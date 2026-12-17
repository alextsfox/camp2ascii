from time import sleep
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import csv
import importlib
import re
import subprocess
import tempfile

import pandas as pd
import numpy as np

import sys
sys.path.insert(0, str((Path(__file__).parent.parent).resolve()))
from camp2ascii import camp2ascii, toa5_to_pandas
from camp2ascii.formats import Config, OutputFormat
from camp2ascii.pipeline import execute_config
from camp2ascii.combine_by_time import combine_by_time


class TestOptionalPyarrow(TestCase):
    def test_import_succeeds_without_pyarrow_and_call_reports_dependency(self):
        code = """
import builtins
real_import = builtins.__import__
def without_pyarrow(name, *args, **kwargs):
    if name == "pyarrow" or name.startswith("pyarrow."):
        raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
    return real_import(name, *args, **kwargs)
builtins.__import__ = without_pyarrow
from camp2ascii import camp2ascii, combine_by_time
try:
    combine_by_time([], measurement_interval="1s", timestamp_alignment="exact")
except ModuleNotFoundError as exc:
    assert exc.name == "pyarrow"
    assert "camp2ascii[extras]" in str(exc)
else:
    raise AssertionError("combine_by_time did not report missing pyarrow")
"""
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_combining_parquet_still_works(self):
        module = importlib.import_module("camp2ascii.combine_by_time")
        path = Path(__file__).parent / "restructure" / "a.parquet"
        with patch.object(module, "get_global_warn", return_value=lambda message: None):
            with patch.object(module, "get_global_log", return_value=lambda message: None):
                result = list(combine_by_time(
                    [path], output_interval=None,
                    measurement_interval="1s", timestamp_alignment="exact",
                ))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][1]["x"].tolist(), list(range(100, 107)))


class TestToa5HeaderFiltering(TestCase):
    def test_cli_hidden_fields_keep_header_and_data_aligned(self):
        project_dir = Path(__file__).resolve().parent.parent
        inputs = ("TOB1_full10.dat", "TOB3_long19.dat")
        options = (
            ([], set()),
            (["-hide-record"], {"RECORD"}),
            (["-hide-timestamps"], {"TIMESTAMP"}),
            (["-hide-record", "-hide-timestamps"], {"RECORD", "TIMESTAMP"}),
        )
        with tempfile.TemporaryDirectory() as directory:
            for input_name in inputs:
                baseline = None
                for option_number, (flags, hidden) in enumerate(options):
                    with self.subTest(input=input_name, flags=flags):
                        output_dir = Path(directory) / input_name / str(option_number)
                        subprocess.run(
                            [
                                sys.executable, "-m", "camp2ascii",
                                str(project_dir / "tests" / "raw" / input_name),
                                "-odir", str(output_dir), "-verbose", "0", *flags,
                            ],
                            cwd=project_dir,
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        files = list(output_dir.glob("*.dat"))
                        self.assertEqual(len(files), 1)
                        with files[0].open(newline="") as stream:
                            rows = list(csv.reader(stream))
                        if baseline is None:
                            baseline = rows
                            continue
                        keep = [i for i, name in enumerate(baseline[1]) if name not in hidden]
                        self.assertEqual(
                            rows[1:],
                            [[row[i] for i in keep] for row in baseline[1:]],
                        )


class TestToa5NumericParsing(TestCase):
    def read_values(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.dat"
            path.write_text(
                '"TOA5","station","CR1000X","1","os","program","123","table"\n'
                '"RECORD","value"\n'
                '"RN","unit"\n'
                '"","Smp"\n'
                + rows,
                encoding="ascii",
            )
            return toa5_to_pandas(path, **kwargs)["value"]

    def test_fraction_after_integer_is_not_truncated(self):
        values = self.read_values('1,1\n2,1.9\n3,"NAN"\n')
        self.assertEqual(values.iloc[:2].tolist(), [1.0, 1.9])
        self.assertTrue(values.isna().iloc[2])

    def test_large_integers_and_missing_values_remain_exact(self):
        values = self.read_values('1,9007199254740993\n2,"NAN"\n', int_na_fill_value=-1)
        self.assertEqual(values.tolist(), [9007199254740993, -1])

    def test_integer_outside_signed_range_with_missing_value(self):
        values = self.read_values('1,18446744073709551615\n2,"NAN"\n')
        self.assertEqual(values.tolist(), [18446744073709551615, -9999])

    def test_large_integer_in_mixed_numeric_column_uses_floats(self):
        values = self.read_values('1,1.5\n2,9007199254740993\n3,"NAN"\n')
        self.assertTrue(pd.api.types.is_float_dtype(values))
        self.assertEqual(values.iloc[:2].tolist(), [1.5, float(9007199254740993)])
        self.assertTrue(values.isna().iloc[2])

    def test_mixed_column_accepts_integer_beyond_uint64(self):
        values = self.read_values('1,1.5\n2,18446744073709551616\n')
        self.assertTrue(pd.api.types.is_float_dtype(values))
        self.assertEqual(values.iloc[1], float(18446744073709551616))

    def test_float_overflow_raises(self):
        with self.assertRaisesRegex(ValueError, "exceeds float range"):
            self.read_values('1,1.5\n2,1e400\n')

    def test_quoted_numeric_text_is_not_converted(self):
        values = self.read_values('1,"000123"\n2,"000456"\n')
        self.assertEqual(values.tolist(), ["000123", "000456"])

    def test_quoted_commas_and_escaped_quotes(self):
        values = self.read_values('1,"hello, world"\n2,"he said ""hi, there"""\n')
        self.assertEqual(values.tolist(), ["hello, world", 'he said "hi, there"'])

    def test_quoted_comma_in_multiline_field(self):
        values = self.read_values('1,"hello,\nworld"\n2,"another, value"\n')
        self.assertEqual(values.tolist(), ["hello,\nworld", "another, value"])

    def test_quoted_comma_before_other_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.dat"
            path.write_text(
                '"TOA5","station","CR1000X","1","os","program","123","table"\n'
                '"RECORD","text","code","measurement"\n'
                '"RN","","",""\n'
                '"","Smp","Smp","Smp"\n'
                '1,"hello, world","00123",42\n',
                encoding="ascii",
            )
            result = toa5_to_pandas(path)
        self.assertEqual(result.loc[1, "text"], "hello, world")
        self.assertEqual(result.loc[1, "code"], "00123")
        self.assertEqual(result.loc[1, "measurement"], 42)


class TestCamp2Ascii(TestCase):
    def test_processing_error_reports_path_and_continues(self):
        for paths in ([Path("bad"), Path("good")], [Path("first"), Path("bad"), Path("good")]):
            with self.subTest(paths=paths):
                cfg = Config(
                    input_files=paths, out_dir=Path("."), stop_cond=0, pbar=None,
                    store_record_numbers=True, store_timestamp=True, timedate_filenames=None,
                    time_interval=None, contiguous_timeseries=0, append_to_last_file=False,
                    output_format=OutputFormat.PANDAS, verbose=1, mode="api", log_file=None,
                )

                def process(path, stop_cond):
                    if path == Path("bad"):
                        raise ValueError("invalid input")
                    return pd.DataFrame({"file": [str(path)]}), None

                with patch("camp2ascii.pipeline.process_file", side_effect=process):
                    with self.assertWarnsRegex(UserWarning, r"Error processing file bad: invalid input"):
                        results = list(execute_config(cfg))

                self.assertEqual([df["file"][0] for df in results], [str(p) for p in paths if p != Path("bad")])

    def test_replicate_cardconvert(self):
        parent = Path(__file__).parent.resolve()
        in_dir = parent / "raw"
        out_dir = parent / "c2a"
        out_dir.mkdir(parents=True, exist_ok=True)

        def _string_to_hash(val):
            if pd.isna(val):
                return np.nan
            return sum(ord(c) for c in str(val))

        for c2a_file in out_dir.iterdir():
            c2a_file.unlink(missing_ok=True)

        try:
            out_files = list(camp2ascii(in_dir, out_dir, pbar=True, verbose=3, timedate_filenames=1))
            out_files = sorted(out_files)
            cc_files = sorted((out_dir.parent / "cc").glob("*.dat"))
            for cc_file, c2a_file in zip(cc_files, out_files):

                c2a_df = pd.read_csv(c2a_file, skiprows=[0, 2, 3], na_values=["NAN", '"NAN"'])
                c2a_df["TIMESTAMP"] = pd.to_datetime(c2a_df["TIMESTAMP"], format="ISO8601")
                cc_df = pd.read_csv(cc_file, skiprows=[0, 2, 3], na_values=["NAN", '"NAN"'])
                cc_df["TIMESTAMP"] = pd.to_datetime(cc_df["TIMESTAMP"], format="ISO8601")

                if "temp_TMx(1)" in cc_df.columns:
                    cc_df["temp_TMx(1)"] = pd.to_datetime(cc_df["temp_TMx(1)"], format="ISO8601")
                    c2a_df["temp_TMx(1)"] = pd.to_datetime(c2a_df["temp_TMx(1)"], format="ISO8601")
                
                for col in cc_df.columns:
                    if col in {"TIMESTAMP", "temp_TMx(1)"}:
                        cc_df[col] = cc_df[col].astype(np.int64)
                        c2a_df[col] = c2a_df[col].astype(np.int64)
                    elif (
                        pd.api.types.is_string_dtype(cc_df[col])
                        or pd.api.types.is_string_dtype(c2a_df[col])
                    ):
                        cc_df[col] = cc_df[col].str.replace(r"\'", "'")
                        c2a_df[col] = c2a_df[col].str.replace(r"\'", "'")
                        cc_df[col] = cc_df[col].map(_string_to_hash)
                        c2a_df[col] = c2a_df[col].map(_string_to_hash)
                    cc_df[col] = cc_df[col].astype(np.float64)
                    c2a_df[col] = c2a_df[col].astype(np.float64)

                cc_df = cc_df.set_index("RECORD")
                c2a_df = c2a_df.set_index("RECORD")

                self.assertTrue(np.allclose(cc_df, c2a_df, equal_nan=True), f"TOB conversion did not match reference data for file {c2a_file.name}")
        finally:
            for c2a_file in out_dir.iterdir():
                c2a_file.unlink(missing_ok=True)
                pass

    def test_output_format(self):
        parent = Path(__file__).parent.resolve()
        in_dir = parent / "raw"
        out_dir = parent / "c2a"
        out_dir.mkdir(parents=True, exist_ok=True)

        for c2a_file in out_dir.iterdir():
            c2a_file.unlink(missing_ok=True)

        try:
            # only test 3 files to save time, and since the output format should be consistent across files
            in_files = sorted(in_dir.glob("*.dat"))[:3]
            print(in_files)

            # strict TOA5 format
            out_files = list(camp2ascii(in_files, out_dir, pbar=False, verbose=0, timedate_filenames=1, output_format=0))
            for out_file in out_files:
                with open(out_file, "r") as f:
                    lines = f.readline()
                    self.assertEqual(lines.strip().split(",")[0], '"TOA5"', f"Expected TOA5 format for output file {out_file.name} when output_format=0")
                self.assertEqual(out_file.suffix, ".dat", f"Expected .dat extension for output file {out_file.name} when output_format=0")
                self.assertEqual(out_file.stem.split("_")[0], "TOA5", f"Expected filename to start with 'TOA5_' for output file {out_file.name} when output_format=0")

            # csv
            out_files = list(camp2ascii(in_files, out_dir, pbar=False, verbose=0, timedate_filenames=1, output_format=1))
            for out_file in out_files:
                with open(out_file, "r") as f:
                    lines = f.readline()
                    self.assertNotEqual(lines.strip().split(",")[0], '"TOA5"', f"Expected non-TOA5 format for output file {out_file.name} when output_format=1")
                self.assertEqual(out_file.suffix, ".csv", f"Expected .csv extension for output file {out_file.name} when output_format=1")

            # feather
            out_files = list(camp2ascii(in_files, out_dir, pbar=False, verbose=0, timedate_filenames=1, output_format=2))
            for out_file in out_files:
                self.assertEqual(out_file.suffix, ".feather", f"Expected .feather extension for output file {out_file.name} when output_format=2")
                try:
                    pd.read_feather(out_file)  # just test that it can be read without error
                except Exception as e:
                    self.fail(f"Expected valid feather file for output file {out_file.name} when output_format=2, but got error: {e}")
            
            # parquet
            out_files = list(camp2ascii(in_files, out_dir, pbar=False, verbose=0, timedate_filenames=1, output_format=3))
            for out_file in out_files:
                self.assertEqual(out_file.suffix, ".parquet", f"Expected .parquet extension for output file {out_file.name} when output_format=3")
                try:
                    pd.read_parquet(out_file)  # just test that it can be read without error
                except Exception as e:
                    self.fail(f"Expected valid parquet file for output file {out_file.name} when output_format=3, but got error: {e}")

            # yield pandas dataframe
            out_df_gen = camp2ascii(in_files, out_dir, pbar=False, verbose=0, timedate_filenames=1, output_format=4)
            for out_df in out_df_gen:
                self.assertIsInstance(out_df, pd.DataFrame, f"Expected output to be a pandas DataFrame when output_format=4, but got {type(out_df)}")
            
        finally:
            for c2a_file in out_dir.iterdir():
                c2a_file.unlink(missing_ok=True)
                pass


    # ------------------------------------------------------------------ #
    # combine_by_time: helpers
    # ------------------------------------------------------------------ #
    _TC_DATA: Path = Path(__file__).parent / "restructure"
    _TC_DAY: str = "2026-01-01 "
    _TC_MODULE: str = "camp2ascii.restructure"
    def _tc_files(self, *names: str) -> list[Path]:
        paths: list[Path] = [self._TC_DATA / f"{n}.parquet" for n in names]
        missing: list[str] = [p.name for p in paths if not p.exists()]
        if missing:
            self.fail(f"Missing test data {missing}; convert the matching .csv in {self._TC_DATA}")
        return paths

    def _tc_run(
        self,
        names: list[str],
        output_interval: str | None,
        meas: str = "1s",
        **kwargs: object,
    ) -> tuple[list[tuple[pd.Timestamp, pd.DataFrame]], dict[str, list[str]]]:
        """Run combine_by_time with warn/log captured. Returns (windows, messages)."""
        msgs: dict[str, list[str]] = {"warn": [], "log": []}
        with patch(f"{self._TC_MODULE}.get_global_warn", return_value=msgs["warn"].append):
            with patch(f"{self._TC_MODULE}.get_global_log", return_value=msgs["log"].append):
                out: list[tuple[pd.Timestamp, pd.DataFrame]] = list(
                    combine_by_time(
                        self._tc_files(*names),
                        output_interval,
                        measurement_interval=meas,
                        **kwargs,
                    )
                )
        return out, msgs

    def _tc_t(self, clock: str, tz: str | None = None) -> pd.Timestamp:
        return pd.Timestamp(self._TC_DAY + clock, tz=tz)

    @staticmethod
    def _tc_labels(out: list[tuple[pd.Timestamp, pd.DataFrame]]) -> list[str]:
        return [ts.strftime("%H:%M:%S") for ts, _ in out]

    def _tc_check_window(self, ts: pd.Timestamp, df: pd.DataFrame, span: str, meas: str) -> None:
        """Invariants every output window must satisfy."""
        span_td: pd.Timedelta = pd.Timedelta(span)
        meas_td: pd.Timedelta = pd.Timedelta(meas)
        self.assertEqual(df.index[0], ts)
        self.assertEqual(df.index[-1], ts + span_td - meas_td)
        self.assertEqual(len(df), span_td // meas_td)
        self.assertTrue(df.index.is_monotonic_increasing, "index not sorted")
        self.assertTrue(df.index.is_unique, "index has duplicates")
        self.assertTrue((np.diff(df.index.asi8) == meas_td.value).all(), "index not continuous")
        self.assertTrue((df.dtypes == np.float32).all(), f"dtypes: {df.dtypes.to_dict()}")

    @staticmethod
    def _tc_assert_values(series: pd.Series, expected: list[float]) -> None:
        # assert_array_equal treats NaN == NaN positionally
        np.testing.assert_array_equal(series.to_numpy(), np.array(expected, dtype=np.float32))

    def _tc_assert_warned(self, msgs: dict[str, list[str]], *substrings: str) -> None:
        self.assertTrue(
            any(all(s in m for s in substrings) for m in msgs["warn"]),
            f"No warning containing {substrings}; got: {msgs['warn']}",
        )

    # ------------------------------------------------------------------ #
    # combine_by_time: windows
    # ------------------------------------------------------------------ #
    def test_combine_spec_example(self) -> None:
        nan: float = np.nan
        out, msgs = self._tc_run(["d", "c", "b", "a"], "5s")

        self.assertEqual(self._tc_labels(out), ["12:00:00", "12:00:05", "12:00:20", "12:00:25"])
        for ts, df in out:
            with self.subTest(window=str(ts)):
                self._tc_check_window(ts, df, "5s", "1s")

        w: dict[str, pd.DataFrame] = {lab: df for lab, (_, df) in zip(self._tc_labels(out), out)}
        self._tc_assert_values(w["12:00:00"]["x"], [100, 101, 102, 103, 104])
        self._tc_assert_values(w["12:00:05"]["x"], [105, 106, 207, 208, nan])  # a + b, NaN tail
        self._tc_assert_values(w["12:00:20"]["x"], [nan, nan, nan, 423, 424])  # NaN head
        self._tc_assert_values(w["12:00:25"]["x"], [425, 426, 427, 428, 429])
        self._tc_assert_warned(msgs, "c.parquet", "empty")

    def test_combine_input_order_does_not_matter(self) -> None:
        ordered, _ = self._tc_run(["a", "b", "c", "d"], "5s")
        shuffled, _ = self._tc_run(["d", "b", "a", "c"], "5s")
        self.assertEqual(self._tc_labels(ordered), self._tc_labels(shuffled))
        for (ts, df1), (_, df2) in zip(ordered, shuffled):
            with self.subTest(window=str(ts)):
                pd.testing.assert_frame_equal(df1, df2)

    def test_combine_fill_empty_windows(self) -> None:
        out, _ = self._tc_run(["a", "b", "c", "d"], "5s", fill_empty_windows=True)
        self.assertEqual(
            self._tc_labels(out),
            ["12:00:00", "12:00:05", "12:00:10", "12:00:15", "12:00:20", "12:00:25"],
        )
        for ts, df in out:
            with self.subTest(window=str(ts)):
                self._tc_check_window(ts, df, "5s", "1s")
        self.assertTrue(out[2][1].isna().all().all())
        self.assertTrue(out[3][1].isna().all().all())

    def test_combine_output_interval_none_spans_everything(self) -> None:
        out, _ = self._tc_run(["a", "b", "c", "d"], None)
        self.assertEqual(len(out), 1)
        ts, df = out[0]
        self.assertEqual(ts, self._tc_t("12:00:00"))
        self._tc_check_window(ts, df, "30s", "1s")  # 12:00:00 .. 12:00:29
        self.assertEqual(df["x"].count(), 7 + 2 + 7)

    def test_combine_sub_second_interval(self) -> None:
        nan: float = np.nan
        out, _ = self._tc_run(["hf"], "1s", meas="100ms")
        self.assertEqual(self._tc_labels(out), ["12:00:00", "12:00:01"])
        for ts, df in out:
            with self.subTest(window=str(ts)):
                self._tc_check_window(ts, df, "1s", "100ms")
        self.assertEqual(out[0][1].index[-1], self._tc_t("12:00:00.900"))
        self._tc_assert_values(out[0][1]["x"], [0, 1, 2, 3, 4] + [nan] * 5)
        self._tc_assert_values(out[1][1]["x"], [nan, nan, 5] + [nan] * 7)

    # ------------------------------------------------------------------ #
    # combine_by_time: duplicates
    # ------------------------------------------------------------------ #
    def test_combine_overlapping_files_resolved_chronologically(self) -> None:
        nan: float = np.nan
        expected: dict[object, list[float]] = {
            "first": [1, 1, 1, 1, 1, 1, 2, 2, 2, nan],
            "last": [1, 1, 1, 2, 2, 2, 2, 2, 2, nan],
            False: [1, 1, 1, nan, nan, nan, 2, 2, 2, nan],
        }
        orders: list[list[str]] = [
            ["overlap_early", "overlap_late"],
            ["overlap_late", "overlap_early"],
        ]
        for keep, values in expected.items():
            for order in orders:
                with self.subTest(keep=keep, order=order):
                    out, _ = self._tc_run(order, "10s", keep=keep)
                    self.assertEqual(len(out), 1)
                    ts, df = out[0]
                    self._tc_check_window(ts, df, "10s", "1s")
                    self._tc_assert_values(df["x"], values)

    def test_combine_unsorted_duplicates_within_file(self) -> None:
        nan: float = np.nan
        cases: list[tuple[object, list[float]]] = [
            ("first", [1, 2, 4, 5, nan]),
            ("last", [1, 3, 4, 5, nan]),
            (False, [1, nan, 4, 5, nan]),
        ]
        for keep, values in cases:
            with self.subTest(keep=keep):
                out, _ = self._tc_run(["dup_within"], "5s", keep=keep)
                self.assertEqual(len(out), 1)
                ts, df = out[0]
                self._tc_check_window(ts, df, "5s", "1s")
                self._tc_assert_values(df["x"], values)

    # ------------------------------------------------------------------ #
    # combine_by_time: columns and timestamps
    # ------------------------------------------------------------------ #
    def test_combine_column_union(self) -> None:
        nan: float = np.nan
        out, msgs = self._tc_run(["cols_yz", "cols_xy"], "10s")
        self.assertEqual(len(out), 1)
        ts, df = out[0]
        self._tc_check_window(ts, df, "10s", "1s")
        self.assertEqual(list(df.columns), ["x", "y", "z"])  # chronological first appearance
        self._tc_assert_values(df["x"], [10, 11, 12] + [nan] * 7)
        self._tc_assert_values(df["y"], [20, 21, 22, 23, 24, 25] + [nan] * 4)
        self._tc_assert_values(df["z"], [nan] * 3 + [33, 34, 35] + [nan] * 4)
        self._tc_assert_warned(msgs, "differing columns")

    def test_combine_off_grid_timestamps(self) -> None:
        nan: float = np.nan
        out, msgs = self._tc_run(["jitter"], "10s")
        self.assertEqual(len(out), 1)
        ts, df = out[0]
        self._tc_check_window(ts, df, "10s", "1s")
        self._tc_assert_values(df["x"], [0, 1, 2, 3, 4] + [nan] * 5)  # 05.500 dropped
        self._tc_assert_warned(msgs, "rounded")
        self._tc_assert_warned(msgs, "still off the grid")

    # ------------------------------------------------------------------ #
    # combine_by_time: timezones
    # ------------------------------------------------------------------ #
    def test_combine_tz_converted_to_first_input_file(self) -> None:
        nan: float = np.nan
        cases: list[tuple[list[str], str]] = [
            (["tz_utc", "tz_offset"], "0h"),
            (["tz_offset", "tz_utc"], "1h"),
        ]
        for order, offset in cases:
            with self.subTest(order=order):
                out, _ = self._tc_run(order, "10s")
                self.assertEqual(len(out), 1)
                ts, df = out[0]
                self._tc_check_window(ts, df, "10s", "1s")
                self.assertEqual(df.index[0].utcoffset(), pd.Timedelta(offset))
                self.assertEqual(df.index[0], self._tc_t("12:00:00", tz="UTC"))
                self._tc_assert_values(df["x"], [0, 1, 2, 3, 4, 5] + [nan] * 4)

    def test_combine_mixed_naive_and_aware_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "tz"):
            self._tc_run(["a", "tz_utc"], "10s")

    # ------------------------------------------------------------------ #
    # combine_by_time: bad inputs and limits
    # ------------------------------------------------------------------ #
    def test_combine_skips_file_without_datetime_index(self) -> None:
        out, msgs = self._tc_run(["no_index", "a"], "5s")
        self.assertEqual(self._tc_labels(out), ["12:00:00", "12:00:05"])
        self._tc_assert_warned(msgs, "no_index", "DatetimeIndex")

    def test_combine_size_warning(self) -> None:
        with patch(f"{self._TC_MODULE}.SIZE_WARN_BYTES", 1):
            _, msgs = self._tc_run(["a"], "5s")
        self._tc_assert_warned(msgs, "SIZE_WARN_BYTES")

    def test_combine_invalid_arguments_raise_eagerly(self) -> None:
        cases: list[dict[str, object]] = [
            {"output_interval": "1min", "measurement_interval": "7s"},
            {"output_interval": "1h", "measurement_interval": "banana"},
            {"output_interval": "1h", "measurement_interval": "1s", "keep": "middle"},
            {"output_interval": "1h", "measurement_interval": "1s", "float_format": "int32"},
        ]
        for kwargs in cases:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaises(ValueError):
                    combine_by_time([], **kwargs)  # no list(): must raise at call time