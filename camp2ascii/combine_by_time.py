"""Combine time-series parquet files into fixed-span, gap-filled DataFrames.

Input files may be unordered, overlapping, empty, or have differing columns.
Output windows are aligned to ``origin`` and contain exactly
``output_interval / measurement_interval`` rows, with missing timestamps
filled by all-NaN rows.

Memory: only files overlapping the current window (plus carry-over from
earlier files) are held at once. Each single input file must fit in memory.
"""

from __future__ import annotations

from collections.abc import Generator, Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Union
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    import pyarrow as pa

from .logginghandler import get_global_log
from .warninghandler import get_global_warn

__all__ = ["combine_by_time"]

#: Warn if one output window is estimated to exceed this many bytes in memory.
SIZE_WARN_BYTES: int = 1_000_000_000
#: Off-grid timestamps are rounded to this resolution.
SNAP_RESOLUTION: str = "10ms"

KeepOption = Literal["first", "last", False]
IntervalLike = Union[str, pd.Timedelta]
AlignmentLike = Literal["start", "end", "exact"]


@dataclass(frozen=True)
class _FileInfo:
    path: Path
    order: int  # position in the user's input list (tie-breaker)
    columns: tuple[str, ...]
    tz: str | None
    index_name: Hashable = None
    start_ns: int = 0
    end_ns: int = 0


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def combine_by_time(
    files: Iterable[Path | str],
    output_interval: IntervalLike | None = "1d",
    *,
    measurement_interval: IntervalLike,
    timestamp_alignment: AlignmentLike,
    origin: str | pd.Timestamp = "1970-01-01 00:00:00",
    keep: KeepOption = "first",
    fill_empty_windows: bool = False,
    float_format: npt.DTypeLike = "float32",
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """
    Similar to the `Use Time` option in the Campbell Scientific CardConvert software, 
    the `combine_by_time` function combines data files and reorganizes them into 
    regular time intervals, such as one DataFrame per day, regardless of the original 
    file boundaries. It yields (interval_start, DataFrame) pairs that you can save 
    or analyze separately; omit output_interval to combine all data into a single 
    DataFrame. The resulting files will completely fill each time window with data, 
    including NaNs for any missing timestamps, allowing them to be passed to downstream 
    software such as EddyPro.

    Currently, the `combine_by_time` function requires the input files to be in 
    parquet format, and requires pyarrow to be installed.

    Requires pyarrow.

    Parameters
    ----------
    files : Iterable[Path | str]
        Parquet files with a pandas ``DatetimeIndex``, in any order, possibly
        overlapping. Empty, unreadable, or non-DatetimeIndex files are skipped
        with a warning.
    output_interval : IntervalLike | None
        Span of each output window, parseable by ``pd.to_timedelta``
        (``"30min"``, ``"1h"``, ``"1d"``). Must be a whole multiple of
        ``measurement_interval``. ``None`` yields one window covering all
        data, including gaps between files.
    measurement_interval : IntervalLike
        Sampling interval of the data (``"100ms"``, ``"1s"``, for example). Required.
    timestamp_alignment : AlignmentLike
        Alignment of the timestamps within each output window. Can be ``"start"``, ``"end"``, or ``"exact"``. Required.
        **See important note below on timestamp alignment.**
    origin : str | pd.Timestamp
        Anchor for window and sample-grid boundaries. A naive origin is
        localized to the data's timezone (or left naive if the data is naive).
    keep : KeepOption
        Duplicate policy for ``Index.duplicated``: ``"first"`` (keep first occurrence), ``"last"`` (keep last occurrence),
        or ``False`` (drop all copies). Applied chronologically.
    fill_empty_windows : bool
        If True, the function will yield windows even when no data is present, filled with NaNs.
        Windows before the first or after the last sample are never yielded.
    float_format : npt.DTypeLike
        Floating dtype for all output columns.
    
    Important
    ---------
        ``"timestamp_alignment"`` affects how measurements on the borders of windows are interpreted:
        * ``"start"`` assumes the timestamp marks the beginning of each measurement interval. 
        * ``"end"`` assumes the timestamp marks the end of each measurement interval (This is the Campbell Scientific convention for averaged data).
        * ``"exact"`` assumes the timestamp marks the exact time the measurement was taken (same behavior as ``"start"``).

        ``"start"`` and ``"end"`` apply to averaged data, while ``"exact"`` applies to instantaneous measurements.

        With ``"start"`` and ``"exact"``, the first timestamp in each output window will be ``window_start``, and the last timestamp will be ``window_start + output_interval - measurement_interval``.

        With ``"end"``, the first timestamp in each output window will be ``window_start + measurement_interval``, and the last timestamp will be ``window_start + output_interval``.

        For example: for a 12hr output window with a 30 minute measurement interval, the timestamps will be aligned as follows:

        * With ``"start"`` or ``"exact"``, the timestamps will be ``00:00, 00:30, 01:00, ..., 11:30``.
        * With ``"end"``, the timestamps will be ``00:30, 01:00, 01:30, ..., 12:00``.

    Yields
    ------
    window_start, df
        ``df`` has a sorted, unique, continuous index from ``window_start`` to
        ``window_start + output_interval - measurement_interval`` inclusive,
        and the union of all input columns.

    """
    try:
        import pyarrow.parquet
    except ModuleNotFoundError as err:
        if err.name != "pyarrow":
            raise
        raise ModuleNotFoundError(
            "combine_by_time requires pyarrow; install it with "
            "`pip install 'camp2ascii[extras]'`.",
            name="pyarrow",
        ) from err

    warn = get_global_warn()

    meas_ns: int = _parse_interval(measurement_interval, "measurement_interval")
    span_ns: int | None = None
    if output_interval is not None:
        span_ns = _parse_interval(output_interval, "output_interval")
        if span_ns % meas_ns:
            raise ValueError(
                f"output_interval={output_interval!r} is not a whole multiple of "
                f"measurement_interval={measurement_interval!r}"
            )
        if span_ns < 30*60*1e9:  # less than 30 minutes
            warn(f"output_interval ({span_ns/1e9/60:.2f} min) is less than 30 minutes.")
    if keep is not False and keep not in ("first", "last"):
        raise ValueError(f"keep must be 'first', 'last', or False, got {keep!r}")
    dtype: np.dtype = np.dtype(float_format)
    if dtype.kind != "f":
        raise ValueError(f"float_format must be a floating dtype, got {dtype}")
    try:
        origin_ts: pd.Timestamp = pd.Timestamp(origin)
    except (ValueError, TypeError) as err:
        raise ValueError(f"origin={origin!r} is not a valid timestamp") from err

    if timestamp_alignment not in ("start", "end", "exact"):
        raise ValueError(
            f"timestamp_alignment must be 'start', 'end', or 'exact', got {timestamp_alignment!r}"
        )
    
    paths: list[Path] = [Path(f) for f in files]  # materialize: read twice
    return _iter_windows(
        paths, span_ns, meas_ns, origin_ts, keep, fill_empty_windows, dtype, timestamp_alignment,
    )

# --------------------------------------------------------------------------- #
# Core loop
# --------------------------------------------------------------------------- #
def _iter_windows(
    paths: Sequence[Path],
    span_ns: int | None,
    meas_ns: int,
    origin: pd.Timestamp,
    keep: KeepOption,
    fill_empty: bool,
    dtype: np.dtype,
    timestamp_alignment: AlignmentLike,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    warn = get_global_warn()
    log = get_global_log()

    # ---- Pass 1: metadata + index scan ----
    infos: list[_FileInfo] = _read_schemas(paths)
    if not infos:
        warn("No usable input files; nothing to combine")
        return
    if len({info.tz is None for info in infos}) > 1:
        naive = [str(i.path) for i in infos if i.tz is None]
        aware = [str(i.path) for i in infos if i.tz is not None]
        raise ValueError(
            f"Cannot mix tz-naive and tz-aware indexes. Naive: {naive}; "
            f"aware: {aware}"
        )
    tz: str | None = infos[0].tz  # first usable file in input order
    origin_ns: int = _origin_ns(origin, tz)

    scanned: list[_FileInfo] = []
    for info in infos:
        result = _scan_index(info, origin_ns, meas_ns)
        if result is not None:
            scanned.append(result)
    if not scanned:
        warn("No usable input files after index scan; nothing to combine")
        return
    scanned.sort(key=lambda i: (i.start_ns, i.order))  # chronological

    columns: list[str] = _union_columns(scanned)
    index_name: Hashable = scanned[0].index_name

    # ---- Window geometry ----
    first_ns: int = scanned[0].start_ns
    last_ns: int = max(i.end_ns for i in scanned)
    if span_ns is None:  # single window over everything, gaps included
        anchor_ns: int = _floor(first_ns, origin_ns, meas_ns)
        span_ns = _floor(last_ns, origin_ns, meas_ns) + meas_ns - anchor_ns  
    else:
        offset_ns: int = meas_ns if timestamp_alignment == "end" else 0
        anchor_ns = origin_ns + offset_ns

    n_rows: int = span_ns // meas_ns
    est_bytes: int = n_rows * (len(columns) * dtype.itemsize + 8)  # +8: index
    if est_bytes > SIZE_WARN_BYTES:
        warn(
            f"Each output window is ~{est_bytes / 1e9:.2f} GB in memory "
            f"({n_rows:,} rows x {len(columns)} columns as {dtype}), above "
            f"SIZE_WARN_BYTES={SIZE_WARN_BYTES:,}"
        )
    log(
        f"Combining {len(scanned)} file(s): {n_rows:,} rows/window, "
        f"{len(columns)} columns, tz={tz}"
    )

    def window_start(ns: int) -> int:
        return _floor(ns, anchor_ns, span_ns)

    # ---- Pass 2: stream ----
    buffer: list[pd.DataFrame] = []
    next_file: int = 0
    n_yielded: int = 0
    w0: int = window_start(first_ns)
    while True:
        w1: int = w0 + span_ns
        # Load every file that could contribute to [w0, w1).
        while next_file < len(scanned) and scanned[next_file].start_ns < w1:
            df = _load_file(
                scanned[next_file], columns, tz, index_name,
                origin_ns, meas_ns, keep, dtype,
            )
            if len(df):
                buffer.append(df)
            next_file += 1

        parts, buffer = _split_buffer(buffer, w1)
        if parts or fill_empty:
            grid = _index_from_ns(
                np.arange(w0, w1, meas_ns, dtype=np.int64), tz, index_name
            )
            start_ts: pd.Timestamp = grid[0]
            yield start_ts, _build_window(
                parts, grid, columns, dtype, keep, f"window {start_ts}"
            )
            n_yielded += 1

        if next_file >= len(scanned) and not buffer:
            break
        if fill_empty:
            w0 = w1
        else:  # jump straight to the next window that has data
            pending: list[int] = [int(p.index.asi8[0]) for p in buffer]
            if next_file < len(scanned):
                pending.append(scanned[next_file].start_ns)
            w0 = max(w1, window_start(min(pending)))

    log(f"Yielded {n_yielded} window(s)")


# --------------------------------------------------------------------------- #
# Pass 1 helpers
# --------------------------------------------------------------------------- #
def _read_schemas(paths: Sequence[Path]) -> list[_FileInfo]:
    """Footer-only checks: readable, non-empty, timestamp index, tz, columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    warn = get_global_warn()
    log = get_global_log()

    infos: list[_FileInfo] = []
    for order, path in enumerate(paths):
        try:
            n_rows: int = pq.read_metadata(path).num_rows
            schema: pa.Schema = pq.read_schema(path)
        except (OSError, pa.ArrowException) as err:
            warn(f"Skipping {path}: cannot read parquet metadata ({err})")
            continue
        if n_rows == 0:
            warn(f"Skipping {path}: file is empty")
            continue
        index_cols: list = (schema.pandas_metadata or {}).get("index_columns", [])
        if len(index_cols) != 1 or not isinstance(index_cols[0], str):
            warn(f"Skipping {path}: no DatetimeIndex found in pandas metadata")
            continue
        index_type: pa.DataType = schema.field(index_cols[0]).type
        if not pa.types.is_timestamp(index_type):
            warn(f"Skipping {path}: index type is {index_type}, not a DatetimeIndex")
            continue
        columns: tuple[str, ...] = tuple(n for n in schema.names if n != index_cols[0])
        infos.append(
            _FileInfo(path=path, order=order, columns=columns, tz=_arrow_tz(index_type))
        )
        log(f"Found {path}: {n_rows:,} rows, {len(columns)} columns, tz={_arrow_tz(index_type)}")
    return infos


def _scan_index(info: _FileInfo, origin_ns: int, meas_ns: int) -> _FileInfo | None:
    """Read only the index to get the file's (snapped) time range."""
    import pyarrow as pa

    warn = get_global_warn()

    try:
        index = pd.read_parquet(info.path, engine="pyarrow", columns=[]).index
    except (OSError, pa.ArrowException) as err:
        warn(f"Skipping {info.path}: cannot read index ({err})")
        return None
    if not isinstance(index, pd.DatetimeIndex):
        warn(f"Skipping {info.path}: index is {type(index).__name__}, not DatetimeIndex")
        return None
    _, ns, _, _ = _normalize_index(index, origin_ns, meas_ns)
    if ns.size == 0:
        warn(f"Skipping {info.path}: index contains only NaT")
        return None
    return replace(
        info, index_name=index.name, start_ns=int(ns.min()), end_ns=int(ns.max())
    )


def _union_columns(infos: Sequence[_FileInfo]) -> list[str]:
    """Union of columns in order of first (chronological) appearance."""
    warn = get_global_warn()

    union: dict[str, None] = {}
    for info in infos:
        for col in info.columns:
            union.setdefault(col, None)
    columns: list[str] = list(union)

    full: set[str] = set(columns)
    missing: list[tuple[str, list[str]]] = [
        (info.path.name, sorted(full - set(info.columns)))
        for info in infos
        if set(info.columns) != full
    ]
    if missing:
        shown: str = "; ".join(f"{name} missing {cols}" for name, cols in missing[:10])
        more: str = f" (+{len(missing) - 10} more files)" if len(missing) > 10 else ""
        warn(
            "Input files have differing columns; missing columns are filled "
            f"with NaN: {shown}{more}"
        )
    return columns


# --------------------------------------------------------------------------- #
# Pass 2 helpers
# --------------------------------------------------------------------------- #
def _load_file(
    info: _FileInfo,
    columns: list[str],
    tz: tzinfo | None,
    index_name: Hashable,
    origin_ns: int,
    meas_ns: int,
    keep: KeepOption,
    dtype: np.dtype,
) -> pd.DataFrame:
    """Read one file: snap -> sort -> dedupe -> union columns -> float dtype."""
    warn = get_global_warn()
    log = get_global_log()

    df: pd.DataFrame = pd.read_parquet(info.path, engine="pyarrow")
    valid, ns, n_snapped, n_off = _normalize_index(df.index, origin_ns, meas_ns)
    n_nat: int = int((~valid).sum())
    if n_nat:
        warn(f"{info.path}: dropped {n_nat:,} NaT timestamp(s)")
        df = df[valid]
    if n_snapped:
        warn(
            f"{info.path}: {n_snapped:,} timestamp(s) off the "
            f"{pd.Timedelta(meas_ns)} grid; rounded to nearest {SNAP_RESOLUTION}"
        )
    if n_off:
        warn(
            f"{info.path}: {n_off:,} timestamp(s) still off the grid after "
            "rounding; they will be dropped"
        )
    df.index = _index_from_ns(ns, tz, index_name)
    df = df.sort_index(kind="stable")
    df = _drop_duplicates(df, keep, str(info.path))
    df = _to_float(df.reindex(columns=columns), dtype, str(info.path))
    log(f"Loaded {info.path}: {len(df):,} rows")
    return df


def _split_buffer(
    buffer: list[pd.DataFrame], end_ns: int
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Split each buffered frame into (rows before end_ns, remainder)."""
    parts: list[pd.DataFrame] = []
    remainder: list[pd.DataFrame] = []
    for frame in buffer:
        cut: int = int(np.searchsorted(frame.index.asi8, end_ns, side="left"))
        if cut > 0:
            parts.append(frame.iloc[:cut])
        if cut < len(frame):
            remainder.append(frame.iloc[cut:])
    return parts, remainder


def _build_window(
    parts: list[pd.DataFrame],
    grid: pd.DatetimeIndex,
    columns: list[str],
    dtype: np.dtype,
    keep: KeepOption,
    label: str,
) -> pd.DataFrame:
    """Sort -> dedupe -> reindex onto the full grid (gaps become NaN rows)."""
    if not parts:
        return pd.DataFrame(
            np.full((len(grid), len(columns)), np.nan, dtype=dtype),
            index=grid,
            columns=columns,
        )
    df: pd.DataFrame = parts[0] if len(parts) == 1 else pd.concat(parts)
    df = df.sort_index(kind="stable")  # stable: earlier file wins ties
    df = _drop_duplicates(df, keep, label)
    return df.reindex(grid)


def _drop_duplicates(df: pd.DataFrame, keep: KeepOption, label: str) -> pd.DataFrame:
    log = get_global_log()

    dup: np.ndarray = df.index.duplicated(keep=keep)
    n_dup: int = int(dup.sum())
    if n_dup:
        log(f"{label}: dropped {n_dup:,} duplicate timestamp row(s) (keep={keep!r})")
        df = df[~dup]
    return df


def _to_float(df: pd.DataFrame, dtype: np.dtype, label: str) -> pd.DataFrame:
    warn = get_global_warn()

    non_numeric: list[str] = [
        c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c].dtype)
    ]
    if non_numeric:
        warn(
            f"{label}: non-numeric column(s) {non_numeric} coerced to {dtype}; "
            "unparseable values become NaN"
        )
        df = df.assign(**{c: pd.to_numeric(df[c], errors="coerce") for c in non_numeric})
    return df.astype(dtype)


# --------------------------------------------------------------------------- #
# Time arithmetic (all integer nanoseconds; UTC ns for tz-aware data)
# --------------------------------------------------------------------------- #
def _parse_interval(value: object, name: str) -> int:
    try:
        td = pd.to_timedelta(value)
    except (ValueError, TypeError) as err:
        raise ValueError(f"{name}={value!r} is not parseable by pd.to_timedelta") from err
    if not isinstance(td, pd.Timedelta) or pd.isna(td) or td <= pd.Timedelta(0):
        raise ValueError(f"{name} must be a single positive duration, got {value!r}")
    return int(td.value)


def _origin_ns(origin: pd.Timestamp, tz: tzinfo | None) -> int:
    if tz is None:
        if origin.tz is not None:
            raise ValueError("origin is tz-aware but the data are tz-naive")
        return int(origin.value)
    if origin.tz is None:
        origin = origin.tz_localize(tz)
    return int(origin.value)  # .value is always ns (UTC for aware)

def _arrow_tz(index_type: pa.TimestampType) -> tzinfo | None:
    """Arrow tz string ('UTC', 'Europe/Berlin', '+01:00') -> tzinfo object."""
    import pyarrow as pa

    if index_type.tz is None:
        return None
    return pa.array([], type=index_type).to_pandas().dt.tz

def _floor(ns: int, anchor_ns: int, step_ns: int) -> int:
    return anchor_ns + ((ns - anchor_ns) // step_ns) * step_ns


def _normalize_index(
    index: pd.DatetimeIndex, origin_ns: int, meas_ns: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return (valid_mask, snapped_ns_of_valid_rows, n_snapped, n_still_off)."""
    valid: np.ndarray = ~np.asarray(index.isna())
    if hasattr(index, "as_unit"):  # pandas >= 2 may read s/ms/us resolution
        index = index.as_unit("ns")
    ns: np.ndarray = index.asi8[valid]
    ns, n_snapped, n_off = _snap_to_grid(ns, origin_ns, meas_ns)
    return valid, ns, n_snapped, n_off


def _snap_to_grid(
    ns: np.ndarray, origin_ns: int, meas_ns: int
) -> tuple[np.ndarray, int, int]:
    """Round only off-grid stamps to SNAP_RESOLUTION; on-grid stamps untouched."""
    off: np.ndarray = (ns - origin_ns) % meas_ns != 0
    n_snapped: int = int(off.sum())
    if n_snapped == 0:
        return ns, 0, 0
    snap_ns: int = int(pd.Timedelta(SNAP_RESOLUTION).value)
    ns = ns.copy()
    ns[off] = ((ns[off] + snap_ns // 2) // snap_ns) * snap_ns
    n_off: int = int(((ns - origin_ns) % meas_ns != 0).sum())
    return ns, n_snapped, n_off


def _index_from_ns(ns: np.ndarray, tz: tzinfo | None, name: Hashable) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(ns.astype(np.int64, copy=False).view("M8[ns]"), name=name)
    if tz is not None:
        index = index.tz_localize("UTC").tz_convert(tz)
    return index