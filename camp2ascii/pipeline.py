from __future__ import annotations

from datetime import datetime
from pathlib import Path
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured
import pandas as pd

from .formats import FileType, Footer, TOA5Header, TOB3Header, TOB2Header, TOB1Header, Config, TO_EPOCH, OutputFormat, OutputFormatLike, TimedateFilenameLike
from .decode import (
    FRAME_HEADER_DTYPE, FINAL_TYPES,
    decode_fp2, decode_fp4, decode_nsec, decode_secnano, decode_frame_header_timestamp, decode_bool, decode_bool8
)
from .headers import parse_file_header
from .ingest import ingest_tob3_data, ingest_tob2_data, ingest_tob1_data
from .output import write_toa5_file, write_csv_file, write_feather_file, write_parquet_file
from .warninghandler import get_global_warn, set_global_warn
from .logginghandler import get_global_log, set_global_log
from .utils import toa5_to_pandas

if TYPE_CHECKING:
    from tqdm.auto import tqdm


def data_to_pandas(data_structured: np.ndarray, header: TOB3Header | TOB2Header | TOB1Header) -> pd.DataFrame:
    """convert data in a structured dtype numpy array to a pandas dataframe.
    For a TOB2 or TOB3 file, this does not include information from the headers and footers, which is handled separately in compute_timestamps_and_records and minor_frames_to_pandas"""
    warn = get_global_warn()

    df = pd.DataFrame()
    for name, t, tname in zip(header.names, header.csci_dtypes, header.intermediate_dtype.names):
        if t == "FP2":
            col = decode_fp2(data_structured[tname], fp2_nan=header.fp2_nan)
        elif t == "FP4":
            col = decode_fp4(data_structured[tname], fp4_nan=header.fp4_nan)
        elif t == "NSEC":
            col = decode_nsec(data_structured[tname])
        elif t == "SECNANO":
            col = decode_secnano(data_structured[tname])
        elif t in {"BOOL", "BOOL4", "BOOL2"}:
            col = decode_bool(data_structured[tname])
        elif t == "BOOL8":
            col = decode_bool8(data_structured[tname])
        elif "ASCII" in t:
            t = "ASCII"
            try:
                col = data_structured[tname]
                col.astype(FINAL_TYPES[t])
            except UnicodeDecodeError:
                try:
                    col = np.array([x.split(b"\x00", 1)[0].decode('ascii', errors='ignore') for x in data_structured[tname]])
                    col = np.where(col == "", "NAN", col)  # convert empty strings to NaN for consistency with TOA5 files, which use "NAN" for missing values in ASCII fields
                    warn(f"Malformed ASCII field '{name}' in {header.path.relative_to(header.path.parent.parent.parent)}. Problematic entries will be filled with 'NAN'. Some data corruption is possible.")
                except UnicodeDecodeError:
                    col = np.array(["NAN"]*len(data_structured[tname]))
                    warn(f"Unrecoverable Malformed ASCII field '{name}' in {header.path.relative_to(header.path.parent.parent.parent)}. This column will be entirely filled with 'NAN'.")
        else:
            col = data_structured[tname]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[name] = col.astype(FINAL_TYPES[t])
        except UnicodeDecodeError:
            df[name] = ""
            warn(f"UnicodeDecodeError encountered while decoding ASCII field '{name}' in {header.path.relative_to(header.path.parent.parent.parent)}. This column will be filled with empty strings.")
    return df

def compute_timestamps_and_records(
    headers_raw: list[bytes], 
    footers_raw: list[bytes], 
    header: TOB3Header,  
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """compute the timestamps and record numbers for each line of data based on the raw header and footer bytes for MAJOR frames only."""
    nframes = len(headers_raw)
    nlines = nframes*header.data_nlines
    headers = structured_to_unstructured(np.frombuffer(b''.join(headers_raw), dtype=FRAME_HEADER_DTYPE[header.file_type]))
    footers = np.empty((nframes, 9), dtype=np.float32)

    # index footers...mostly for debugging for now
    # for i, (foot, head) in enumerate(zip(footers_raw, headers)):
    #     timestamp = decode_frame_header_timestamp(head[0], head[1], header.frame_time_res)
    #     if header.file_type == FileType.TOB3:
    #         record = head[2]
    #     else:
    #         record = -9999
    #     footers[i] = np.array([foot.offset, foot.file_mark, foot.ring_mark, foot.empty_frame, foot.minor_frame, foot.validation, foot.validation in (header.val_stamp, int(0xFFFF ^ header.val_stamp)), timestamp, record], dtype=np.float32)

    # create timestamps and records for each record
    timestamps = np.empty(nlines, dtype=np.int64)
    records = np.empty(nlines, dtype=np.int32)
    for i in range(nframes):
        beg_timestamp = decode_frame_header_timestamp(headers[i, 0], headers[i, 1], header.frame_time_res)
        timestamps[i*header.data_nlines:(i+1)*header.data_nlines] = np.arange(
            beg_timestamp, 
            beg_timestamp + header.data_nlines*np.int64(header.rec_intvl*1_000)*1_000_000, 
            np.int64(header.rec_intvl*1_000)*1_000_000,
            dtype=np.int64
        )
        if header.file_type == FileType.TOB3:
            beg_record = headers[i, 2]
            records[i*header.data_nlines:(i+1)*header.data_nlines] = np.arange(beg_record, beg_record + header.data_nlines)
        else:
            records[i*header.data_nlines:(i+1)*header.data_nlines] = -9999
    records = records
    timestamps = timestamps

    return timestamps, records, footers

def minor_frames_to_pandas(
    minor_headers_raw: list[list[bytes]],
    minor_data_raw: list[list[bytes]],
    minor_footers_raw: list[list[Footer]],
    header: TOB3Header | TOB2Header
) -> pd.DataFrame:
    """Minor frames need special processing
    This handles converting the datablocks from the minor frames to pandas, and then handling the record numbers and timestamps for those lines based on the minor frame headers and footers.
    """

    data_structured = np.frombuffer(b''.join([b''.join(d) for d in minor_data_raw]), dtype=header.intermediate_dtype)  
    total_lines = data_structured.shape[0]
    timestamps = np.empty(total_lines, dtype=np.int64)
    records = np.empty(total_lines, dtype=np.int64)
    lineno = 0
    for i_minor in range(len(minor_data_raw)):
        for j_sub in range(len(minor_data_raw[i_minor])):
            sub_header = np.frombuffer(minor_headers_raw[i_minor][j_sub], dtype=FRAME_HEADER_DTYPE[header.file_type])[0]
            sub_tstart = decode_frame_header_timestamp(sub_header[0], sub_header[1], header.frame_time_res)
            sub_recstart = sub_header[2] if header.file_type == FileType.TOB3 else -9999 

            sub_nlines = len(minor_data_raw[i_minor][j_sub]) // header.line_nbytes
            timestamps[lineno:lineno+sub_nlines] = np.arange(
                sub_tstart, 
                sub_tstart + sub_nlines*np.int64(header.rec_intvl*1_000)*1_000_000, 
                np.int64(header.rec_intvl*1_000)*1_000_000,
                dtype=np.int64
            )
            records[lineno:lineno+sub_nlines] = np.arange(sub_recstart, sub_recstart + sub_nlines) if sub_recstart != -9999 else -9999 
            lineno += sub_nlines
            
    df = data_to_pandas(data_structured, header)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df["TIMESTAMP"] = pd.to_datetime(timestamps, unit='ns')
        df["RECORD"] = records
    return df

def process_file(path: Path | str, n_invalid: int | None = None) -> tuple[pd.DataFrame, TOA5Header | TOB1Header | TOB2Header | TOB3Header]:
    path = Path(path)

    with open(path, "rb") as input_buff:
        header, ascii_header_nbytes = parse_file_header(input_buff, path)

        if header.file_type in (FileType.TOB3, FileType.TOB2):
            headers_raw, data_raw, footers_raw, mask, minor_headers_raw, minor_data_raw, minor_footers_raw = ingest_tob3_data(input_buff, header, ascii_header_nbytes, n_invalid)
            data_structured = np.frombuffer(b''.join(data_raw), dtype=header.intermediate_dtype)
            

            df = data_to_pandas(data_structured, header)
            # timestamps and records are gleaned from the header information, not from the data blocks
            timestamps, records, footers = compute_timestamps_and_records(headers_raw, footers_raw, header)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df["TIMESTAMP"] = pd.to_datetime(timestamps, unit='ns')
                df["RECORD"] = records
            df = df[[df.columns[-1]] + list(df.columns[:-1])]  # move record to the front

            # minor frames need special handling
            minor_df = minor_frames_to_pandas(minor_headers_raw, minor_data_raw, minor_footers_raw, header)

            df = pd.concat([df, minor_df], ignore_index=True)

        elif header.file_type == FileType.TOB1:
            data_raw = ingest_tob1_data(input_buff, header, ascii_header_nbytes)
            data_structured = np.frombuffer(data_raw, dtype=header.intermediate_dtype)
            # Each line of data in a TOB1 file has everything we need, but the timestamps are stored in a special way
            df = data_to_pandas(data_structured, header)
            if {"SECONDS", "NANOSECONDS"}.issubset(set(header.names)):
                timestamps = (df["SECONDS"].astype(np.int64) + TO_EPOCH)*1_000_000_000 + df["NANOSECONDS"].astype(np.int64)
                df["TIMESTAMP"] = pd.to_datetime(timestamps, unit='ns')
    

    
    if header.file_type == FileType.TOA5:
        df = toa5_to_pandas(path)
        df.reset_index(inplace=True)
        df.rename(columns={"index": "TIMESTAMP"}, inplace=True)

    if "TIMESTAMP" and "RECORD" in df.columns:
        df = df[["TIMESTAMP", "RECORD"] + [col for col in df.columns if col not in ["TIMESTAMP", "RECORD"]]]
        df = df.sort_values(["RECORD", "TIMESTAMP"], ignore_index=True)
    elif "RECORD" in df.columns:
        df = df[["RECORD"] + [col for col in df.columns if col != "RECORD"]]
        df = df.sort_values("RECORD", ignore_index=True)
    elif "TIMESTAMP" in df.columns:
        df = df[["TIMESTAMP"] + [col for col in df.columns if col != "TIMESTAMP"]]
        df = df.sort_values("TIMESTAMP", ignore_index=True)
    
    return df, header

def execute_config_api(cfg: Config) -> Iterator[tuple[pd.DataFrame, Any]]:

    log_file_buffer = None
    if cfg.log_file is not None:
        log_file_buffer = open(cfg.log_file, "a")
    set_global_warn(mode=cfg.mode, verbose=cfg.verbose, logfile_buffer=log_file_buffer)
    set_global_log(mode=cfg.mode, verbose=cfg.verbose, logfile_buffer=log_file_buffer)

    warn = get_global_warn()

    nbytes_proc_total = 0
    try:
        longest_name = max(len(p.name) for p in cfg.input_files)
        for path in cfg.input_files:
            
            # progress bar
            if cfg.pbar is not None:
                padded = ("{:>" + str(longest_name) + "s}").format(path.name)
                cfg.pbar.set_description(padded)
                cfg.pbar.refresh()
            
            # skip any files that raise errors during processing, but log the error and the file that caused it
            try:
                df, header = process_file(path, cfg.stop_cond)
            except Exception as e:  # TODO: consider logging the traceback or adding an option to raise the exception instead of skipping
                import traceback
                warn(f"Error processing file {path}: {e}. Skipping this file.")
                warn(traceback.format_exc())
                yield pd.DataFrame(), None
                continue
            
            if cfg.pbar is not None:
                nbytes_proc_total += path.stat().st_size
                cfg.pbar.n = nbytes_proc_total
                cfg.pbar.refresh()

            if not cfg.store_timestamp:
                df = df.drop(columns="TIMESTAMP", errors='ignore')
            if not cfg.store_record_numbers:
                df = df.drop(columns="RECORD", errors='ignore')

            if cfg.timestamp_index and "TIMESTAMP" in df.columns and cfg.output_format == OutputFormat.PANDAS:
                df.set_index("TIMESTAMP", inplace=True)
            yield df, header

    finally:
        if log_file_buffer is not None:
            log_file_buffer.close()

def execute_config_cli(cfg: Config) -> Iterator[Path]:

    df_header_gen = execute_config_api(cfg)

    for (df, header), path in zip(df_header_gen, cfg.input_files):
        if df is None or df.empty or header is None:
            continue

        # we have a prefix, which is either TOA5_ or nothing
        # we have the original file stem
        # we have a number we can append to the stem to avoid filename collisions
        # we have a timedate that is either _YYYYMMDD etc or nothing
        # we have a suffix that is either .dat, .csv, .feather, or .parquet depending on the output format
        # in the end, we have: <prefix><stem><num><timedate><suffix>
        prefix = ""
        original_stem = Path(path).stem
        num = 0
        timedate = ""
        suffix = ""
        match cfg.output_format:
            case OutputFormat.TOA5:
                suffix = ".dat"
                prefix = "TOA5_"
            case OutputFormat.CSV:
                suffix = ".csv"
            case OutputFormat.FEATHER:
                suffix = ".feather"
            case OutputFormat.PARQUET:
                suffix = ".parquet"
            case _:
                raise ValueError(f"Unsupported output format: {cfg.output_format}")
        
        if cfg.timedate_filenames is not None:
            timedate = "_" + df["TIMESTAMP"].min().strftime(cfg.timedate_filenames)

        while (out_path := Path(cfg.out_dir) / (prefix + original_stem + "_" + str(num) + timedate + suffix)).exists():
            num += 1
        
        match cfg.output_format:
            case OutputFormat.TOA5:
                write_toa5_file(df, header, out_path, cfg.store_timestamp, cfg.store_record_numbers)
            case OutputFormat.CSV:
                write_csv_file(df, header, out_path, cfg.store_timestamp, cfg.store_record_numbers)
            case OutputFormat.FEATHER:
                write_feather_file(df, header, out_path, cfg.store_timestamp, cfg.store_record_numbers, cfg.timestamp_index)
            case OutputFormat.PARQUET:
                write_parquet_file(df, header, out_path, cfg.store_timestamp, cfg.store_record_numbers, cfg.timestamp_index)
            case _:
                raise ValueError(f"Unsupported output format: {cfg.output_format}")
                
        yield out_path

def execute_config(cfg: Config) -> Iterator[Path] | Iterator[tuple[pd.DataFrame, Any]]:
    if cfg.output_format != OutputFormat.PANDAS:
        return execute_config_cli(cfg)
    else:
        return execute_config_api(cfg)

def _build_config(
    input_files: str | Path, 
    output_dir: str | Path | None, 
    n_invalid: int | None = None, 
    pbar: bool = False, 
    store_record_numbers: bool = True,
    store_timestamp: bool = True,
    time_interval: datetime.timedelta | None = None,
    timedate_filenames: str | None = None,
    contiguous_timeseries: int = 0,
    append_to_last_file: bool = False,
    output_format: OutputFormatLike = "pandas",
    verbose: int=1,
    mode: str = "api",
    log_file: Path | None = None,
    timestamp_index: bool = False,
):
    if output_format not in ("pandas", "toa5", "csv", "feather", "parquet"):
        raise ValueError(f"Invalid output_format: {output_format}. Must be one of 'pandas', 'toa5', 'csv', 'feather', or 'parquet'.")
    if not isinstance(verbose, int) or verbose < 0 or verbose > 3:
        raise ValueError(f"Invalid verbose level: {verbose}. Must be an integer between 0 and 3.")
    if output_dir is None and (output_format != "pandas" or verbose == 3):
        raise ValueError("output_dir must be specified when output_format is not 'pandas' or verbose is 3.")

    warn = get_global_warn()

    # parse input files (supports glob pattern, directory, or single file)
    if isinstance(input_files, map):
        input_files = list(input_files)
    if isinstance(input_files, str):
        if "?" in input_files or "*" in input_files:
            input_files = list(glob(input_files))
    if isinstance(input_files, (str, Path)) and Path(input_files).is_dir():
        input_files = list(Path(input_files).glob("*"))
    if not isinstance(input_files, (list, tuple)):
        input_files = [input_files]
    input_files = [Path(p) for p in input_files]
    
    out_dir = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    if n_invalid == 0:
        n_invalid = None
    if n_invalid is not None and not isinstance(n_invalid, int):
        raise ValueError("n_invalid must be a non-negative integer or None.")

    if pbar:
        try:
            from tqdm.auto import tqdm
            total_bytes_to_read = sum(p.stat().st_size for p in input_files)
            pbar = tqdm(
                total=total_bytes_to_read, 
                unit="B", unit_scale=True, unit_divisor=1024, 
                desc="Processing files", 
                mininterval=0.25
            )
        except ImportError:
            warn("tqdm not installed; progress bar disabled.")
            pbar = None
    elif not pbar:
        pbar = None
    else:
        raise ValueError("Invalid value for pbar. Must be a boolean.")

    match timedate_filenames:
        case "ymd":
            timedate_filenames = r"%Y_%m_%d_%H%M"
        case "yj":
            timedate_filenames = r"%Y_%j_%H%M"
        case None:
            timedate_filenames = None
        case "none":
            timedate_filenames = None
        case 0:
            timedate_filenames = None
        case _:
            raise ValueError("Invalid value for timedate_filenames. Must be 'ymd', 'yj', or None.")
    
    match output_format:
        case "toa5":
            output_format = OutputFormat.TOA5
        case "csv":
            output_format = OutputFormat.CSV
        case "feather":
            output_format = OutputFormat.FEATHER
        case "parquet":
            output_format = OutputFormat.PARQUET
        case "pandas":
            output_format = OutputFormat.PANDAS

    cfg = Config(
        input_files=input_files,
        out_dir=out_dir,
        stop_cond=n_invalid,
        pbar=pbar,
        store_record_numbers=store_record_numbers,
        store_timestamp=store_timestamp,
        time_interval=time_interval,
        timedate_filenames=timedate_filenames,
        contiguous_timeseries=contiguous_timeseries,
        append_to_last_file=append_to_last_file,
        output_format=output_format,
        verbose=verbose,
        mode=mode,
        log_file=log_file,
        timestamp_index=timestamp_index,
    )
    return cfg