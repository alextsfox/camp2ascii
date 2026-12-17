"""
Python tool to convert Campbell Scientific TOB1/TOB2/TOB3 binary files to ASCII (TOA5) or filtered binary output.

Can be used as a module or as a standalone script.

To use as a module, import the `camp2ascii` function and call it with appropriate parameters.
To use as a standalone script, run it from the command line with input and output arguments.

Copyright (C) 2026 Alexander Fox, University of Wyoming
"""

from __future__ import annotations

from glob import glob
from typing import TYPE_CHECKING, Literal
from pathlib import Path
import datetime
from collections.abc import Iterator

import pandas as pd


from .pipeline import execute_config
from .formats import Config, OutputFormat
from .warninghandler import get_global_warn, set_global_warn
from .logginghandler import get_global_log, set_global_log

if TYPE_CHECKING:
    from tqdm import tqdm

OutputFormatLike = Literal["pandas", "feather", "parquet", "csv", "toa5"]
TimedateFilenameLike = Literal["ymd", "yj"]

def camp2ascii(
        input_files: str | Path, 
        *,
        
        store_record_number: bool = True,
        store_timestamps: bool = True,
        
        output_format: OutputFormatLike = "pandas",
        output_dir: str | Path | None = None, 
        timedate_filenames: TimedateFilenameLike | None = None,
        
        n_invalid: int = 10, 
        
        verbose: int = 1,
        pbar: bool = False, 
) -> Iterator[Path] | Iterator[pd.DataFrame]:
    """Primary API function to convert Campbell Scientific TOB files to ASCII (and other formats).

    Binary files will be read from `input_files`, converted to to ASCII or another format, and written to `output_dir` or returned.
    
    Note
    ----
    Some parameters are interdependent:
    * ``output_dir``: not required when both ``output_format="pandas"`` and ``verbose < 3``. When ``output_format`` is not ``pandas``  but ``verbose = 3``, the output directory will be used to store the log files.
    * ``timedate_filenames``: not relevant when ``output_format="pandas"``.

    Parameters
    ----------
    input_files : str | Path | list[str | Path]
        Input files. Can be a single file, a directory, or a glob pattern.

    store_record_number : bool, optional
        Whether to include the RECORD field in the output files. Default is True.
    store_timestamps : bool, optional
        Whether to include the TIMESTAMP field in the output files. Default is True.
    
    output_format: OutputFormatLike, optional
        Options are ``"pandas"`` (default), ``"toa5"``, ``"csv"``, ``"feather"``, and ``"parquet"``.
        ``pandas`` returns an iterator of Pandas DataFrames. All other options return an iterator of Paths to the generated output files.
    output_dir : str | Path | None, optional
        Path to output directory. If the directory does not exist, it will be created. 
        Not required when ``output_format="pandas"`` and ``verbose < 3``.
    timedate_filenames: TimedateFilenameLike | None, optional
        Name files based on the first timestamp in file. Default is None. "ymd": use YYYY_MM_DD_HHMM format. "yj": use YYYY_DDD_HHMM format.
        Not required when ``output_format="pandas"``.

    n_invalid : int, optional
        Stop after encountering N invalid data frames when processing files. Default is 10. Use 0 to never stop.
        If many of your input files are only partially filled with usable data, setting this to a low number (e.g. 10) can speed up processing.
        As a point of reference, TOB3 and TOB2 files will generally have ~2-10 lines of data per frame, and TOB1 files will have 1 line of data per frame.
    
    pbar : bool, optional
        Print a progress bar to stdout (requires tqdm). Default is False.
    verbose: int, optional
        Level of verbosity for warnings and informational messages. Default is 1.
        * 0: no warnings or informational messages will be shown.
        * 1: show warnings (default)
        * 2: show all warnings and logs
        * 3: write all warnings and logs (except pbar) to a file named .camp2ascii_*.log in the output directory.


    Returns
    -------
    Iterator[Path] | Iterator[pd.DataFrame]
        Iterator of Paths to the generated output files or Pandas DataFrames, depending on the output format.

    """
    log_file_buffer = None
    log_file = None
    if verbose == 3 and output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file_number = len(list(out_dir.glob('.camp2ascii_*.log')))+1
        log_file = out_dir / f".camp2ascii_{log_file_number}.log"
        log_file_buffer = open(log_file, "w")
    set_global_warn(mode="api", verbose=verbose, logfile_buffer=log_file_buffer)
    set_global_log(mode="api", verbose=verbose, logfile_buffer=log_file_buffer)

    time_interval = None
    contiguous_timeseries = 0

    try:
        return _main(
            input_files=input_files,
            output_dir=output_dir,
            n_invalid=n_invalid,
            pbar=pbar,
            store_record_numbers=store_record_number,
            store_timestamp=store_timestamps,
            time_interval=time_interval,
            timedate_filenames=timedate_filenames,
            contiguous_timeseries=contiguous_timeseries,
            append_to_last_file=False,
            output_format=output_format,
            verbose=verbose,
            mode="api",
            log_file=log_file,
        )
    finally:
        if log_file_buffer is not None:
            log_file_buffer.close()


def _main(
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
) -> Iterator[Path] | Iterator[pd.DataFrame]:
    """For the primary API function, see camp2ascii()."""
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
            from tqdm import tqdm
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

    # TODO: add tests for time_interval
    if time_interval:
        time_interval = pd.Timedelta(time_interval).to_pytimedelta()
        if time_interval.total_seconds() < 60.0:
            warn(f"time_interval of {time_interval.total_seconds()}s may produce many small files. Consider increasing the time interval to at least 60 seconds.")
        warn("time_interval is currently an experimental feature. Use with caution and verify that output files are split as expected.")
    if time_interval and not timedate_filenames:
        warn("time_interval is enabled but timedate_filenames is not. This may produce files with difficult-to-interpret names. Consider enabling timedate_filenames to include the timestamp in the file name.")

    # TODO: add tests for contiguous_timeseries
    if contiguous_timeseries not in (0, 1, 2):
        raise ValueError("Invalid value for contiguous_timeseries. Must be 0 (disabled), 1 (conservative), or 2 (aggressive).")
    if contiguous_timeseries == 0 and time_interval:
        warn("time_interval is enabled but contiguous_timeseries is False. This may produce files with non-contiguous timestamps and no indication of missing data. Consider enabling contiguous_timeseries to fill missing timestamps with NANs.")
    if contiguous_timeseries:
        warn("contiguous_timeseries is currently an experimental feature. Use with caution and verify that output files have missing timestamps filled with NANs as expected.")

    # TODO: make this work, probably by using a hash of the input headers and storing them in the output directory
    # in a file called .camp2asciihistory or something
    # when we intake files, check the binary file header hash against the hashes in .camp2asciihistory to determine whether to append to an existing file or create a new file
    # whenever using append_to_last_file, always enable new_files_only
    # low priority
    append_to_last_file = bool(append_to_last_file)
    if append_to_last_file:
        warn("append_to_last_file is not implemented currently. This option will be ignored.")
        append_to_last_file = False
    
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
    )

    # TODO: append to last file is unsafe, because it could result in data scrambling if we run this twice in the same output directory
    # also we need to make sure that things are sorted by time
    # consider also just not using this argument
    # ach but this won't work for TOA5 files because they don't have file start timestamps
    # and now that I think about it, neither do TOB1 files either.
    output = execute_config(cfg)

    return output
    


if __name__ == "__main__":
    raise SystemExit(0)
