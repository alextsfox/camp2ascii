"""
Python tool to convert Campbell Scientific TOB1/TOB2/TOB3 binary files to ASCII (TOA5) or filtered binary output.

Can be used as a module or as a standalone script.

To use as a module, import the `camp2ascii` function and call it with appropriate parameters.
To use as a standalone script, run it from the command line with input and output arguments.

Copyright (C) 2026 Alexander Fox, University of Wyoming
"""

from __future__ import annotations

from glob import glob
from typing import TYPE_CHECKING, Literal, Any
from pathlib import Path
import datetime
from collections.abc import Iterator
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd


from .pipeline import execute_config, _build_config
from .formats import Config, OutputFormat, OutputFormatLike, TimedateFilenameLike
from .warninghandler import get_global_warn, set_global_warn
from .logginghandler import get_global_log, set_global_log

if TYPE_CHECKING:
    from tqdm.auto import tqdm

def camp2ascii(
        input_files: str | Path, 
        *,
        
        store_record_number: bool = True,
        store_timestamps: bool = True,
        timestamp_index: bool = False,
        
        output_format: OutputFormatLike = "pandas",
        output_dir: str | Path | None = None, 
        timedate_filenames: TimedateFilenameLike | None = None,
        
        n_invalid: int = 10, 
        
        verbose: int = 1,
        pbar: bool = False, 
) -> Iterator[Path] | Iterator[tuple[pd.DataFrame, Any]]:
    """Primary API function to convert Campbell Scientific TOB files to ASCII (and other formats). Despite the name, it can also return data as Pandas DataFrames and other binary formats`.

    Binary files will be read from `input_files`, converted to to ASCII or another format, and written to `output_dir` or returned.

    See the github repo page (https://github.com/alex-fox/camp2ascii) for more information and examples.
    
    Note
    ----
    Some parameters are interdependent:
    * ``output_dir``: not required when both ``output_format="pandas"`` and ``verbose < 3``. When ``output_format`` is not ``pandas``  but ``verbose = 3``, the output directory will be used to store the log files.
    * ``timedate_filenames``: not relevant when ``output_format="pandas"``.
    * ``timestamp_index``: only relevant when ``store_timestamps`` is True.

    Important
    ---------
    When using averaged data, TIMESTAMPS in the TOB files correspond to the **end** of the averaging interval.
    
    When using instantaneous data, TIMESTAMPS correspond to the exact measurement time.

    Parameters
    ----------
    input_files : str | Path | list[str | Path]
        Input files. Can be a single file, a directory, or a glob pattern.

    store_record_number : bool, optional
        Whether to include the RECORD field in the output files. Default is True.
    store_timestamps : bool, optional
        Whether to include the TIMESTAMP field in the output files. Default is True.
    timestamp_index : bool, optional
        Whether to use the TIMESTAMP column as the index for the output DataFrames. Default is False. Only relevant when ``store_timestamps`` is True and ``output_format`` is one of ``"pandas"``, ``"feather"``, or ``"parquet"``.
    
    output_format: OutputFormatLike, optional
        Options are ``"pandas"`` (default), ``"toa5"``, ``"csv"``, ``"feather"``, and ``"parquet"``.
        ``pandas`` returns an iterator of Pandas DataFrames. All other options return an iterator of Paths to the generated output files.
        ``feather`` and ``parquet`` require the ``pyarrow`` package.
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
    Iterator[Path] | Iterator[tuple[pd.DataFrame, Any]]
        Iterator of Paths to the generated output files or tuples of Pandas DataFrames and header metadata, depending on the output format.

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
        cfg = _build_config(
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
            timestamp_index=timestamp_index,
        )
        return execute_config(cfg)
    finally:
        if log_file_buffer is not None:
            log_file_buffer.close()
  
if __name__ == "__main__":
    raise SystemExit(0)
