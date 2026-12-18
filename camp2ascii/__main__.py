from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Optional
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

from .pipeline import execute_config_cli, _build_config
from .formats import OutputFormatLike, TimedateFilenameLike
from .warninghandler import get_global_warn, set_global_warn
from .logginghandler import set_global_log


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="camp2ascii",
        description=""\
            "CLI tool to convert Campbell Scientific TOB1/TOB2/TOB3 binary files to ASCII \n" \
            "(TOA5) or other formats (CSV, Feather, Parquet). See the github repo page \n"\
            "(https://github.com/alex-fox/camp2ascii) for more information and examples.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        metavar="INPUT",
        nargs="+",
        help="Input files. Can be one or more files, a directory, or a glob pattern.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        dest="output_dir",
        metavar="DIR",
        required=True,
        help="Write output files to DIR; create it if necessary.",
    )
    parser.add_argument("--n-invalid", dest="n_invalid", type=int, default=10, metavar="N",
        help="Stop reading a TOB2/TOB3 file after N consecutive invalid frames. (default: 10) \n"\
            "10. Use 0 to disable this limit. A lower limit can help when reading partially \n"
            "filled files. As a point of reference, TOB3 and TOB2 files will generally have \n"
            "~2-10 lines of data per frame, and TOB1 files have 1 line of data per frame.")
    parser.add_argument("--progress", dest="pbar", action="store_true", help="Print a progress bar to stdout (requires tqdm).")
    parser.add_argument("-v", "--verbosity", dest="verbose", type=int, choices=[0, 1, 2, 3], default=1, help="Level of verbosity for warnings and informational messages (default: 1).\n"\
        "0: silent\n"\
        "1: emit warnings to stderr (default)\n"\
        "2: emit warnings to stderr and informational logs to stdout\n"\
        "3: write all warnings and logs (except the progress bar) to a file named \n"\
        "   .camp2ascii_*.log in the output directory.")
    parser.add_argument("--timedate-filenames", dest="timedate_filenames", choices=["ymd", "yj"], default=None, help="Name files based on the first timestamp in each file (default: disabled).\n"\
        "ymd: use YYYY_MM_DD_HHMM format\n"\
        "yj: use YYYY_DDD_HHMM format")
    parser.add_argument("--hide-timestamps", dest="store_timestamp", action="store_false", help="Do not include the TIMESTAMP field in the output files.")
    parser.add_argument("--hide-record", dest="store_record_number", action="store_false", help="Do not include the RECORD field in the output files.")
    parser.add_argument("--timestamp-index", dest="timestamp_index", action="store_true", help="Use the TIMESTAMP column as the index for the output DataFrames. \nIrrelevant if hide-timestamps is used or if the output format is 'toa5' or 'csv'")
    parser.add_argument("-f", "--output-format", dest="output_format", choices=["toa5", "csv", "feather", "parquet"], default="toa5", help="Output file format (default: toa5). \"feather\" and \"parquet\" require the \npyarrow package.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_file_buffer = None
    log_file = None
    if args.verbose == 3:
        log_file_number = len(list(out_dir.glob('.camp2ascii_*.log'))) + 1
        log_file = out_dir / f".camp2ascii_{log_file_number}.log"
        log_file_buffer = open(log_file, "w")
    set_global_warn(mode="cli", verbose=args.verbose, logfile_buffer=log_file_buffer)
    set_global_log(mode="cli", verbose=args.verbose, logfile_buffer=log_file_buffer)
    
    n_invalid = args.n_invalid if args.n_invalid > 0 else None
    cfg = _build_config(
        input_files=args.inputs,
        output_dir=out_dir,
        n_invalid=n_invalid,
        pbar=args.pbar,
        store_record_numbers=args.store_record_number,
        store_timestamp=args.store_timestamp,
        timestamp_index=args.timestamp_index,
        timedate_filenames=args.timedate_filenames,
        mode="cli",
        log_file=log_file,
        output_format=args.output_format,
        verbose=args.verbose,
    )

    try:
        # force execution of the generator
        list(execute_config_cli(cfg))
        return 0
    finally:
        if log_file_buffer is not None:
            log_file_buffer.close()
    


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))