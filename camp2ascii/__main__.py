from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Optional
from pathlib import Path
import sys

from .camp2ascii import _main as c2a_main
from .warninghandler import set_global_warn
from .logginghandler import set_global_log


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="camp2ascii",
        description="CLI tool to convert Campbell Scientific TOB1/TOB2/TOB3 binary files to ASCII (TOA5) or other formats (CSV, Feather, Parquet).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        metavar="INPUT",
        nargs="+",
        help="Input files. Can be one or more files, a directory, or a glob pattern.",
    )
    parser.add_argument(
        "-odir",
        dest="output_dir",
        metavar="OUTPUT",
        required=True,
        help="Path to output directory. If the directory does not exist, it will be created.",
    )
    parser.add_argument("-n-invalid", dest="n_invalid", type=int, default=10, help="Stop after encountering N invalid data frames when processing files. Default is 10. Use 0 to never stop.\n"\
        "If many of your input files are only partially filled with usable data, setting this to a low number (e.g. 10) can speed up processing.\n"\
        "As a point of reference, TOB3 and TOB2 files will generally have ~2-10 lines of data per frame, and TOB1 files will have 1 line of data per frame.")
    parser.add_argument("-pbar", dest="pbar", action="store_true", help="Print a progress bar to stdout (requires tqdm).")
    parser.add_argument("-verbose", dest="verbose", type=int, choices=[0, 1, 2, 3], default=1, help="Level of verbosity for warnings and informational messages. Default is 1.\n"\
        "0: no warnings or informational messages will be shown.\n"\
        "1: show warnings (default)\n"\
        "2: show all warnings and logs\n"\
        "3: write all warnings and logs (except pbar) to a file named .camp2ascii_*.log in the output directory.")
    # parser.add_argument("-time-interval", dest="time_interval", default=None, help="Time interval for output file splitting (e.g., '15min').")
    parser.add_argument("-timedate-filenames", dest="timedate_filenames", choices=["ymd", "yj"], default=None, help="Name files based on the first timestamp in each file. Default is disabled.\n"\
        "ymd: use YYYY_MM_DD_HHMM format\n"\
        "yj: use YYYY_DDD_HHMM format")
    # parser.add_argument("-contiguous-timeseries", dest="contiguous_timeseries", choices=[0, 1, 2], type=int, default=0, help="Whether to stitch fill in missing timestamps in the final output files with NANs.\n"\
    #     "0: disabled (default)\n"\
    #     "1: conservative. Missing timestamps fill with NANs in existing output files (after time splitting).\n"\
    #     "2: aggressive. If used with time_interval, also generate files containing all NANs if necessary to fill gaps between existing files.")
    parser.add_argument("-hide-timestamps", dest="store_timestamp", action="store_false", help="Do not include the TIMESTAMP field in the output files. Default is to include it.")
    parser.add_argument("-hide-record", dest="store_record_number", action="store_false", help="Do not include the RECORD field in the output files. Default is to include it.")
    parser.add_argument("-output-format", dest="output_format", choices=["toa5", "csv", "feather", "parquet"], default="toa5", help="Output file format. Options are \"toa5\" (default), \"csv\", \"feather\", and \"parquet\".")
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

    contiguous_timeseries = 0
    time_interval = None
    try:
        n_invalid = args.n_invalid if args.n_invalid > 0 else None
        out_files = c2a_main(
            input_files=args.inputs,
            output_dir=out_dir,
            n_invalid=n_invalid,
            pbar=args.pbar,
            store_record_numbers=args.store_record_number,
            store_timestamp=args.store_timestamp,
            time_interval=time_interval,
            timedate_filenames=args.timedate_filenames,
            contiguous_timeseries=contiguous_timeseries,
            append_to_last_file=False,
            mode="cli",
            log_file=log_file,
            output_format=args.output_format,
            verbose=args.verbose,
        )

        sys.stdout.write("\n".join(str(p) for p in out_files) + "\n")
        return 0
    finally:
        if log_file_buffer is not None:
            log_file_buffer.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))