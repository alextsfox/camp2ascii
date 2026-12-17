# TODO: put this in the snakemake pipeline, not here maybe

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .logginghandler import get_global_log


@dataclass
class StartEnd:
    start: pd.Timestamp
    end: pd.Timestamp

def compute_concat_mapping(input_files: list[Path], file_time_span: str, aq_freq: str) -> dict[str, list[Path]]:
    log = get_global_log()

    # step 1: compute the start and end times for each raw file and for each output file
    raw_start_end: dict[Path, StartEnd] = {}
    target_start_end: dict[str, StartEnd] = {}

    for file in input_files:
        tmp = pd.read_feather(file, columns=["TIMESTAMP"]).set_index("TIMESTAMP")
        fstart, fend = tmp.index.min(), tmp.index.max()
        raw_start_end[file] = StartEnd(fstart, fend)
    raw_start_end = dict(sorted(raw_start_end.items(), key=lambda item: item[1].start))

    record_start = list(raw_start_end.values())[0].start.floor(file_time_span)
    record_end = list(raw_start_end.values())[-1].end.ceil(file_time_span)
    target_start_end = {
        intvl.left.strftime(r"%Y_%m_%d_%Hh%Mm"): StartEnd(intvl.left, intvl.right - pd.Timedelta(aq_freq))
        for intvl in pd.interval_range(start=record_start, end=record_end, freq=file_time_span)
    }

    # we now have the start and end times for each raw file and for each output file
    # next, we must determine the overlap between each raw file and each output file, and use that to 
    # determine which raw files should be combined to create each output file
    # the result will be a dict that maps each output file name to a list of raw files that should be concatenated to create it, which can then be used as the input to the next step of the pipeline
    # {output_file_name: [raw_file1, raw_file2, ...], ...}
    # our problem boils down to:
    # given an interval [a1, a2] and a set of intervals{[b1, b2], [b2, b3], [b4, b5],...], find all intervals that overlap with [a, b]
    concat_mapping: dict[str, list[Path]] = {}
    for tgt_name, tgt_intvl in target_start_end.items():
        # print(f"Searching for files that overlap with target interval {tgt_name} ({tgt_intvl.start} to {tgt_intvl.end})")
        cover = []
        for fp, cand_intvl in raw_start_end.items():
            # print(f"\tChecking candidate file {fp} ({cand_intvl.start} to {cand_intvl.end})")
            if tgt_intvl.start <= cand_intvl.end and tgt_intvl.end > cand_intvl.start:
                # print(f"\t\tSuccess.")
                cover.append(fp)
        concat_mapping[tgt_name] = cover

    # for k, v in concat_mapping.items():
    #     print(k)
    #     print(f"\t{v}")

    log("Computed time splits:")
    for k, v in concat_mapping.items():
        log(f"\t{k}: {len(v)} files")

    return concat_mapping

def execute_single_concat(input_files: list[Path], out_file: Path, file_timespan: str, aq_freq: str) -> pd.DataFrame:
    df = pd.concat([pd.read_feather(f) for f in input_files]).set_index("TIMESTAMP")

    tstart = pd.to_datetime(out_file.stem, format=r"%Y_%m_%d_%Hh%Mm")
    tend = tstart + pd.Timedelta(file_timespan) - pd.Timedelta(aq_freq)
    new_idx = pd.date_range(start=tstart, end=tend, freq=aq_freq)

    df = df.reindex(new_idx).sort_index()

    log = get_global_log()
    log(f"Concatenated {len(input_files)} files to create {out_file.name} with {len(df)} records.")

    return df

