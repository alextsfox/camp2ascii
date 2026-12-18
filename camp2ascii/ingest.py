from __future__ import annotations

from math import floor
from typing import TYPE_CHECKING
from io import BufferedReader

import numpy as np

from .warninghandler import get_global_warn
from .logginghandler import get_global_log
from .formats import FileType, Footer, FRAME_FOOTER_NBYTES, FRAME_HEADER_NBYTES, TOB3Header, TOB2Header, TOB1Header

if TYPE_CHECKING:
    from tqdm.std import tqdm

def parse_footer(footer_bytes: bytes) -> Footer:
    content = int.from_bytes(footer_bytes[-4:], "little", signed=False)
    return Footer(
        offset=content & 0x7FF,
        file_mark=bool((content >> 11) & 0x1),
        ring_mark=bool((content >> 12) & 0x1),
        empty_frame=bool((content >> 14) & 0x1),  # bit 14
        minor_frame=bool((content >> 15) & 0x1),  # bit 15
        validation=(content >> 16) & 0xFFFF,
    )

def parse_minor_frame(
    input_buff: BufferedReader,
    offset: int,
    frame_nbytes: int,
    file_type: FileType,
    val_stamp: int,
) -> tuple[list[bytes], list[bytes], list[Footer]] | None:
    # Seek back to frame start and read the major frame as a single buffer
    input_buff.seek(-frame_nbytes, 1)
    buf = input_buff.read(frame_nbytes)

    header_size = FRAME_HEADER_NBYTES[file_type]
    pos = len(buf)

    minor_headers_raw: list[bytes] = []
    minor_data_raw: list[bytes] = []
    minor_footers_raw: list[Footer] = []

    valid_stamps = {val_stamp, int(0xFFFF ^ val_stamp), val_stamp - 1, val_stamp + 1}

    while pos >= FRAME_FOOTER_NBYTES:
        footer = parse_footer(buf[pos - FRAME_FOOTER_NBYTES : pos])
        
        # In Campbell TOB2/TOB3, subframe chaining continues while minor flag is present
        if not footer.minor_frame and pos != len(buf):
            break

        size = footer.offset
        if size < (header_size + FRAME_FOOTER_NBYTES) or size > pos:
            break

        begin = pos - size

        if footer.validation in valid_stamps and not footer.empty_frame:
            hdr = buf[begin : begin + header_size]
            data = buf[begin + header_size : pos - FRAME_FOOTER_NBYTES]
            minor_headers_raw.append(hdr)
            minor_data_raw.append(data)
            minor_footers_raw.append(footer)

        pos = begin
        if not footer.minor_frame:
            break

    if not minor_headers_raw:
        return None

    # Chronological ordering (earliest subframe first)
    minor_headers_raw.reverse()
    minor_data_raw.reverse()
    minor_footers_raw.reverse()

    return minor_headers_raw, minor_data_raw, minor_footers_raw

def parse_major_frame(input_buff: BufferedReader, frame_nbytes, file_type) -> tuple[bytes, bytes, Footer]:
    # return to beginning of the frame to reader header and data once validation is successful
    input_buff.seek(-frame_nbytes, 1)
    header_bytes = input_buff.read(FRAME_HEADER_NBYTES[file_type])
    data_bytes = input_buff.read(frame_nbytes - FRAME_HEADER_NBYTES[file_type] - FRAME_FOOTER_NBYTES)
    input_buff.seek(FRAME_FOOTER_NBYTES, 1)

    return header_bytes, data_bytes

def ingest_tob1_data(input_buff: BufferedReader, header: TOB1Header, ascii_header_nbytes: int) -> tuple[list[bytes], list[bytes], list[Footer], np.ndarray]:
    """TOB1 files do not have frame headers or footers, so we return empty lists for those and read the entire data section as a single block."""
    input_buff.seek(ascii_header_nbytes)
    data_bytes = input_buff.read()
    nlines = len(data_bytes) // header.line_nbytes
    data_bytes = data_bytes[:nlines*header.line_nbytes]  # truncate to a whole number of lines in case of corrupted trailing data
    return data_bytes

def ingest_tob3_data(
    input_buff: BufferedReader,
    header: TOB3Header | TOB2Header,
    ascii_header_nbytes: int,
    n_invalid: int | None,
) -> tuple[list[bytes], list[bytes], list[Footer], np.ndarray, list[list[bytes]], list[list[bytes]], list[list[Footer]]]:
    """Ingest raw TOB3/TOB2 data using vectorized NumPy buffer slicing"""
    warn = get_global_warn()
    log = get_global_log()

    frame_hdr_nbytes = FRAME_HEADER_NBYTES[header.file_type]
    frame_sz = header.frame_nbytes

    # Read binary section into a contiguous 2D uint8 numpy array
    input_buff.seek(0, 2)
    file_size = input_buff.tell()
    input_buff.seek(ascii_header_nbytes)

    total_bytes = file_size - ascii_header_nbytes
    n_frames = total_bytes // frame_sz

    if n_frames <= 0:
        return [], [], [], np.zeros(0, dtype=bool), [], [], []

    raw_bytes = input_buff.read(n_frames * frame_sz)
    frames = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((n_frames, frame_sz))

    # Footer extraction and stamp validation (32-bit little-endian)
    foot_raw = np.ascontiguousarray(frames[:, -FRAME_FOOTER_NBYTES:]).view("<u4").ravel()
    stamps = (foot_raw >> 16) & 0xFFFF

    v = header.val_stamp
    # Support exact, complement, and ±1 tolerance in a vectorized condition
    valid_mask = (
        (stamps == v)
        # ring memory is indicated by complementary validation stamp. 
        # We don't explicitely handle ring memory here, but files with ring-memory frames will still return valid data
        | (stamps == ((~v) & 0xFFFF))  
        | (stamps == (v - 1))
        | (stamps == (v + 1))
    )

    offsets = foot_raw & 0x7FF
    file_marks = ((foot_raw >> 11) & 0x1).astype(bool)
    ring_marks = ((foot_raw >> 12) & 0x1).astype(bool)
    empty_marks = ((foot_raw >> 13) & 0x1).astype(bool)
    minor_marks = ((foot_raw >> 14) & 0x1).astype(bool)

    headers_raw: list[bytes] = []
    data_raw: list[bytes] = []
    footers_raw: list[Footer] = []

    minor_headers_raw: list[list[bytes]] = []
    minor_data_raw: list[list[bytes]] = []
    minor_footers_raw: list[list[Footer]] = []

    skipped_consecutive = 0

    # Extract data
    for i in range(n_frames):
        if not valid_mask[i]:
            skipped_consecutive += 1
            if n_invalid is not None and skipped_consecutive >= n_invalid:
                log(f"Stopping after finding {skipped_consecutive} consecutive invalid frames.")
                break
            continue

        skipped_consecutive = 0
        footer_obj = Footer(
            offset=int(offsets[i]),
            file_mark=bool(file_marks[i]),
            ring_mark=bool(ring_marks[i]),
            empty_frame=bool(empty_marks[i]),
            minor_frame=bool(minor_marks[i]),
            validation=int(stamps[i]),
        )

        if minor_marks[i]:
            # Process minor subframes from byte buffer slice
            frame_bytes = frames[i].tobytes()
            minor_raw = parse_minor_frame(
                frame_bytes,
                header.frame_nbytes,
                header.file_type,
                header.val_stamp,
            )
            if minor_raw is not None:
                minor_headers_raw.append(minor_raw[0])
                minor_data_raw.append(minor_raw[1])
                minor_footers_raw.append(minor_raw[2])
        else:
            # Memory slice conversion directly to Python bytes
            hdr_b = frames[i, :frame_hdr_nbytes].tobytes()
            dat_b = frames[i, frame_hdr_nbytes : frame_sz - FRAME_FOOTER_NBYTES].tobytes()

            headers_raw.append(hdr_b)
            data_raw.append(dat_b)
            footers_raw.append(footer_obj)

    mask = np.zeros(len(data_raw) * header.data_nlines, dtype=bool)

    return (
        headers_raw,
        data_raw,
        footers_raw,
        mask,
        minor_headers_raw,
        minor_data_raw,
        minor_footers_raw,
    )

def ingest_tob2_data(input_buff: BufferedReader, header: TOB2Header, ascii_header_nbytes: int, n_invalid: int | None) -> tuple[list[bytes], list[bytes], list[Footer], np.ndarray]:
    """ingest the raw data from a tob2 file, returning lists of the raw header, data, and footer bytes for each frame, as well as a mask indicating which lines are missing due to minor frames."""
    return ingest_tob3_data(input_buff, header, ascii_header_nbytes, n_invalid)  # TOB2 and TOB3 have the same frame structure, just different header content
