from pathlib import Path
from typing import Literal
import re
import csv

import numpy as np
import pandas as pd

from .headers import parse_file_header
from .formats import FileType
from .logginghandler import set_global_log, _GLOBAL_LOG
from .warninghandler import set_global_warn, _GLOBAL_WARN

def toa5_to_pandas(
    path: str | Path, 
    index_col:Literal["TIMESTAMP", "RECORD"] | None = "RECORD", 
    sort_index: bool = True,
    na_values=["NAN", '"NAN"', "-9999"],
    int_na_fill_value: int = -9999,
    try_to_parse_dates: bool = True,
) -> pd.DataFrame:
    """
    Reads a TOA5 file into a pandas dataframe, attempting to infer the correct data types for each column:
    * Integer columns retain their exact values; missing integers are filled with `int_na_fill_value`.
    * Mixed integer and fractional columns are parsed as floats.
    * Quoted numeric text is not converted and remains as strings.
    * Float columns may raise an error if a value exceeds the float range.
    * Columns that contain only NaN values are parsed as floats.
    * Columns that are detected to contain timestamps are parsed as datetime objects.


    This function may be quite slow for large ASCII files, as it reads and parses the file line by line to infer data types.
    For very large files, consider simply running

    ```python
    df = pd.read_csv(
        path, 
        skiprows=[0, 2, 3], 
        na_values=["NAN", '"NAN"', "-9999"], 
        dtype=dtypes,
        quotechar='"',
        index_col="RECORD",
    )
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])
    ```
    with a mapping of known data types may be preferable.

    Warning
    --------
    The function is not guaranteed to perfectly infer all data types, since it relies on empirical data from the file, rather than explicit metadata.
    
    Text fields may be parsed incorrectly or raise exceptions:
    * Date-like text (e.g. ``"2026-02-19 notes"``) may raise a ValueError
      when ``try_to_parse_dates=True``.
    * An empty field or custom missing-value marker before text may cause the
      column to be inferred as numeric and raise a ValueError.
    * Non-ASCII text raises a UnicodeDecodeError during type inference. This should not be an issue in most cases, since TOA5 files should be ASCII-encoded.


    Parameters
    ----------
    path : str | Path
        Path to the TOA5 file.
    index_col : "TIMESTAMP" | "RECORD" | None, optional
        Column to set as index. If None, the dataframe will not have an index column. Default is "RECORD".
    sort_index : bool, optional
        Whether to sort the dataframe by the index after setting it. Default is True.
    na_values : list, optional
        List of values in the file to interpret as NaN. Default is ["NAN", '"NAN"', "-9999"].
    int_na_fill_value : int, optional
        Fill value for missing values in integer columns. Default is -9999.
    try_to_parse_dates : bool, optional
        Whether to attempt to parse any columns that look like timestamps as datetime objects. Default is True.

    Notes
    -----
    Mixed integer and fractional columns are parsed as floats; large integers
    in those columns may lose precision.
    """

    if _GLOBAL_WARN is None:
        set_global_warn("api")
    if _GLOBAL_LOG is None:
        set_global_log("api")

    with open(path, "rb") as input_buff:
        header, header_nbytes = parse_file_header(input_buff, path)

        if header.file_type != FileType.TOA5:
            raise TypeError(f"File {path} is not a TOA5 file")

        input_buff.seek(header_nbytes)
        raw_lines = []

        def capture_lines():
            for line in input_buff:
                decoded = line.decode("ascii")
                raw_lines.append(decoded)
                yield decoded

        reader = csv.reader(capture_lines(), delimiter=",", quotechar='"')
        cols_parsed = 0
        dtypes = {n: None for n in header.names}
        
        for line in reader:
            # Retain the original quotes to distinguish numeric text from numbers.
            raw_fields = re.findall(r'(?:^|,)("(?:[^"]|"")*"|[^,\r\n]*)', "".join(raw_lines))
            raw_lines.clear()
            if not line:
                continue
            for i, (_, val) in enumerate(zip(line, raw_fields, strict=True)):
                if dtypes[header.names[i]] is not None:
                    continue
                if ('"' in val) and ('"NAN"' not in val):
                    dtypes[header.names[i]] = "str"
                elif ("e" in val) or ("." in val) or ("E" in val) or ("+" in val):
                    dtypes[header.names[i]] = "float"
                elif val != '"NAN"':
                    dtypes[header.names[i]] = "int"
            # exit the loop once we've parsed all the columns
            if cols_parsed == len(header.names):
                break
        # all nans: parse as float
        for i, col in enumerate(dtypes):
            if dtypes[col] is None:
                dtypes[col] = "float"
                

    df = pd.read_csv(
        path, 
        skiprows=[0, 2, 3], 
        na_values=na_values, 
        dtype={name: "str" if typ in ("int", "float") else typ for name, typ in dtypes.items()},
        quotechar='"',
    )
    for name, typ in dtypes.items():
        if typ in ("int", "float"):
            values = df[name]
            present = values.dropna()
            if not present.empty and present.str.fullmatch(r"[+-]?\d+").all() and typ == "int":
                integers = [int(value) if pd.notna(value) else int_na_fill_value for value in values]
                if all(-(2**63) <= value < 2**63 for value in integers):
                    dtype = "int64"
                elif all(0 <= value < 2**64 for value in integers):
                    dtype = "uint64"
                else:
                    dtype = "object"
                df[name] = pd.Series(integers, index=df.index, dtype=dtype)
            else:
                numbers = values.astype(float)
                infinity_literals = values.str.strip().str.lower().isin(
                    ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity")
                )
                if (np.isinf(numbers) & ~infinity_literals).any():
                    raise ValueError(f"Numeric value in column {name!r} exceeds float range.")
                df[name] = numbers
        if typ == "str" and pd.api.types.is_string_dtype(df[name]):
            df[name] = df[name].str.replace(r"\'", "'")

                
    if try_to_parse_dates:
        for col in df.select_dtypes(exclude=[np.number]).columns:
            if dtypes.get(col) in ("int", "float"):
                continue
            
            # try to parse known timestamp columns first
            proc = header.processing[header.names.index(col)] if col in header.names else None
            if proc.upper() in {"TS", "TMX", "TMN"}:
                df[col] = pd.to_datetime(df[col], format="ISO8601", errors="coerce")
                continue

            # the column may not be a timestamp, but it might still be parseable as one.
            for i in range(df.shape[0]):
                val = df.at[i, col]
                if pd.isna(val):
                    continue
                if re.match(r'[12]\d{3}-\d{2}-\d{2}', val) is not None:
                    df[col] = pd.to_datetime(df[col], format="ISO8601")
                # quit as soon as we fail to parse a non-na value
                break

    if index_col is not None:
        if index_col not in df.columns:
            raise ValueError(f"Index column {index_col} not found in {path.relative_to(path.parent.parent.parent)} columns.")
        df.set_index(index_col, inplace=True)
        if sort_index:
            df.sort_index(inplace=True)
    
    return df