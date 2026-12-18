Python package to convert Campbell Scientific TOB files into other formats. Despite the name, it can output both ascii and binary formats, as well as pandas dataframes.

This tool is inspired by the identically-named camp2ascii written by Mathias Bavay: https://git.wsl.ch/bavay/camp2ascii

# Installation

You can install `camp2ascii` using `pip`:

```bash
pip install "camp2ascii[extras]"
```

or, to install without the optional dependencies (`tqdm` for the progress bar and `pyarrow` for feather and parquet output):
```bash
pip install camp2ascii
```

# Usage
`camp2ascii` can be used as a command line tool or as a python module. 

Supported input formats are TOB1, TOB2, and TOB3. Supported output formats are TOA5, CSV, Apache Feather, Apache Parquet, and pandas DataFrames (python API only).

## Command line

The following command calls the CLI:
```bash
camp2ascii ./64293_20Hz*.dat -odir ./ascii_files -pbar
```

This will attempt to convert all files matching the glob pattern `./64293_20Hz*.dat` from TOB (binary) format to TOA5 (ASCII) format, outputting the resulting files to the `./ascii_files` directory. A progress bar will be displayed.

`INPUT` can be one or more files or a directory. The shell can expand an unquoted glob into file paths. Run `camp2ascii -h` or see the [CLI reference](#cli-reference) for options.

## Python API

`camp2ascii` is a generator-style function: it returns an iterator so that files are read and converted lazily. Wrap it in `list(...)` to process everything at once, use `next(...)` to process the next file, or iterate over it in a for loop.

`toa5_to_pandas` reads a TOA5 file into a pandas DataFrame, attempting to infer the correct data types for each column.

Similar to the `Use Time` option in the Campbell Scientific CardConvert software, 
the `combine_by_time` function combines data files and reorganizes them into 
regular time intervals, such as one DataFrame per day, regardless of the original 
file boundaries. It yields (interval_start, DataFrame) pairs that you can save 
or analyze separately; omit output_interval to combine all data into a single 
DataFrame. The resulting files will completely fill each time window with data, 
including NaNs for any missing timestamps, allowing them to be passed to downstream 
software such as EddyPro. See the [API reference](#python-api-reference) for parameters.

### Convert to ASCII and analyze

```python
import pandas as pd
import matplotlib.pyplot as plt
# if you installed manually, without pip
# import sys
# sys.path.insert(0, "/path/to/install_directory")
from camp2ascii import camp2ascii, toa5_to_pandas

# convert to TOA5 files: calling list(...) forces the generator to evaluate all files immediately
out_files = list(camp2ascii(
    "./64293_20Hz*.dat", 
    output_dir="./ascii_files", 
    output_format="toa5", 
    pbar=True
))

# read in data using pandas, summarize to 5 minute averages, and plot sonic temperature
data = pd.concat([
    toa5_to_pandas(path, index_col="TIMESTAMP").resample("5min").mean(numeric_only=True)
    for path in out_files
])
data = data.sort_index()
data.plot(y="sonic_temp", style='o')

plt.show()
```

### Get DataFrames directly

If you don't need files on disk, skip `output_dir` and use the default `output_format="pandas"`:
```python
from camp2ascii import camp2ascii

for df, header in camp2ascii("./64293_20Hz*.dat"):
    print(df[["TIMESTAMP", "RECORD"]].head())
```

Each DataFrame has a `RangeIndex`, with `TIMESTAMP` and `RECORD` as ordinary columns (unless hidden with `store_timestamps=False` or `store_record_number=False`).

### Reading TOA5 files

The snippet above uses `toa5_to_pandas`, but you can also do `pd.read_csv(path, skiprows=[0, 2, 3], na_values=["NAN"], parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")`. However, several quirks of the TOA5 format make this approach error-prone: integers in python cannot be NAN (but can in TOA5 files) and due to how NANs are stored in TOA5 files (as `"NAN"`, in quotes), pandas has trouble correctly identifying certain datatypes. `toa5_to_pandas` will generally work better for this purpose.

### Running in parallel

Each input file is processed independently, so you can convert files in parallel with one call per file. When doing so, avoid `verbose=3` and and make sure input file names are unique, since these two conditions can lead to race conditions in the log and output files. Additionally, avoid using `pbar=True` in parallel execution.

```python
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from camp2ascii import camp2ascii

def convert(path):
    return list(camp2ascii(path, output_dir="./ascii_files", output_format="toa5", verbose=1))

if __name__ == "__main__":
    files = sorted(Path("./raw_files").glob("*.dat"))
    with ProcessPoolExecutor() as ex:
        out_files = [p for paths in ex.map(convert, files) for p in paths]
```

### Combining files by time

The `combine_by_time` function allows you to merge multiple `.parquet` files with time indices, aligning them based on their timestamps. This is useful when you have data split across multiple files but want a single time-aligned DataFrame.

```python
from camp2ascii import camp2ascii, combine_by_time

# combine_by_time requires time-indexed parquet files to work
parquet_files = list(camp2ascii(
    "./64293_20Hz*.dat", 
    output_dir="./parquet_files", 
    output_format="parquet", 
    timestamp_index=True
))
combined_df_generator = combine_by_time(
    parquet_files,
    output_interval="30min",
    measurement_interval="50ms",
    timestamp_alignment="exact"
)
for window_start, combined_df in combined_df_generator:
    print(combined_df.head())

```

## CLI reference

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `INPUT` | path(s) or glob pattern | required | One or more input files, a directory, or a glob pattern. |
| `-o`, `--output-dir` | path | required | Output directory; created if necessary. |
| `-f`, `--output-format` | `toa5`, `csv`, `feather`, `parquet` | `toa5` | Output file format. Feather and Parquet require `pyarrow`. |
| `--n-invalid` | integer | `10` | Stop reading a TOB2/TOB3 file after this many consecutive invalid frames; `0` disables the limit. A lower limit can speed up reading partially filled files. |
| `--timedate-filenames` | `ymd` or `yj` | disabled | Name output files using the first timestamp: `YYYY_MM_DD_HHMM` for `ymd`, or `YYYY_DDD_HHMM` for `yj`, where `DDD` is the three-digit day of year. |
| `--hide-record` | flag | off | Omit the `RECORD` field from output files. |
| `--hide-timestamps` | flag | off | Omit the `TIMESTAMP` field from output files. |
| `--timestamp-index` | flag | off | Use `TIMESTAMP` as the DataFrame index for Feather or Parquet output. Has no effect when `--hide-timestamps` is used or the output format is TOA5 or CSV. |
| `-v`, `--verbosity` | integer `0`–`3` | `1` | `0`: silent; `1`: warnings to stderr; `2`: warnings to stderr and informational logs to stdout; `3`: warnings and logs, excluding the progress bar, to a `.camp2ascii_*.log` file in the output directory. |
| `--progress` | flag | off | Print a progress bar to stdout; requires `tqdm`. |
| `-h`, `--help` | flag | off | Show CLI help and exit. |

## Python API reference

Import the functions with `from camp2ascii import camp2ascii, toa5_to_pandas, combine_by_time`. For full details, use `help()` on a function.

### `camp2ascii`

Arguments after `input_files` are keyword-only. Returns an iterator of `(DataFrame, header)` tuples for pandas output, or output `Path` objects for file formats.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `input_files` | path, string, or list of paths/strings | required | Input file, directory, glob pattern, or list of file paths. |
| `store_record_number` | bool | `True` | Include the `RECORD` column. |
| `store_timestamps` | bool | `True` | Include the `TIMESTAMP` column. |
| `timestamp_index` | bool | `False` | Use `TIMESTAMP` as the index for pandas, Feather, or Parquet output when timestamps are included. |
| `output_format` | string | `"pandas"` | One of `"pandas"`, `"toa5"`, `"csv"`, `"feather"`, or `"parquet"`; the last two require `pyarrow`. |
| `output_dir` | path or `None` | `None` | Output directory; required for file output or `verbose=3`. |
| `timedate_filenames` | `"ymd"`, `"yj"`, or `None` | `None` | Include the first timestamp in output filenames, using calendar date or year and day-of-year. |
| `n_invalid` | int | `10` | Stop after this many invalid frames per file; `0` disables the limit. |
| `verbose` | int | `1` | Verbosity level `0`–`3`, as in the CLI reference. |
| `pbar` | bool | `False` | Show a progress bar; requires `tqdm`. |

### `toa5_to_pandas`

Reads a TOA5 file and returns a pandas `DataFrame`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | path or string | required | TOA5 file to read. |
| `index_col` | `"TIMESTAMP"`, `"RECORD"`, or `None` | `"RECORD"` | Column to use as the index; `None` leaves the default index. |
| `sort_index` | bool | `True` | Sort by index when an index column is selected. |
| `na_values` | list | `["NAN", '"NAN"', "-9999"]` | Additional values recognized as missing. |
| `int_na_fill_value` | int | `-9999` | Fill value for missing values in integer columns. |
| `try_to_parse_dates` | bool | `True` | Attempt to identify and parse timestamp columns. |

### `combine_by_time`

Requires `pyarrow`. Returns an iterator of `(window_start, DataFrame)` tuples. `measurement_interval` and `timestamp_alignment` are required keyword arguments.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `files` | iterable of paths/strings | required | Time-indexed Parquet files; may overlap or have different columns. |
| `output_interval` | duration string, `pandas.Timedelta`, or `None` | `"1d"` | Window length, a whole multiple of `measurement_interval`; `None` produces one window spanning the data. |
| `measurement_interval` | duration string or `pandas.Timedelta` | required | Sampling interval, e.g. `"50ms"` or `"1s"`. |
| `timestamp_alignment` | `"start"`, `"end"`, or `"exact"` | required | Whether timestamps mark the start or end of averaging intervals, or exact measurement times. |
| `origin` | string or `pandas.Timestamp` | `"1970-01-01 00:00:00"` | Anchor for window and sample-grid boundaries. |
| `keep` | `"first"`, `"last"`, or `False` | `"first"` | How to handle duplicate timestamps: keep the first, last, or neither. |
| `fill_empty_windows` | bool | `False` | Yield all-NaN windows for gaps between input data. |
| `float_format` | NumPy dtype | `"float32"` | Floating-point dtype for output columns. |

## Further examples
Further examples can be found in the `examples` directory of the [project repository](https://github.com/alextsfox/camp2ascii/tree/master/examples)