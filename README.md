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

This will attempt to convert all files matching the glob pattern `./64293_20Hz*.dat` from TOB (binary) format to TOA5 (ASCII) format, outputting the resulting files to the `./ascii_files` directory. A progress bar will be displayed. The output paths are printed to stdout, one per line.

`INPUT` can be one or more files, a directory, or a glob pattern. Run `camp2ascii -h` for the full list of options.

## Python API

`camp2ascii` is a generator-style function: it returns an iterator so that files are read and converted lazily. Wrap it in `list(...)` to process everything at once, use `next(...)` to process the next file, or iterate over it in a for loop.

`toa5_to_pandas` reads a TOA5 file into a pandas DataFrame, attempting to infer the correct data types for each column.

`combine_by_time` is a convenience function designed to mimic the `Use Time` option in the Campbell Scientific CardConvert software by aligning and merging multiple files based on their timestamps. This function is still experimental, and requires all input files to have identical columns, measurement intervals, and be .parquet files with time indices.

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

for df in camp2ascii("./64293_20Hz*.dat"):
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