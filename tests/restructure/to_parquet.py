if __name__ == "__main__":
    import pandas as pd
    from pathlib import Path
    for file in Path(".").glob("*.csv"):
        df = pd.read_csv(file)
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
            df = df.set_index("time")
        df.to_parquet(file.with_suffix(".parquet"))