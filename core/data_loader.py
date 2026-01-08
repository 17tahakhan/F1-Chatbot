import os
import pandas as pd
from pathlib import Path

# Check for data in spec location first, then fallback to data/raw
SPEC_DATA_DIR = os.path.join("data", "raw", "f1_csv_dataset")
FALLBACK_DATA_DIR = os.path.join("data", "raw")

# Determine which directory exists
if os.path.exists(SPEC_DATA_DIR):
    DATA_DIR = SPEC_DATA_DIR
elif os.path.exists(FALLBACK_DATA_DIR):
    DATA_DIR = FALLBACK_DATA_DIR
else:
    DATA_DIR = SPEC_DATA_DIR  # Will raise error on first load_csv call

def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{filename} not found in {DATA_DIR}")
    return pd.read_csv(path)

def load_all_data():
    """
    Load all relevant CSV files into a dictionary of DataFrames.
    """
    data = {}
    
    data["circuits"] = load_csv("circuits.csv")
    data["constructors"] = load_csv("constructors.csv")
    data["constructor_results"] = load_csv("constructor_results.csv")
    data["constructor_standings"] = load_csv("constructor_standings.csv")
    data["drivers"] = load_csv("drivers.csv")
    data["driver_standings"] = load_csv("driver_standings.csv")
    data["lap_times"] = load_csv("lap_times.csv")
    data["pit_stops"] = load_csv("pit_stops.csv")
    data["qualifying"] = load_csv("qualifying.csv")
    data["races"] = load_csv("races.csv")
    data["results"] = load_csv("results.csv")
    data["seasons"] = load_csv("seasons.csv")
    data["sprint_results"] = load_csv("sprint_results.csv")
    data["status"] = load_csv("status.csv")
    
    return data

if __name__ == "__main__":
    all_data = load_all_data()
    for key, df in all_data.items():
        print(f"{key}: {df.shape}")
