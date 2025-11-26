import pandas as pd
from pathlib import Path

# ---- edit this to your CSV path ----
csv_path = Path("C:/Users/Rhythm/OneDrive - BIRLA INSTITUTE OF TECHNOLOGY and SCIENCE/Desktop/DG SOP/data ("
                "1).txt/working_censor_data.csv")

# 1) load CSV robustly (handles combined datetime or separate date/time cols)
# Try to detect if there's a single datetime column or separate date + time
df = pd.read_csv(csv_path, low_memory=False)

# If there are separate 'date' and 'time' columns, combine them into one datetime
if {'date', 'time'}.issubset(df.columns):
    # join date + time into a single string and parse
    df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str),
                                    errors='coerce', utc=False)
# If there's a single column named 'datetime' or similar, try to parse it
elif 'datetime' in df.columns:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce', utc=False)
else:
    # Try to find a column that looks like a timestamp (heuristic)
    for col in df.columns:
        if df[col].dtype == object:
            try:
                tmp = pd.to_datetime(df[col], errors='coerce')
                if tmp.notna().sum() > 0.9 * len(tmp):  # mostly parseable
                    df['datetime'] = tmp
                    break
            except Exception:
                pass

# 2) Keep only the columns we need (datetime, moteid, temperature)
# If your CSV uses different names, change them here
keep_cols = []
if 'datetime' in df.columns:
    keep_cols.append('datetime')
if 'moteid' in df.columns:
    keep_cols.append('moteid')
elif 'nodeid' in df.columns:
    df = df.rename(columns={'nodeid': 'moteid'})
    keep_cols.append('moteid')

# Temperature column variants
temp_col = None
for candidate in ['temperature', 'temp', 't', 'Temperature', 'Temperature_C']:
    if candidate in df.columns:
        temp_col = candidate
        break
if temp_col:
    keep_cols.append(temp_col)
else:
    raise ValueError("Couldn't find a temperature column — rename it to 'temperature' or tell me the actual column name.")

df_small = df[keep_cols].copy()
df_small = df_small.rename(columns={temp_col: 'temperature'})

# 3) Basic cleaning / diagnostics
print("Total rows (readings):", len(df_small))
print("Unique sensors (moteid):", df_small['moteid'].nunique())

# count readings per sensor
counts = df_small.groupby('moteid')['datetime'].count().sort_index()
print("Readings per sensor (summary):")
print(counts.describe())
print(counts.value_counts().sort_index())

# 4) If you expect 10 readings per sensor, check and warn if not
expected_readings = 10
bad = counts[counts != expected_readings]
if len(bad) > 0:
    print(f"WARNING: {len(bad)} sensors do not have {expected_readings} readings. See counts above.")
else:
    print("All sensors have the expected number of readings.")

# keep the row with max epoch per (moteid, datetime)
if 'epoch' in df_small.columns:
    df_resolved = df_small.sort_values('epoch').groupby(['moteid','datetime'], as_index=False).last()
else:
    df_resolved = df_small.copy()
pivot = df_resolved.pivot_table(
    index='moteid',
    columns='datetime',
    values='temperature',
    aggfunc='mean'   # or 'median' or 'first' depending on what you decided
)

print("Pivot shape:", pivot.shape)
pivot.to_csv("temperature_matrix_sensors_by_time.csv", index=True)
print("Saved pivot.")

print("Number of sensors (rows):", pivot.shape[0])
print("Number of time-samples (columns):", pivot.shape[1])
print("Any missing values per sensor (count):\n", pivot.isna().sum(axis=1).head(10))
pivot_filled = pivot.interpolate(axis=1, limit_direction='both')  # linear interpolate along time
pivot_filled = pivot_filled.fillna(method='ffill', axis=1).fillna(method='bfill', axis=1)

print("Any remaining NaNs:", pivot_filled.isna().sum().sum())
pivot_filled.to_csv("temperature_filled_matrix.csv", index=True)
