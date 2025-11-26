import pandas as pd
from pathlib import Path
import os
input_path = r"C:\Users\Rhythm\OneDrive - BIRLA INSTITUTE OF TECHNOLOGY and SCIENCE\Desktop\DG SOP\data (1).txt\data_compress.txt"

output_path = r"C:\Users\Rhythm\Downloads\clean_sensor_data(3).csv"



cols = ['date','time', 'epoch', 'moteid', 'temperature', 'humidity','light', 'voltage']

df = pd.read_csv(input_path, delim_whitespace=True, names=cols, header = None)
df.to_csv("data_compress.txt", index=False)
df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'], errors='coerce')

df['epoch'] = pd.to_numeric(df['epoch'], errors='coerce').astype('Int64')
df['moteid'] = pd.to_numeric(df['moteid'], errors='coerce').astype('Int64')

df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
df['humidity'] = pd.to_numeric(df['humidity'], errors='coerce')
df['light'] = pd.to_numeric(df['light'], errors='coerce')
df['voltage'] = pd.to_numeric(df['voltage'], errors='coerce')




print(df.head())
print(df.dtypes)

df.to_csv(output_path, index=False)
print(f"✅ Clean CSV saved successfully to:\n{output_path}")