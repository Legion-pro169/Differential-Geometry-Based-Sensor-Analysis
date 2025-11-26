import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dg_temperature_sensor_impact_ranking.csv")  # or your filename

plt.scatter(df['baseline_curvature'], df['impact_score'], color='lightblue', edgecolor='k')
for i, s in enumerate(df.index):
    color = 'red' if str(s) in ['12'] else 'green' if str(s) in ['15'] else 'black'
    plt.text(df['baseline_curvature'].iloc[i], df['impact_score'].iloc[i], str(s), color=color, fontsize=8)

plt.xlabel("Baseline Curvature (local uniqueness)")
plt.ylabel("Impact Score (global influence)")
plt.title("Curvature vs Impact — Highlighting Sensors 12 & 15")
plt.grid(True)
plt.show()
