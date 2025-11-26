import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dg_temperature_sensor_impact_ranking.csv")  # or your filename

plt.scatter(df['baseline_curvature'], df['impact_score'])
plt.xlabel("Baseline Curvature (Local Uniqueness)")
plt.ylabel("Impact Score (Global Structural Influence)")
plt.title("Curvature vs Impact Relationship")
plt.grid(True)
plt.show()

corr = df['baseline_curvature'].corr(df['impact_score'])
print(f"Correlation between curvature and impact: {corr:.3f}")
