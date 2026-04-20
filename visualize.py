import pandas as pd
import matplotlib.pyplot as plt

file_1 = "/home/iyussif/Documents/Human touch/AAgrasp_normalized.csv"
file_2 = "/home/iyussif/Documents/Human touch/AAextend_normalized.csv"
file_3 = "/home/iyussif/Documents/Human touch/AAflex_normalized.csv"
file_4 = "/home/iyussif/Documents/Human touch/AApinch_normalized.csv"  

df1 = pd.read_csv(file_1)
df2 = pd.read_csv(file_2)
df3 = pd.read_csv(file_3)
df4 = pd.read_csv(file_4)

start_index = int(input("Enter start index (0-based): "))
end_index = int(input("Enter end index (inclusive): "))

start_index = max(0, start_index)
end_index = min(
    len(df1) - 1,
    len(df2) - 1,
    len(df3) - 1,
    len(df4) - 1,
    end_index
)

df1_slice = df1.iloc[start_index:end_index + 1]
df2_slice = df2.iloc[start_index:end_index + 1]
df3_slice = df3.iloc[start_index:end_index + 1]
df4_slice = df4.iloc[start_index:end_index + 1]

# 2x2 layout
fig, axes = plt.subplots(2, 2, figsize=(18, 12), sharey=True)

# ---- Plot GRASP 1 ----
for col in df1_slice.columns:
    axes[0, 0].plot(df1_slice.index, df1_slice[col], label=col)

axes[0, 0].set_title("GRASP 1 Sensor Readings")
axes[0, 0].set_xlabel("Sample Index")
axes[0, 0].set_ylabel("Normalized Value (0–1)")
axes[0, 0].grid(True)
axes[0, 0].legend()

# ---- Plot FLEX ----
for col in df2_slice.columns:
    axes[0, 1].plot(df2_slice.index, df2_slice[col], label=col)

axes[0, 1].set_title("FLEX Sensor Readings")
axes[0, 1].set_xlabel("Sample Index")
axes[0, 1].grid(True)
axes[0, 1].legend()

# ---- Plot EXTEND ----
for col in df3_slice.columns:
    axes[1, 0].plot(df3_slice.index, df3_slice[col], label=col)

axes[1, 0].set_title("EXTEND Sensor Readings")
axes[1, 0].set_xlabel("Sample Index")
axes[1, 0].set_ylabel("Normalized Value (0–1)")
axes[1, 0].grid(True)
axes[1, 0].legend()

# ---- Plot FOURTH FILE ----
for col in df4_slice.columns:
    axes[1, 1].plot(df4_slice.index, df4_slice[col], label=col)

axes[1, 1].set_title("FPGS Sensor Readings")
axes[1, 1].set_xlabel("Sample Index")
axes[1, 1].grid(True)
axes[1, 1].legend()

plt.suptitle(f"Sensor Comparison (Index {start_index} to {end_index})", fontsize=16)
plt.tight_layout()
plt.show()
