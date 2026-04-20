import pandas as pd
import numpy as np

WINDOW_SIZE = 80



# -------- FILE PATHS --------
def extract_features_avg_sensor(csv_path):
    import pandas as pd
    import numpy as np

    df = pd.read_csv(csv_path)

    features = []

    sensor_columns = [col for col in df.columns if col.startswith('s')]

    SUB_WINDOW_SIZE = 10

    fs = 20
    min_duration = 1.0
    min_samples = int(fs * min_duration)

    threshold_offset = 0.5

    # -------- Convert to NumPy once (faster) --------
    sensor_data = df[sensor_columns].values
    num_sensors = sensor_data.shape[1]

    # -------- Baseline --------
    baseline = sensor_data[:10].mean(axis=0)

    # -------- Vectorized Threshold Detection --------
    above_threshold = (sensor_data - baseline) > threshold_offset
    gesture_signal = above_threshold.any(axis=1)

    # -------- Find Start and End Indices --------
    changes = np.diff(gesture_signal.astype(int))

    start_indices = np.where(changes == 1)[0] + 1
    end_indices = np.where(changes == -1)[0] + 1

    # Edge case: gesture continues till end
    if gesture_signal[0]:
        start_indices = np.insert(start_indices, 0, 0)
    if gesture_signal[-1]:
        end_indices = np.append(end_indices, len(sensor_data))

    # -------- Process Each Gesture --------
    for start_idx, end_idx in zip(start_indices, end_indices):

        duration = end_idx - start_idx
        if duration < min_samples:
            continue

        window = sensor_data[start_idx:end_idx]

        # -------- Trim to middle 80% --------
        total_len = len(window)
        trim_start = int(0.1 * total_len)
        trim_end = int(0.9 * total_len)
        window = window[trim_start:trim_end]

        if len(window) < SUB_WINDOW_SIZE:
            continue

        # -------- Make divisible by SUB_WINDOW_SIZE --------
        usable_length = (len(window) // SUB_WINDOW_SIZE) * SUB_WINDOW_SIZE
        window = window[:usable_length]

        # -------- Reshape for fast RMS + MAX --------
        reshaped = window.reshape(-1, SUB_WINDOW_SIZE, num_sensors)

        rms_vals = np.sqrt(np.mean(reshaped ** 2, axis=1))
        max_vals = np.max(reshaped, axis=1)

        # -------- Label --------
        if 'motion' in df.columns:
            gesture_label = df['motion'].iloc[start_idx:end_idx].mode()[0]
        else:
            gesture_label = 'unknown'

        # -------- Store Features --------
        for i in range(rms_vals.shape[0]):
            window_features = {}

            for j, col in enumerate(sensor_columns):
                window_features[f"{col}_rms"] = rms_vals[i, j]
                window_features[f"{col}_max"] = max_vals[i, j]

            window_features['motion'] = gesture_label
            features.append(window_features)

    return pd.DataFrame(features)






# -------- FILE PATHS --------
files = {
    "1.pinch": [
        "/home/iyussif/Documents/Human touch/yusp.csv",
        # "/home/iyussif/Documents/Human touch/y11.csv"
    ],

    "2.Fflex": [
        "/home/iyussif/Documents/Human touch/yusff.csv",
        # "/home/iyussif/Documents/Human touch/y22.csv"
    ],

    # "3.Wflex": [
    #     "/home/iyussif/Documents/Human touch/yuswf.csv",
        # "/home/iyussif/Documents/Human touch/y33.csv"
    # ],

    "4.Pgrasp": [
        "/home/iyussif/Documents/Human touch/yuspg.csv",
        # "/home/iyussif/Documents/Human touch/y44.csv"
    ],

    "5.fist": [
        "/home/iyussif/Documents/Human touch/yusfs.csv",
        # "/home/iyussif/Documents/Human touch/y55.csv"
    ],

    # "6.open": [
    #     "/home/iyussif/Documents/Human touch/y0.csv",
    #     "/home/iyussif/Documents/Human touch/y00.csv"
    # ],
}

# -------- FEATURE EXTRACTION --------
all_features = []

for motion, paths in files.items():   
    for path in paths:               
        df_features = extract_features_avg_sensor(path)
        df_features["motion"] = motion
        all_features.append(df_features)

final_features = pd.concat(all_features, ignore_index=True)

# -------- SAVE TO CSV --------
output_file = "/home/iyussif/Documents/Human touch/Nall_motions_features_avg_sensor.csv"
final_features.to_csv(output_file, index=False)

print(f"Feature file saved as: {output_file}")
print(final_features.head())
