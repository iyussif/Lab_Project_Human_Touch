import serial
import numpy as np
import pandas as pd
import joblib
from time import sleep

# -------- Config --------
PORT = '/dev/ttyACM0'  # Replace with your Arduino port
BAUDRATE = 115200
fs = 10  # Arduino sampling rate (samples per second)
threshold_offset = 0.5
SUB_WINDOW_SIZE = 10
min_duration = 1.0
min_samples = int(fs * min_duration)

# Map KMeans cluster IDs to gesture names
cluster_to_gesture = {
    0: "fflex",
    1: "grasp",
    2: "pinch",
    3: "wrisrflex",
    4: "fist",
    5: "open"
}

# Number of sensors
num_sensors = 5

# Load saved ML model
kmeans_model = joblib.load("/home/iyussif/Documents/Human touch/models/kmeans_motion_model.joblib")

# Optional: load saved scaler (if you saved it)
scaler = joblib.load("/home/iyussif/Documents/Human touch/models/scaler_motion.joblib")  # you need to save scaler similarly

# -------- Rolling buffer for real-time detection --------
buffer = []

# -------- Serial Connection --------
ser = serial.Serial(PORT, BAUDRATE, timeout=1)
sleep(2)  # wait for Arduino to initialize

# -------- Helper functions --------
def detect_gestures(buffer_array, baseline, threshold_offset, min_samples):
    """Return list of (start_idx, end_idx) where gestures are detected"""
    above_threshold = (buffer_array - baseline) > threshold_offset
    gesture_signal = above_threshold.any(axis=1)
    
    changes = np.diff(gesture_signal.astype(int))
    start_indices = np.where(changes == 1)[0] + 1
    end_indices = np.where(changes == -1)[0] + 1

    if gesture_signal[0]:
        start_indices = np.insert(start_indices, 0, 0)
    if gesture_signal[-1]:
        end_indices = np.append(end_indices, len(buffer_array))

    gestures = []
    for s, e in zip(start_indices, end_indices):
        if (e - s) >= min_samples:
            gestures.append((s, e))
    return gestures

def extract_features_from_window(window_array):
    """Extract RMS + MAX features in sub-windows"""
    total_len = len(window_array)
    trim_start = int(0.1 * total_len)
    trim_end = int(0.9 * total_len)
    trimmed = window_array[trim_start:trim_end]

    if len(trimmed) < SUB_WINDOW_SIZE:
        return []

    usable_len = (len(trimmed) // SUB_WINDOW_SIZE) * SUB_WINDOW_SIZE
    trimmed = trimmed[:usable_len]

    reshaped = trimmed.reshape(-1, SUB_WINDOW_SIZE, num_sensors)
    rms_vals = np.sqrt(np.mean(reshaped ** 2, axis=1))
    max_vals = np.max(reshaped, axis=1)

    features_list = []
    for i in range(reshaped.shape[0]):
        feat_dict = {}
        for j in range(num_sensors):
            feat_dict[f"s{j+1}_rms"] = rms_vals[i, j]
            feat_dict[f"s{j+1}_max"] = max_vals[i, j]
        features_list.append(feat_dict)
    return features_list

# -------- Initialize baseline --------
# Use first 10 samples to compute baseline
baseline = None

print("Starting real-time gesture recognition...")

try:
    while True:
        line = ser.readline().decode('utf-8').strip()
        if not line:
            continue

        try:
            # Expecting comma-separated sensor values
            values = [float(x) for x in line.split(",")]
            if len(values) != num_sensors:
                continue
            buffer.append(values)
        except:
            continue

        # Initialize baseline with first 10 samples
        if baseline is None and len(buffer) >= 10:
            baseline = np.mean(np.array(buffer[:10]), axis=0)

        # Process buffer when it has at least min_samples
        if baseline is not None and len(buffer) >= min_samples:
            buffer_array = np.array(buffer)
            gestures = detect_gestures(buffer_array, baseline, threshold_offset, min_samples)

            # Keep track of last processed index
            processed_up_to = 0

            for s, e in gestures:
                gesture_window = buffer_array[s:e]
                features_list = extract_features_from_window(gesture_window)
                if not features_list:
                    continue

                df_feat = pd.DataFrame(features_list)
                X_scaled = scaler.transform(df_feat)
                cluster_preds = kmeans_model.predict(X_scaled)

                for pred in cluster_preds:
                    print(f"Predicted gesture: {cluster_to_gesture.get(pred, pred)}")
                # Update last processed index
                processed_up_to = max(processed_up_to, e)

            # -------- Safely remove processed samples from buffer --------
            if processed_up_to > 0:
                buffer = buffer[processed_up_to:]

except KeyboardInterrupt:
    print("Exiting real-time recognition...")
    ser.close()