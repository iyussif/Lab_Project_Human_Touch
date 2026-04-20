

import serial
import numpy as np
import pandas as pd
import joblib
from time import sleep

from turtlesim.srv import Spawn, Kill, SetPen
from turtlesim.msg import Pose
import random
import math
from std_srvs.srv import Empty


# -------- ROS2 IMPORTS --------
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

# -------- Config --------
PORT = '/dev/ttyACM0'
BAUDRATE = 115200
fs = 10
threshold_offset = 0.5
SUB_WINDOW_SIZE = 10
min_duration = 1.0
min_samples = int(fs * min_duration)

num_sensors = 5

# -------- Load ML Model --------
kmeans_model = joblib.load("/home/iyussif/Documents/Human touch/models/kmeans_motion_model.joblib")
scaler = joblib.load("/home/iyussif/Documents/Human touch/models/scaler_motion.joblib")

# -------- ROS2 Node --------
class GestureTurtleController(Node):
    def __init__(self):
        super().__init__('gesture_turtle_controller')

        self.publisher_ = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)

        # ROS service clients
        self.spawn_client = self.create_client(Spawn, '/spawn')
        self.kill_client = self.create_client(Kill, '/kill')
        self.clear_client = self.create_client(Empty, '/clear')

        # current spawned turtle
        self.spawned_turtle = None

        # automatically spawn a turtle every second if none exists
        self.create_timer(1.0, self.spawn_random_turtle)

    # ----- Spawn logic -----
    def spawn_random_turtle(self):
        if self.spawned_turtle is not None:
            return

        spawn_req = Spawn.Request()
        spawn_req.x = random.uniform(1.0, 10.0)
        spawn_req.y = random.uniform(1.0, 10.0)
        spawn_req.theta = random.uniform(0.0, 6.28)
        spawn_req.name = ''

        future = self.spawn_client.call_async(spawn_req)

        # non-blocking callback when spawn completes
        def spawn_callback(fut):
            result = fut.result()
            if result is not None:
                self.spawned_turtle = result.name
                self.get_logger().info(f"Spawned {self.spawned_turtle}")

        future.add_done_callback(spawn_callback)

    # ----- Gesture actions -----
    def move_forward(self):
        msg = Twist()
        msg.linear.x = 0.5
        msg.angular.z = 0.0
        self.publisher_.publish(msg)

    def rotate(self):
        msg = Twist()
        msg.linear.x = 0.0
        msg.angular.z = 0.5
        self.publisher_.publish(msg)

    
    def rotatel(self):
        msg = Twist()
        msg.linear.x = 0.0
        msg.angular.z = -0.5
        self.publisher_.publish(msg)

    def kill_turtle(self):
        if self.spawned_turtle is None:
            return

        req = Kill.Request()
        req.name = self.spawned_turtle
        self.kill_client.call_async(req)
        self.get_logger().info(f"Killed {self.spawned_turtle}")
        self.spawned_turtle = None

    def clear_screen(self):
        req = Empty.Request()
        self.clear_client.call_async(req)

    # ----- Map gesture cluster to action -----
    def control_turtle(self, cluster_id):
        if cluster_id == 2:
            self.move_forward()
        elif cluster_id == 0:
            self.rotate()
        elif cluster_id == 1:
            self.kill_turtle()
            self.clear_screen()
        elif cluster_id == 3:
            self.rotatel()

# -------- Helper Functions --------
def detect_gestures(buffer_array, baseline, threshold_offset, min_samples):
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

# -------- Main --------
def main():
    rclpy.init()
    turtle_node = GestureTurtleController()

    buffer = []
    baseline = None

    ser = serial.Serial(PORT, BAUDRATE, timeout=1)
    sleep(2)

    print("Starting real-time gesture recognition with ROS2 turtle control...")

    try:
        while rclpy.ok():
            rclpy.spin_once(turtle_node, timeout_sec=0)

            line = ser.readline().decode('utf-8').strip()
            if not line:
                continue

            try:
                values = [float(x) for x in line.split(",")]
                if len(values) != num_sensors:
                    continue
                buffer.append(values)
            except:
                continue

            if baseline is None and len(buffer) >= 10:
                baseline = np.mean(np.array(buffer[:10]), axis=0)

            if baseline is not None and len(buffer) >= min_samples:

                buffer_array = np.array(buffer)
                gestures = detect_gestures(buffer_array, baseline, threshold_offset, min_samples)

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
                        print(f"Predicted gesture cluster: {pred}")
                        turtle_node.control_turtle(pred)

                    processed_up_to = max(processed_up_to, e)

                if processed_up_to > 0:
                    buffer = buffer[processed_up_to:]

    except KeyboardInterrupt:
        print("Shutting down...")

    ser.close()
    turtle_node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()





