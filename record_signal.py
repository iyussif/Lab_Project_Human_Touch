# Records Arduino USB serial data into a CSV file (Linux)
# Shows live sensor values in terminal while recording
# PLUS: visual timing cue window with a pulse every 3 seconds

import serial
import csv
import time
import os
import threading
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -------- USER SETTINGS --------
PORT = "/dev/ttyACM0"   # Update if your Arduino shows on a different port
BAUD = 115200
RECORD_SECONDS = 10     # Total duration
INTERVAL_SECONDS = 2    # One gesture every 4 seconds    # One gesture every 3 seconds
FILENAME = "yusgp.csv"   # relax 0, flex 1, extend 2 grasp 3
# -------------------------------

# Show full file path
print("Saving file to:", os.path.abspath(FILENAME))

# Shared timing state
start_time = None
stop_flag = False

# ---------------- Serial recording thread ----------------
def record_serial():
    global start_time, stop_flag

    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)  # Wait for Arduino reset

    with open(FILENAME, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["s1", "s2", "s3", "s4", "s5"])

        print("Recording...")
        print("Press Ctrl+C to stop early.\n")
        start_time = time.time()

        try:
            while time.time() - start_time < RECORD_SECONDS and not stop_flag:
                line = ser.readline().decode("utf-8").strip()
                if not line:
                    continue

                data = line.split(",")
                sensors = 5
                if len(data) == sensors:
                    writer.writerow(data)
                    print(" | ".join(data))

                    elapsed = int(time.time() - start_time)
                    remaining = RECORD_SECONDS - elapsed
                    print(f"\rTime left: {remaining:02d} sec", end="")

        except KeyboardInterrupt:
            print("\nRecording stopped by user.")

    stop_flag = True
    ser.close()
    print("\nRecording finished.")

# ---------------- Visual cue window ----------------
def visual_cue():
    fig, ax = plt.subplots()
    ax.set_title("Gesture Timing Cue")
    ax.set_xlim(0, RECORD_SECONDS)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cue")

    line, = ax.plot([], [], lw=2)
    cursor = ax.axvline(0)

    def pulse(t):
        # Binary pulse aligned to 4-second windows
        # Each 4s window has EXACTLY one rise fully inside it
        # Window: [0----4)
        # 0–1.5s : 0 (prep)
        # 1.5–2.5s : 1 (MOVE)  <-- centered in window
        # 2.5–4.0s : 0 (rest)
        phase_time = t % INTERVAL_SECONDS
        if 3.0 <= phase_time < 6.0:
            return 1
        else:
            return 0


    xs, ys = [], []

    def update(frame):
        if start_time is None:
            return line, cursor

        t = time.time() - start_time
        if t > RECORD_SECONDS or stop_flag:
            plt.close(fig)
            return line, cursor

        xs.append(t)
        ys.append(pulse(t))

        line.set_data(xs, ys)
        cursor.set_xdata([t, t])
        return line, cursor

    ani = FuncAnimation(fig, update, interval=50)
    plt.show()

# ---------------- Run both ----------------
serial_thread = threading.Thread(target=record_serial, daemon=True)
serial_thread.start()

visual_cue()

stop_flag = True
serial_thread.join()
