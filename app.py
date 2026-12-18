import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import math

# ---------------- CONFIGURATION ----------------
VIDEO_PATH = "AI&DS Dataset Video.mp4"
OUTPUT_PATH = "output_with_speed.mp4"

PIXELS_PER_METER = 35  

VEHICLE_CLASSES = [2, 5, 7]   # car, bus, truck
# ----------------------------------------------

model = YOLO("yolov8n.pt")

tracker = sv.ByteTrack()

cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

positions = {}

# NEW: store speed history for smoothing
speed_history = {}
SMOOTHING_WINDOW = 5   # try 5 or 7 for best results


def compute_speed(p1, p2):
    pixel_distance = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    meters = pixel_distance / PIXELS_PER_METER
    speed_mps = meters * fps
    speed_kph = speed_mps * 3.6

    return speed_kph


while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4)[0]

    detections = sv.Detections.from_ultralytics(results)

    mask = np.array([cls in VEHICLE_CLASSES for cls in detections.class_id], dtype=bool)
    detections = detections[mask]

    tracked = tracker.update_with_detections(detections)

    for box, track_id in zip(tracked.xyxy, tracked.tracker_id):
        x1, y1, x2, y2 = map(int, box)

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        if track_id not in positions:
            positions[track_id] = []

        positions[track_id].append((cx, cy))

        if len(positions[track_id]) >= 2:
            p1 = positions[track_id][-2]
            p2 = positions[track_id][-1]

            raw_speed = compute_speed(p1, p2)

            # Initialize history if needed
            if track_id not in speed_history:
                speed_history[track_id] = []

            # Add current speed
            speed_history[track_id].append(raw_speed)

            # Keep only last N values
            if len(speed_history[track_id]) > SMOOTHING_WINDOW:
                speed_history[track_id].pop(0)

            # Compute smoothed speed
            smooth_speed = sum(speed_history[track_id]) / len(speed_history[track_id])

            label = f"ID {track_id} | {int(smooth_speed)} km/h"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255,0,0), 2)

    out.write(frame)
    cv2.imshow("Speed Estimation", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing complete. Output saved as:", OUTPUT_PATH)
