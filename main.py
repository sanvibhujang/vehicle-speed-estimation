import os
import csv
import cv2
import subprocess
import numpy as np
from ultralytics import YOLO
from speed_estimator import DepthSpeedEstimator
import config

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--source", default="videos/test.mp4", help="input video")
parser.add_argument("--output", default="outputs/result.mp4", help="annotated output video")
parser.add_argument("--headless", action="store_true", help="no pop-up windows (use on Colab)")
parser.add_argument("--depth-every", type=int, default=1,
                    help="run depth every N frames (1 = every frame; higher = faster but less accurate)")
args = parser.parse_args()

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE == "cuda"     # half precision only on GPU
print("Running on:", DEVICE)


def main():
    video_path = args.source

    # [NEW] Read the real size, fps and frame count from the video
    # instead of hard-coding 1920x1080 @ 25 fps (a wrong size breaks the reshape below)
    probe = cv2.VideoCapture(video_path)
    if not probe.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    probe.release()
    print(f"Video: {width}x{height} @ {fps:.1f} fps, {total_frames} frames")

    # 1. SETUP RAW STREAM INGESTION (FFmpeg pipe replacing default cv2.VideoCapture overhead)
    ffmpeg_cmd = [
        'ffmpeg',
        '-i', video_path,
        '-f', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-'
    ]

    print("Opening raw stream pipe via FFmpeg...")
    pipe = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8)
    frame_size = width * height * 3

    # 2. LOAD YOLOv8 & DEPTH ANYTHING V2
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')  # Lightweight YOLOv8 nano model

    print("Initializing Depth Anything v2 Speed Estimator...")
    depth_speed_estimator = DepthSpeedEstimator(
        encoder=config.ENCODER,
        checkpoint_path=config.CHECKPOINT_PATH,
        alpha=config.EMA_ALPHA,
        fps=fps
    )
    # [NEW] Make sure the depth model sits on the GPU and is in inference mode
    depth_speed_estimator.model = depth_speed_estimator.model.to(DEVICE).eval()

    # [NEW] Output video writer (replaces the pop-up window on Colab)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # [NEW] CSV of every speed reading
    csv_path = os.path.splitext(args.output)[0] + "_speeds.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_out = csv.writer(csv_file)
    csv_out.writerow(["frame", "track_id", "class_id", "speed_kmh"])

    # [NEW] Frame counter and cached depth map
    frame_idx = 0
    depth_map = None

    print("Starting processing loop on raw video stream...")
    while True:
        # Read raw frame buffer directly from memory stream
        raw_frame = pipe.stdout.read(frame_size)
        if len(raw_frame) < frame_size:   # [CHANGED] also stops cleanly on a half-read last frame
            break

        # Convert raw byte stream into OpenCV BGR numpy array
        frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3)).copy()

        # 3. RUN DEPTH ANYTHING V2 INFERENCE ON THE FRAME (expects RGB image)
        # [CHANGED] only every N frames, with mixed precision on the GPU
        if depth_map is None or frame_idx % args.depth_every == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_HALF):
                depth_map = depth_speed_estimator.model.infer_image(frame_rgb)

        # 4. RUN YOLOv8 + BYTE TRACKER
        # [CHANGED] explicit device + half precision
        results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                              device=DEVICE, half=USE_HALF, verbose=False)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()

            for box, track_id, cls in zip(boxes, track_ids, classes):
                # Filter for vehicles (class 2: car, 3: motorcycle, 5: bus, 7: truck in COCO dataset)
                if int(cls) in [2, 3, 5, 7]:
                    # 5. COMPUTE SPEED USING DEPTH + EMA FILTER
                    speed = depth_speed_estimator.update_speed(int(track_id), box, depth_map)

                    # [NEW] log the reading
                    csv_out.writerow([frame_idx, int(track_id), int(cls), round(float(speed), 1)])

                    # 6. DRAW VISUAL OVERLAYS ON THE FRAME
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    label = f"ID: {int(track_id)} | {speed:.1f} km/h"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # [NEW] Save the annotated frame to the output video
        writer.write(frame)

        # [CHANGED] Only show a window when not headless (Colab has no screen)
        if not args.headless:
            cv2.imshow("Raw Stream + Depth Anything v2 + EMA Speed Estimation", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # [NEW] Progress every 50 frames
        if frame_idx % 50 == 0:
            print(f"frame {frame_idx}/{total_frames}", flush=True)
        frame_idx += 1

    # [CHANGED] Clean-up: close everything we opened
    pipe.terminate()
    writer.release()
    csv_file.close()
    if not args.headless:
        cv2.destroyAllWindows()
    print("Saved:", args.output)
    print("Saved:", csv_path)


if __name__ == '__main__':
    main()