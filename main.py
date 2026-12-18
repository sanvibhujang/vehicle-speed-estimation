import cv2
import subprocess
import numpy as np
from ultralytics import YOLO
from speed_estimator import DepthSpeedEstimator
import config

def main():
    video_path = "input/sample.mp4"  # Path to your input video
    width, height = 1920,1080        # Match your input video resolution
    fps = 25.0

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

    print("Starting processing loop on raw video stream...")
    while True:
        # Read raw frame buffer directly from memory stream
        raw_frame = pipe.stdout.read(frame_size)
        if not raw_frame:
            break
        
        # Convert raw byte stream into OpenCV BGR numpy array
        frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3)).copy()

        # 3. RUN DEPTH ANYTHING V2 INFERENCE ON THE FRAME (expects RGB image)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        depth_map = depth_speed_estimator.model.infer_image(frame_rgb)

        # 4. RUN YOLOv8 + BYTE TRACKER
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()

            for box, track_id, cls in zip(boxes, track_ids, classes):
                # Filter for vehicles (class 2: car, 3: motorcycle, 5: bus, 7: truck in COCO dataset)
                if int(cls) in [2, 3, 5, 7]:
                    # 5. COMPUTE SPEED USING DEPTH + EMA FILTER
                    speed = depth_speed_estimator.update_speed(int(track_id), box, depth_map)

                    # 6. DRAW VISUAL OVERLAYS ON THE FRAME
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    label = f"ID: {int(track_id)} | {speed:.1f} km/h"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Display live processed frame
        cv2.imshow("Raw Stream + Depth Anything v2 + EMA Speed Estimation", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    pipe.terminate()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()