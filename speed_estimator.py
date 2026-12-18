import torch
import cv2
import numpy as np
import sys
import os

# Add Depth Anything v2 to path if cloned locally, or ensure package is installed
# Make sure depth_anything_v2 package is accessible
try:
    from depth_anything_v2.dpt import DepthAnythingV2
except ImportError:
    print("Please install depth_anything_v2 package: pip install git+https://github.com/DepthAnything/Depth-Anything-V2.git")
    sys.exit(1)

class DepthSpeedEstimator:
    def __init__(self, encoder='vits', checkpoint_path='checkpoints/depth_anything_v2_vits.pth', alpha=0.20, fps=30.0):
        self.fps = fps
        self.alpha = alpha  # EMA smoothing factor
        self.previous_depths = {}  # Store past tracking depths for speed calculation
        self.smoothed_speeds = {}  # Store past EMA speed values per track ID
        
        # Select device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Initializing Depth Anything v2 on device: {self.device}")

        # Model configurations for Depth Anything v2
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
        }

        self.model = DepthAnythingV2(**model_configs[encoder])
        
        if os.path.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        else:
            print(f"Warning: Checkpoint not found at {checkpoint_path}. Make sure to download weights!")
            
        self.model = self.model.to(self.device).eval()

    def update_speed(self, track_id, box, depth_map):
        """
        Computes vehicle speed using Depth Anything v2 metric depth + EMA filter.
        """
        x1, y1, x2, y2 = map(int, box)
        
        # Use the bottom-center point of the bounding box (where tires touch the road)
        cx = int((x1 + x2) / 2)
        cy = int(y2)
        
        # Ensure coordinates are within depth map boundaries
        h, w = depth_map.shape
        cx = np.clip(cx, 0, w - 1)
        cy = np.clip(cy, 0, h - 1)

        # Get estimated depth (in meters or relative units depending on checkpoint)
        current_depth = float(depth_map[cy, cx])
        
        # Avoid division by zero or invalid depth
        if current_depth <= 0:
            return 0.0

        # Calculate instantaneous speed if we have historical depth for this track ID
        if track_id in self.previous_depths:
            prev_depth, prev_time = self.previous_depths[track_id]
            
            # Distance change magnitude (meters) over time step dt
            distance_change = abs(current_depth - prev_depth)
            dt = 1.0 / self.fps
            
            # Raw speed calculation (m/s converted to km/h)
            raw_speed_ms = distance_change / dt
            raw_speed_kmh = raw_speed_ms * 3.6
            
            # Apply EMA Filter: V_smooth = alpha * V_new + (1 - alpha) * V_old
            if track_id in self.smoothed_speeds:
                prev_speed = self.smoothed_speeds[track_id]
                smoothed_speed = self.alpha * raw_speed_kmh + (1 - self.alpha) * prev_speed
            else:
                smoothed_speed = raw_speed_kmh
                
            self.smoothed_speeds[track_id] = smoothed_speed
        else:
            smoothed_speed = 0.0

        # Update history
        self.previous_depths[track_id] = (current_depth, 1.0 / self.fps)
        return smoothed_speed