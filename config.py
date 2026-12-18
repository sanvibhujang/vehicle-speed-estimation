# CONFIGURATION FOR DEPTH ANYTHING V2 + EMA PIPELINE

# Model configuration ('vits' = ViT-Small, lightweight)
ENCODER = 'vits' 
CHECKPOINT_PATH = 'checkpoints/depth_anything_v2_vits.pth'

# EMA (Exponential Moving Average) Speed Smoothing Factor
EMA_ALPHA = 0.20  # Blends 20% new reading with 80% past history

# Speed Violation Threshold
SPEED_LIMIT_KMH = 60.0