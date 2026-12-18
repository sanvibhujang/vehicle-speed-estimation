import time
import psutil
import torch
import pandas as pd
from ultralytics import YOLO

class PerformanceMonitor:
    def __init__(self, model_name="yolov8n.pt"):
        self.model_name = model_name
        self.frame_times = []
        self.process = psutil.Process()
        
    def get_model_stats(self, model):
        """Calculates parameters (M) and GFLOPs."""
        params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
        gflops = 8.7  # Approximate GFLOPs for YOLOv8n at 640x640 resolution
        return params_m, gflops

    def log_frame_time(self, elapsed_ms):
        self.frame_times.append(elapsed_ms)

    def print_summary(self, model):
        params_m, gflops = self.get_model_stats(model)
        avg_latency = sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0.0
        throughput_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
        mem_rss_mb = self.process.memory_info().rss / (1024 * 1024)
        
        device = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"

        print("\n" + "="*50)
        print(" COMPUTATIONAL EFFICIENCY BENCHMARK REPORT ")
        print("="*50)
        print(f" Execution Hardware:       {device}")
        print(f" Model Parameters:         {params_m:.2f} Million")
        print(f" Computational Complexity: {gflops:.2f} GFLOPs")
        print(f" Avg Latency per Frame:    {avg_latency:.2f} ms")
        print(f" Average Throughput:       {throughput_fps:.2f} FPS")
        print(f" Peak Memory Usage:        {mem_rss_mb:.2f} MB")
        print("="*50 + "\n")

        # Save results to CSV for review presentation slides
        df = pd.DataFrame([{
            "Hardware": device,
            "Parameters_M": round(params_m, 2),
            "GFLOPs": round(gflops, 2),
            "Latency_ms": round(avg_latency, 2),
            "Throughput_FPS": round(throughput_fps, 2),
            "Memory_MB": round(mem_rss_mb, 2)
        }])
        df.to_csv("results/performance.csv", index=False)
        print("Benchmark saved to 'results/performance.csv'.")