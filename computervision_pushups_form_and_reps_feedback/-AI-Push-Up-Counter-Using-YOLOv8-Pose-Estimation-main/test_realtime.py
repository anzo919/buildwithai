"""
Real-time Push-Up Counter Test Harness

This script measures FPS and validates the counter logic on video.
Run one of the example videos and see performance metrics.

Usage:
    python test_realtime.py --video example/L/01.mp4
    python test_realtime.py --video example/R/02.mp4
    python test_realtime.py --video example/F/01.mp4
    python test_realtime.py --help
"""

import cv2
import os
import sys
import time
import argparse
import numpy as np
import torch

# Allowlist classes for torch deserialization (PyTorch 2.6+)
# PyTorch 2.6 changed torch.load default to weights_only=True, which requires allowlisting
# classes that are in the model checkpoint files.
# IMPORTANT: This must be done BEFORE importing YOLO to ensure safe globals are set
# before the model loading code runs.
try:
    from ultralytics.nn.tasks import PoseModel
    # Add PyTorch classes commonly found in model checkpoints
    safe_classes = [
        PoseModel,
        torch.nn.modules.container.Sequential,
        torch.nn.modules.conv.Conv2d,
        torch.nn.modules.batchnorm.BatchNorm2d,
        torch.nn.modules.activation.SiLU,
        torch.nn.modules.pooling.MaxPool2d,
        torch.nn.modules.upsampling.Upsample,
        torch.nn.modules.linear.Linear,
    ]
    # Only add safe globals if the method exists (PyTorch 2.6+)
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals(safe_classes)
except (ImportError, AttributeError):
    # If anything fails here, loading will fall back to the default behavior
    pass

# Patch ultralytics torch_safe_load function to handle PyTorch 2.6+ weights_only issue
try:
    import ultralytics.nn.tasks as ultralytics_tasks
    if hasattr(ultralytics_tasks, 'torch_safe_load'):
        original_torch_safe_load = ultralytics_tasks.torch_safe_load
        def patched_torch_safe_load(file):
            """Patched version that uses weights_only=False for PyTorch 2.6+ compatibility."""
            try:
                return torch.load(file, map_location='cpu', weights_only=False), file
            except Exception:
                # Fallback to original if patched version fails
                return original_torch_safe_load(file)
        ultralytics_tasks.torch_safe_load = patched_torch_safe_load
except (ImportError, AttributeError):
    pass

# Now import YOLO after setting up safe globals
from ultralytics import YOLO
from utils import (
    align_points_to_fixed_reference_line,
    getAngle,
    draw_pts,
    draw_connection,
    draw_pushup_bar,
    draw_counter
)


class RealtimeTestRunner:
    """Test harness for real-time push-up counter."""

    def __init__(self, video_path, model_path='yolov8n-pose.pt', conf=0.5, 
                 target_width=640, target_height=360):
        """
        Args:
            video_path: Path to video file
            model_path: Path to YOLOv8 pose model
            conf: Confidence threshold for detection
            target_width, target_height: Resolution for inference (smaller = faster)
        """
        self.video_path = video_path
        self.model_path = model_path
        self.conf = conf
        self.target_width = target_width
        self.target_height = target_height
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = YOLO(model_path)
        print(f"Model device: {self.model.device}")
        
        # Video capture
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        
        self.fps_input = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        print(f"Video: {self.frame_count} frames at {self.fps_input:.1f} FPS")
        
        # Skeleton definitions
        self.connection_body = [(1, 2), (2, 3), (1, 4), (4, 5), (5, 6), (1, 6)]
        self.connection_relative = [(2, 3), (3, 4), (4, 5), (2, 5)]
        
        # Counter state
        self.counter = 0
        self.stage = 'up'
        
        # Metrics
        self.times = []
        self.frame_idx = 0
        self.missing_keypoints = 0

    def process_side(self, frame, p, side_indices, relative_indices, 
                     anchor_idx, side_letter, pt1, pt2):
        """Process one side of the body and return updated frame + counter + stage."""
        side_points = [p[i] for i in side_indices]
        relative_points = [p[i] for i in relative_indices]

        frame = draw_pts(frame, side_points)
        frame = draw_connection(frame, side_points, self.connection_body)

        frame, angle_deg = getAngle(frame, p[anchor_idx], p[anchor_idx + 2], p[anchor_idx + 4])

        aligned_pts = align_points_to_fixed_reference_line(
            relative_points, pt1, pt2, frame, side_letter,
            fixed_start=(690, 50) if side_letter == 'F' else None,
            fixed_length=400
        )

        frame = draw_pts(frame, aligned_pts[2:])
        frame = draw_connection(frame, aligned_pts, self.connection_relative)

        frame = draw_pushup_bar(frame, angle_deg)
        frame, self.counter, self.stage = draw_counter(frame, angle_deg, self.counter, self.stage, aligned_pts)

        return frame

    def run(self, show_window=True):
        """Run the test, capturing timing and counter data."""
        print(f"\nRunning real-time test on {self.video_path}...")
        print(f"Target resolution: {self.target_width}x{self.target_height}")
        print("Press 'q' in window to stop.\n")
        
        t_start = time.time()
        
        while self.cap.isOpened():
            t_frame_start = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Resize
            frame = cv2.resize(frame, (self.target_width, self.target_height))
            
            # Inference
            t_infer_start = time.time()
            results = self.model.predict(frame, conf=self.conf, verbose=False)
            t_infer = time.time() - t_infer_start
            
            # Extract keypoints
            try:
                keypoints = results[0].keypoints.xy[0]
                p = keypoints.cpu().numpy()
            except (IndexError, AttributeError):
                self.missing_keypoints += 1
                if show_window:
                    cv2.imshow("Real-time Test", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                self.frame_idx += 1
                continue
            
            # Process both sides
            pt1_left = p[5]
            pt2_left = p[15]
            frame = self.process_side(
                frame, p,
                side_indices=[0, 5, 7, 9, 11, 13, 15],
                relative_indices=[0, 7, 5, 11, 13, 15],
                anchor_idx=5,
                side_letter='L',
                pt1=pt1_left, pt2=pt2_left
            )
            
            # Display stats overlay
            t_frame_total = time.time() - t_frame_start
            self.times.append(t_frame_total)
            
            if self.frame_idx % 10 == 0:
                avg_time = np.mean(self.times[-30:]) if len(self.times) > 0 else 0
                current_fps = 1.0 / avg_time if avg_time > 0 else 0
                text = f"FPS: {current_fps:.1f} | Inference: {t_infer*1000:.1f}ms | Reps: {self.counter}"
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show
            if show_window:
                cv2.imshow("Real-time Test", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            self.frame_idx += 1
        
        self.cap.release()
        if show_window:
            cv2.destroyAllWindows()
        
        t_total = time.time() - t_start
        self.print_summary(t_total)

    def print_summary(self, t_total):
        """Print performance and counter summary."""
        if len(self.times) == 0:
            print("No frames processed.")
            return
        
        avg_time_per_frame = np.mean(self.times)
        avg_fps = 1.0 / avg_time_per_frame if avg_time_per_frame > 0 else 0
        min_fps = 1.0 / np.max(self.times) if len(self.times) > 0 else 0
        max_fps = 1.0 / np.min(self.times) if len(self.times) > 0 else 0
        
        print("\n" + "="*60)
        print("REAL-TIME TEST SUMMARY")
        print("="*60)
        print(f"Total frames processed:     {self.frame_idx}")
        print(f"Frames with missing keypts: {self.missing_keypoints}")
        print(f"Total elapsed time:         {t_total:.2f}s")
        print(f"\nPerformance:")
        print(f"  Average FPS:              {avg_fps:.2f}")
        print(f"  Min FPS (slowest frame):  {min_fps:.2f}")
        print(f"  Max FPS (fastest frame):  {max_fps:.2f}")
        print(f"  Avg time/frame:           {avg_time_per_frame*1000:.2f}ms")
        print(f"\nCounter Results:")
        print(f"  Final rep count:          {self.counter}")
        print(f"  Current stage:            {self.stage}")
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Test real-time push-up counter on a video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_realtime.py --video example/L/01.mp4
  python test_realtime.py --video example/R/02.mp4 --width 480 --height 270
  python test_realtime.py --video example/F/01.mp4 --conf 0.6
        """
    )
    parser.add_argument('--video', required=True, help='Path to video file')
    parser.add_argument('--model', default='yolov8n-pose.pt', help='Path to YOLOv8 model')
    parser.add_argument('--conf', type=float, default=0.5, help='Detection confidence threshold')
    parser.add_argument('--width', type=int, default=640, help='Target frame width')
    parser.add_argument('--height', type=int, default=360, help='Target frame height')
    parser.add_argument('--no-display', action='store_true', help='Run without displaying window')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video not found: {args.video}")
        sys.exit(1)
    
    try:
        tester = RealtimeTestRunner(
            args.video,
            model_path=args.model,
            conf=args.conf,
            target_width=args.width,
            target_height=args.height
        )
        tester.run(show_window=not args.no_display)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
