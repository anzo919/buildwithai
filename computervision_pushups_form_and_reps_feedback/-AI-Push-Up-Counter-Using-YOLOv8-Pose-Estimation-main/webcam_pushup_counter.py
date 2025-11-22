"""
Live Webcam Push-Up Counter with Manual Position Selection

Opens your PC's camera and counts push-ups in real-time.
Choose your position at startup: FRONT, LEFT, RIGHT, or AUTO-DETECT.

Usage:
    python webcam_pushup_counter.py
    python webcam_pushup_counter.py --camera 0
    python webcam_pushup_counter.py --width 640 --height 480
"""

import cv2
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
    draw_counter,
    analyze_full_form,
    draw_form_feedback,
    draw_color_coded_skeleton,
    AudioFeedback
)


class WebcamPushupCounter:
    """Real-time push-up counter using webcam with manual/auto position selection."""

    def __init__(self, camera_id=0, model_path='yolov8n-pose.pt', conf=0.5,
                 target_width=1280, target_height=720, audio_feedback=False, 
                 skip_position_menu=False):
        """
        Args:
            camera_id: Camera device ID (0 is default)
            model_path: Path to YOLOv8 pose model
            conf: Confidence threshold for detection
            target_width, target_height: Resolution for display and inference
            audio_feedback: Enable audio feedback (requires pyttsx3)
            skip_position_menu: If True, skip the position selection menu (for GUI use)
        """
        self.camera_id = camera_id
        self.model_path = model_path
        self.conf = conf
        self.target_width = target_width
        self.target_height = target_height
        self.audio_feedback = AudioFeedback(enabled=audio_feedback)

        # Load model
        print(f"Loading model from {model_path}...")
        self.model = YOLO(model_path)
        print(f"Model device: {self.model.device}\n")

        # Open webcam
        print(f"Opening camera {camera_id}...")
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_id}")

        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # Skeleton definitions
        self.connection_body = [(1, 2), (2, 3), (1, 4), (4, 5), (5, 6), (1, 6)]
        self.connection_relative = [(2, 3), (3, 4), (4, 5), (2, 5)]

        # Counter state (separate tracking for each position)
        self.counter_left = 0
        self.stage_left = 'up'
        self.counter_right = 0
        self.stage_right = 'up'
        self.counter_front = 0
        self.stage_front = 'up'
        
        # Position tracking
        self.detected_position = None  # Will be set by user
        self.manual_position_set = False  # Whether user has manually set position
        self.position_confidence = 0.0
        self.position_history = []
        self.skip_position_menu = skip_position_menu  # Skip menu for GUI
        
        # Form analysis tracking
        self.current_form_analysis = None

        # Performance tracking
        self.frame_times = []
        self.frame_count = 0
        self.start_time = time.time()

    def show_position_selection_menu(self):
        """Display position selection menu and wait for user input."""
        print("\n" + "="*60)
        print("SELECT YOUR POSITION")
        print("="*60)
        print("[F] FRONT view - Facing camera straight on")
        print("[L] LEFT profile - Left side closer to camera")
        print("[R] RIGHT profile - Right side closer to camera")
        print("[A] AUTO-DETECT - System detects your position automatically")
        print("="*60)
        print("\nWaiting for position selection...")
        
        # Create a simple frame with instructions
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 25
        cv2.putText(frame, "SELECT YOUR POSITION", (80, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        cv2.putText(frame, "[F] FRONT", (150, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "[L] LEFT", (150, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "[R] RIGHT", (150, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "[A] AUTO-DETECT", (150, 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        while True:
            cv2.imshow("Push-Up Counter - Position Selection", frame)
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('f') or key == ord('F'):
                self.detected_position = 'FRONT'
                self.manual_position_set = True
                print("\n✓ Position set to: FRONT")
                break
            elif key == ord('l') or key == ord('L'):
                self.detected_position = 'LEFT'
                self.manual_position_set = True
                print("\n✓ Position set to: LEFT")
                break
            elif key == ord('r') or key == ord('R'):
                self.detected_position = 'RIGHT'
                self.manual_position_set = True
                print("\n✓ Position set to: RIGHT")
                break
            elif key == ord('a') or key == ord('A'):
                self.detected_position = None
                self.manual_position_set = False
                print("\n✓ Position mode: AUTO-DETECT")
                break
        
        cv2.destroyWindow("Push-Up Counter - Position Selection")
        time.sleep(0.5)

    def detect_position(self, p):
        """Auto-detect body position based on shoulder positions."""
        left_shoulder = p[5]
        right_shoulder = p[6]
        left_hip = p[11]
        right_hip = p[12]

        shoulder_width = abs(right_shoulder[0] - left_shoulder[0])
        shoulder_y_diff = abs(right_shoulder[1] - left_shoulder[1])
        
        left_pos = (left_shoulder[0] + left_hip[0]) / 2
        right_pos = (right_shoulder[0] + right_hip[0]) / 2
        asymmetry = abs(right_pos - left_pos) / (shoulder_width + 1e-6)

        if shoulder_y_diff > shoulder_width * 0.3:
            return 'FRONT', 0.5
        
        if asymmetry > 0.25:
            if right_pos > left_pos:
                confidence = min(0.9, 0.5 + asymmetry * 0.5)
                return 'LEFT', confidence
            else:
                confidence = min(0.9, 0.5 + asymmetry * 0.5)
                return 'RIGHT', confidence
        else:
            confidence = min(0.95, 0.7 + (0.25 - asymmetry) * 2)
            return 'FRONT', confidence

    def update_position_estimate(self, position, confidence):
        """Smooth position detection using a rolling window."""
        self.position_history.append((position, confidence))
        if len(self.position_history) > 10:
            self.position_history.pop(0)
        
        positions = [p[0] for p in self.position_history]
        position_counts = {}
        for pos in positions:
            position_counts[pos] = position_counts.get(pos, 0) + 1
        
        best_pos = max(position_counts, key=position_counts.get)
        avg_confidence = np.mean([c for p, c in self.position_history if p == best_pos])
        
        self.detected_position = best_pos
        self.position_confidence = avg_confidence

    def process_body(self, frame, p):
        """Process the detected body based on selected/detected position."""
        # If manual position NOT set, auto-detect
        if not self.manual_position_set:
            position, confidence = self.detect_position(p)
            self.update_position_estimate(position, confidence)

        # Process based on current position
        if self.detected_position == 'FRONT':
            frame = self.process_front_position(frame, p)
        elif self.detected_position == 'LEFT':
            frame = self.process_left_position(frame, p)
        elif self.detected_position == 'RIGHT':
            frame = self.process_right_position(frame, p)

        return frame

    def process_front_position(self, frame, p):
        """Process FRONT view (both arms)."""
        # Left side
        pt1_left = p[5]
        pt2_left = p[15]
        frame = self.process_side(
            frame, p,
            side_indices=[0, 5, 7, 9, 11, 13, 15],
            relative_indices=[0, 7, 5, 11, 13, 15],
            anchor_idx=5,
            counter_ref='front_left',
            side_letter='F',
            pt1=pt1_left, pt2=pt2_left
        )

        # Right side
        pt1_right = p[6]
        pt2_right = p[16]
        frame = self.process_side(
            frame, p,
            side_indices=[0, 6, 8, 10, 12, 14, 16],
            relative_indices=[0, 8, 6, 12, 14, 16],
            anchor_idx=6,
            counter_ref='front_right',
            side_letter='F',
            pt1=pt1_right, pt2=pt2_right
        )

        # Use front counter (average of left and right for stability)
        self.counter_front = max(self.counter_front, max(self.counter_left, self.counter_right))
        
        return frame

    def process_left_position(self, frame, p):
        """Process LEFT profile view."""
        pt1 = p[5]
        pt2 = p[15]
        frame = self.process_side(
            frame, p,
            side_indices=[0, 5, 7, 9, 11, 13, 15],
            relative_indices=[0, 7, 5, 11, 13, 15],
            anchor_idx=5,
            counter_ref='left',
            side_letter='L',
            pt1=pt1, pt2=pt2
        )
        return frame

    def process_right_position(self, frame, p):
        """Process RIGHT profile view."""
        pt1 = p[6]
        pt2 = p[16]
        frame = self.process_side(
            frame, p,
            side_indices=[0, 6, 8, 10, 12, 14, 16],
            relative_indices=[0, 8, 6, 12, 14, 16],
            anchor_idx=6,
            counter_ref='right',
            side_letter='R',
            pt1=pt1, pt2=pt2
        )
        return frame

    def process_side(self, frame, p, side_indices, relative_indices,
                     anchor_idx, counter_ref, side_letter, pt1, pt2):
        """Process one side of the body with form analysis."""
        # Validate keypoints before processing
        max_idx = max(anchor_idx + 4, max(side_indices) if side_indices else 0, max(relative_indices) if relative_indices else 0)
        if len(p) <= max_idx:
            # Not enough keypoints detected, skip processing
            return frame
        
        # Check if required keypoints are valid (not NaN or inf)
        required_indices = [anchor_idx, anchor_idx + 2, anchor_idx + 4]
        for idx in required_indices:
            if idx >= len(p):
                return frame
            # Check for NaN or inf values
            if np.any(np.isnan(p[idx])) or np.any(np.isinf(p[idx])):
                return frame
        
        side_points = [p[i] for i in side_indices]
        relative_points = [p[i] for i in relative_indices]

        frame, angle_deg = getAngle(frame, p[anchor_idx], p[anchor_idx + 2], p[anchor_idx + 4])

        try:
            aligned_pts = align_points_to_fixed_reference_line(
                relative_points, pt1, pt2, frame, side_letter,
                fixed_start=(690, 50) if side_letter == 'F' else None,
                fixed_length=400
            )

            # Determine current stage for form analysis
            current_stage = 'up'
            if counter_ref == 'left':
                current_stage = self.stage_left
            elif counter_ref == 'right':
                current_stage = self.stage_right
            elif counter_ref == 'front_left':
                current_stage = self.stage_left
            elif counter_ref == 'front_right':
                current_stage = self.stage_right

            # Analyze form
            position_name = self.detected_position if self.detected_position else 'LEFT'
            form_analysis = analyze_full_form(p, angle_deg, current_stage, position_name)

            # Draw color-coded skeleton based on form
            frame = draw_color_coded_skeleton(frame, side_points, self.connection_body, 
                                             form_analysis, position_name)
            frame = draw_color_coded_skeleton(frame, aligned_pts, self.connection_relative,
                                             form_analysis, position_name)

            frame = draw_pushup_bar(frame, angle_deg)
            
            # Update appropriate counter based on which side we're processing
            if counter_ref == 'left':
                frame, self.counter_left, self.stage_left = draw_counter(
                    frame, angle_deg, self.counter_left, self.stage_left, aligned_pts
                )
            elif counter_ref == 'right':
                frame, self.counter_right, self.stage_right = draw_counter(
                    frame, angle_deg, self.counter_right, self.stage_right, aligned_pts
                )
            elif counter_ref == 'front_left':
                frame, self.counter_left, self.stage_left = draw_counter(
                    frame, angle_deg, self.counter_left, self.stage_left, aligned_pts
                )
            elif counter_ref == 'front_right':
                frame, self.counter_right, self.stage_right = draw_counter(
                    frame, angle_deg, self.counter_right, self.stage_right, aligned_pts
                )
            
            # Store form analysis for display
            # For front view, we'll use the last processed side's analysis
            # For profile views, use the single side's analysis
            self.current_form_analysis = form_analysis
            
            # Provide audio feedback
            self.audio_feedback.provide_feedback(form_analysis)
            
        except Exception as e:
            pass

        return frame

    def run(self):
        """Run the webcam counter loop."""
        # Show position selection menu first (unless skipped for GUI)
        if not self.skip_position_menu:
            self.show_position_selection_menu()
        
        print(f"\nStarting push-up counter...")
        print(f"Position mode: {'MANUAL (' + self.detected_position + ')' if self.manual_position_set else 'AUTO-DETECT'}")
        print("="*60 + "\n")

        while True:
            t_frame_start = time.time()
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            frame = cv2.resize(frame, (self.target_width, self.target_height))

            t_infer_start = time.time()
            results = self.model.predict(frame, conf=self.conf, verbose=False)
            t_infer = time.time() - t_infer_start

            try:
                keypoints = results[0].keypoints.xy[0]
                p = keypoints.cpu().numpy()
                frame = self.process_body(frame, p)
            except (IndexError, AttributeError, RuntimeError):
                cv2.putText(frame, "No pose detected", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            t_frame_total = time.time() - t_frame_start
            self.frame_times.append(t_frame_total)

            # Display position indicator
            if self.manual_position_set:
                pos_text = f"Position: {self.detected_position} (MANUAL)"
                pos_color = (0, 200, 255)
            else:
                pos_text = f"Position: {self.detected_position} ({self.position_confidence:.0%})"
                pos_color = (0, 255, 0) if self.position_confidence > 0.7 else (0, 165, 255)
            
            cv2.putText(frame, pos_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, pos_color, 2)

            # Display current counter based on position
            if self.detected_position == 'FRONT':
                current_counter = self.counter_front
            elif self.detected_position == 'LEFT':
                current_counter = self.counter_left
            else:  # RIGHT
                current_counter = self.counter_right

            counter_text = f"Reps: {current_counter}"
            cv2.putText(frame, counter_text, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

            # Display form feedback
            if self.current_form_analysis:
                # Position feedback on right side, make it smaller and less intrusive
                feedback_x = self.target_width - 280
                feedback_y = 100
                frame = draw_form_feedback(frame, self.current_form_analysis, 
                                         position=(feedback_x, feedback_y), max_width=270)

            # Display FPS every 10 frames
            if self.frame_count % 10 == 0:
                if len(self.frame_times) > 0:
                    avg_time = np.mean(self.frame_times[-30:])
                    current_fps = 1.0 / avg_time if avg_time > 0 else 0
                    fps_text = f"FPS: {current_fps:.1f}"
                    cv2.putText(frame, fps_text, (self.target_width - 200, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Display instructions
            instructions = "[Q] Quit  [S] Reset  [P] Change Position"
            if self.audio_feedback.enabled:
                instructions += "  [A] Toggle Audio"
            cv2.putText(frame, instructions, 
                        (10, self.target_height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Push-Up Counter - Webcam", frame)

            self.frame_count += 1

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("\nQuitting...")
                break
            elif key == ord('s') or key == ord('S'):
                self.counter_left = 0
                self.counter_right = 0
                self.counter_front = 0
                self.stage_left = 'up'
                self.stage_right = 'up'
                self.stage_front = 'up'
                print("All counters reset to 0")
            elif key == ord('p') or key == ord('P'):
                self.manual_position_set = False
                self.position_history = []
                print("\nPosition mode switched to AUTO-DETECT")
            elif key == ord('a') or key == ord('A'):
                self.audio_feedback.enabled = not self.audio_feedback.enabled
                status = "enabled" if self.audio_feedback.enabled else "disabled"
                print(f"\nAudio feedback {status}")

        self.cap.release()
        cv2.destroyAllWindows()
        self.print_summary()

    def print_summary(self):
        """Print performance summary."""
        elapsed = time.time() - self.start_time

        if len(self.frame_times) == 0:
            print("No frames processed.")
            return

        avg_time = np.mean(self.frame_times)
        avg_fps = 1.0 / avg_time if avg_time > 0 else 0

        print("\n" + "="*60)
        print("PUSH-UP COUNTER SESSION SUMMARY")
        print("="*60)
        print(f"Duration:               {elapsed:.1f}s")
        print(f"Frames processed:       {self.frame_count}")
        print(f"Average FPS:            {avg_fps:.1f}")
        print(f"\nReps by position:")
        print(f"  FRONT view:           {self.counter_front}")
        print(f"  LEFT profile:         {self.counter_left}")
        print(f"  RIGHT profile:        {self.counter_right}")
        print(f"\nFinal position:         {self.detected_position}")
        print(f"Position mode:          {'MANUAL' if self.manual_position_set else 'AUTO-DETECT'}")
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Count push-ups using your webcam with position selection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python webcam_pushup_counter.py
  python webcam_pushup_counter.py --camera 1
  python webcam_pushup_counter.py --width 1280 --height 720
        """
    )
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID')
    parser.add_argument('--model', default='yolov8n-pose.pt', help='Path to YOLOv8 model')
    parser.add_argument('--conf', type=float, default=0.5, help='Detection confidence threshold')
    parser.add_argument('--width', type=int, default=1280, help='Frame width')
    parser.add_argument('--height', type=int, default=720, help='Frame height')
    parser.add_argument('--audio', action='store_true', help='Enable audio feedback (requires pyttsx3)')

    args = parser.parse_args()

    try:
        counter = WebcamPushupCounter(
            camera_id=args.camera,
            model_path=args.model,
            conf=args.conf,
            target_width=args.width,
            target_height=args.height,
            audio_feedback=args.audio
        )
        counter.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
