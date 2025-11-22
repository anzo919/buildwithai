"""
leftright.py

Detect whether the person in a video/webcam moved to the left or to the right.
Usage:
    python leftright.py --source 0        # webcam device 0
    python leftright.py --source path.mp4

Algorithm (simple and robust):
- Use YOLOv8 pose keypoints to compute a centroid of valid keypoints each frame.
- Track per-frame x displacement (dx) of the centroid and accumulate it.
- Normalize accumulated displacement by frame width (or torso width when available).
- When the absolute normalized displacement exceeds a threshold, declare "left" or "right".
- Also overlay the current decision on the video.

This is intentionally simple so it's easy to tune for your camera/videos.
"""

import argparse
import cv2
import numpy as np
import os
import time
import asyncio
import threading
import json
import torch
import torch.serialization
try:
    import websockets
except Exception:
    websockets = None
from ultralytics import YOLO
from utils import draw_pts, draw_connection

# Fix for PyTorch 2.6+ weights_only issue
# PyTorch 2.6 changed default weights_only=True, need to allowlist required classes
try:
    import torch.nn.modules.container
    import torch.nn.modules
    # Add Sequential and other common PyTorch classes that might be in model files
    safe_classes = [
        torch.nn.modules.container.Sequential,
        torch.nn.modules.container.ModuleList,
        torch.nn.modules.container.ModuleDict,
    ]
    torch.serialization.add_safe_globals(safe_classes)
    # Also try to add ultralytics classes if available
    try:
        from ultralytics.nn.tasks import PoseModel
        torch.serialization.add_safe_globals([PoseModel])
    except Exception:
        pass
except Exception:
    pass

# Additional fallback: Monkey-patch torch.load to use weights_only=False for model files
# This is needed because ultralytics may call torch.load internally
# Only do this if we trust the model files (which we do in this case)
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    # If weights_only is not explicitly set, default to False for compatibility
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load


def compute_centroid(p):
    # p: (N,2) numpy array
    if p is None:
        return None
    # Consider a point valid when it's not NaN and not the (0,0) placeholder
    try:
        not_nan = ~np.isnan(p).any(axis=1)
        norms = np.linalg.norm(p, axis=1)
        valid = not_nan & (norms > 1.0)
    except Exception:
        return None
    if valid.sum() == 0:
        return None
    pts = p[valid]
    return pts.mean(axis=0)


def torso_width(p):
    try:
        l_sh, r_sh = p[5], p[6]
        if not (np.isnan(l_sh).any() or np.isnan(r_sh).any()):
            return np.linalg.norm(l_sh - r_sh)
    except Exception:
        pass
    try:
        l_hip, r_hip = p[11], p[12]
        if not (np.isnan(l_hip).any() or np.isnan(r_hip).any()):
            return np.linalg.norm(l_hip - r_hip)
    except Exception:
        pass
    return None


def body_center_shoulders_hips(p):
    # Prefer shoulders+hips to compute a stable body center for calibration
    pts = []
    try:
        for idx in (5, 6, 11, 12):
            pt = p[idx]
            # skip invalid or zero points
            if not np.isnan(pt).any() and np.linalg.norm(pt) > 1.0:
                pts.append(pt)
    except Exception:
        pass
    if len(pts) == 0:
        return compute_centroid(p)
    pts = np.array(pts)
    return pts.mean(axis=0)


def detect_rotation_gesture(p, threshold=15, verbose=False):
    """
    Detect if either wrist rises above its corresponding shoulder.
    
    Args:
        p: (N,2) numpy array of keypoints
        threshold: Minimum pixels wrist must be above shoulder (default: 15)
        verbose: Print debug information
    
    Returns:
        'left' if left wrist raised, 'right' if right wrist raised, None otherwise
    """
    try:
        # Keypoint indices: left_wrist=9, right_wrist=10, left_shoulder=5, right_shoulder=6
        left_wrist = p[9]
        right_wrist = p[10]
        left_shoulder = p[5]
        right_shoulder = p[6]
        
        # Check if keypoints are valid (not NaN)
        left_wrist_valid = not np.isnan(left_wrist).any() and np.linalg.norm(left_wrist) > 1.0
        right_wrist_valid = not np.isnan(right_wrist).any() and np.linalg.norm(right_wrist) > 1.0
        left_shoulder_valid = not np.isnan(left_shoulder).any() and np.linalg.norm(left_shoulder) > 1.0
        right_shoulder_valid = not np.isnan(right_shoulder).any() and np.linalg.norm(right_shoulder) > 1.0
        
        # Check left wrist above left shoulder (Y decreases upward in image coordinates)
        if left_wrist_valid and left_shoulder_valid:
            y_diff = left_shoulder[1] - left_wrist[1]  # Positive when wrist is above shoulder
            if verbose:
                print(f'Left: wrist_y={left_wrist[1]:.1f}, shoulder_y={left_shoulder[1]:.1f}, diff={y_diff:.1f}, threshold={threshold}')
            if y_diff >= threshold:
                return 'left'
        
        # Check right wrist above right shoulder
        if right_wrist_valid and right_shoulder_valid:
            y_diff = right_shoulder[1] - right_wrist[1]  # Positive when wrist is above shoulder
            if verbose:
                print(f'Right: wrist_y={right_wrist[1]:.1f}, shoulder_y={right_shoulder[1]:.1f}, diff={y_diff:.1f}, threshold={threshold}')
            if y_diff >= threshold:
                return 'right'
        
    except (IndexError, AttributeError) as e:
        if verbose:
            print(f'Rotation detection error: {e}')
        pass
    
    return None


def rotate_piece():
    """
    Placeholder function for Tetris piece rotation.
    This will be connected to the actual Tetris game controller.
    """
    # TODO: Connect to Tetris game API
    pass


def detect_left_right(source=0, verbose=True, show=True):
    """
    Run detection on a video file or webcam index.
    source: path or int (webcam index)
    Returns: last_decision ('left'|'right'|None)
    """
    model = YOLO('yolov8n-pose.pt')

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f'Could not open source: {source}')

    # initial read to get frame size
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError('Could not read from source')
    frame = cv2.resize(frame, (1280, 720))
    frame = cv2.flip(frame, 1)  # Flip horizontally so left is left and right is right
    frame_h, frame_w = frame.shape[:2]

    connection_body = [(1, 2), (2, 3), (1, 4), (4, 5), (5, 6), (1, 6)]

    # Calibration state
    is_calibrated = False
    calib_start = None
    calib_required = 2.0  # seconds
    calib_message_timer = 0

    prev_grid = None
    last_grid = None

    # Rotation detection state
    last_rotation_time = 0
    rotation_cooldown = 0.5  # seconds
    rotation_display_timer = 0
    last_rotation_type = None  # Track which rotation was detected

    # main loop (use the already read frame by seeking back)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))
        frame = cv2.flip(frame, 1)  # Flip horizontally so left is left and right is right
        frame_h, frame_w = frame.shape[:2]

        results = model.predict(frame, conf=0.5, verbose=False)
        if len(results) == 0 or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
            if show:
                cv2.imshow('LeftRight', frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
            continue

        keypoints = results[0].keypoints.xy[0]
        p = keypoints.cpu().numpy()
        if len(p) == 0:
            if show:
                cv2.imshow('LeftRight', frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
            continue

        # Draw skeleton
        frame = draw_pts(frame, p)
        frame = draw_connection(frame, p, connection_body)

        # compute a stable body center using shoulders+hips if possible
        body_center = body_center_shoulders_hips(p)

        # Draw calibration zone (centered rectangle)
        zone_w = int(frame_w * 0.25)
        zone_h = int(frame_h * 0.25)
        zone_x1 = frame_w // 2 - zone_w // 2
        zone_y1 = frame_h // 2 - zone_h // 2
        zone_x2 = zone_x1 + zone_w
        zone_y2 = zone_y1 + zone_h
        # semi-transparent rectangle for zone
        overlay = frame.copy()
        cv2.rectangle(overlay, (zone_x1, zone_y1), (zone_x2, zone_y2), (200, 200, 0), -1)
        alpha = 0.12
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        cv2.rectangle(frame, (zone_x1, zone_y1), (zone_x2, zone_y2), (0, 200, 200), 2)

        # Draw computed body center for debugging
        if body_center is not None:
            bc_x, bc_y = int(body_center[0]), int(body_center[1])
            cv2.circle(frame, (bc_x, bc_y), 8, (0, 0, 255), -1)
            cv2.putText(frame, f'center: {bc_x},{bc_y}', (bc_x + 10, bc_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Calibration logic
        now = time.time()
        if not is_calibrated:
            if body_center is not None:
                cx, cy = int(body_center[0]), int(body_center[1])
                inside = (zone_x1 <= cx <= zone_x2) and (zone_y1 <= cy <= zone_y2)
                # debug print
                if verbose:
                    print(f'Calib check: center=({cx},{cy}) inside={inside}')
                if inside:
                    if calib_start is None:
                        calib_start = now
                    elif now - calib_start >= calib_required:
                        is_calibrated = True
                        calib_message_timer = 60  # show message for short time (frames)
                else:
                    calib_start = None

            cv2.putText(frame, 'Stand in the center to start the game', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            if calib_start is not None:
                elapsed = now - calib_start
                cv2.putText(frame, f'Calibrating: {elapsed:.1f}/{calib_required}s', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if show:
                cv2.imshow('LeftRight', frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
            continue
        else:
            if calib_message_timer > 0:
                cv2.putText(frame, 'Calibrated! Game Starting...', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                calib_message_timer -= 1

        # Rotation gesture detection (only after calibration)
        if is_calibrated:
            # Visual debug: draw wrist and shoulder positions
            try:
                left_wrist = p[9]
                right_wrist = p[10]
                left_shoulder = p[5]
                right_shoulder = p[6]
                
                # Draw shoulders
                if not np.isnan(left_shoulder).any():
                    cv2.circle(frame, (int(left_shoulder[0]), int(left_shoulder[1])), 8, (255, 0, 0), -1)
                if not np.isnan(right_shoulder).any():
                    cv2.circle(frame, (int(right_shoulder[0]), int(right_shoulder[1])), 8, (255, 0, 0), -1)
                
                # Draw wrists
                if not np.isnan(left_wrist).any():
                    cv2.circle(frame, (int(left_wrist[0]), int(left_wrist[1])), 8, (0, 255, 0), -1)
                if not np.isnan(right_wrist).any():
                    cv2.circle(frame, (int(right_wrist[0]), int(right_wrist[1])), 8, (0, 255, 0), -1)
                
                # Draw lines connecting wrist to shoulder for visual reference
                if not np.isnan(left_wrist).any() and not np.isnan(left_shoulder).any():
                    y_diff = left_shoulder[1] - left_wrist[1]  # Positive when wrist above shoulder
                    line_color = (0, 255, 0) if y_diff >= 15 else (128, 128, 128)  # Green if above threshold
                    cv2.line(frame, 
                            (int(left_wrist[0]), int(left_wrist[1])), 
                            (int(left_shoulder[0]), int(left_shoulder[1])), 
                            line_color, 3)
                    # Show distance text
                    mid_x = int((left_wrist[0] + left_shoulder[0]) / 2)
                    mid_y = int((left_wrist[1] + left_shoulder[1]) / 2)
                    cv2.putText(frame, f'L: {y_diff:.0f}', (mid_x - 20, mid_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2)
                
                if not np.isnan(right_wrist).any() and not np.isnan(right_shoulder).any():
                    y_diff = right_shoulder[1] - right_wrist[1]  # Positive when wrist above shoulder
                    line_color = (0, 255, 0) if y_diff >= 15 else (128, 128, 128)  # Green if above threshold
                    cv2.line(frame, 
                            (int(right_wrist[0]), int(right_wrist[1])), 
                            (int(right_shoulder[0]), int(right_shoulder[1])), 
                            line_color, 3)
                    # Show distance text
                    mid_x = int((right_wrist[0] + right_shoulder[0]) / 2)
                    mid_y = int((right_wrist[1] + right_shoulder[1]) / 2)
                    cv2.putText(frame, f'R: {y_diff:.0f}', (mid_x - 20, mid_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2)
            except (IndexError, AttributeError):
                pass
            
            # Lower threshold for more sensitive detection (15 pixels instead of 30)
            rotation_gesture = detect_rotation_gesture(p, threshold=15, verbose=verbose)
            if rotation_gesture is not None:
                # Check cooldown
                if now - last_rotation_time >= rotation_cooldown:
                    # Trigger rotation
                    rotate_piece()
                    # Print in simple format like GRID output
                    print(f'{rotation_gesture} rotation')
                    last_rotation_type = rotation_gesture
                    last_rotation_time = now
                    rotation_display_timer = 30  # Show feedback for ~1 second at 30 FPS
                elif verbose:
                    print(f'Rotation detected but on cooldown ({now - last_rotation_time:.2f}s / {rotation_cooldown}s)')
            
            # Decrement timer every frame (not just when gesture detected)
            if rotation_display_timer > 0:
                rotation_display_timer -= 1

        # After calibration: split screen into 10 vertical grids
        column_width = frame_w / 10.0
        # draw vertical grid lines and labels
        for i in range(1, 10):
            x = int(i * column_width)
            cv2.line(frame, (x, 0), (x, frame_h), (200, 200, 200), 1)
        # draw grid labels
        for i in range(10):
            x = int((i + 0.5) * column_width)
            cv2.putText(frame, str(i), (x - 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # determine current grid
        if body_center is not None:
            center_x = body_center[0]
            grid_index = int(center_x // column_width)
            grid_index = max(0, min(9, grid_index))

            # highlight current grid with translucent rectangle
            gx1 = int(grid_index * column_width)
            gx2 = int((grid_index + 1) * column_width)
            overlay = frame.copy()
            cv2.rectangle(overlay, (gx1, 0), (gx2, frame_h), (0, 255, 0), -1)
            frame = cv2.addWeighted(overlay, 0.08, frame, 0.92, 0)

            # Overlay current grid index
            cv2.putText(frame, f'GRID: {grid_index}', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            # Print GRID output when it changes
            if last_grid != grid_index:
                print(f'GRID: {grid_index}')
                last_grid = grid_index
        else:
            cv2.putText(frame, 'GRID: ?', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

        # Display rotation feedback (draw after all other overlays so it's visible)
        if is_calibrated and rotation_display_timer > 0 and last_rotation_type is not None:
            # Create visible but smaller text
            text = f'{last_rotation_type.upper()} ROTATION!'
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 3
            
            # Calculate text size and position (centered)
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            text_x = (frame_w - text_width) // 2
            text_y = frame_h // 2  # Center vertically
            
            # Draw background rectangle (smaller padding)
            overlay = frame.copy()
            bg_color = (0, 0, 0)  # Black background
            cv2.rectangle(overlay, 
                         (text_x - 15, text_y - text_height - 15), 
                         (text_x + text_width + 15, text_y + baseline + 15), 
                         bg_color, -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
            
            # Draw bright colored text (cyan/yellow for high visibility)
            text_color = (0, 255, 255)  # Cyan
            if last_rotation_type == 'left':
                text_color = (0, 255, 255)  # Cyan for left
            else:
                text_color = (0, 255, 255)  # Cyan for right
            
            # Draw text with outline for better visibility
            # Draw outline (black) first
            for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                cv2.putText(frame, text, (text_x + dx, text_y + dy), 
                           font, font_scale, (0, 0, 0), thickness + 1)
            # Draw main text
            cv2.putText(frame, text, (text_x, text_y), 
                       font, font_scale, text_color, thickness)

        if show:
            cv2.imshow('LeftRight', frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')):
                break

    cap.release()
    if show:
        cv2.destroyAllWindows()
    return last_grid


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Detect left/right person movement using pose centroids')
    parser.add_argument('--source', '-s', default='0', help='Video path or webcam index (default 0)')
    parser.add_argument('--no-show', action='store_true', help='Do not show video window')
    parser.add_argument('--quiet', action='store_true', help='Less verbose')
    args = parser.parse_args()

    src = args.source
    # interpret numeric webcam index
    if src.isdigit():
        src = int(src)

    try:
        decision = detect_left_right(source=src, verbose=not args.quiet, show=not args.no_show)
        print('Final decision:', decision)
    except Exception as e:
        print('Error running detection:', e)
