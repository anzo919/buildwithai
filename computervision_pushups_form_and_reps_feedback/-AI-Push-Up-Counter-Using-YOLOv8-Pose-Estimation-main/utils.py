import cv2
import numpy as np
import math
from typing import Tuple, List, Dict, Optional
import threading
import time

# Optional audio feedback
try:
    import pyttsx3
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


# ---------------- Push-up Progress Bar ----------------
def draw_pushup_bar(frame, angle, min_angle=70, max_angle=180):
    # --- Calculation: Clamp angle between min and max ---
    angle = max(min(angle, max_angle), min_angle)

    # --- Setup: Bar position and size ---
    bar_x, bar_width = 30, 30
    bar_height = 200
    bar_y = (frame.shape[0] - bar_height) // 2

    # --- Setup: Define colors for bar and outline ---
    empty = (230, 230, 230)
    red, green, outline = (0, 0, 255), (0, 255, 0), (50, 50, 50)

    # --- Drawing: Empty background bar ---
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), empty, -1)

    # --- Drawing: Labels for UP and DOWN ---
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "UP", (bar_x, bar_y - 10), font, 0.6, red, 2)
    cv2.putText(frame, "DOWN", (bar_x - 10, bar_y + bar_height + 25), font, 0.6, green, 2)

    # --- Calculation: Midpoint angle and half bar height ---
    mid_angle = (min_angle + max_angle) // 2
    half_h = bar_height // 2

    # --- Decision + Calculation: Fill bar based on angle ---
    if angle < mid_angle:  # DOWN phase
        # --- Calculation: Ratio + fill height for DOWN (green) ---
        ratio = (mid_angle - angle) / (mid_angle - min_angle)
        fill = int(half_h * ratio)
        # --- Drawing: Fill green bottom half ---
        cv2.rectangle(frame, (bar_x, bar_y + half_h),
                      (bar_x + bar_width, bar_y + half_h + fill), green, -1)
    else:  # UP phase
        # --- Calculation: Ratio + fill height for UP (red) ---
        ratio = (angle - mid_angle) / (max_angle - mid_angle)
        fill = int(half_h * ratio)
        # --- Drawing: Fill red top half ---
        cv2.rectangle(frame, (bar_x, bar_y + half_h - fill),
                      (bar_x + bar_width, bar_y + half_h), red, -1)

    # --- Drawing: Outline around the bar ---
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), outline, 2)

    # --- Return: Modified frame with progress bar ---
    return frame



# ---------------- Rotate Point Around Center ----------------
def rotate_point(pt, center, angle_deg):
    angle_rad = math.radians(angle_deg)
    x, y = pt
    cx, cy = center
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    # Translate to origin
    x_shifted, y_shifted = x - cx, y - cy

    # Rotate point
    x_rot = x_shifted * cos_a - y_shifted * sin_a
    y_rot = x_shifted * sin_a + y_shifted * cos_a

    # Translate back
    return (x_rot + cx, y_rot + cy)

# ---------------- Align Keypoints to Reference ----------------
def align_points_to_fixed_reference_line(
    points, pt1, pt2, frame,
    mode,
    fixed_start, fixed_y=50,
    fixed_length=600, padding=15
):
    print(mode)
    print(fixed_start)
    h, w, _ = frame.shape

    # --- Step 1: Original line calculation ---
    # Calculate difference vector (dx, dy) between pt1 and pt2
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]

    # Find original line length using Euclidean distance formula
    orig_len = math.hypot(dx, dy)

    # Find center (midpoint) coordinates of the line pt1→pt2
    center = ((pt1[0] + pt2[0]) / 2, (pt1[1] + pt2[1]) / 2)

    # --- Step 2: Rotate points ---
    # Calculate rotation angle to align line horizontally (with extra rotate_angle)
    angle = -math.degrees(math.atan2(dy, dx))

    # Rotate all points around the line center
    rot = [rotate_point(p, center, angle) for p in points]

    # Rotate pt1 and pt2 themselves for alignment reference
    rot_pt1, rot_pt2 = rotate_point(pt1, center, angle), rotate_point(pt2, center, angle)

    # Recalculate new center after rotation
    rot_center = ((rot_pt1[0] + rot_pt2[0]) / 2, (rot_pt1[1] + rot_pt2[1]) / 2)

    # --- Step 3: Scaling ---
    # Calculate scaling factor to resize line to fixed_length
    scale = fixed_length / orig_len

    # Scale all rotated points outward/inward relative to rotated center
    scaled = [(rot_center[0] + (x - rot_center[0]) * scale,
               rot_center[1] + (y - rot_center[1]) * scale) for x, y in rot]

    # --- Step 4: Shifting ---
    if mode == 'F':  
        # Align pt1 exactly to fixed_start
        scaled_pt1 = (rot_center[0] + (rot_pt1[0] - rot_center[0]) * scale,
                      rot_center[1] + (rot_pt1[1] - rot_center[1]) * scale)

        # Calculate shift values so that scaled pt1 moves to fixed_start
        shift_x, shift_y = fixed_start[0] - scaled_pt1[0], fixed_start[1] - scaled_pt1[1]
    else:  
        # Center-align: move rotated center to middle of frame horizontally,
        # and align vertically with fixed_y
        shift_x, shift_y = (w/2 - rot_center[0]), (fixed_y - rot_center[1])

    # Apply shift to all scaled points
    shifted = [(x + shift_x, y + shift_y) for x, y in scaled]

    # --- Step 5: Clamping ---
    # Ensure all points stay within frame boundaries (respecting padding margin)
    return [(max(padding, min(w - padding, x)),
             max(padding, min(h - padding, y))) for x, y in shifted]



# ---------------- Compute Angle Between Three Points ----------------  
def getAngle(img, pt1, pt2, pt3, color=(255, 255, 0), thickness=2, font_scale=0.6):
    # Convert to numpy
    pt1, pt2, pt3 = np.array(pt1), np.array(pt2), np.array(pt3)

    # Check for invalid keypoints (NaN or inf values)
    if np.any(np.isnan(pt1)) or np.any(np.isnan(pt2)) or np.any(np.isnan(pt3)):
        # Return default angle if keypoints are invalid
        angle_deg = 180
        return img, angle_deg
    
    if np.any(np.isinf(pt1)) or np.any(np.isinf(pt2)) or np.any(np.isinf(pt3)):
        angle_deg = 180
        return img, angle_deg

    # Vectors
    v1, v2 = pt1 - pt2, pt3 - pt2

    # Check for zero-length vectors to avoid division by zero
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    # If either vector has zero or very small norm, return default angle
    if norm_v1 < 1e-6 or norm_v2 < 1e-6:
        angle_deg = 180
        return img, angle_deg

    # Normalize and compute angle
    unit_v1, unit_v2 = v1 / norm_v1, v2 / norm_v2
    dot_product = np.clip(np.dot(unit_v1, unit_v2), -1.0, 1.0)
    
    # Compute angle and handle any remaining NaN cases
    angle_rad = np.arccos(dot_product)
    if np.isnan(angle_rad) or np.isinf(angle_rad):
        angle_deg = 180
    else:
        angle_deg = int(round(np.degrees(angle_rad)))

    # Draw angle text
    cv2.putText(img, f'{angle_deg} degree',
                (int(pt2[0]) + 13, int(pt2[1])),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return img, angle_deg


# ---------------- Draw Line Between Two Points ----------------
def draw_line(img, pt1, pt2, color=(255,255,255)):    
    cv2.line(img, (int(pt1[0]),int(pt1[1])), (int(pt2[0]),int(pt2[1])), color, 4)
    return img


# ---------------- Draw Keypoints ----------------
def draw_pts(img, points, color=(0,255,0), border_color=(255,0,255)):
    """Draw keypoints with customizable colors."""
    for pt in points:
        cv2.circle(img, (int(pt[0]), int(pt[1])), 7, color, -1)   # filled
        cv2.circle(img, (int(pt[0]), int(pt[1])), 10, border_color, 2) # border
    return img


# ---------------- Draw Skeleton Connections ----------------
def draw_connection(img, points, connection, colors=None):
    """
    Draw skeleton connections with optional color coding.
    colors: list of colors for each connection, or None for default
    """
    if colors is None:
        # Default: last connection red, others white
        for k, (i,j) in enumerate(connection):
            color = (0,0,255) if k == len(connection) - 1 else (255,255,255)
            img = draw_line(img, points[i], points[j], color)
    else:
        # Use provided colors
        for k, (i,j) in enumerate(connection):
            color = colors[k] if k < len(colors) else (255,255,255)
            img = draw_line(img, points[i], points[j], color)
    return img


# ---------------- Counter Logic (Push-ups) ----------------
def draw_counter(img, angle, counter, stage, align_pts):
    font, color = cv2.FONT_HERSHEY_COMPLEX, (255, 255, 255)

    # ---------------- Counter display settings ----------------
    if counter < 10:
        scale = 2       # font size
        thick = 4       # line thickness
        pos = (20, 65)  # text position (x, y)

    elif counter < 100:
        scale = 2
        thick = 4
        pos = (2, 65)

    else:  # 100 or more
        scale = 1.2
        thick = 3
        pos = (4, 60)

    # ---------------- Push-up detection logic ----------------
    nose_y = align_pts[0][1]   # Y-position of nose
    elbow_y = align_pts[1][1]  # Y-position of elbow

    # Detect going DOWN
    if angle < 95 and elbow_y < nose_y and stage == 'up':
        stage = 'down'

    # Detect going UP and count rep
    elif angle > 130 and stage == 'down':
        counter += 1
        stage = 'up'
    

    # ---------------- Pink quarter circle (top-left corner) ----------------
    center = (0, 0)            # corner of image
    radius = 100               # size of quarter circle
    pink = (255, 0, 255)       # BGR color for pink
    start_angle = 0            # from 0 to 90 degrees
    end_angle = 90
    thickness = -1             # filled

    # Draw the quarter circle
    cv2.ellipse(img, center, (radius, radius), 0, start_angle, end_angle, pink, thickness)

    # ---------------- Draw counter value ----------------
    cv2.putText(img, str(counter), pos, font, scale, color, thick, cv2.LINE_AA)

    return img, counter, stage


# ---------------- Form Analysis Functions ----------------

def analyze_back_straight(p, position='LEFT'):
    """
    Analyze if back is straight by checking shoulder-hip alignment.
    Returns: (is_correct, feedback_message, severity_score)
    """
    if position == 'FRONT':
        # For front view, check if shoulders and hips are level
        left_shoulder = p[5]
        right_shoulder = p[6]
        left_hip = p[11]
        right_hip = p[12]
        
        # Check shoulder level
        shoulder_y_diff = abs(left_shoulder[1] - right_shoulder[1])
        shoulder_avg_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_avg_y = (left_hip[1] + right_hip[1]) / 2
        
        # Calculate spine angle (shoulder to hip)
        spine_angle = math.degrees(math.atan2(
            hip_avg_y - shoulder_avg_y,
            abs(left_shoulder[0] - right_shoulder[0])
        ))
        
        # Check if spine is too tilted (should be close to vertical)
        spine_tilt = abs(90 - abs(spine_angle))
        
        if spine_tilt > 15 or shoulder_y_diff > 30:
            return False, "Keep your back straight and shoulders level", min(1.0, spine_tilt / 30)
        return True, "Good back alignment", 0.0
    
    else:  # LEFT or RIGHT profile
        # For profile view, check if shoulder-hip line is straight
        shoulder = p[5] if position == 'LEFT' else p[6]
        hip = p[11] if position == 'LEFT' else p[12]
        
        # Calculate angle of shoulder-hip line relative to vertical
        dx = abs(hip[0] - shoulder[0])
        dy = abs(hip[1] - shoulder[1])
        
        if dy < 1e-6:
            return False, "Invalid pose detected", 1.0
        
        angle_from_vertical = math.degrees(math.atan2(dx, dy))
        
        # For proper form, back should be relatively straight (angle < 20 degrees)
        if angle_from_vertical > 20:
            return False, "Keep your back straight", min(1.0, (angle_from_vertical - 20) / 30)
        return True, "Good back alignment", 0.0


def analyze_hips_level(p, position='LEFT'):
    """
    Analyze if hips are level (not sagging or raised too high).
    Returns: (is_correct, feedback_message, severity_score)
    """
    left_hip = p[11]
    right_hip = p[12]
    left_shoulder = p[5]
    right_shoulder = p[6]
    
    if position == 'FRONT':
        # Check if hips are level horizontally
        hip_y_diff = abs(left_hip[1] - right_hip[1])
        
        # Check if hips are too low relative to shoulders
        shoulder_avg_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_avg_y = (left_hip[1] + right_hip[1]) / 2
        vertical_diff = hip_avg_y - shoulder_avg_y
        
        # Normalize by shoulder width
        shoulder_width = abs(right_shoulder[0] - left_shoulder[0])
        if shoulder_width < 1e-6:
            return False, "Invalid pose", 1.0
        
        normalized_diff = vertical_diff / shoulder_width
        
        if hip_y_diff > 20:
            return False, "Keep your hips level", min(1.0, hip_y_diff / 40)
        elif normalized_diff > 1.5:  # Hips too low
            return False, "Don't let your hips sag", min(1.0, (normalized_diff - 1.5) / 0.5)
        elif normalized_diff < 0.8:  # Hips too high
            return False, "Lower your hips slightly", min(1.0, (0.8 - normalized_diff) / 0.3)
        return True, "Good hip position", 0.0
    
    else:  # Profile view
        # Check hip position relative to shoulder and ankle
        shoulder = p[5] if position == 'LEFT' else p[6]
        hip = p[11] if position == 'LEFT' else p[12]
        ankle = p[15] if position == 'LEFT' else p[16]
        
        # Calculate if hip is sagging (too low relative to shoulder-ankle line)
        # For proper form, hip should be roughly in line with shoulder-ankle
        shoulder_ankle_angle = math.degrees(math.atan2(
            ankle[1] - shoulder[1],
            abs(ankle[0] - shoulder[0])
        ))
        
        hip_shoulder_angle = math.degrees(math.atan2(
            hip[1] - shoulder[1],
            abs(hip[0] - shoulder[0])
        ))
        
        angle_diff = abs(hip_shoulder_angle - shoulder_ankle_angle)
        
        if angle_diff > 15:
            if hip[1] > shoulder[1] + 50:  # Hip sagging
                return False, "Don't let your hips sag", min(1.0, angle_diff / 30)
            else:
                return False, "Keep your body aligned", min(1.0, angle_diff / 30)
        return True, "Good hip alignment", 0.0


def analyze_elbow_angle(angle_deg, stage='up'):
    """
    Analyze if elbow angle is in proper range for push-up form.
    Returns: (is_correct, feedback_message, severity_score)
    """
    # Proper push-up angles:
    # - At top (up): 160-180 degrees (almost straight)
    # - At bottom (down): 70-95 degrees (good depth)
    
    if stage == 'up':
        if angle_deg < 160:
            return False, "Straighten your arms more at the top", min(1.0, (160 - angle_deg) / 30)
        elif angle_deg > 180:
            return True, "Good arm extension", 0.0
        else:
            return True, "Good form", 0.0
    else:  # down stage
        if angle_deg > 95:
            return False, "Go lower for full range of motion", min(1.0, (angle_deg - 95) / 25)
        elif angle_deg < 70:
            return False, "Don't go too low", min(1.0, (70 - angle_deg) / 20)
        else:
            return True, "Good depth", 0.0


def analyze_full_form(p, angle_deg, stage, position='LEFT'):
    """
    Comprehensive form analysis combining all checks.
    Returns: Dict with form analysis results
    """
    back_result = analyze_back_straight(p, position)
    hips_result = analyze_hips_level(p, position)
    elbow_result = analyze_elbow_angle(angle_deg, stage)
    
    # Calculate overall form score (0-1, where 1 is perfect)
    overall_score = 1.0 - max(
        back_result[2],  # severity score
        hips_result[2],
        elbow_result[2]
    )
    
    # Collect all feedback messages
    feedback_messages = []
    if not back_result[0]:
        feedback_messages.append(back_result[1])
    if not hips_result[0]:
        feedback_messages.append(hips_result[1])
    if not elbow_result[0]:
        feedback_messages.append(elbow_result[1])
    
    if len(feedback_messages) == 0:
        feedback_messages.append("Excellent form!")
    
    return {
        'back': back_result,
        'hips': hips_result,
        'elbow': elbow_result,
        'overall_score': overall_score,
        'feedback_messages': feedback_messages,
        'is_good_form': overall_score > 0.7
    }


# ---------------- Form Feedback Display ----------------

def draw_form_feedback(img, form_analysis, position=(10, 100), max_width=300):
    """
    Draw form feedback text overlay on the frame with semi-transparent background.
    """
    y_offset = position[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    line_height = 25
    
    # Background rectangle for readability (semi-transparent)
    num_lines = len(form_analysis['feedback_messages']) + 1
    bg_height = num_lines * line_height + 10
    x1, y1 = position[0] - 5, position[1] - 20
    x2, y2 = position[0] + max_width, position[1] + bg_height
    
    # Create overlay with semi-transparent black background
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    # Blend with 60% opacity (alpha=0.6) so user can still see behind it
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # Draw border
    cv2.rectangle(img,
                  (x1, y1),
                  (x2, y2),
                  (255, 255, 255), 2)
    
    # Overall form score
    score_color = (0, 255, 0) if form_analysis['is_good_form'] else (0, 165, 255)
    score_text = f"Form Score: {form_analysis['overall_score']*100:.0f}%"
    cv2.putText(img, score_text, (position[0], y_offset),
                font, font_scale + 0.1, score_color, thickness + 1)
    y_offset += line_height + 5
    
    # Feedback messages
    for msg in form_analysis['feedback_messages']:
        # Color code: green for good, orange for warnings
        color = (0, 255, 0) if "Good" in msg or "Excellent" in msg else (0, 165, 255)
        cv2.putText(img, msg, (position[0], y_offset),
                    font, font_scale, color, thickness)
        y_offset += line_height
    
    return img


def draw_color_coded_skeleton(img, points, connections, form_analysis, position='LEFT'):
    """
    Draw skeleton with color coding based on form analysis.
    Green = good form, Red = needs correction.
    """
    # Determine colors for each body part based on form
    back_color = (0, 255, 0) if form_analysis['back'][0] else (0, 0, 255)  # Green or Red
    hips_color = (0, 255, 0) if form_analysis['hips'][0] else (0, 0, 255)
    elbow_color = (0, 255, 0) if form_analysis['elbow'][0] else (0, 0, 255)
    
    # Map connections to form checks
    # For profile view: connections represent different body parts
    connection_colors = []
    for i, (start_idx, end_idx) in enumerate(connections):
        # Determine which body part this connection represents
        if position == 'LEFT' or position == 'RIGHT':
            # Map indices to body parts (simplified mapping)
            if i < len(connections) - 2:
                connection_colors.append(back_color)  # Back connections
            elif i == len(connections) - 2:
                connection_colors.append(hips_color)  # Hip connection
            else:
                connection_colors.append(elbow_color)  # Arm connection
        else:
            # For front view, use overall form score
            overall_color = (0, 255, 0) if form_analysis['is_good_form'] else (0, 0, 255)
            connection_colors.append(overall_color)
    
    # Draw connections with color coding
    img = draw_connection(img, points, connections, connection_colors)
    
    # Draw keypoints with color coding
    keypoint_color = (0, 255, 0) if form_analysis['is_good_form'] else (0, 0, 255)
    img = draw_pts(img, points, color=keypoint_color, border_color=(255, 255, 255))
    
    return img


# ---------------- Audio Feedback ----------------

class AudioFeedback:
    """Thread-safe audio feedback using text-to-speech."""
    
    def __init__(self, enabled=True):
        self.enabled = enabled and AUDIO_AVAILABLE
        self.engine = None
        self.last_feedback_time = {}
        self.min_feedback_interval = 3.0  # Minimum seconds between same feedback
        
        if self.enabled:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 150)  # Speech rate
                self.engine.setProperty('volume', 0.8)  # Volume (0-1)
            except Exception as e:
                print(f"Warning: Could not initialize audio feedback: {e}")
                self.enabled = False
    
    def speak(self, text, priority='normal'):
        """Speak text with throttling to avoid spam."""
        if not self.enabled or not self.engine:
            return
        
        # Throttle feedback to avoid repeating too often
        current_time = time.time()
        if text in self.last_feedback_time:
            if current_time - self.last_feedback_time[text] < self.min_feedback_interval:
                return
        
        self.last_feedback_time[text] = current_time
        
        # Run in separate thread to avoid blocking
        def speak_thread():
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                print(f"Audio feedback error: {e}")
        
        thread = threading.Thread(target=speak_thread, daemon=True)
        thread.start()
    
    def provide_feedback(self, form_analysis):
        """Provide audio feedback based on form analysis."""
        if not self.enabled:
            return
        
        # Prioritize the most important feedback
        if not form_analysis['back'][0]:
            self.speak("Keep your back straight")
        elif not form_analysis['hips'][0]:
            self.speak("Keep your hips level")
        elif not form_analysis['elbow'][0]:
            self.speak(form_analysis['elbow'][1])
        elif form_analysis['is_good_form']:
            # Only say "Good job" occasionally to avoid spam
            if time.time() % 10 < 1:  # Roughly every 10 seconds
                self.speak("Good job")

