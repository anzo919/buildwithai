# Project Structure Analysis

## 📁 File Structure

### Main Files
1. **`webcam_pushup_counter.py`** (468 lines) - Main application for real-time webcam push-up counting
2. **`test_realtime.py`** (243 lines) - Test harness for video file testing and performance metrics

### Helper/Utility Files
3. **`utils.py`** (230 lines) - Core utility functions for pose processing and visualization
4. **`Helping_Code_For_Explanation/bar_explnation.py`** - Demo/explanation code for progress bar
5. **`Helping_Code_For_Explanation/rotated_angle_explanation.py`** - Demo/explanation code for angle rotation

### Configuration & Resources
6. **`yolov8n-pose.pt`** - Pre-trained YOLOv8 pose estimation model weights
7. **`aziz.yaml`** - Configuration file (purpose unclear from codebase)
8. **`README.md`** - Project documentation
9. **`TESTING_GUIDE.md`** - Testing instructions

### Data
10. **`example/`** - Directory containing test videos (F/, L/, R/ subdirectories)

---

## 📦 Dependencies

### External Libraries
- **`ultralytics`** - YOLOv8 pose estimation model
- **`cv2` (OpenCV)** - Computer vision operations, video capture, image processing
- **`numpy`** - Numerical operations and array handling
- **`math`** - Mathematical functions (trigonometry, distance calculations)

### Standard Library
- `sys` - System-specific parameters
- `time` - Time measurement and delays
- `argparse` - Command-line argument parsing
- `os` - Operating system interface

---

## 🔧 Functions Overview

### `webcam_pushup_counter.py`

#### Class: `WebcamPushupCounter`
- **`__init__()`** - Initialize model, camera, and state variables
- **`show_position_selection_menu()`** - Display position selection UI (F/L/R/AUTO)
- **`detect_position()`** - Auto-detect body position (FRONT/LEFT/RIGHT) from keypoints
- **`update_position_estimate()`** - Smooth position detection with rolling window
- **`process_body()`** - Route processing based on detected/selected position
- **`process_front_position()`** - Process FRONT view (both arms)
- **`process_left_position()`** - Process LEFT profile view
- **`process_right_position()`** - Process RIGHT profile view
- **`process_side()`** - Core processing for one side of body
- **`run()`** - Main webcam loop
- **`print_summary()`** - Print session statistics

#### Function: `main()`
- Parse command-line arguments and launch application

### `test_realtime.py`

#### Class: `RealtimeTestRunner`
- **`__init__()`** - Initialize model and video capture
- **`process_side()`** - Process one side of body (similar to webcam version)
- **`run()`** - Process video frames and measure performance
- **`print_summary()`** - Print test metrics

#### Function: `main()`
- Parse arguments and run video test

### `utils.py`

#### Core Functions
- **`draw_pushup_bar()`** - Draw visual progress bar showing push-up phase
- **`rotate_point()`** - Rotate a point around a center by given angle
- **`align_points_to_fixed_reference_line()`** - Align keypoints to fixed reference (normalization)
- **`getAngle()`** - Calculate angle between three points (elbow-shoulder-wrist)
- **`draw_line()`** - Draw line between two points
- **`draw_pts()`** - Draw keypoint markers on frame
- **`draw_connection()`** - Draw skeleton connections between keypoints
- **`draw_counter()`** - Update and display push-up counter with logic

---

## 📊 Detailed Analysis: `webcam_pushup_counter.py`

### 1. YOLOv8 Initialization

**Location:** `__init__()` method (lines 32-50)

```python
self.model = YOLO(model_path)  # Default: 'yolov8n-pose.pt'
```

**Details:**
- Loads YOLOv8 pose estimation model from `yolov8n-pose.pt`
- Model automatically detects device (CPU/GPU)
- Uses confidence threshold (`conf=0.5` by default)
- Model outputs 17 keypoints per detected person:
  - 0: Nose
  - 1-4: Eyes, Ears
  - 5-6: Shoulders (left, right)
  - 7-8: Elbows (left, right)
  - 9-10: Wrists (left, right)
  - 11-12: Hips (left, right)
  - 13-14: Knees (left, right)
  - 15-16: Ankles (left, right)

### 2. Webcam/Video Input Handling

**Location:** `__init__()` and `run()` methods

**Initialization (lines 52-61):**
```python
self.cap = cv2.VideoCapture(camera_id)  # Default: camera 0
self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)   # Default: 640
self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height) # Default: 480
self.cap.set(cv2.CAP_PROP_FPS, 30)
```

**Frame Capture Loop (lines 318-325):**
```python
ret, frame = self.cap.read()
frame = cv2.resize(frame, (self.target_width, self.target_height))
```

**Features:**
- Supports configurable camera ID via `--camera` argument
- Configurable resolution via `--width` and `--height` arguments
- Frames are resized to target resolution for consistent processing
- Error handling for camera open failures

### 3. Pose Detection and Keypoints Usage

**Location:** `run()` method (lines 327-334)

**Inference:**
```python
results = self.model.predict(frame, conf=self.conf, verbose=False)
keypoints = results[0].keypoints.xy[0]  # Extract first person's keypoints
p = keypoints.cpu().numpy()  # Convert to numpy array
```

**Keypoint Indices Used:**
- **Position Detection:**
  - `p[5]` - Left shoulder
  - `p[6]` - Right shoulder
  - `p[11]` - Left hip
  - `p[12]` - Right hip

- **LEFT Profile Processing:**
  - `p[0]` - Nose
  - `p[5]` - Left shoulder (anchor)
  - `p[7]` - Left elbow
  - `p[9]` - Left wrist
  - `p[11]` - Left hip
  - `p[13]` - Left knee
  - `p[15]` - Left ankle

- **RIGHT Profile Processing:**
  - `p[0]` - Nose
  - `p[6]` - Right shoulder (anchor)
  - `p[8]` - Right elbow
  - `p[10]` - Right wrist
  - `p[12]` - Right hip
  - `p[14]` - Right knee
  - `p[16]` - Right ankle

- **FRONT View Processing:**
  - Processes both left and right sides simultaneously
  - Uses both arm keypoints for dual-arm tracking

### 4. Gesture Calculations

#### A. Angle Calculation (Elbow-Shoulder-Wrist)

**Location:** `process_side()` method (line 273), implemented in `utils.py::getAngle()`

```python
frame, angle_deg = getAngle(frame, p[anchor_idx], p[anchor_idx + 2], p[anchor_idx + 4])
# For LEFT: shoulder(5), elbow(7), wrist(9)
# For RIGHT: shoulder(6), elbow(8), wrist(10)
```

**Method:**
- Uses vector dot product between shoulder→elbow and elbow→wrist vectors
- Calculates angle using `arccos(dot_product)` after normalization
- Returns angle in degrees (0-180°)
- **Critical for rep counting:** Angle thresholds determine push-up phases

#### B. Position Detection (Shoulder/Torso Analysis)

**Location:** `detect_position()` method (lines 139-165)

**Calculations:**
```python
shoulder_width = abs(right_shoulder[0] - left_shoulder[0])  # Horizontal distance
shoulder_y_diff = abs(right_shoulder[1] - left_shoulder[1])  # Vertical asymmetry

# Torso asymmetry calculation
left_pos = (left_shoulder[0] + left_hip[0]) / 2
right_pos = (right_shoulder[0] + right_hip[0]) / 2
asymmetry = abs(right_pos - left_pos) / (shoulder_width + 1e-6)
```

**Logic:**
- **FRONT:** High vertical shoulder difference OR low asymmetry
- **LEFT/RIGHT:** High asymmetry with directional check
- Uses rolling window (10 frames) for stable detection

**Note:** This is the closest to "torso width" calculation - uses shoulder width and asymmetry metrics.

#### C. Keypoint Alignment (Normalization)

**Location:** `process_side()` method (lines 276-280), implemented in `utils.py::align_points_to_fixed_reference_line()`

**Process:**
1. **Calculate reference line:** Shoulder to wrist (`pt1` → `pt2`)
2. **Rotate:** Align line horizontally using rotation matrix
3. **Scale:** Normalize to fixed length (400px for profiles, 600px for front)
4. **Shift:** Position to fixed location on frame
5. **Clamp:** Ensure points stay within frame boundaries

**Purpose:** Normalizes body position/scale for consistent angle calculations across different camera distances and angles.

#### D. Counter Logic (Push-up Detection)

**Location:** `utils.py::draw_counter()` (lines 181-228)

**Key Metrics:**
```python
angle = elbow-shoulder-wrist angle
nose_y = aligned_pts[0][1]    # Nose Y-position (aligned coordinates)
elbow_y = aligned_pts[1][1]   # Elbow Y-position (aligned coordinates)
```

**State Machine:**
- **Stage 'up':** Starting position
- **Transition to 'down':** 
  - `angle < 95°` AND `elbow_y < nose_y` (elbow below nose)
- **Transition to 'up' (count rep):**
  - `angle > 130°` AND `stage == 'down'`

**Note:** The code does NOT explicitly calculate:
- **Centroid:** Not directly calculated, but midpoint calculations exist for alignment
- **Wrist Oscillation:** Not tracked as a separate metric; wrist position is used in alignment but not for oscillation detection

### 5. Output Display

#### A. Console Output

**Initialization Messages:**
- Model loading status
- Camera device info
- Position selection menu
- Session start confirmation

**Runtime Messages:**
- Position changes
- Counter resets
- Mode switches

**Summary (on exit):**
- Session duration
- Total frames processed
- Average FPS
- Reps by position (FRONT/LEFT/RIGHT)
- Final position and mode

#### B. Visual Overlay

**Frame Annotations (via OpenCV):**

1. **Keypoints & Skeleton:**
   - Green filled circles with magenta borders for keypoints
   - White lines connecting body parts
   - Red line for special connection (last in connection list)

2. **Aligned Keypoints:**
   - Additional keypoints drawn after alignment transformation
   - Shows normalized body representation

3. **Progress Bar:**
   - Vertical bar on left side (30px wide, 200px tall)
   - Green fill for DOWN phase (bottom half)
   - Red fill for UP phase (top half)
   - Labels: "UP" (top) and "DOWN" (bottom)
   - Fills proportionally based on angle (70-180° range)

4. **Counter Display:**
   - Large number in top-left corner
   - Pink quarter-circle background
   - Font size adjusts for 1-digit, 2-digit, 3+ digit counts
   - Position: (20,65) for <10, (2,65) for <100, (4,60) for 100+

5. **Angle Display:**
   - Text overlay showing angle in degrees
   - Positioned near elbow keypoint
   - Format: "{angle} degree"

6. **Status Information:**
   - Position indicator (top-left): "Position: {FRONT/LEFT/RIGHT} ({confidence}%)"
   - Rep counter (below position): "Reps: {count}"
   - FPS display (top-right): "FPS: {fps:.1f}" (updates every 10 frames)
   - Instructions (bottom): "[Q] Quit  [S] Reset  [P] Change Position"

7. **Error Messages:**
   - "No pose detected" - Red text when keypoints unavailable

#### C. Window Display

- **Window Title:** "Push-Up Counter - Webcam"
- **Display Method:** `cv2.imshow()` with `cv2.waitKey(1)` for 1ms delay
- **Frame Rate:** Limited by processing speed (typically 15-30 FPS depending on hardware)

---

## 🔄 Processing Flow

1. **Initialize** → Load model, open camera, set resolution
2. **Position Selection** → User selects or auto-detect position
3. **Main Loop:**
   - Capture frame from webcam
   - Resize to target resolution
   - Run YOLOv8 inference
   - Extract keypoints
   - Detect/update position (if auto-mode)
   - Process based on position (LEFT/RIGHT/FRONT)
   - Calculate angle (elbow-shoulder-wrist)
   - Align keypoints to reference line
   - Update counter based on angle thresholds
   - Draw overlays (keypoints, skeleton, bar, counter, stats)
   - Display frame
   - Handle keyboard input (Q/S/P)
4. **Cleanup** → Release camera, destroy windows, print summary

---

## 🎯 Key Design Patterns

1. **State Machine:** Counter uses 'up'/'down' stages for rep detection
2. **Position Abstraction:** Separate processing paths for FRONT/LEFT/RIGHT views
3. **Normalization:** Alignment transforms ensure consistent measurements
4. **Rolling Window:** Position detection uses 10-frame history for stability
5. **Modular Design:** Core logic in `utils.py`, application logic in main files

---

## 📝 Notes on Requested Metrics

The user asked about:
- ✅ **Centroid:** Not explicitly calculated, but midpoint calculations exist in alignment
- ✅ **Torso Width:** Calculated as `shoulder_width` in position detection
- ❌ **Wrist Oscillation:** Not implemented as a separate metric; wrist position is used but not tracked over time for oscillation patterns

The system primarily relies on **angle-based detection** rather than oscillation patterns for push-up counting.

