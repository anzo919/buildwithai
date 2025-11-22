# Form Analysis & Real-Time Feedback Features

## Overview

The push-up counter now includes comprehensive form analysis and real-time feedback to help users maintain proper push-up technique.

## Features

### 1. Form Analysis

The system analyzes three key aspects of push-up form:

#### A. Back Alignment
- **FRONT View**: Checks if shoulders are level and spine is vertical
- **Profile Views (LEFT/RIGHT)**: Analyzes shoulder-hip alignment to detect back arching or sagging
- **Feedback**: "Keep your back straight" when alignment is off

#### B. Hip Position
- **FRONT View**: Checks if hips are level horizontally and at proper height relative to shoulders
- **Profile Views**: Analyzes hip position relative to shoulder-ankle line
- **Feedback**: 
  - "Keep your hips level" (if tilted)
  - "Don't let your hips sag" (if too low)
  - "Lower your hips slightly" (if too high)

#### C. Elbow Angle
- **UP Stage**: Checks if arms are properly extended (160-180°)
- **DOWN Stage**: Validates proper depth (70-95°)
- **Feedback**:
  - "Straighten your arms more at the top" (if angle < 160°)
  - "Go lower for full range of motion" (if angle > 95°)
  - "Don't go too low" (if angle < 70°)

### 2. Visual Feedback

#### Color-Coded Skeleton
- **Green**: Body parts with correct form
- **Red**: Body parts needing correction
- The skeleton connections and keypoints change color based on form analysis

#### Form Score Display
- **Location**: Top-right corner of the screen
- **Shows**:
  - Overall form score (0-100%)
  - Specific feedback messages for each issue
  - Color-coded: Green for good form (>70%), Orange for needs improvement

### 3. Audio Feedback (Optional)

- **Requires**: `pyttsx3` library (`pip install pyttsx3`)
- **Features**:
  - Spoken instructions for form corrections
  - Throttled to avoid spam (minimum 3 seconds between same feedback)
  - Positive reinforcement ("Good job!") when form is excellent
  - Can be toggled on/off with `[A]` key during runtime

## Usage

### Basic Usage (Visual Feedback Only)
```bash
python webcam_pushup_counter.py
```

### With Audio Feedback
```bash
python webcam_pushup_counter.py --audio
```

### Custom Resolution
```bash
python webcam_pushup_counter.py --width 1280 --height 720 --audio
```

## Keyboard Controls

- **`[Q]`**: Quit application
- **`[S]`**: Reset counter to 0
- **`[P]`**: Switch position mode to AUTO-DETECT
- **`[A]`**: Toggle audio feedback on/off (if audio was enabled at startup)

## Display Elements

### Left Side
- **Rep Counter**: Large number in top-left with pink quarter-circle background
- **Position Indicator**: Shows current position (FRONT/LEFT/RIGHT) and mode
- **Progress Bar**: Vertical bar showing push-up phase (UP/DOWN)

### Right Side
- **Form Score**: Overall form percentage
- **Feedback Messages**: Specific advice for form corrections
- **Color Coding**: Green for good, Orange for warnings

### Center
- **Color-Coded Skeleton**: 
  - Green keypoints/connections = correct form
  - Red keypoints/connections = needs correction
- **Angle Display**: Shows elbow-shoulder-wrist angle in degrees

## Technical Details

### Form Analysis Algorithm

1. **Back Analysis**:
   - Calculates angle between shoulder and hip keypoints
   - For profile views: Measures deviation from vertical alignment
   - Threshold: >20° deviation triggers warning

2. **Hip Analysis**:
   - Compares hip positions relative to shoulders
   - Normalizes by shoulder width for consistency
   - Checks for level alignment and proper height

3. **Elbow Analysis**:
   - Uses existing angle calculation (elbow-shoulder-wrist)
   - Validates against proper push-up angle ranges
   - Stage-aware (different thresholds for UP vs DOWN)

### Form Score Calculation

```
overall_score = 1.0 - max(back_severity, hips_severity, elbow_severity)
```

Where severity scores range from 0.0 (perfect) to 1.0 (critical error).

### Audio Feedback Throttling

- Minimum 3 seconds between identical feedback messages
- Prioritizes most critical issues (back > hips > elbow)
- Positive feedback ("Good job") only every ~10 seconds to avoid spam

## Dependencies

### Required
- All existing dependencies (OpenCV, NumPy, Ultralytics YOLOv8)

### Optional (for Audio)
- `pyttsx3`: Text-to-speech library
  ```bash
  pip install pyttsx3
  ```

## Notes

- Form analysis works best with clear visibility of all keypoints
- Profile views (LEFT/RIGHT) provide more accurate back and hip analysis
- Front view is better for detecting shoulder/hip level issues
- Audio feedback runs in a separate thread to avoid blocking video processing
- Form feedback updates in real-time as pose changes

## Troubleshooting

### Audio Not Working
- Install pyttsx3: `pip install pyttsx3`
- Check system audio settings
- Audio will gracefully disable if unavailable (no errors)

### Form Analysis Not Showing
- Ensure all keypoints are detected (check for "No pose detected" message)
- Try adjusting camera angle or lighting
- Make sure you're in frame and fully visible

### Feedback Too Frequent
- Audio feedback is automatically throttled (3-second minimum)
- Visual feedback updates every frame but audio is controlled
- Press `[A]` to disable audio if needed

