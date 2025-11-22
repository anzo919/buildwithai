# Real-Time Push-Up Counter Testing Guide

## Quick Start

### Option 1: Test on Example Video (Easiest)
```powershell
# Test on left-side view at 640x360 (balanced speed/quality)
python test_realtime.py --video example/L/01.mp4

# Test on front view at lower resolution (fastest)
python test_realtime.py --video example/F/01.mp4 --width 480 --height 270

# Test on right view at higher resolution (slower, better quality)
python test_realtime.py --video example/R/01.mp4 --width 1280 --height 720
```

### Option 2: Run Original Interactive App
```powershell
# Start the menu-driven interface
python main.py

# Then press L, R, or F to select a video side view
# The video folder structure must be:
#   Videos/L/*.mp4
#   Videos/R/*.mp4
#   Videos/F/*.mp4
# (Currently the repo has example/L,R,F — rename or adjust the code)
```

---

## Understanding Performance Metrics

When you run `test_realtime.py`, you'll see a live window with real-time FPS overlay and at the end a summary:

```
============================================================
REAL-TIME TEST SUMMARY
============================================================
Total frames processed:     120
Frames with missing keypts: 0
Total elapsed time:         15.32s

Performance:
  Average FPS:              7.83
  Min FPS (slowest frame):  5.21
  Max FPS (fastest frame):  9.15
  Avg time/frame:           127.68ms

Counter Results:
  Final rep count:          5
  Current stage:            up
============================================================
```

**What to look for:**
- **Average FPS ≥ 15**: Acceptable for real-time use (30 FPS is ideal, 15 is minimum).
- **Average FPS < 10**: Too slow; consider lower resolution or GPU.
- **Frames with missing keypts > 0**: Body not detected in some frames — check video quality or angle.
- **Counter results**: Should match the actual push-ups in the video (±1–2 reps due to angle threshold sensitivity).

---

## Testing Scenarios

### Scenario 1: Baseline Performance (CPU)
**What to test:** Default settings on your machine to see CPU-only speed.

```powershell
# Run at native resolution
python test_realtime.py --video example/L/01.mp4 --width 1280 --height 720

# Expected result (CPU desktop):
#   - FPS: 2–8 (very slow)
#   - Verdict: Not real-time without GPU
```

### Scenario 2: Optimized for Speed (Lower Resolution)
**What to test:** Smaller resolution to see speed improvement.

```powershell
# Run at 640x360 (4x fewer pixels = ~4x faster inference)
python test_realtime.py --video example/L/01.mp4 --width 640 --height 360

# Expected result (CPU):
#   - FPS: ~2x faster than scenario 1
#   - Verdict: Still likely too slow, but noticeable improvement
```

### Scenario 3: GPU Acceleration (if CUDA available)
**What to test:** Same as scenario 2, but with GPU PyTorch.

```powershell
# First, ensure GPU PyTorch is installed:
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Then run:
python test_realtime.py --video example/L/01.mp4 --width 640 --height 360

# Expected result (GPU, e.g., RTX 3060):
#   - FPS: 20–50
#   - Verdict: Real-time capable
```

### Scenario 4: Counter Accuracy Test
**What to test:** Does the counter correctly count reps in the example videos?

```powershell
# Watch the live window and count manually
python test_realtime.py --video example/L/01.mp4

# Visually verify:
#   - Counter increments when person completes a push-up
#   - Counter doesn't skip or double-count
#   - Progress bar fills correctly (red on UP, green on DOWN)
```

### Scenario 5: High-Resolution Quality Check
**What to test:** Best possible counter accuracy at the cost of speed.

```powershell
python test_realtime.py --video example/L/01.mp4 --width 1280 --height 720

# Expected:
#   - FPS: Very low (1–5)
#   - Counter: Most accurate (fewer missed keypoints)
#   - Use case: Batch processing or non-real-time analysis
```

---

## Performance Tuning Tips

### To Make It Faster (Higher FPS)
1. **Lower resolution**: `--width 480 --height 270` (default is 640×360)
2. **Use GPU**: Install CUDA-enabled PyTorch (`torch` with `cu118` or `cu121` index)
3. **Reduce confidence**: `--conf 0.3` (trades some accuracy for speed)
4. **Disable display**: `--no-display` (no OpenCV window overhead)

### To Make It More Accurate (Better Counter)
1. **Higher resolution**: `--width 1280 --height 720`
2. **Stricter confidence**: `--conf 0.6` or `--conf 0.7`
3. **Use a larger YOLOv8 model** (e.g., `yolov8s-pose.pt` or `yolov8m-pose.pt`) instead of `yolov8n-pose.pt`
   - Slower but more accurate keypoint detection

### GPU Installation (Windows)
```powershell
# Check if GPU is available after install
python -c "import torch; print(torch.cuda.is_available())"

# If True, your GPU will be used; if False, only CPU
```

---

## Interpreting Counter Accuracy

The counter uses angle thresholds to detect push-up phases:
- **Angle < 95°**: Detected as DOWN (arm bent, lowered position)
- **Angle > 130°**: Detected as UP (arm extended, raised position)
- **In between**: Hysteresis to prevent jitter

**Why might it miss or double-count?**
- Camera angle: Side view (L/R) works better than extreme angles
- Person partially out of frame: Shoulder or wrist keypoints missing
- Fast movements: Inference lag may skip intermediate frames
- Lighting: Poor lighting reduces keypoint confidence

**How to validate:**
1. Watch the progress bar on screen — should smoothly transition red↔green
2. Count manually and compare to final counter
3. Check keypoint visibility (green circles) — all arm joints should be visible

---

## Troubleshooting

### "Failed to open video: example/L/01.mp4"
```
→ Video file path is wrong or doesn't exist
→ Check the example/ folder structure:
   example/
     ├── L/
     ├── R/
     └── F/
→ Use full path: python test_realtime.py --video "C:\...\example\L\01.mp4"
```

### "Model device: cpu" (no GPU detected)
```
→ PyTorch is using CPU only
→ Install GPU version:
   pip install torch --index-url https://download.pytorch.org/whl/cu118
→ Verify: python -c "import torch; print(torch.cuda.is_available())"
→ If still False, check NVIDIA drivers and CUDA compatibility
```

### "Frames with missing keypts: 45" (many frames)
```
→ Keypoint detection is failing
→ Possible causes:
   - Person partially out of frame
   - Poor lighting
   - Extreme camera angle
   - Try higher confidence: --conf 0.7
   - Or use a larger model: yolov8s-pose.pt
```

### FPS is very low even with GPU
```
→ Check if GPU is actually being used:
   python -c "import torch; print(torch.cuda.is_available())"
→ Reduce resolution: --width 480 --height 270
→ Disable display: --no-display
→ Profile: time each step (inference vs frame I/O)
```

---

## Summary: Is It Real-Time?

| Hardware | Resolution | FPS | Real-Time? | Verdict |
|----------|-----------|-----|-----------|---------|
| CPU (modern i7) | 1280×720 | 2–5 | ❌ No | Too slow |
| CPU | 640×360 | 5–10 | ⚠️ Marginal | Acceptable if ≥8 FPS |
| GPU (RTX 3060) | 640×360 | 20–40 | ✅ Yes | Good for real-time |
| GPU (RTX 3060) | 1280×720 | 10–20 | ✅ Yes | Acceptable, slight lag |

**Bottom line:** Use GPU for reliable real-time performance (15+ FPS). CPU-only is suitable for batch processing or demos on low-res video.

---

## Next Steps

1. **Run the test:** `python test_realtime.py --video example/L/01.mp4`
2. **Check your FPS** and compare to the table above
3. **If too slow:** Install GPU PyTorch or lower resolution
4. **If counter inaccurate:** Validate keypoint visibility, check camera angle
5. **For production:** Consider multithreading or a streaming inference API for higher FPS
