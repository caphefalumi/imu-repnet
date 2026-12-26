# Rep Counting with the MM-Fit Dataset

This guide covers how to load the MM-Fit data in this folder and use it to count exercise repetitions. It covers the file layout, how to cut out exercise sets, standard splits and metrics, and a working baseline you can use as a starting point.

---

## 1. What's in the folder

```
mm-fit/
├── w00/ … w20/            # 21 workout sessions
│   ├── wXX_labels.csv     # one row per exercise set
│   ├── wXX_sw_l_acc.npy   # smartwatch, left wrist, accelerometer
│   ├── wXX_sw_l_gyr.npy   # smartwatch, left wrist, gyroscope
│   ├── wXX_sw_l_hr.npy    # smartwatch, left wrist, heart rate   (missing in w05, w10, w18)
│   ├── wXX_sw_r_acc.npy   # smartwatch, right wrist, accelerometer
│   ├── wXX_sw_r_gyr.npy   # smartwatch, right wrist, gyroscope
│   ├── wXX_sw_r_hr.npy    # smartwatch, right wrist, heart rate  (missing in some sessions)
│   ├── wXX_sp_r_acc.npy   # smartphone, right pocket, accelerometer
│   ├── wXX_sp_r_gyr.npy   # smartphone, right pocket, gyroscope
│   ├── wXX_sp_r_mag.npy   # smartphone, right pocket, magnetometer
│   ├── wXX_sp_l_*_N.npy   # smartphone, left pocket (only w03, w06, w08, w13, w14, w17)
│   ├── wXX_eb_l_acc.npy   # earbud, left ear, accelerometer
│   ├── wXX_eb_l_gyr.npy   # earbud, left ear, gyroscope
│   ├── wXX_pose_2d.npy    # 2D body pose estimated from video
│   └── wXX_pose_3d.npy    # 3D body pose estimated from video
```

The device prefixes are `sw` (smartwatch), `sp` (smartphone), and `eb` (earbud). The side suffixes are `l` (left) and `r` (right).

Not every session has every file. Always check that a file exists before you load it.

### 1.1 Labels: `wXX_labels.csv`

The labels file has no header. Each row is one exercise set:

| col | name          | example   | meaning                              |
|-----|---------------|-----------|--------------------------------------|
| 0   | `start_frame` | `4040`    | first video frame of the set         |
| 1   | `end_frame`   | `4500`    | last video frame of the set          |
| 2   | `reps`        | `10`      | **ground-truth repetition count**    |
| 3   | `exercise`    | `squats`  | exercise name                        |

> **Important:** The labels give **one rep count per set**. They do not give a timestamp for each rep, so you cannot train a per-rep detector directly. Rep counting here means predicting a count for each set. See §4 for approaches that work within this limit.

The dataset has 10 exercises and 616 sets in total:

| exercise | sets | | exercise | sets |
|---|---|---|---|---|
| squats | 64 | | dumbbell_rows | 64 |
| pushups | 65 | | tricep_extensions | 64 |
| situps | 65 | | lateral_shoulder_raises | 56 |
| lunges | 62 | | dumbbell_shoulder_press | 60 |
| bicep_curls | 59 | | jumping_jacks | 57 |

Almost all sets have 10 reps (566 of 616). The rest range from 1 to 14 reps. Because of this, **a model that always predicts 10 already scores well**, so always compare your results against that trivial baseline.

### 1.2 Inertial sensors: `*_acc.npy`, `*_gyr.npy`, `*_mag.npy`

Each of these files holds an array of shape `(N, 5)` with dtype `float64`:

| col | content |
|-----|---------|
| 0 | video frame number the sample is aligned to |
| 1 | Unix timestamp in **milliseconds** |
| 2–4 | x, y, z values (acc in m/s², gyr in rad/s, mag in µT) |

Approximate sampling rates (they are **not perfectly uniform**, so resample before filtering):

| sensor | rate |
|---|---|
| smartwatch (`sw_*`) acc/gyr | ~100 Hz |
| smartphone (`sp_*`) acc/gyr | ~200 Hz |
| smartphone mag | ~100 Hz |
| earbud (`eb_l_*`) | ~50–90 Hz, irregular |
| heart rate (`*_hr`) | ~1 Hz, shape `(N, 3)`: frame, timestamp, bpm |

### 1.3 Pose: `pose_2d.npy`, `pose_3d.npy`

- `pose_2d.npy` has shape `(2, F, 19)`. The first axis is the coordinate (x, y). Column 0 holds the frame number, and the remaining 18 columns hold the keypoints.
- `pose_3d.npy` has shape `(3, F, 18)`. The first axis is the coordinate (x, y, z). Column 0 holds the frame number, and the remaining 17 columns hold the joints.
- Video runs at about **30 fps**, so to convert frames to seconds, divide by 30.

### 1.4 Alignment

Every modality is indexed by **video frame number** in column 0. That is the key you use to cut a labelled set out of any sensor stream:

```python
mask = (arr[:, 0] >= start_frame) & (arr[:, 0] <= end_frame)   # IMU
mask = (pose[0, :, 0] >= start_frame) & (pose[0, :, 0] <= end_frame)  # pose
```

---

## 2. Setup

```bash
pip install numpy scipy pandas
# optional, for learned models
pip install torch scikit-learn
```

---

## 3. Loading helpers

```python
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/path/to/mm-fit")

def load_labels(wid):
    return pd.read_csv(ROOT / wid / f"{wid}_labels.csv", header=None,
                       names=["start_frame", "end_frame", "reps", "exercise"])

def load_sensor(wid, name):
    """name e.g. 'sw_l_acc', 'sp_r_gyr', 'eb_l_acc'. Returns None if missing."""
    p = ROOT / wid / f"{wid}_{name}.npy"
    return np.load(p) if p.exists() else None

def segment(arr, start, end):
    """Slice an IMU array (N,5) to one labelled set by frame number."""
    m = (arr[:, 0] >= start) & (arr[:, 0] <= end)
    return arr[m]

def segment_pose(pose, start, end):
    """Slice a pose array (C,F,J) to one set; drops the frame column."""
    m = (pose[0, :, 0] >= start) & (pose[0, :, 0] <= end)
    return pose[:, m, 1:]          # (C, frames, joints)
```

Example of building a table with one row per set:

```python
sets = []
for wid in [f"w{i:02d}" for i in range(21)]:
    acc = load_sensor(wid, "sw_l_acc")
    for r in load_labels(wid).itertuples():
        seg = segment(acc, r.start_frame, r.end_frame)
        sets.append(dict(workout=wid, exercise=r.exercise, reps=r.reps,
                         t=seg[:, 1] / 1000.0, xyz=seg[:, 2:5]))
```

---

## 4. Approaches to rep counting

### A. Signal processing (no training needed)

Repetitions show up as periodic motion. A typical pipeline:

1. **Resample** the set to a uniform rate (for example 100 Hz) with `np.interp` on the timestamps.
2. **Remove the mean**, then project the 3 axes onto their **first principal component**. This gives one 1-D signal that follows the dominant movement direction.
3. **Low-pass filter** the signal (Butterworth, cutoff around 1 Hz) to remove jitter.
4. **Estimate the rep period** from the first autocorrelation peak.
5. **Count peaks** with `scipy.signal.find_peaks`, setting `distance ≈ 0.6 × period`. Count on both `s` and `-s` and take the larger result, because the movement can be either polarity.

A working implementation is in §6.

### B. Supervised count regression

Treat the count as the target for each set:

- **Input:** a resampled window per set (fixed length, padded or interpolated), using one or several sensors.
- **Model:** a 1-D CNN, a GRU, or a transformer, followed by a regression head that predicts `reps` (or classification over 1 to 15).
- **Caveat:** most targets are 10, so the model can collapse to always predicting 10. To counter this, augment the data by **cropping sets** (for example, keep the first *k*/10 of a 10-rep set and label it *k*, assuming roughly uniform pacing) or by **concatenating sets**.

### C. Density-map or pseudo-label approach

1. Use approach A to get pseudo rep boundaries.
2. Keep only the sets where the predicted count matches the label.
3. Train a per-frame "rep event" or density model on those sets. Its sum over a set equals the count.

### D. Pose-based counting

Use joint angles or joint trajectories from `pose_3d` (for example, knee angle for squats and lunges, elbow angle for curls and pushups), then apply the same peak-counting method as in A. Pose is camera-based, so it works well for exercises where wrist IMUs are weak, such as squats and lunges.

### Choosing a sensor per exercise

| exercise | good signal |
|---|---|
| bicep_curls, tricep_extensions, lateral_raises, shoulder_press, dumbbell_rows | wrist (`sw_l_*` / `sw_r_*`), elbow angle (pose) |
| squats, lunges | phone (`sp_r_*`), earbud, knee angle (pose) |
| pushups, situps | earbud (head motion), wrist, pose |
| jumping_jacks | any IMU |

If you don't know the exercise at test time, first classify it (the original MM-Fit paper does activity recognition) and then apply that exercise's counter.

---

## 5. Splits and metrics

### Standard splits (from the MM-Fit paper and repo)

| split | workouts |
|---|---|
| train | w01, w02, w03, w04, w06, w07, w08, w16, w17, w18 |
| val | w14, w15, w19 |
| test | w00, w05, w12, w13, w20 |
| unseen subjects | w09, w10, w11 |

Always split **by workout, not by set**. Sets from the same session share the subject and device placement, so a split by set leaks information between train and test.

### Metrics

- **MAE**: mean absolute error between the predicted and true count per set.
- **OBO accuracy**: the fraction of sets with `|pred − true| ≤ 1`.
- **Exact accuracy**: the fraction of sets with `pred == true`.
- Report results **per exercise** as well as overall.
- Report the **"always predict 10" baseline** next to your results.

---

## 6. Reference baseline (peak counting)

Save the script below as `baseline.py` and run it:

```bash
python baseline.py /path/to/mm-fit
```

```python
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(sys.argv[1])

def load_labels(wid):
    return pd.read_csv(ROOT / wid / f"{wid}_labels.csv", header=None,
                       names=["start_frame", "end_frame", "reps", "exercise"])

def load_sensor(wid, name):
    p = ROOT / wid / f"{wid}_{name}.npy"
    return np.load(p) if p.exists() else None

def segment(arr, start, end):
    m = (arr[:, 0] >= start) & (arr[:, 0] <= end)
    return arr[m]

def count_reps(seg, fs=100, cutoff=1.0):
    t = seg[:, 1] / 1000.0
    x = seg[:, 2:5]
    tu = np.arange(t[0], t[-1], 1 / fs)
    x = np.stack([np.interp(tu, t, x[:, i]) for i in range(3)], 1)
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    s = x @ vt[0]
    b, a = butter(2, cutoff / (fs / 2), "low")
    s = filtfilt(b, a, s)
    ac = np.correlate(s, s, "full")[len(s) - 1:]
    lo = int(0.8 * fs)
    period = lo + np.argmax(ac[lo:int(6 * fs)])
    best = 0
    for sig in (s, -s):
        pk, _ = find_peaks(sig, distance=int(0.6 * period), prominence=0.3 * sig.std())
        best = max(best, len(pk))
    return best

rows = []
for wid in ["w00", "w05", "w12", "w13", "w20"]:          # test split
    acc = load_sensor(wid, "sw_l_acc")
    for r in load_labels(wid).itertuples():
        seg = segment(acc, r.start_frame, r.end_frame)
        if len(seg) < 50: continue
        rows.append((wid, r.exercise, r.reps, count_reps(seg)))
df = pd.DataFrame(rows, columns=["workout", "exercise", "true", "pred"])
df["err"] = (df.pred - df.true).abs()
print(df.groupby("exercise").err.mean().round(2))
print("MAE", df.err.mean().round(2), "OBO acc", (df.err <= 1).mean().round(3))
```

**Result on the test split** (left smartwatch accelerometer only, no tuning):

| exercise | MAE |
|---|---|
| squats | 0.00 |
| dumbbell_rows | 0.00 |
| lunges | 0.07 |
| lateral_shoulder_raises | 0.42 |
| situps | 0.53 |
| tricep_extensions | 0.53 |
| dumbbell_shoulder_press | 0.67 |
| jumping_jacks | 0.83 |
| pushups | 1.73 |
| bicep_curls | 5.08 |
| **overall** | **MAE 0.95, OBO 86.3%** |

Ideas for improvement:

- Bicep curls do badly on the left wrist alone. Try the right wrist, the gyroscope, or a fusion of both wrists.
- Tune `cutoff`, `distance`, and `prominence` for each exercise on the **val** split.
- Combine sensors by voting, or by taking the median count across several sensors.

---

## 7. Gotchas

- **Missing files:** Heart rate is absent in several sessions, and the left-pocket phone exists in only 6 sessions. Its files carry an index suffix (`_0`, `_5`, `_7`).
- **Label boundaries can fall slightly outside the sensor range.** For example, the first label in w00 starts at frame 4040, but the data starts at 4050. Filter by frame and skip any empty segments.
- **Non-uniform sampling:** Always resample on the timestamps (col 1) before filtering or running an FFT.
- **Gravity:** Accelerometer readings include gravity (about 9.8 m/s²). Removing the mean, or high-passing, gets rid of it before you count.
- **Units:** Timestamps are in milliseconds.
- **Citation:** If you publish results, cite *Strömbäck, D., Huang, S., & Radu, V. (2020). MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices. Proc. ACM IMWUT 4(4).*
