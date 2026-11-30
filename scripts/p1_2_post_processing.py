import os
import sys
from glob import glob
import numpy as np
import pandas as pd


try:
    from scipy.signal import savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values  
        pts_seq.append(pts)

    return np.array(pts_seq)   


def apply_temporal_smoothing(seq, window_size=7, polyorder=2):
  
    T = seq.shape[0]
    if T < window_size:
        return seq


    if HAS_SCIPY:
        if window_size % 2 == 0:
            window_size += 1
        return savgol_filter(seq, window_length=window_size, polyorder=polyorder, axis=0)

   
    pad = window_size // 2
    padded = np.pad(seq, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    kernel = np.ones(window_size) / window_size
    smoothed = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="valid"), axis=0, arr=padded)
    return smoothed


def create_height_only_target(raw_seq):
   
    seq = raw_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    frame_ground = foot_y[:, None]

    seq[:, :, 1] -= frame_ground
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def create_height_corrected_target(raw_seq):
 
    seq = raw_seq.copy()


    seq = apply_temporal_smoothing(seq, window_size=7, polyorder=2)


    LEFT_FOOT = 31
    RIGHT_FOOT = 32


    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    
    frame_ground = foot_y[:, None]


    seq[:, :, 1] -= frame_ground

  
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path):
   
    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):
            x, y, z = motion[t, landmark]
            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )


    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


def main():
    paths = glob(os.path.join(RAW_KEYPOINTS_DIR, "**", "*.npz"), recursive=True)
    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        print("No .npz files found.")
        return

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        raw_seq = load_raw_keypoints(path)      
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        no_smooth_seq = create_height_only_target(raw_seq)
        no_smooth_csv_path = os.path.join(OUT_DIR, f"{base}_no_smooth.csv")
        export_unity_csv(no_smooth_seq, no_smooth_csv_path)

        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        smoothed_csv_path = os.path.join(OUT_DIR, f"{base}_smoothed.csv")
        export_unity_csv(target_seq, smoothed_csv_path)

    print("\nDone processing all keypoint files.")


    vis = PoseViser(fps=60)
    raw = np.load(os.path.join(OUT_DIR, "illusion_target.npy"))
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()