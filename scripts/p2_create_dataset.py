from pathlib import Path
from collections import defaultdict
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_keypoints(path):
    if path.suffix == ".npy":
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

    raise ValueError(f"Unsupported file format: {path.suffix}")


def compute_joint_angle(a, b, c):
   
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=1, keepdims=True) + 1e-8
    norm_bc = np.linalg.norm(bc, axis=1, keepdims=True) + 1e-8
    cos_angle = np.sum(ba * bc, axis=1, keepdims=True) / (norm_ba * norm_bc)
    return np.arccos(np.clip(cos_angle, -1.0, 1.0))


def extract_custom_features(motion):

    T = motion.shape[0]


    pos_flat = motion.reshape(T, 99)


    vel_flat = np.diff(motion, axis=0, prepend=motion[0:1]).reshape(T, 99)

    
    wrist_dist = np.linalg.norm(motion[:, 15] - motion[:, 16], axis=1, keepdims=True)
    ankle_dist = np.linalg.norm(motion[:, 27] - motion[:, 28], axis=1, keepdims=True)
    l_hip_wrist = np.linalg.norm(motion[:, 23] - motion[:, 15], axis=1, keepdims=True)
    r_hip_wrist = np.linalg.norm(motion[:, 24] - motion[:, 16], axis=1, keepdims=True)


    l_elbow_angle = compute_joint_angle(motion[:, 11], motion[:, 13], motion[:, 15])
    r_elbow_angle = compute_joint_angle(motion[:, 12], motion[:, 14], motion[:, 16])
    l_knee_angle = compute_joint_angle(motion[:, 23], motion[:, 25], motion[:, 27])
    r_knee_angle = compute_joint_angle(motion[:, 24], motion[:, 26], motion[:, 28])

    features = np.concatenate([
        pos_flat,
        vel_flat,
        wrist_dist,
        ankle_dist,
        l_hip_wrist,
        r_hip_wrist,
        l_elbow_angle,
        r_elbow_angle,
        l_knee_angle,
        r_knee_angle,
    ], axis=1)

    return features  


def extract_motion_descriptor(motion):

    l_wrist_speed = np.linalg.norm(np.diff(motion[:, 15], axis=0), axis=1).mean()
    r_wrist_speed = np.linalg.norm(np.diff(motion[:, 16], axis=0), axis=1).mean()

    fast_wrist = max(l_wrist_speed, r_wrist_speed)
    slow_wrist = min(l_wrist_speed, r_wrist_speed) + 1e-8
    asymmetry_ratio = fast_wrist / slow_wrist

    hip_y_range = np.ptp((motion[:, 23, 1] + motion[:, 24, 1]) / 2.0)

    ankle_speed = (
        np.linalg.norm(np.diff(motion[:, 27], axis=0), axis=1).mean() +
        np.linalg.norm(np.diff(motion[:, 28], axis=0), axis=1).mean()
    ) / 2.0

    upper_speed = (l_wrist_speed + r_wrist_speed) / 2.0

    return np.array([asymmetry_ratio, hip_y_range, ankle_speed, upper_speed], dtype=np.float32)


def generate_labels_from_motions(motions, n_clusters=3, seed=42):

    descriptors = np.array([extract_motion_descriptor(m) for m in motions])

    mean = descriptors.mean(axis=0, keepdims=True)
    std = descriptors.std(axis=0, keepdims=True) + 1e-8
    norm_desc = (descriptors - mean) / std

    rng = np.random.default_rng(seed)
    k = min(n_clusters, len(norm_desc))
    init_idx = rng.choice(len(norm_desc), size=k, replace=False)
    centroids = norm_desc[init_idx].copy()

    
    cluster_ids = np.zeros(len(norm_desc), dtype=int)
    for _ in range(50):
        dists = np.linalg.norm(norm_desc[:, None, :] - centroids[None, :, :], axis=2)
        new_ids = np.argmin(dists, axis=1)
        if np.array_equal(cluster_ids, new_ids):
            break
        cluster_ids = new_ids
        for c in range(k):
            members = norm_desc[cluster_ids == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)

    
    cluster_stats = {}
    for c in range(k):
        members = descriptors[cluster_ids == c]
        cluster_stats[c] = members.mean(axis=0) if len(members) > 0 else np.zeros(4)

    remaining = set(range(k))
    cluster_to_name = {}

    
    tennis_c = max(remaining, key=lambda c: cluster_stats[c][0])
    cluster_to_name[tennis_c] = "tennis"
    remaining.remove(tennis_c)

    
    if remaining:
        weight_c = max(remaining, key=lambda c: cluster_stats[c][1] - cluster_stats[c][2] * 5.0)
        cluster_to_name[weight_c] = "weight"
        remaining.remove(weight_c)

    
    for c in remaining:
        cluster_to_name[c] = "dance"

    return [cluster_to_name[cid] for cid in cluster_ids]


def create_sequences(features):

    if features.ndim != 2:
        raise ValueError(f"Invalid feature shape: {features.shape}")

    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN or Inf")

    D = features.shape[1]
    sequences = []

    for start in range(0, len(features) - SEQ_LENGTH + 1, STRIDE):
        clip = features[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, D))

    return sequences


def split_video_paths(paths, rng):

    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    all_paths = sorted(
        list(INPUT_DIR.rglob("*.npz")) + list(INPUT_DIR.rglob("*.npy"))
    )

    if not all_paths:
        raise RuntimeError(f"No keypoint files found in: {INPUT_DIR}")

    motions = [load_raw_keypoints(p) for p in all_paths]
    auto_class_names = generate_labels_from_motions(motions, n_clusters=3, seed=SEED)

    grouped_items = defaultdict(list)
    for path, motion, class_name in zip(all_paths, motions, auto_class_names):
        features = extract_custom_features(motion)  # [TODO 1 적용] (T, 206)
        grouped_items[class_name].append((path, features))

    
    valid_classes = {k: v for k, v in grouped_items.items() if len(v) >= 2}
    small_classes = {k: v for k, v in grouped_items.items() if len(v) < 2}
    if small_classes and valid_classes:
        largest_class = max(valid_classes.keys(), key=lambda k: len(valid_classes[k]))
        for k, v in small_classes.items():
            print(f"Notice: Class '{k}' has only {len(v)} video(s), merging into '{largest_class}'.")
            valid_classes[largest_class].extend(v)
        grouped_items = valid_classes

    class_names = sorted(grouped_items.keys())
    labels = {name: i for i, name in enumerate(class_names)}

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_name in class_names:
        label = labels[class_name]
        items = grouped_items[class_name]

        train_items, val_items = split_video_paths(items, rng)

        print(f"\nClass (auto-generated): {class_name}")
        print(f"  Train videos: {len(train_items)}")
        print(f"  Val videos:   {len(val_items)}")

        for split, selected_items in [
            ("train", train_items),
            ("val", val_items),
        ]:
            for path, features in selected_items:
                sequences = create_sequences(features)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()