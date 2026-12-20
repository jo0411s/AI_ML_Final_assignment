# scripts/p2_create_dataset.py (KNN 지도학습용 5클래스 데이터셋 생성 - punch 반영)

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# 직접 정리한 클래스 폴더 경로 (by_class를 검수해 쓸 경우 아래 주석으로 교체)
INPUT_DIR = ROOT / "data" / "raw_keypoints"
# INPUT_DIR = ROOT / "data" / "clustered_clips" / "by_class"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

# 고정 5클래스 라벨 ID (idle 폴더가 없어도 labels.json에 항상 포함됨)
CLASSES = ["punch", "defense", "dodge", "idle", "kick"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_keypoints(path):
    """
    Return:
        motion: (T, 33, 3) float32
        frame_ids: (T,) int64
    """
    if path.suffix == ".npy":
        motion = np.load(path)
        if motion.ndim != 3 or motion.shape[1:] != (33, 3):
            raise ValueError(f"Invalid processed data shape: {motion.shape}")
        if len(motion) == 0:
            return None, None
        frame_ids = np.arange(len(motion), dtype=np.int64)
        return motion.astype(np.float32), frame_ids

    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            if "data" not in npz:
                raise ValueError(f"Missing 'data' key in npz file: {path}")
            data = npz["data"]
        if len(data) == 0:
            return None, None

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"],
        )

        pts_seq = []
        frame_ids = []
        for frame_id, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
            if pts.shape != (33, 3):
                continue
            pts_seq.append(pts)
            frame_ids.append(int(round(float(frame_id))))

        if not pts_seq:
            return None, None

        return np.asarray(pts_seq, dtype=np.float32), np.asarray(
            frame_ids, dtype=np.int64
        )

    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def create_sequences(motion, frame_ids):
    sequences = []
    frame_ranges = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start : start + SEQ_LENGTH]
        if not np.isfinite(clip).all():
            continue
        sequences.append(clip.reshape(SEQ_LENGTH, 99).astype(np.float32))
        frame_ranges.append(
            (int(frame_ids[start]), int(frame_ids[start + SEQ_LENGTH - 1]))
        )

    return sequences, frame_ranges


def split_video_paths(paths, rng, class_name):
    """
    영상 파일 단위로 train/val 분할 (동일 영상 윈도우 누수 방지).
    영상이 1개뿐인 클래스는 오류 없이 train에만 넣고 안내 출력.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        print(
            f"  [Notice] '{class_name}' 클래스 영상이 1개뿐이라 train에만 포함합니다."
        )
        return paths, []

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    all_subdirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    class_dirs = [p for p in all_subdirs if p.name.lower() in CLASS_TO_ID]
    ignored_dirs = [p.name for p in all_subdirs if p.name.lower() not in CLASS_TO_ID]

    if ignored_dirs:
        print(
            f"[Notice] 클래스명({CLASSES})과 일치하지 않아 제외된 폴더: {ignored_dirs}"
        )

    if not class_dirs:
        raise RuntimeError(
            f"No valid class folders ({CLASSES}) found inside {INPUT_DIR}.\n"
            "클립들을 punch/, defense/, dodge/, kick/ (선택: idle/) 폴더에 넣고 실행하거나 "
            "INPUT_DIR을 검수 완료된 폴더 경로로 변경하세요."
        )

    found_names = {d.name.lower() for d in class_dirs}
    if "idle" not in found_names:
        print(
            "[Notice] idle/ 폴더가 없습니다. KNN 거리·확률 임계값 폴백으로 "
            "4개 핵심 동작 외 자세를 idle로 판정합니다. (걷기·대기 영상이 있다면 추가 권장)"
        )

    X_train, y_train, meta_train = [], [], []
    X_val, y_val, meta_val = [], [], []

    for class_dir in class_dirs:
        cls_name = class_dir.name.lower()
        label = CLASS_TO_ID[cls_name]

        paths = sorted(
            set(class_dir.rglob("*.npz")) | set(class_dir.rglob("*.npy"))
        )
        if not paths:
            print(f"\nClass: {cls_name} -> 파일 없음, 건너뜀")
            continue

        train_paths, val_paths = split_video_paths(paths, rng, cls_name)

        print(f"\nClass: {cls_name} (id={label})")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [("train", train_paths), ("val", val_paths)]:
            for path in selected_paths:
                motion, frame_ids = load_raw_keypoints(path)
                if motion is None:
                    print(f"  [{split}] Skipped (empty/invalid): {path.name}")
                    continue

                sequences, frame_ranges = create_sequences(motion, frame_ids)
                if not sequences:
                    print(
                        f"  [{split}] Skipped (shorter than {SEQ_LENGTH} valid frames): "
                        f"{path.name}"
                    )
                    continue

                rel_path = str(path.relative_to(ROOT)).replace("\\", "/")
                for seq, (start_f, end_f) in zip(sequences, frame_ranges):
                    item = {
                        "split": split,
                        "class_name": cls_name,
                        "label": int(label),
                        "video_name": path.stem,
                        "video_path": rel_path,
                        "start_frame": start_f,
                        "end_frame": end_f,
                    }
                    if split == "train":
                        X_train.append(seq)
                        y_train.append(label)
                        meta_train.append(item)
                    else:
                        X_val.append(seq)
                        y_val.append(label)
                        meta_val.append(item)

                print(
                    f"  [{split}] Loaded {len(sequences)} sequences <- {path.name}"
                )

    if not X_train:
        raise RuntimeError(
            "No valid training sequences were created. Check video lengths or SEQ_LENGTH."
        )

    X_train_arr = np.asarray(X_train, dtype=np.float32)
    y_train_arr = np.asarray(y_train, dtype=np.int64)
    X_val_arr = (
        np.asarray(X_val, dtype=np.float32)
        if X_val
        else np.empty((0, SEQ_LENGTH, 99), dtype=np.float32)
    )
    y_val_arr = (
        np.asarray(y_val, dtype=np.int64)
        if y_val
        else np.empty((0,), dtype=np.int64)
    )

    X_all_arr = (
        np.concatenate([X_train_arr, X_val_arr], axis=0)
        if len(X_val_arr) > 0
        else X_train_arr.copy()
    )
    y_all_arr = (
        np.concatenate([y_train_arr, y_val_arr], axis=0)
        if len(y_val_arr) > 0
        else y_train_arr.copy()
    )
    meta_all = meta_train + meta_val

    np.save(OUTPUT_DIR / "X_train.npy", X_train_arr)
    np.save(OUTPUT_DIR / "y_train.npy", y_train_arr)
    np.save(OUTPUT_DIR / "X_val.npy", X_val_arr)
    np.save(OUTPUT_DIR / "y_val.npy", y_val_arr)
    np.save(OUTPUT_DIR / "X_all.npy", X_all_arr)
    np.save(OUTPUT_DIR / "y_all.npy", y_all_arr)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(CLASS_TO_ID, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "meta_train.json", "w", encoding="utf-8") as f:
        json.dump(meta_train, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "meta_val.json", "w", encoding="utf-8") as f:
        json.dump(meta_val, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "meta_all.json", "w", encoding="utf-8") as f:
        json.dump(meta_all, f, indent=2, ensure_ascii=False)

    dataset_config = {
        "seq_length": SEQ_LENGTH,
        "stride": STRIDE,
        "val_ratio": VAL_RATIO,
        "seed": SEED,
        "input_dir": str(INPUT_DIR.relative_to(ROOT)).replace("\\", "/"),
        "num_train_sequences": int(len(X_train_arr)),
        "num_val_sequences": int(len(X_val_arr)),
    }
    with open(OUTPUT_DIR / "dataset_config.json", "w", encoding="utf-8") as f:
        json.dump(dataset_config, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train_arr.shape, "| y_train:", y_train_arr.shape)
    print("X_val:  ", X_val_arr.shape, "| y_val:  ", y_val_arr.shape)
    print("Labels: ", CLASS_TO_ID)
    print("\nSequence counts per class:")
    train_cnt = np.bincount(y_train_arr, minlength=len(CLASSES))
    val_cnt = (
        np.bincount(y_val_arr, minlength=len(CLASSES))
        if len(y_val_arr) > 0
        else np.zeros(len(CLASSES), dtype=np.int64)
    )
    empty_classes = []
    for name, idx in CLASS_TO_ID.items():
        print(f"  {name:7s}: train={train_cnt[idx]:4d}, val={val_cnt[idx]:4d}")
        if train_cnt[idx] == 0:
            empty_classes.append(name)

    if empty_classes:
        print(
            f"\n[Warn] 학습 시퀀스가 0개인 클래스가 있습니다: {empty_classes}\n"
            f"  -> {INPUT_DIR} 아래 해당 폴더명, 파일(.npz/.npy) 존재 여부, "
            f"SEQ_LENGTH({SEQ_LENGTH}) 이상 프레임 여부를 확인하세요."
        )


if __name__ == "__main__":
    build_dataset()