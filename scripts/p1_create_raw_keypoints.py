# scripts/p1_create_raw_keypoints.py
# split_videos 내 테스트 mp4 -> test_keypoints(.npz) 읽기 전용 변환 + 유튜브/로컬 분리 모드 겸용

import os
import re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
SPLIT_VIDEO_DIR = os.path.join(ROOT, "data", "split_videos")

# ---------------------------------------------------------
# 실행 모드 설정
# ---------------------------------------------------------
# True : 아래 SPLIT_TEST_SOURCE_DIR의 test .mp4를 읽기 전용으로 읽어 test_keypoints/에 .npz 저장
# False: 기존 유튜브 다운로드 및 LOCAL_TEST_VIDEOS 자동 분리 모드 실행
CONVERT_SPLIT_TEST_TO_NPZ = True

# 추려 둔 테스트 .mp4가 들어 있는 폴더 경로
# - 이전 자동 분리 경로 그대로 사용: os.path.join(SPLIT_VIDEO_DIR, "test")
# - 별도 폴더(예: split_videos/test_selected)에 모은 경우: os.path.join(SPLIT_VIDEO_DIR, "test_selected")
# - split_videos/ 바로 아래에 둔 경우: SPLIT_VIDEO_DIR
SPLIT_TEST_SOURCE_DIR = os.path.join(SPLIT_VIDEO_DIR, "test")

# 공통 옵션
OVERWRITE_EXISTING = False     # False: 이미 있는 .npz 건너뜀 (같은 이름 mp4를 교체했으면 True)
MIN_KEYPOINT_VISIBILITY = 0.0  # 0.0: 감지된 전체 프레임 저장 (노이즈 제외 시 0.25 권장)

# False 모드(유튜브/로컬 자동 분리) 옵션
AUTO_SPLIT_TRAIN = False
SAVE_SPLIT_VIDEOS = False
AUTO_SPLIT_TEST = True
SAVE_SPLIT_TEST_VIDEOS = True

# 자동 동작 분리 하이퍼파라미터
ENABLE_SCENE_CUT = True
SCENE_CUT_THRESH = 0.55
SCENE_MAD_THRESH = 25.0

MAX_GAP_FRAMES = 8
MIN_SEGMENT_FRAMES = 30        # p2/p3/p4의 SEQ_LENGTH(기본 30) 기준
WINDOW_SEC = 0.4
SMOOTH_KERNEL = 5

POS_WEIGHT = 1.0
ANG_WEIGHT = 1.0
SPD_WEIGHT = 1.0
CHANGE_THRESHOLD = 1.6
MIN_PROMINENCE = 0.45

KEY_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
ANGLE_TRIPLETS = [
    (11, 13, 15),  # left elbow
    (12, 14, 16),  # right elbow
    (23, 11, 13),  # left shoulder
    (24, 12, 14),  # right shoulder
    (11, 23, 25),  # left hip
    (12, 24, 26),  # right hip
    (23, 25, 27),  # left knee
    (24, 26, 28),  # right knee
]


def create_pose_model():
    mp_pose = mp.solutions.pose
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def sanitize_filename(title):
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", title)
    cleaned = cleaned.replace(" ", "_").strip(" ._")
    return cleaned if cleaned else "video"


def download_youtube(url):
    yt = YouTube(url)
    name = sanitize_filename(yt.title)
    filepath = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")

    if not OVERWRITE_EXISTING and os.path.exists(filepath):
        print(f"[Skip download] Already exists -> {filepath}")
        return filepath, name

    stream = (
        yt.streams.filter(file_extension="mp4", progressive=True)
        .order_by("resolution")
        .desc()
        .first()
    )
    if stream is None:
        stream = yt.streams.filter(file_extension="mp4").first()
    if stream is None:
        raise RuntimeError(f"No MP4 stream available for URL: {url}")

    stream.download(output_path=RAW_VIDEO_DIR, filename=f"{name}.mp4")
    print(f"Downloaded -> {filepath}")
    return filepath, name


def compute_frame_signature(bgr_frame):
    small = cv2.resize(bgr_frame, (160, 90))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist, gray


def smooth_array(arr, kernel_size):
    if kernel_size <= 1 or len(arr) < 3:
        return arr.astype(np.float32, copy=True)
    if kernel_size % 2 == 0:
        kernel_size += 1
    k = min(kernel_size, len(arr) if len(arr) % 2 == 1 else len(arr) - 1)
    if k <= 1:
        return arr.astype(np.float32, copy=True)

    pad = k // 2
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    out = np.empty_like(arr, dtype=np.float32)
    for d in range(arr.shape[1]):
        out[:, d] = np.convolve(padded[:, d], kernel, mode="valid")
    return out


def extract_frame_features(block_pts, block_frames, fps):
    hip_center = 0.5 * (block_pts[:, 23:24, :] + block_pts[:, 24:25, :])
    centered = block_pts - hip_center

    shoulder_center = 0.5 * (centered[:, 11, :] + centered[:, 12, :])
    torso_len = np.linalg.norm(shoulder_center, axis=-1)
    scale = float(np.median(torso_len))
    if scale < 1e-4 or not np.isfinite(scale):
        scale = 1.0
    norm_pts = centered / scale

    key_pts = norm_pts[:, KEY_JOINTS, :]
    pos_raw = key_pts.reshape(len(block_pts), -1)

    angles = []
    for a, b, c in ANGLE_TRIPLETS:
        v1 = norm_pts[:, a, :] - norm_pts[:, b, :]
        v2 = norm_pts[:, c, :] - norm_pts[:, b, :]
        denom = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
        cos_ang = np.sum(v1 * v2, axis=-1) / np.maximum(denom, 1e-8)
        angles.append(np.arccos(np.clip(cos_ang, -1.0, 1.0)))
    ang_raw = np.stack(angles, axis=1).astype(np.float32)

    spd_raw = np.zeros((len(block_pts), len(KEY_JOINTS)), dtype=np.float32)
    if len(block_pts) >= 2:
        dt = np.maximum(1, np.diff(block_frames)).astype(np.float32) / float(fps)
        diff = key_pts[1:] - key_pts[:-1]
        spd_raw[1:] = np.linalg.norm(diff, axis=-1) / dt[:, None]
        spd_raw[0] = spd_raw[1]

    pos_feat = smooth_array(pos_raw, SMOOTH_KERNEL)
    ang_feat = smooth_array(ang_raw, SMOOTH_KERNEL)
    spd_feat = smooth_array(spd_raw, SMOOTH_KERNEL)

    return pos_feat, ang_feat, spd_feat


def split_into_contiguous_blocks(frame_ids, pts_arr, vis_arr, scene_cut_frames):
    n = len(frame_ids)
    if n == 0:
        return []

    blocks = []
    start = 0
    block_start_reason = "video_start"
    cut_ptr = 0
    n_cuts = len(scene_cut_frames)

    for i in range(1, n):
        prev_f = int(frame_ids[i - 1])
        curr_f = int(frame_ids[i])

        while cut_ptr < n_cuts and scene_cut_frames[cut_ptr] <= prev_f:
            cut_ptr += 1
        has_cut = cut_ptr < n_cuts and scene_cut_frames[cut_ptr] <= curr_f
        has_gap = (curr_f - prev_f) > MAX_GAP_FRAMES

        if has_cut or has_gap:
            reason = "scene_cut" if has_cut else "tracking_gap"
            blocks.append(
                {
                    "frames": frame_ids[start:i],
                    "pts": pts_arr[start:i],
                    "vis": vis_arr[start:i],
                    "start_reason": block_start_reason,
                    "end_reason": reason,
                }
            )
            start = i
            block_start_reason = reason

    blocks.append(
        {
            "frames": frame_ids[start:n],
            "pts": pts_arr[start:n],
            "vis": vis_arr[start:n],
            "start_reason": block_start_reason,
            "end_reason": "video_end",
        }
    )
    return blocks


def find_change_points(block_pts, block_frames, fps):
    L = len(block_pts)
    if L < 2 * MIN_SEGMENT_FRAMES:
        return []

    win = max(6, int(round(fps * WINDOW_SEC)))
    win = min(win, max(4, (L // 2) - 1))
    if L < 2 * win + 1:
        return []

    pos_feat, ang_feat, spd_feat = extract_frame_features(
        block_pts, block_frames, fps
    )

    def window_rms_diff(arr):
        cs = np.vstack(
            [np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr, axis=0)]
        )
        t = np.arange(win, L - win + 1)
        left_mean = (cs[t] - cs[t - win]) / float(win)
        right_mean = (cs[t + win] - cs[t]) / float(win)
        return np.linalg.norm(right_mean - left_mean, axis=1) / np.sqrt(arr.shape[1])

    d_pos = window_rms_diff(pos_feat)
    d_ang = window_rms_diff(ang_feat)
    d_spd = window_rms_diff(spd_feat)

    novelty = (
        POS_WEIGHT * (d_pos / 0.25)
        + ANG_WEIGHT * (d_ang / 0.50)
        + SPD_WEIGHT * (d_spd / 1.00)
    ).astype(np.float32)

    if len(novelty) < 3:
        return []

    novelty = smooth_array(novelty[:, None], 5)[:, 0]

    prev_n = novelty[:-2]
    curr_n = novelty[1:-1]
    next_n = novelty[2:]
    local_max_mask = (
        (curr_n >= CHANGE_THRESHOLD)
        & (curr_n >= prev_n)
        & (curr_n >= next_n)
        & ((curr_n > prev_n) | (curr_n > next_n))
    )
    cand_k = np.where(local_max_mask)[0] + 1

    search_r = max(win, MIN_SEGMENT_FRAMES)
    scored_candidates = []
    for k in cand_k:
        t = int(k + win)
        if t < MIN_SEGMENT_FRAMES or (L - t) < MIN_SEGMENT_FRAMES:
            continue
        left_min = float(novelty[max(0, k - search_r) : k].min())
        right_min = float(novelty[k + 1 : min(len(novelty), k + search_r + 1)].min())
        prominence = float(novelty[k] - max(left_min, right_min))
        if prominence >= MIN_PROMINENCE:
            scored_candidates.append((float(novelty[k]), t))

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    accepted = [0, L]
    for _, t in scored_candidates:
        if all(abs(t - b) >= MIN_SEGMENT_FRAMES for b in accepted):
            accepted.append(t)

    accepted.sort()
    return accepted[1:-1]


def save_segment_npz(seg_pts, seg_vis, out_path):
    """
    p2_create_dataset.py / p4_predict.py 호환 포맷:
    key='data', columns=[frame(0..T-1), landmark(0..32), x, y, z, visibility]
    """
    T = len(seg_pts)
    frames = np.repeat(np.arange(T, dtype=np.float64), 33)[:, None]
    landmarks = np.tile(np.arange(33, dtype=np.float64), T)[:, None]
    xyz = seg_pts.reshape(T * 33, 3).astype(np.float64)
    vis = seg_vis.reshape(T * 33, 1).astype(np.float64)
    data = np.concatenate([frames, landmarks, xyz, vis], axis=1)
    np.savez(out_path, data=data)


def export_split_videos(video_path, segments, out_video_dir, clean_prefix=None):
    if not segments:
        return
    os.makedirs(out_video_dir, exist_ok=True)

    if clean_prefix:
        for fname in os.listdir(out_video_dir):
            if fname.startswith(f"{clean_prefix}_seg") and fname.endswith(".mp4"):
                os.remove(os.path.join(out_video_dir, fname))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Warn] Cannot reopen video for clip export: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or not np.isfinite(fps):
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    seg_idx = 0
    writer = None
    frame_idx = 0

    try:
        while seg_idx < len(segments):
            ret, frame = cap.read()
            if not ret:
                break

            seg = segments[seg_idx]
            if frame_idx == seg["orig_start"]:
                mp4_path = os.path.join(out_video_dir, f"{seg['seg_name']}.mp4")
                candidate_writer = cv2.VideoWriter(
                    mp4_path, fourcc, fps, (width, height)
                )
                if candidate_writer.isOpened():
                    writer = candidate_writer
                    seg["video_clip"] = mp4_path
                else:
                    candidate_writer.release()
                    print(f"[Warn] Failed to open VideoWriter for: {mp4_path}")

            if writer is not None and seg["orig_start"] <= frame_idx <= seg["orig_end"]:
                writer.write(frame)

            if frame_idx == seg["orig_end"]:
                if writer is not None:
                    writer.release()
                    writer = None
                seg_idx += 1

            frame_idx += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()


def extract_3d_keypoints(
    video_path,
    dir_path=RAW_KEYPOINT_DIR,
    name="Data",
    auto_split=False,
    save_split_videos=False,
    split_video_subdir="",
):
    os.makedirs(dir_path, exist_ok=True)

    if auto_split:
        video_out_dir = os.path.join(dir_path, name)
        summary_csv = os.path.join(video_out_dir, "segments.csv")
        if (
            not OVERWRITE_EXISTING
            and os.path.isdir(video_out_dir)
            and os.path.exists(summary_csv)
        ):
            existing_npz = sorted(
                os.path.join(video_out_dir, f)
                for f in os.listdir(video_out_dir)
                if f.startswith(f"{name}_seg") and f.endswith(".npz")
            )
            if existing_npz:
                print(
                    f"[Skip extract] Already split ({len(existing_npz)} segments) -> {video_out_dir}"
                )
                return existing_npz
    else:
        out_path = os.path.join(dir_path, f"{name}.npz")
        if not OVERWRITE_EXISTING and os.path.exists(out_path):
            print(f"[Skip extract] Already exists -> {out_path}")
            return [out_path]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or not np.isfinite(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_ids = []
    pts_list = []
    vis_list = []
    scene_cut_frames = []

    prev_hist = None
    prev_gray = None
    frame_idx = 0

    pose_model = create_pose_model()
    pbar = tqdm(
        total=total_frames if total_frames > 0 else None,
        desc=f"Extracting {name[:25]}",
        ascii=True,           # unicode 막대 -> ASCII 막대로 변경
        dynamic_ncols=False,  # 윈도우 콘솔 버그 방지
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if auto_split and ENABLE_SCENE_CUT:
                hist, gray = compute_frame_signature(frame)
                if prev_hist is not None:
                    hist_dist = cv2.compareHist(
                        prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA
                    )
                    mad = float(
                        np.mean(
                            np.abs(
                                gray.astype(np.float32)
                                - prev_gray.astype(np.float32)
                            )
                        )
                    )
                    if hist_dist >= SCENE_CUT_THRESH and mad >= SCENE_MAD_THRESH:
                        scene_cut_frames.append(frame_idx)
                prev_hist, prev_gray = hist, gray

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks:
                lms = res.pose_world_landmarks.landmark
                if len(lms) == 33:
                    pts = np.array(
                        [[lm.x, -lm.y, lm.z] for lm in lms], dtype=np.float32
                    )
                    vis = np.array([lm.visibility for lm in lms], dtype=np.float32)

                    if (
                        MIN_KEYPOINT_VISIBILITY <= 0.0
                        or float(vis[KEY_JOINTS].mean()) >= MIN_KEYPOINT_VISIBILITY
                    ):
                        frame_ids.append(frame_idx)
                        pts_list.append(pts)
                        vis_list.append(vis)

            frame_idx += 1
            pbar.update(1)
    finally:
        cap.release()
        pbar.close()
        pose_model.close()

    if not pts_list:
        print(f"[Skip] No valid pose detected -> {video_path}")
        return []

    frame_ids_arr = np.asarray(frame_ids, dtype=np.int64)
    pts_arr = np.asarray(pts_list, dtype=np.float32)
    vis_arr = np.asarray(vis_list, dtype=np.float32)

    if not auto_split:
        out_path = os.path.join(dir_path, f"{name}.npz")
        save_segment_npz(pts_arr, vis_arr, out_path)
        warn = (
            f" [Warn: {MIN_SEGMENT_FRAMES}프레임 미만이라 p4 추론 시 길이 오류가 날 수 있음]"
            if len(pts_arr) < MIN_SEGMENT_FRAMES
            else ""
        )
        print(f"Saved 3D keypoints -> {out_path} ({len(pts_arr)} frames){warn}")
        return [out_path]

    blocks = split_into_contiguous_blocks(
        frame_ids_arr, pts_arr, vis_arr, scene_cut_frames
    )

    video_out_dir = os.path.join(dir_path, name)
    os.makedirs(video_out_dir, exist_ok=True)
    if OVERWRITE_EXISTING:
        for fname in os.listdir(video_out_dir):
            if fname.startswith(f"{name}_seg") and fname.endswith(".npz"):
                os.remove(os.path.join(video_out_dir, fname))

    segments = []
    saved_paths = []
    seg_counter = 0

    for block in blocks:
        b_frames = block["frames"]
        b_pts = block["pts"]
        b_vis = block["vis"]
        b_len = len(b_pts)

        if b_len < MIN_SEGMENT_FRAMES:
            continue

        cuts = find_change_points(b_pts, b_frames, fps)
        bounds = [0] + cuts + [b_len]

        for i in range(len(bounds) - 1):
            s, e = bounds[i], bounds[i + 1]
            seg_len = e - s
            if seg_len < MIN_SEGMENT_FRAMES:
                continue

            seg_frames = b_frames[s:e]
            seg_pts = b_pts[s:e]
            seg_vis = b_vis[s:e]

            orig_start = int(seg_frames[0])
            orig_end = int(seg_frames[-1])
            seg_name = f"{name}_seg{seg_counter:03d}_f{orig_start:04d}-{orig_end:04d}"
            npz_path = os.path.join(video_out_dir, f"{seg_name}.npz")
            save_segment_npz(seg_pts, seg_vis, npz_path)

            _, _, seg_spd = extract_frame_features(seg_pts, seg_frames, fps)
            start_reason = block["start_reason"] if i == 0 else "change_point"
            end_reason = (
                block["end_reason"] if i == len(bounds) - 2 else "change_point"
            )

            segments.append(
                {
                    "seg_name": seg_name,
                    "orig_start": orig_start,
                    "orig_end": orig_end,
                    "start_sec": round(orig_start / fps, 3),
                    "end_sec": round(orig_end / fps, 3),
                    "num_detected_frames": int(seg_len),
                    "duration_sec": round((orig_end - orig_start + 1) / fps, 3),
                    "avg_speed": round(float(seg_spd.mean()), 4),
                    "start_reason": start_reason,
                    "end_reason": end_reason,
                    "npz_path": npz_path,
                    "video_clip": "",
                }
            )
            saved_paths.append(npz_path)
            seg_counter += 1

    if not segments:
        print(
            f"[Notice] No segment >= {MIN_SEGMENT_FRAMES} frames found for {name}."
        )
        return []

    if save_split_videos:
        out_video_dir = (
            os.path.join(SPLIT_VIDEO_DIR, split_video_subdir, name)
            if split_video_subdir
            else os.path.join(SPLIT_VIDEO_DIR, name)
        )
        export_split_videos(
            video_path,
            segments,
            out_video_dir,
            clean_prefix=name if OVERWRITE_EXISTING else None,
        )

    summary_csv = os.path.join(video_out_dir, "segments.csv")
    pd.DataFrame(segments).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print(
        f"Auto-split complete ({len(segments)} segments, "
        f"scene_cuts={len(scene_cut_frames)}) -> {video_out_dir}"
    )
    print(f"Segment summary CSV -> {summary_csv}")
    return saved_paths


def list_split_video_info():
    split_root = Path(SPLIT_VIDEO_DIR)
    if not split_root.is_dir():
        return [], []
    subdirs = sorted(p.name for p in split_root.iterdir() if p.is_dir())
    mp4s = sorted(
        str(p.relative_to(split_root)).replace("\\", "/")
        for p in split_root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".mp4"
    )
    return subdirs, mp4s


def convert_split_test_to_npz():
    """
    SPLIT_TEST_SOURCE_DIR 내부의 테스트 .mp4 파일을 읽기 전용으로 읽어
    상대 폴더 구조를 유지한 채 data/test_keypoints/에 .npz로 저장.
    data/split_videos/ 폴더는 절대 생성·수정·삭제하지 않음.
    """
    src_root = Path(SPLIT_TEST_SOURCE_DIR)
    if not src_root.is_dir():
        print(f"[Error] 테스트 영상 폴더를 찾을 수 없습니다: {src_root}")
        subdirs, _ = list_split_video_info()
        if subdirs:
            print(f"  data/split_videos/ 내 하위 폴더: {subdirs}")
        print("  SPLIT_TEST_SOURCE_DIR 값을 실제 test mp4 폴더 경로로 수정하세요.")
        return

    mp4_paths = sorted(
        p for p in src_root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".mp4"
    )
    if not mp4_paths:
        print(f"[Notice] {src_root} 안에 .mp4 파일이 없습니다.")
        _, all_mp4s = list_split_video_info()
        if all_mp4s:
            print(f"  data/split_videos/ 내 .mp4 예시 (최대 10개): {all_mp4s[:10]}")
        return

    os.makedirs(RAW_TEST_DIR, exist_ok=True)
    print(
        f"Found {len(mp4_paths)} test mp4 files in {src_root} (READ-ONLY) "
        f"-> saving .npz to {RAW_TEST_DIR}"
    )

    saved, skipped, failed = 0, 0, 0
    for mp4_path in mp4_paths:
        rel_dir = mp4_path.parent.relative_to(src_root)
        out_dir = Path(RAW_TEST_DIR) / rel_dir
        out_npz = out_dir / f"{mp4_path.stem}.npz"

        if not OVERWRITE_EXISTING and out_npz.exists():
            skipped += 1
            print(f"[Skip] Already exists -> {out_npz}")
            continue

        try:
            res = extract_3d_keypoints(
                str(mp4_path),
                dir_path=str(out_dir),
                name=mp4_path.stem,
                auto_split=False,         # 이미 추려 둔 테스트 클립 재분할 방지
                save_split_videos=False,  # split_videos/ 수정·갱신 방지
            )
            if res:
                saved += 1
            else:
                failed += 1
        except Exception as e:
            failed += 1
            print(f"[Error] Failed to process {mp4_path}: {e}")

    print(
        f"\nDone (split_videos untouched): "
        f"saved={saved}, skipped={skipped}, failed/empty={failed}"
    )


def list_raw_videos():
    if not os.path.isdir(RAW_VIDEO_DIR):
        return []
    return sorted(
        f for f in os.listdir(RAW_VIDEO_DIR)
        if os.path.isfile(os.path.join(RAW_VIDEO_DIR, f))
        and f.lower().endswith(".mp4")
    )


def main():
    # 0) split_videos/test/ 안의 테스트 mp4 -> test_keypoints/*.npz 변환 모드
    if CONVERT_SPLIT_TEST_TO_NPZ:
        convert_split_test_to_npz()
        return

    os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
    os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
    os.makedirs(RAW_TEST_DIR, exist_ok=True)

    # 1) 학습용 유튜브 URL
    class_urls = {
        "attack": [],
        "defense": [],
        "dodge": [],
        "idle": [],
        "kick": [],
    }

    # 2) data/raw_videos/ 안에 저장해 둔 로컬 테스트 영상 파일명
    LOCAL_TEST_VIDEOS = []

    # 3) 유튜브 테스트 영상 URL
    test_url_list = []

    has_any_job = (
        any(class_urls.values())
        or bool(LOCAL_TEST_VIDEOS)
        or bool(test_url_list)
    )
    if not has_any_job:
        print("[Notice] 처리할 URL 또는 LOCAL_TEST_VIDEOS가 비어 있습니다.")
        available = list_raw_videos()
        if available:
            print(f"data/raw_videos/ 내 발견된 .mp4 ({len(available)}개):")
            for fname in available:
                print(f'  - "{fname}"')
        return

    for cls_name, urls in class_urls.items():
        if not urls:
            continue
        save_dir = os.path.join(RAW_KEYPOINT_DIR, cls_name)
        for url in urls:
            try:
                video_path, name = download_youtube(url)
                extract_3d_keypoints(
                    video_path,
                    dir_path=save_dir,
                    name=name,
                    auto_split=AUTO_SPLIT_TRAIN,
                    save_split_videos=SAVE_SPLIT_VIDEOS,
                    split_video_subdir=cls_name,
                )
            except Exception as e:
                print(f"[Error] Skipped {cls_name} URL ({url}): {e}")

    for entry in LOCAL_TEST_VIDEOS:
        video_path = entry if os.path.isabs(entry) else os.path.join(RAW_VIDEO_DIR, entry)
        if not os.path.isfile(video_path):
            print(f"[Error] 테스트 영상을 찾을 수 없습니다: {video_path}")
            continue

        try:
            stem = os.path.splitext(os.path.basename(video_path))[0]
            name = sanitize_filename(stem)
            extract_3d_keypoints(
                video_path,
                dir_path=RAW_TEST_DIR,
                name=name,
                auto_split=AUTO_SPLIT_TEST,
                save_split_videos=SAVE_SPLIT_TEST_VIDEOS,
                split_video_subdir="test",
            )
        except Exception as e:
            print(f"[Error] Skipped local test video ({entry}): {e}")

    for url in test_url_list:
        try:
            video_path, name = download_youtube(url)
            extract_3d_keypoints(
                video_path,
                dir_path=RAW_TEST_DIR,
                name=name,
                auto_split=AUTO_SPLIT_TEST,
                save_split_videos=SAVE_SPLIT_TEST_VIDEOS,
                split_video_subdir="test",
            )
        except Exception as e:
            print(f"[Error] Skipped test URL ({url}): {e}")


if __name__ == "__main__":
    main()