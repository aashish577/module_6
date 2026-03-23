
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import bilinear_sample_flow, ensure_dir, flow_to_color, read_json


def pick_sparse_points(frame_gray: np.ndarray, max_corners: int = 30) -> np.ndarray:
    pts = cv2.goodFeaturesToTrack(frame_gray, maxCorners=max_corners, qualityLevel=0.01, minDistance=15, blockSize=7)
    if pts is None:
        return np.zeros((0, 2), dtype=np.float32)
    return pts.reshape(-1, 2)


def save_flow_sample(video_path: Path, frame_idx: int, out_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for _ in range(frame_idx + 1):
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Video {video_path} is shorter than expected.")
        frames.append(frame)
    cap.release()
    prev = cv2.cvtColor(frames[frame_idx - 1], cv2.COLOR_BGR2GRAY)
    curr = cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    color = flow_to_color(flow)
    panel = np.hstack([frames[frame_idx], color, cv2.addWeighted(frames[frame_idx], 0.55, color, 0.45, 0)])
    cv2.putText(panel, "current frame | optical flow color | overlay", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), panel)


def analyze_video(
    video_path: Path,
    output_dir: Path,
    out_prefix: str,
    validation_frame0: int,
    validation_frame1: int,
    gt_validation_path: Optional[Path] = None,
    gt_key: Optional[str] = None,
) -> dict:
    output_dir = ensure_dir(output_dir)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    ret, prev_frame = cap.read()
    if not ret:
        raise RuntimeError(f"Could not read: {video_path}")
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vis_writer = cv2.VideoWriter(str(output_dir / f"{out_prefix}_flow.mp4"), fourcc, fps, (prev_frame.shape[1], prev_frame.shape[0]))

    idx = 0
    mean_mags = []
    flow_pair = None
    frame_pair_prev = None
    frame_pair_next = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2)
        mean_mags.append(float(mag.mean()))
        vis = flow_to_color(flow)
        overlay = cv2.addWeighted(frame, 0.55, vis, 0.45, 0)
        cv2.putText(
            overlay,
            f"Frame {idx+1}->{idx+2}   mean|v|={mag.mean():.3f}px",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        vis_writer.write(overlay)
        if idx == validation_frame0:
            flow_pair = flow.copy()
            frame_pair_prev = prev_frame.copy()
            frame_pair_next = frame.copy()
        prev_gray = gray
        prev_frame = frame
        idx += 1

    vis_writer.release()
    cap.release()

    if flow_pair is None or frame_pair_prev is None or frame_pair_next is None:
        raise RuntimeError("Validation frame pair could not be extracted from the video.")

    gt_points = None
    gt_points_next = None
    if gt_validation_path and gt_validation_path.exists() and gt_key:
        gt = read_json(gt_validation_path)
        if video_path.stem in gt and str(validation_frame0) in gt[video_path.stem] and str(validation_frame1) in gt[video_path.stem]:
            gt_points = np.array(gt[video_path.stem][str(validation_frame0)][gt_key], dtype=np.float32)
            gt_points_next = np.array(gt[video_path.stem][str(validation_frame1)][gt_key], dtype=np.float32)

    if gt_points is None:
        pts0 = pick_sparse_points(cv2.cvtColor(frame_pair_prev, cv2.COLOR_BGR2GRAY))
        if len(pts0) == 0:
            raise RuntimeError("No validation points could be found.")
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            cv2.cvtColor(frame_pair_prev, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(frame_pair_next, cv2.COLOR_BGR2GRAY),
            pts0.reshape(-1, 1, 2),
            None,
        )
        status = status.reshape(-1).astype(bool)
        gt_points = pts0[status]
        gt_points_next = pts1.reshape(-1, 2)[status]
    else:
        gt_points = gt_points.reshape(-1, 2)
        gt_points_next = gt_points_next.reshape(-1, 2)

    vis_img = frame_pair_prev.copy()
    rows = []
    for i, (p0, p1) in enumerate(zip(gt_points, gt_points_next), start=1):
        u, v = bilinear_sample_flow(flow_pair, float(p0[0]), float(p0[1]))
        pred = np.array([p0[0] + u, p0[1] + v], dtype=np.float32)
        err = float(np.linalg.norm(pred - p1))
        rows.append([i, p0[0], p0[1], float(u), float(v), pred[0], pred[1], p1[0], p1[1], err])

        cv2.circle(vis_img, tuple(np.round(p0).astype(int)), 4, (0, 255, 255), -1)
        cv2.circle(vis_img, tuple(np.round(pred).astype(int)), 5, (0, 0, 255), 2)
        cv2.circle(vis_img, tuple(np.round(p1).astype(int)), 5, (0, 255, 0), 2)
        cv2.arrowedLine(vis_img, tuple(np.round(p0).astype(int)), tuple(np.round(pred).astype(int)), (0, 0, 255), 2, tipLength=0.25)

    cv2.putText(vis_img, "yellow=start, red=predicted, green=actual", (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.imwrite(str(output_dir / f"{out_prefix}_validation.png"), vis_img)

    df = pd.DataFrame(rows, columns=["point_id", "x_t", "y_t", "u", "v", "x_pred", "y_pred", "x_actual", "y_actual", "error_px"])
    df.to_csv(output_dir / f"{out_prefix}_validation.csv", index=False)

    plt.figure(figsize=(9, 3.2))
    plt.plot(mean_mags)
    plt.xlabel("Frame pair index")
    plt.ylabel("Mean flow magnitude (px)")
    plt.title(f"{out_prefix}: average dense optical-flow magnitude over time")
    plt.tight_layout()
    plt.savefig(output_dir / f"{out_prefix}_flow_stats.png", dpi=160)
    plt.close()

    save_flow_sample(video_path, validation_frame1, output_dir / f"{out_prefix}_flow_sample.png")

    return {
        "video": str(video_path),
        "mean_flow_magnitude": float(np.mean(mean_mags)) if mean_mags else 0.0,
        "max_mean_flow_magnitude": float(np.max(mean_mags)) if mean_mags else 0.0,
        "validation_mean_error_px": float(df["error_px"].mean()),
        "validation_max_error_px": float(df["error_px"].max()),
        "num_validation_points": int(len(df)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute dense optical flow, visualizations, and tracking validation.")
    parser.add_argument("--video1", type=Path, required=True)
    parser.add_argument("--video2", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs") / "partA")
    parser.add_argument("--gt-json", type=Path, default=None, help="Optional ground-truth validation JSON for synthetic demo videos.")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output)
    summaries = []

    gt1_key = "rectangle_corners" if args.gt_json and args.video1.stem == "video_translation_motion" else None
    gt2_key = "square_corners" if args.gt_json and args.video2.stem == "video_rotation_motion" else None

    summaries.append(analyze_video(args.video1, output_dir, "video1", 150, 151, args.gt_json, gt1_key))
    summaries.append(analyze_video(args.video2, output_dir, "video2", 180, 181, args.gt_json, gt2_key))

    pd.DataFrame(summaries).to_csv(output_dir / "partA_summary.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
