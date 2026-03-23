
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from common import write_json, ensure_dir


W, H = 640, 360
FPS = 10
NFRAMES = 300


def add_background(frame: np.ndarray) -> None:
    yy, xx = np.mgrid[0:H, 0:W]
    frame[:] = np.dstack(
        [
            (40 + 20 * np.sin(xx / 40)).astype(np.uint8),
            (50 + 30 * np.sin((xx + yy) / 55)).astype(np.uint8),
            (70 + 20 * np.cos(yy / 35)).astype(np.uint8),
        ]
    )
    for x in range(0, W, 40):
        cv2.line(frame, (x, 0), (x, H - 1), (30, 30, 30), 1)
    for y in range(0, H, 40):
        cv2.line(frame, (0, y), (W - 1, y), (30, 30, 30), 1)
    rng = np.random.default_rng(0)
    pts = rng.integers([0, 0], [W, H], size=(120, 2))
    for p in pts:
        cv2.circle(frame, tuple(map(int, p)), 1, (210, 210, 210), -1)


def write_video1(path: Path):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, FPS, (W, H))
    gt = {}
    for t in range(NFRAMES):
        frame = np.zeros((H, W, 3), np.uint8)
        add_background(frame)
        cv2.rectangle(frame, (0, 250), (W, H), (55, 55, 55), -1)
        for i in range(0, W, 80):
            x = (i + int(5 * t)) % (W + 80) - 40
            cv2.rectangle(frame, (x, 300), (x + 30, 308), (240, 240, 240), -1)

        rx = 40 + 1.6 * t
        ry = 180 + 12 * math.sin(2 * math.pi * t / 90)
        rw, rh = 120, 58
        x1, y1 = int(rx), int(ry)
        x2, y2 = int(rx + rw), int(ry + rh)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 120, 255), -1)
        cv2.rectangle(frame, (x1 + 12, y1 + 12), (x1 + 48, y1 + 30), (180, 220, 255), -1)
        cv2.rectangle(frame, (x1 + 58, y1 + 12), (x1 + 94, y1 + 30), (180, 220, 255), -1)
        cv2.line(frame, (x1 + 60, y1), (x1 + 60, y2), (10, 60, 150), 2)
        cv2.circle(frame, (x1 + 25, y2 + 2), 12, (20, 20, 20), -1)
        cv2.circle(frame, (x2 - 25, y2 + 2), 12, (20, 20, 20), -1)

        bx = 520 - 1.2 * t
        by = 70 + 0.55 * t + 12 * math.sin(2 * math.pi * t / 50)
        if by > 220:
            by = 220 - (by - 220)
        cv2.circle(frame, (int(bx), int(by)), 22, (80, 255, 120), -1)
        cv2.line(frame, (int(bx - 12), int(by - 12)), (int(bx + 12), int(by + 12)), (30, 120, 40), 2)
        cv2.line(frame, (int(bx + 12), int(by - 12)), (int(bx - 12), int(by + 12)), (30, 120, 40), 2)

        out.write(frame)
        if t in [150, 151]:
            gt[str(t)] = {
                "rectangle_corners": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "ball_center": [int(bx), int(by)],
            }
    out.release()
    return gt


def rotated_square_points(cx: float, cy: float, side: float, theta: float) -> np.ndarray:
    s = side / 2.0
    pts = np.array([[-s, -s], [s, -s], [s, s], [-s, s]], dtype=np.float32)
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float32)
    pts = pts @ R.T
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


def write_video2(path: Path):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, FPS, (W, H))
    gt = {}
    for t in range(NFRAMES):
        frame = np.zeros((H, W, 3), np.uint8)
        add_background(frame)
        cx = 320 + 35 * math.sin(2 * math.pi * t / 150)
        cy = 180 + 20 * math.sin(2 * math.pi * t / 110)
        side = 120 + 18 * math.sin(2 * math.pi * t / 70)
        theta = 0.05 * t
        pts = rotated_square_points(cx, cy, side, theta).astype(int)
        cv2.fillConvexPoly(frame, pts, (220, 80, 160))
        cv2.circle(frame, (int(cx), int(cy)), int(side * 0.22), (255, 220, 100), -1)
        for k in range(4):
            p1 = tuple(pts[k])
            p2 = tuple(pts[(k + 2) % 4])
            cv2.line(frame, p1, p2, (110, 30, 90), 2)

        r = int(40 + 12 * math.sin(2 * math.pi * t / 60))
        cv2.circle(frame, (160, 85 + int(0.45 * t) % 180), r, (90, 240, 240), 3)
        barx = int(70 + 1.4 * t)
        cv2.line(frame, (barx, 40), (barx + 90, 150), (250, 250, 250), 6)

        out.write(frame)
        if t in [180, 181]:
            gt[str(t)] = {"square_corners": pts.astype(int).tolist(), "square_center": [int(cx), int(cy)]}
    out.release()
    return gt


def euler_to_R(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    roll = np.deg2rad(roll_deg)
    Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]], dtype=np.float32)
    Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx


def write_planar_views(output_dir: Path, source_image_path: Path):
    src = cv2.imread(str(source_image_path))
    tex = cv2.resize(src, (800, 1131), interpolation=cv2.INTER_AREA)
    Htex, Wtex = tex.shape[:2]
    world_w = 0.6
    world_h = world_w * Htex / Wtex
    K = np.array([[900, 0, 320], [0, 900, 240], [0, 0, 1]], dtype=np.float32)

    world_corners = np.array(
        [[-world_w / 2, -world_h / 2, 0], [world_w / 2, -world_h / 2, 0], [world_w / 2, world_h / 2, 0], [-world_w / 2, world_h / 2, 0]],
        dtype=np.float32,
    )
    tex_corners = np.array([[0, 0], [Wtex - 1, 0], [Wtex - 1, Htex - 1], [0, Htex - 1]], dtype=np.float32)

    poses = [
        dict(name="view1", yaw=0, pitch=0, roll=0, t=[0.0, 0.0, 1.35]),
        dict(name="view2", yaw=12, pitch=-5, roll=3, t=[-0.03, -0.02, 1.30]),
        dict(name="view3", yaw=-15, pitch=6, roll=-4, t=[0.04, 0.01, 1.28]),
        dict(name="view4", yaw=7, pitch=10, roll=5, t=[0.00, 0.03, 1.22]),
    ]

    meta = {"intrinsics": K.tolist(), "world_size_m": [world_w, world_h], "source_image": source_image_path.name}

    for p in poses:
        R = euler_to_R(p["yaw"], p["pitch"], p["roll"])
        t = np.array(p["t"], dtype=np.float32).reshape(3, 1)
        Xc = (R @ world_corners.T + t).T
        uvw = (K @ Xc.T).T
        uv = uvw[:, :2] / uvw[:, 2:3]
        Himg = cv2.getPerspectiveTransform(tex_corners.astype(np.float32), uv.astype(np.float32))
        warped = cv2.warpPerspective(tex, Himg, (640, 480), borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((Htex, Wtex), 255, np.uint8), Himg, (640, 480), borderValue=0)
        bg = np.full((480, 640, 3), 18, dtype=np.uint8)
        out = bg.copy()
        out[mask > 0] = warped[mask > 0]
        cv2.imwrite(str(output_dir / f"{p['name']}.png"), out)
        C = (-R.T @ t).flatten()
        meta[p["name"]] = {
            "yaw_deg": p["yaw"],
            "pitch_deg": p["pitch"],
            "roll_deg": p["roll"],
            "R": R.tolist(),
            "t": t.flatten().tolist(),
            "camera_center": C.tolist(),
            "image_corners": uv.tolist(),
        }

    cv2.imwrite(str(output_dir / "poster_source_resized.png"), tex)
    write_json(output_dir / "camera_parameters.json", meta)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    video_dir = ensure_dir(project_root / "data" / "demo_videos")
    planar_dir = ensure_dir(project_root / "data" / "planar_object")

    gt = {
        "video_translation_motion": write_video1(video_dir / "video_translation_motion.mp4"),
        "video_rotation_motion": write_video2(video_dir / "video_rotation_motion.mp4"),
    }
    write_json(video_dir / "ground_truth_validation.json", gt)

    source_img = project_root / "data" / "planar_object" / "poster_europe_en.jpg"
    if source_img.exists():
        write_planar_views(planar_dir, source_img)
    else:
        print(f"Skipped planar-view generation because {source_img} was not found.")


if __name__ == "__main__":
    main()
