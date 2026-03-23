
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd):
    print(">", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the full assignment pipeline.")
    parser.add_argument("--video1", type=Path, default=Path("data/demo_videos/video_translation_motion.mp4"))
    parser.add_argument("--video2", type=Path, default=Path("data/demo_videos/video_rotation_motion.mp4"))
    parser.add_argument("--views-dir", type=Path, default=Path("data/planar_object"))
    parser.add_argument("--generate-demo-assets", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent

    if args.generate_demo_assets:
        run([sys.executable, "src/generate_demo_assets.py"], root)

    gt_json = root / "data" / "demo_videos" / "ground_truth_validation.json"
    camera_json = root / "data" / "planar_object" / "camera_parameters.json"

    run(
        [
            sys.executable,
            "src/part_a_optical_flow.py",
            "--video1",
            str(args.video1),
            "--video2",
            str(args.video2),
            "--output",
            str(root / "outputs" / "partA"),
            "--gt-json",
            str(gt_json),
        ],
        root,
    )

    run(
        [
            sys.executable,
            "src/part_b_planar_sfm.py",
            "--views-dir",
            str(args.views_dir),
            "--output",
            str(root / "outputs" / "partB"),
            "--camera-json",
            str(camera_json),
        ],
        root,
    )


if __name__ == "__main__":
    main()
