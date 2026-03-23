
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import create_feature_detector, ensure_dir, match_descriptors, read_json


def pose_from_homography(H: np.ndarray, K: np.ndarray):
    A = np.linalg.inv(K) @ H
    lam = 1.0 / ((np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2.0)
    r1 = lam * A[:, 0]
    r2 = lam * A[:, 1]
    t = lam * A[:, 2]
    r3 = np.cross(r1, r2)
    R_approx = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R_approx)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R *= -1
        t *= -1
    return R, t


def plane_homography_from_pose(R1: np.ndarray, t1: np.ndarray, R2: np.ndarray, t2: np.ndarray, K: np.ndarray):
    H1 = K @ np.column_stack([R1[:, 0], R1[:, 1], t1])
    H2 = K @ np.column_stack([R2[:, 0], R2[:, 1], t2])
    return H2 @ np.linalg.inv(H1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Planar structure-from-motion using 4 viewpoints of one planar object.")
    parser.add_argument("--views-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs") / "partB")
    parser.add_argument("--camera-json", type=Path, default=None, help="Optional camera-parameter JSON for synthetic-view evaluation.")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output)

    views = [cv2.imread(str(args.views_dir / f"view{i}.png")) for i in range(1, 5)]
    if any(v is None for v in views):
        raise RuntimeError("Expected files view1.png, view2.png, view3.png, and view4.png.")
    grays = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in views]

    montage = np.vstack([np.hstack([views[0], views[1]]), np.hstack([views[2], views[3]])])
    cv2.imwrite(str(output_dir / "views_montage.png"), montage)


    detector, detector_name = create_feature_detector()
    kp_desc = [detector.detectAndCompute(g, None) for g in grays]

    camera_meta = read_json(args.camera_json) if args.camera_json and args.camera_json.exists() else None
    K = np.array(camera_meta["intrinsics"], dtype=np.float64) if camera_meta else np.array([[900, 0, 320], [0, 900, 240], [0, 0, 1]], dtype=np.float64)

    pose_rows = []
    boundary_rows = []
    reprojection_means = []

    ref_img = views[0]
    ref_corners_img = None
    plane_xy = None
    H_refimg_to_world = None
    world_corners = None

    if camera_meta:
        ref_corners_img = np.array(camera_meta["view1"]["image_corners"], dtype=np.float32)
        world_w, world_h = camera_meta["world_size_m"]
        world_corners = np.array(
            [[-world_w / 2, -world_h / 2, 0], [world_w / 2, -world_h / 2, 0], [world_w / 2, world_h / 2, 0], [-world_w / 2, world_h / 2, 0]],
            dtype=np.float32,
        )
        plane_xy = world_corners[:, :2].astype(np.float32)
        H_refimg_to_world = cv2.getPerspectiveTransform(ref_corners_img, plane_xy)

    for idx in range(2, 5):
        k1, d1 = kp_desc[0]
        k2, d2 = kp_desc[idx - 1]
        good = match_descriptors(d1, d2, detector_name)
        pts1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H_est, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
        if H_est is None or mask is None:
            raise RuntimeError(f"Homography estimation failed for view{idx}.")
        inlier_mask = mask.ravel().astype(bool)

        drawn = cv2.drawMatches(
            ref_img,
            k1,
            views[idx - 1],
            k2,
            [m for j, m in enumerate(good) if inlier_mask[j]][:60],
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv2.imwrite(str(output_dir / f"matches_view1_view{idx}.png"), drawn)

        R_rec, t_rec = pose_from_homography(H_est, K)

        row = {"view": f"view{idx}", "good_matches": len(good), "inliers": int(inlier_mask.sum())}
        if camera_meta:
            gtR1 = np.array(camera_meta["view1"]["R"], dtype=np.float64)
            gtt1 = np.array(camera_meta["view1"]["t"], dtype=np.float64)
            gtRi = np.array(camera_meta[f"view{idx}"]["R"], dtype=np.float64)
            gtti = np.array(camera_meta[f"view{idx}"]["t"], dtype=np.float64)
            H_gt = plane_homography_from_pose(gtR1, gtt1, gtRi, gtti, K)
            H_est_n = H_est / H_est[2, 2]
            H_gt_n = H_gt / H_gt[2, 2]
            rot_err = np.rad2deg(np.arccos(np.clip((np.trace(R_rec.T @ gtRi) - 1.0) / 2.0, -1.0, 1.0)))
            t_rec_n = t_rec / np.linalg.norm(t_rec)
            gt_t_n = gtti / np.linalg.norm(gtti)
            trans_dir_err = np.rad2deg(np.arccos(np.clip(np.dot(t_rec_n, gt_t_n), -1.0, 1.0)))
            row["relative_H_error"] = float(np.linalg.norm(H_est_n - H_gt_n) / np.linalg.norm(H_gt_n))
            row["rotation_error_deg"] = float(rot_err)
            row["translation_dir_error_deg"] = float(trans_dir_err)
        pose_rows.append(row)

        if camera_meta:
            obs = np.array(camera_meta[f"view{idx}"]["image_corners"], dtype=np.float32).reshape(-1, 1, 2)
            pred = cv2.perspectiveTransform(ref_corners_img.reshape(-1, 1, 2), H_est)
            corner_err = np.linalg.norm(pred.reshape(-1, 2) - obs.reshape(-1, 2), axis=1)
            reprojection_means.append(float(np.mean(corner_err)))

            overlay = views[idx - 1].copy()
            for p in obs.reshape(-1, 2):
                cv2.circle(overlay, tuple(np.round(p).astype(int)), 9, (0, 255, 0), 2)
            for p in pred.reshape(-1, 2):
                cv2.circle(overlay, tuple(np.round(p).astype(int)), 7, (0, 0, 255), 2)
            cv2.polylines(overlay, [np.round(obs).astype(int)], True, (0, 255, 0), 2)
            cv2.polylines(overlay, [np.round(pred).astype(int)], True, (0, 0, 255), 2)
            cv2.putText(overlay, "green=actual, red=projected-from-estimated-H", (15, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imwrite(str(output_dir / f"reprojection_view{idx}.png"), overlay)

            Hinv = np.linalg.inv(H_est)
            rec_ref = cv2.perspectiveTransform(obs, Hinv).reshape(-1, 1, 2).astype(np.float32)
            rec_world = cv2.perspectiveTransform(rec_ref, H_refimg_to_world).reshape(-1, 2)
            for j, (X, Y) in enumerate(rec_world):
                gtX, gtY = world_corners[j, :2]
                boundary_rows.append(
                    {
                        "view": f"view{idx}",
                        "corner_id": j + 1,
                        "ref_x_px": float(rec_ref[j, 0, 0]),
                        "ref_y_px": float(rec_ref[j, 0, 1]),
                        "X_rec_m": float(X),
                        "Y_rec_m": float(Y),
                        "X_gt_m": float(gtX),
                        "Y_gt_m": float(gtY),
                        "plane_error_m": float(np.hypot(X - gtX, Y - gtY)),
                    }
                )

    pose_df = pd.DataFrame(pose_rows)
    pose_df.to_csv(output_dir / "pose_recovery_summary.csv", index=False)

    if boundary_rows:
        boundary_df = pd.DataFrame(boundary_rows)
        boundary_df.to_csv(output_dir / "boundary_reconstruction.csv", index=False)

        fig, ax = plt.subplots(figsize=(6, 6))
        gt_xy = np.vstack([plane_xy, plane_xy[0]])
        ax.plot(gt_xy[:, 0], gt_xy[:, 1], "-k", lw=2, label="ground truth boundary")
        for view, grp in boundary_df.groupby("view"):
            pts = grp[["X_rec_m", "Y_rec_m"]].to_numpy()
            pts = np.vstack([pts, pts[0]])
            ax.plot(pts[:, 0], pts[:, 1], "o--", label=f"{view} recovered", alpha=0.85)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Recovered planar boundary from inverse homographies")
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "boundary_reconstruction.png", dpi=160)
        plt.close()

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(list({r["view"] for r in pose_rows}), reprojection_means)
        ax.set_ylabel("Mean corner reprojection error (px)")
        ax.set_title("Boundary reprojection accuracy")
        plt.tight_layout()
        plt.savefig(output_dir / "reprojection_error_summary.png", dpi=160)
        plt.close()

        if camera_meta:
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(111, projection="3d")
            plane_pts = np.vstack([world_corners, world_corners[0]])
            ax.plot(plane_pts[:, 0], plane_pts[:, 1], plane_pts[:, 2], "-k", lw=2, label="planar object boundary")
            ax.plot_trisurf(world_corners[:, 0], world_corners[:, 1], world_corners[:, 2], alpha=0.35)
            for i in range(1, 5):
                C = np.array(camera_meta[f"view{i}"]["camera_center"])
                ax.scatter([C[0]], [C[1]], [C[2]], s=60)
                ax.text(C[0], C[1], C[2], f"  view{i}")
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.set_title("Ground-truth camera centers used to synthesize the 4 views")
            ax.view_init(elev=25, azim=-60)
            plt.tight_layout()
            plt.savefig(output_dir / "camera_layout.png", dpi=160)
            plt.close()

    print(pose_df.to_string(index=False))


if __name__ == "__main__":
    main()
