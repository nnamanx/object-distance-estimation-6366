"""Sanity check and presentation helper for CSCI 4/6366 object distance estimation."""
from pathlib import Path
import numpy as np
from distance_utils import (
    disparity_to_depth_m,
    heuristic_distance_from_height_m,
    fit_linear_depth_calibration,
)


def summarize_project() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    stereo_dir = repo_root / "stereo"
    scenes = sorted(p.name for p in stereo_dir.iterdir()) if stereo_dir.exists() else []

    # Sample KITTI intrinsics check (f = 721.54 px, B = 0.537 m)
    sample_disp = np.array([[24.0, 12.0], [6.0, 0.0]], dtype=np.float32)
    stereo_depths = disparity_to_depth_m(sample_disp, focal_px=721.54, baseline_m=0.537)
    car_dist = heuristic_distance_from_height_m(known_height_m=1.50, box_height_px=120.0, focal_px=721.54)

    rel_midas = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
    target_m = np.array([40.0, 20.0, 13.33, 10.0], dtype=np.float64)
    slope, intercept = fit_linear_depth_calibration(rel_midas, target_m)

    print("Stereo directory items:", scenes)
    print("Sample stereo depths (m):", np.round(stereo_depths, 2).tolist())
    print(f"Estimated car distance from bounding-box height (m): {car_dist:.2f}")
    print(f"Least-squares depth calibration -> slope: {slope:.3f}, intercept: {intercept:.3f}")


if __name__ == "__main__":
    summarize_project()
