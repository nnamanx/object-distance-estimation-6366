"""Helper utilities for stereo depth, perspective sizing, and scaled MiDaS distance (CSCI 6366)."""
import numpy as np


def disparity_to_depth_m(disparity: np.ndarray, focal_px: float, baseline_m: float, min_disp: float = 1e-3) -> np.ndarray:
    """Compute metric depth Z = (f * B) / d in meters from disparity in pixels."""
    disp = np.asarray(disparity, dtype=np.float32)
    valid = np.isfinite(disp) & (disp > min_disp)
    out = np.full(disp.shape, np.nan, dtype=np.float32)
    out[valid] = (float(focal_px) * float(baseline_m)) / disp[valid]
    return out


def heuristic_distance_from_height_m(known_height_m: float, box_height_px: float, focal_px: float) -> float:
    """Estimate object distance Z = (f * H_real) / h_px from bounding-box pixel height."""
    if box_height_px <= 0 or focal_px <= 0:
        return float("nan")
    return (float(known_height_m) * float(focal_px)) / float(box_height_px)


def fit_linear_depth_calibration(rel_depth: np.ndarray, ref_depth_m: np.ndarray) -> tuple[float, float]:
    """Fit slope `a` and intercept `b` via least squares so `a * rel_depth + b` matches metric depth."""
    x = np.asarray(rel_depth, dtype=np.float64).ravel()
    y = np.asarray(ref_depth_m, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if np.count_nonzero(mask) < 2:
        return 1.0, 0.0
    design = np.column_stack([x[mask], np.ones(np.count_nonzero(mask))])
    slope, intercept = np.linalg.lstsq(design, y[mask], rcond=None)[0]
    return float(slope), float(intercept)
