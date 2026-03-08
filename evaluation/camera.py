"""Camera projection utilities for FIFA Skeletal Tracking.

Extracted from evaluate_visio_vs_gt.py, visualize_bbox_comparison.py, and main.py.
"""

from __future__ import annotations

import numpy as np


def project_3d_to_2d(
    pts_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    k: np.ndarray | None = None,
) -> np.ndarray:
    """Project 3D world points to 2D pixel coordinates.

    Args:
        pts_3d: (N, 3) points in world coordinates.
        K: (3, 3) intrinsic matrix.
        R: (3, 3) rotation matrix.
        t: (3,) translation vector.
        k: (5,) distortion coefficients (optional, uses k1/k2).

    Returns:
        (N, 2) pixel coordinates. NaN for points behind camera.
    """
    pts_cam = (R @ pts_3d.T).T + t  # (N, 3)
    result = np.full((len(pts_3d), 2), np.nan)
    valid = pts_cam[:, 2] > 0

    if not valid.any():
        return result

    x = pts_cam[valid, 0] / pts_cam[valid, 2]
    y = pts_cam[valid, 1] / pts_cam[valid, 2]

    # Apply radial distortion if provided
    if k is not None and len(k) >= 2:
        r2 = x**2 + y**2
        distortion = 1.0 + k[0] * r2 + k[1] * r2**2
        x = x * distortion
        y = y * distortion

    result[valid, 0] = K[0, 0] * x + K[0, 2]
    result[valid, 1] = K[1, 1] * y + K[1, 2]

    return result


def ray_from_pixel(
    xy: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    k1: float = 0.0,
    k2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the ray from camera center through an image pixel.

    Corrects for radial distortion using k1 and k2.

    Args:
        xy: (2,) pixel coordinates [x, y].
        K: (3, 3) intrinsic matrix.
        R: (3, 3) rotation matrix.
        t: (3,) translation vector.
        k1: First radial distortion coefficient.
        k2: Second radial distortion coefficient.

    Returns:
        origin: (3,) camera center in world coordinates.
        direction: (3,) unit ray direction in world coordinates.
    """
    p = np.array([xy[0], xy[1], 1.0])
    p_norm = np.linalg.inv(K) @ p
    x_d, y_d = p_norm[0], p_norm[1]

    r2 = x_d**2 + y_d**2
    factor = 1 + k1 * r2 + k2 * (r2**2)

    x_undist = x_d / factor
    y_undist = y_d / factor

    d_cam = np.array([x_undist, y_undist, 1.0])
    direction = R.T @ d_cam
    direction = direction / np.linalg.norm(direction)

    origin = -R.T @ t
    return origin, direction


def intersect_ray_ground_plane(
    origin: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Intersect a ray with the z=0 ground plane.

    Args:
        origin: (3,) ray origin.
        direction: (3,) ray direction.

    Returns:
        (3,) intersection point on z=0 plane.
    """
    t = -origin[2] / direction[2]
    return origin + t * direction
