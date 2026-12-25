"""The camera, written out rather than assumed.

A grading rig is a lens, a sensor and a light. If the renderer's camera is a
different instrument from the one above the belt, a model trained on rendered
images is being asked to transfer across a gap nobody measured. So the camera
here is explicit: a pinhole with focal lengths in pixels, a principal point
that is not assumed to sit at the centre of the sensor, and Brown-Conrady
radial and tangential distortion.

The calibration routine recovers those numbers from views of a checkerboard.
Because the board is rendered through a camera whose parameters are known
exactly, the recovery can be scored against the truth instead of against
re-projection error alone - re-projection error can be driven low by a wrong
camera that happens to fit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Camera:
    """A pinhole camera with Brown-Conrady distortion.

    ``fx``/``fy`` are focal lengths in pixels, ``cx``/``cy`` the principal
    point in pixels, ``k1``/``k2`` radial distortion and ``p1``/``p2``
    tangential distortion from a lens that is not quite square to the sensor.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    @property
    def matrix(self) -> np.ndarray:
        """The 3x3 intrinsic matrix."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )

    @property
    def distortion(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2])


def default_camera(width: int = 160, height: int = 160) -> Camera:
    """A plausible machine-vision camera looking down at a belt.

    The principal point is deliberately a little off centre and the lens a
    little barrelled, because real ones are, and a renderer whose camera is
    perfect teaches a model that lenses are perfect.
    """
    focal = 1.9 * width
    return Camera(
        width=width,
        height=height,
        fx=focal,
        fy=focal * 0.998,
        cx=width / 2 + 1.4,
        cy=height / 2 - 0.9,
        k1=-0.11,
        k2=0.03,
        p1=0.0008,
        p2=-0.0005,
    )


def rotation(vector: np.ndarray) -> np.ndarray:
    """Rodrigues: a rotation vector to a 3x3 rotation matrix."""
    theta = float(np.linalg.norm(vector))
    if theta < 1e-12:
        return np.eye(3)
    axis = vector / theta
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + np.sin(theta) * cross
        + (1.0 - np.cos(theta)) * (cross @ cross)
    )


def distort(normalised: np.ndarray, camera: Camera) -> np.ndarray:
    """Apply radial and tangential distortion to normalised image points."""
    x, y = normalised[:, 0], normalised[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + camera.k1 * r2 + camera.k2 * r2 * r2
    x_out = (
        x * radial
        + 2.0 * camera.p1 * x * y
        + camera.p2 * (r2 + 2.0 * x * x)
    )
    y_out = (
        y * radial
        + camera.p1 * (r2 + 2.0 * y * y)
        + 2.0 * camera.p2 * x * y
    )
    return np.stack([x_out, y_out], axis=1)


def project(points: np.ndarray, camera: Camera, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Project world points into pixels through a pose and the camera."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    camera_frame = points @ rotation(np.asarray(rvec, float)).T + np.asarray(tvec, float)
    depth = np.clip(camera_frame[:, 2], 1e-6, None)
    normalised = camera_frame[:, :2] / depth[:, None]
    warped = distort(normalised, camera)
    return np.stack(
        [camera.fx * warped[:, 0] + camera.cx, camera.fy * warped[:, 1] + camera.cy],
        axis=1,
    )


def undistort(pixels: np.ndarray, camera: Camera, iterations: int = 20) -> np.ndarray:
    """Recover normalised points from distorted pixels, by fixed-point iteration."""
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    x = (pixels[:, 0] - camera.cx) / camera.fx
    y = (pixels[:, 1] - camera.cy) / camera.fy
    guess = np.stack([x, y], axis=1)
    for _ in range(iterations):
        error = distort(guess, camera) - np.stack([x, y], axis=1)
        guess = guess - error
    return guess


def checkerboard(rows: int = 6, columns: int = 8, square: float = 0.02) -> np.ndarray:
    """The 3D corners of a flat checkerboard, in metres, lying on z = 0."""
    grid = np.array(
        [[c * square, r * square, 0.0] for r in range(rows) for c in range(columns)]
    )
    return grid - grid.mean(axis=0)


def board_poses(count: int = 12, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """A spread of board positions and tilts in front of the camera.

    Calibration needs the board seen at several angles: views that are all
    square to the lens leave the focal length and the distortion entangled.
    """
    rng = np.random.default_rng(seed)
    poses = []
    for _ in range(count):
        rvec = rng.uniform(-0.45, 0.45, size=3)
        tvec = np.array(
            [
                rng.uniform(-0.05, 0.05),
                rng.uniform(-0.05, 0.05),
                rng.uniform(0.35, 0.65),
            ]
        )
        poses.append((rvec, tvec))
    return poses


def observe(camera: Camera, board: np.ndarray, poses, noise: float = 0.0, seed: int = 0):
    """Where the board's corners land in the image, optionally with detector noise.

    ``noise`` is the standard deviation, in pixels, of the error a corner
    detector makes on a real photograph. Calibrating on noiseless corners
    would flatter the routine.
    """
    rng = np.random.default_rng(seed)
    views = []
    for rvec, tvec in poses:
        pixels = project(board, camera, rvec, tvec)
        if noise > 0:
            pixels = pixels + rng.normal(0.0, noise, size=pixels.shape)
        views.append(pixels)
    return views


def _pack(camera: Camera, poses) -> np.ndarray:
    head = [camera.fx, camera.fy, camera.cx, camera.cy, camera.k1, camera.k2, camera.p1, camera.p2]
    tail = [v for rvec, tvec in poses for v in (*rvec, *tvec)]
    return np.array(head + tail, dtype=float)


def _unpack(values: np.ndarray, width: int, height: int, count: int):
    fx, fy, cx, cy, k1, k2, p1, p2 = values[:8]
    camera = Camera(width, height, fx, fy, cx, cy, k1, k2, p1, p2)
    poses = []
    for index in range(count):
        chunk = values[8 + index * 6 : 14 + index * 6]
        poses.append((chunk[:3], chunk[3:]))
    return camera, poses


def calibrate(views, board: np.ndarray, width: int, height: int) -> tuple[Camera, dict]:
    """Recover the camera from observed board corners.

    The intrinsics and every board pose are solved together by least squares on
    re-projection error, started from a deliberately wrong guess - focal length
    from the image width alone, principal point at the centre, no distortion -
    so the routine has to do the work rather than be handed the answer.
    """
    count = len(views)
    guess_camera = Camera(width, height, float(width), float(width), width / 2, height / 2)
    guess_poses = [
        (np.zeros(3), np.array([0.0, 0.0, 0.5])) for _ in range(count)
    ]
    observed = np.concatenate([v.reshape(-1) for v in views])

    def residual(values: np.ndarray) -> np.ndarray:
        camera, poses = _unpack(values, width, height, count)
        predicted = np.concatenate(
            [project(board, camera, rvec, tvec).reshape(-1) for rvec, tvec in poses]
        )
        return predicted - observed

    solution = least_squares(
        residual, _pack(guess_camera, guess_poses), method="lm", max_nfev=20000
    )
    camera, _ = _unpack(solution.x, width, height, count)
    errors = solution.fun.reshape(-1, 2)
    return camera, {
        "views": count,
        "corners_per_view": len(board),
        "reprojection_rms_px": float(np.sqrt((errors**2).sum(axis=1).mean())),
        "converged": bool(solution.success),
    }


def recovery(truth: Camera, found: Camera) -> dict:
    """How far the recovered camera is from the one that made the images."""
    return {
        "focal_length_px": abs(found.fx - truth.fx),
        "focal_length_share": abs(found.fx - truth.fx) / truth.fx,
        "principal_point_px": float(
            np.hypot(found.cx - truth.cx, found.cy - truth.cy)
        ),
        "k1": abs(found.k1 - truth.k1),
        "k2": abs(found.k2 - truth.k2),
    }


def rectify_scale(camera: Camera) -> float:
    """How much the lens stretches the corner of the frame against the centre.

    One number for how much distortion is present, so a report can say whether
    correcting for it was worth the trouble on this rig.
    """
    corner = np.array([[(camera.width / 2) / camera.fx, (camera.height / 2) / camera.fy]])
    warped = distort(corner, camera)
    return float(np.linalg.norm(warped) / np.linalg.norm(corner))
