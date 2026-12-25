import numpy as np

from sortsim import camera as cam


def test_projection_of_the_optical_centre_lands_on_the_principal_point():
    camera = cam.default_camera()
    pixel = cam.project(
        np.array([[0.0, 0.0, 0.4]]), camera, np.zeros(3), np.zeros(3)
    )
    assert np.allclose(pixel[0], [camera.cx, camera.cy], atol=1e-9)


def test_undistort_inverts_distort():
    camera = cam.default_camera()
    points = np.random.default_rng(0).uniform(-0.3, 0.3, size=(60, 2))
    pixels = np.stack(
        [
            camera.fx * cam.distort(points, camera)[:, 0] + camera.cx,
            camera.fy * cam.distort(points, camera)[:, 1] + camera.cy,
        ],
        axis=1,
    )
    assert np.allclose(cam.undistort(pixels, camera), points, atol=1e-6)


def test_calibration_recovers_a_camera_it_was_not_told_about():
    """The whole point: the solver starts from a wrong guess and finds the truth."""
    truth = cam.default_camera()
    board = cam.checkerboard()
    views = cam.observe(truth, board, cam.board_poses(14), noise=0.0, seed=1)
    found, info = cam.calibrate(views, board, truth.width, truth.height)
    error = cam.recovery(truth, found)
    assert info["reprojection_rms_px"] < 1e-3
    assert error["focal_length_share"] < 1e-4
    assert error["principal_point_px"] < 1e-2


def test_calibration_degrades_gracefully_with_detector_noise():
    truth = cam.default_camera()
    board = cam.checkerboard()
    poses = cam.board_poses(14)
    quiet = cam.recovery(
        truth,
        cam.calibrate(
            cam.observe(truth, board, poses, noise=0.1, seed=2), board, truth.width, truth.height
        )[0],
    )
    noisy = cam.recovery(
        truth,
        cam.calibrate(
            cam.observe(truth, board, poses, noise=0.6, seed=2), board, truth.width, truth.height
        )[0],
    )
    assert quiet["focal_length_share"] < noisy["focal_length_share"]
    assert noisy["focal_length_share"] < 0.05


def test_rotation_matrices_are_orthonormal():
    rng = np.random.default_rng(3)
    for _ in range(10):
        matrix = cam.rotation(rng.uniform(-2.0, 2.0, size=3))
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(matrix), 1.0)
