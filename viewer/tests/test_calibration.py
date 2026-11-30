import io
import queue
from unittest.mock import patch
from urllib.error import URLError

import numpy as np
import pytest

from open_svo2_viewer.calibration import (
    MAX_CONFIG_BYTES,
    FactoryCalibration,
    Undistorter,
    download_calibration,
)


@pytest.fixture
def calibration_text():
    return """
[LEFT_CAM_HD]
fx=800
fy=810
cx=639.5
cy=359.5
k1=0.1
k2=-0.01
p1=0
p2=0
k3=0
[RIGHT_CAM_HD]
fx=805
fy=815
cx=637
cy=360
k1=0.2
k2=-0.02
p1=0
p2=0
k3=0
[STEREO]
Baseline=120
TY=0.1
TZ=0.2
CV_HD=0.001
RX_HD=0.002
RZ_HD=0.003
"""


def test_factory_calibration_reuses_intrinsics(calibration_text):
    calibration = FactoryCalibration.from_text(calibration_text, 123, 1280, 720)
    assert calibration.mode == "HD"
    assert calibration.intrinsics.left.camera_matrix[0, 0] == 800
    np.testing.assert_array_equal(
        calibration.intrinsics.right.dist_coeffs, [0.2, -0.02, 0, 0, 0])
    assert calibration.intrinsics.baseline == 120
    older = calibration_text.replace("TY=", "TY_HD=").replace("TZ=", "TZ_HD=")
    assert FactoryCalibration.from_text(older, 123, 1280, 720).intrinsics.ty == 0.1


def test_rational_distortion_order(calibration_text):
    raw = calibration_text + "".join(
        f"\n[{camera}_DISTO]\nk1=1\nk2=2\nk3=3\nk4=4\nk5=5\nk6=6\np1=7\np2=8\n"
        for camera in ("LEFT", "RIGHT"))
    calibration = FactoryCalibration.from_text(raw, 123, 1280, 720)
    np.testing.assert_array_equal(
        calibration.intrinsics.left.dist_coeffs, [1, 2, 7, 8, 3, 4, 5, 6])


@pytest.mark.parametrize("old,new", [
    ("fx=800", "fx=-1"), ("fx=800", "fx=nan"), ("k1=0.1", "k1=inf"),
    ("Baseline=120", "Baseline=0"), ("TZ=0.2", "TZ=nan"),
    ("[LEFT_CAM_HD]", "[LEFT_CAM_WRONG]"),
    ("fx=800", "distortion_model=1\nfx=800"),
    ("fx=800", "s1=0.1\nfx=800"), ("fx=800", "k4=0.1\nfx=800"),
])
def test_invalid_parameters(calibration_text, old, new):
    with pytest.raises(ValueError):
        FactoryCalibration.from_text(calibration_text.replace(old, new), 123, 1280, 720)


def test_unknown_resolution_never_silently_scales(calibration_text):
    with pytest.raises(ValueError, match="no scaling"):
        FactoryCalibration.from_text(calibration_text, 123, 1000, 800)


def test_download_is_bounded_and_uses_official_https(calibration_text):
    with patch("open_svo2_viewer.calibration.urlopen") as open_url:
        open_url.return_value = io.BytesIO(calibration_text.encode())
        assert download_calibration(123) == calibration_text
        open_url.assert_called_once_with("https://calib.stereolabs.com/?SN=123", timeout=20)
        open_url.return_value = io.BytesIO(b"x" * (MAX_CONFIG_BYTES + 1))
        with pytest.raises(ValueError, match="exceeds"):
            download_calibration(123)
        open_url.side_effect = URLError("offline")
        with pytest.raises(URLError):
            download_calibration(123)


def test_undistortion_matches_opencv_and_preserves_input(calibration_text):
    cv2 = pytest.importorskip("cv2")
    calibration = FactoryCalibration.from_text(calibration_text, 123, 1280, 720)
    grid = np.indices((720, 1280)).sum(axis=0).astype(np.uint8)
    left = np.stack([grid, grid, grid], axis=-1)
    right = 255 - left
    image = np.concatenate([left, right], axis=1)
    original = image.copy()
    transform = Undistorter(calibration)
    actual = transform.apply(image)
    for camera, source, output in (
        (calibration.intrinsics.left, left, actual[:, :1280]),
        (calibration.intrinsics.right, right, actual[:, 1280:]),
    ):
        expected = cv2.undistort(
            source, camera.camera_matrix, camera.dist_coeffs, None, camera.camera_matrix)
        assert np.abs(output.astype(float) - expected.astype(float)).mean() < 0.1
    np.testing.assert_array_equal(image, original)
    with pytest.raises(ValueError, match="dimensions"):
        transform.apply(image[:100])


def test_missing_opencv_reports_installation_command(calibration_text):
    import builtins

    original_import = builtins.__import__

    def missing_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ModuleNotFoundError("No cv2", name="cv2")
        return original_import(name, *args, **kwargs)

    calibration = FactoryCalibration.from_text(calibration_text, 123, 1280, 720)
    with patch("builtins.__import__", side_effect=missing_cv2):
        with pytest.raises(RuntimeError, match="--extra undistort"):
            Undistorter(calibration)


def test_stale_download_cannot_replace_new_recording(calibration_text):
    from unittest.mock import Mock

    from open_svo2_viewer.sidebar import Sidebar

    sidebar = Sidebar.__new__(Sidebar)
    sidebar._generation = 2
    sidebar._results = queue.Queue()
    sidebar._on_undistorter = Mock()
    sidebar._replace = Mock()
    sidebar._update_controls = Mock()
    sidebar.after = Mock()
    calibration = FactoryCalibration.from_text(calibration_text, 123, 1280, 720)
    sidebar._results.put((1, "raw", calibration_text))
    sidebar._results.put((1, "calibration", calibration))
    sidebar._results.put((1, "error", "old download failed"))
    sidebar._poll()
    sidebar._on_undistorter.assert_not_called()
    sidebar._replace.assert_not_called()
    sidebar._update_controls.assert_not_called()


def test_sidebar_displays_download_errors():
    from unittest.mock import Mock

    from open_svo2_viewer.sidebar import Sidebar

    sidebar = Sidebar.__new__(Sidebar)
    sidebar._generation = 1
    sidebar._results = queue.Queue()
    sidebar._results.put((1, "error", "Calibration failed: offline"))
    sidebar._enabled = Mock()
    sidebar._on_undistorter = Mock()
    sidebar.status = Mock()
    sidebar._update_controls = Mock()
    sidebar.after = Mock()
    sidebar._poll()
    sidebar.status.configure.assert_called_once_with(text="Calibration failed: offline")
    sidebar._enabled.set.assert_called_once_with(False)
    sidebar._on_undistorter.assert_called_once_with(None)
