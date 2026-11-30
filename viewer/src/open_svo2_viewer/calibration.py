"""Stereolabs factory calibration and optional display-only lens undistortion."""

import configparser
import math
from dataclasses import dataclass
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray
from open_svo2 import StereoIntrinsics

CALIBRATION_URL = "https://calib.stereolabs.com/?SN={serial}"
MAX_CONFIG_BYTES = 1 << 20
RESOLUTIONS = {
    (2208, 1242): "2K",
    (1920, 1200): "FHD1200",
    (1920, 1080): "FHD",
    (1280, 720): "HD",
    (960, 600): "SVGA",
    (672, 376): "VGA",
}


def download_calibration(serial: int) -> str:
    """Fetch a factory .conf over HTTPS; send only the camera serial number."""
    if serial <= 0:
        raise ValueError("Camera serial number must be positive.")
    with urlopen(CALIBRATION_URL.format(serial=serial), timeout=20) as response:
        raw = response.read(MAX_CONFIG_BYTES + 1)
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("Calibration response exceeds 1 MiB.")
    return raw.decode("utf-8-sig")


@dataclass
class FactoryCalibration:
    """Validated raw-camera parameters for the exact recording resolution.

    The .conf format has no guaranteed serial field. ``serial`` identifies the
    requested camera, not proof of identity for an imported local file.
    """

    serial: int
    width: int
    height: int
    mode: str
    raw: str
    intrinsics: StereoIntrinsics

    @classmethod
    def from_text(cls, raw: str, serial: int, width: int, height: int):
        mode = RESOLUTIONS.get((width, height))
        if mode is None:
            raise ValueError(f"Unsupported calibration resolution: {width}x{height}; no scaling.")
        config = configparser.ConfigParser(interpolation=None)
        config.optionxform = lambda optionstr: optionstr
        config.read_string(raw)
        # Reuse the library's parameter ordering and rational distortion model.
        values = {}
        for section in (f"LEFT_CAM_{mode}", f"RIGHT_CAM_{mode}",
                        "LEFT_DISTO", "RIGHT_DISTO", "STEREO"):
            if not config.has_section(section):
                continue
            values[section] = {key: float(value) for key, value in config[section].items()}
        for section in (f"LEFT_CAM_{mode}", f"RIGHT_CAM_{mode}"):
            if section not in values:
                raise ValueError(f"Missing camera section {section}.")
            model = values[section].get("distortion_model", 0)
            if model != 0:
                raise ValueError(f"Unsupported distortion_model {model} in {section}.")
            distortion = section.split("_CAM_")[0] + "_DISTO"
            coefficients = values.get(distortion, values[section])
            unsupported = ("s1", "s2", "s3", "s4")
            if distortion not in values:
                unsupported += ("k4", "k5", "k6")
            if any(coefficients.get(key, 0) != 0 for key in unsupported):
                name = distortion if distortion in values else section
                raise ValueError(f"Unsupported distortion coefficients in {name}.")
        stereo = values.get("STEREO")
        if stereo is None:
            raise ValueError("Missing STEREO section.")
        # Older ZED configurations store TY/TZ per resolution.
        for key in ("TY", "TZ"):
            if key not in stereo and f"{key}_{mode}" in stereo:
                stereo[key] = stereo[f"{key}_{mode}"]
        try:
            intrinsics = StereoIntrinsics.from_config(values, mode=mode)
        except KeyError as e:
            raise ValueError(f"Missing calibration parameter: {e}") from e
        for camera in (intrinsics.left, intrinsics.right):
            if not np.isfinite(camera.camera_matrix).all() or not np.isfinite(
                camera.dist_coeffs
            ).all():
                raise ValueError("Non-finite camera calibration parameters.")
            if camera.camera_matrix[0, 0] <= 0 or camera.camera_matrix[1, 1] <= 0:
                raise ValueError("Calibration focal lengths must be positive.")
        if not all(math.isfinite(value) for value in (
            intrinsics.baseline, intrinsics.ty, intrinsics.tz,
            intrinsics.cv, intrinsics.rx, intrinsics.rz,
        )) or intrinsics.baseline <= 0:
            raise ValueError("Invalid stereo transformation parameters.")
        return cls(serial, width, height, mode, raw, intrinsics)


class Undistorter:
    """Cached OpenCV remap tables; no stereo rectification or automatic crop.

    Output uses the original camera matrix and size. Black border regions may
    appear. This operates on raw, unrotated RGB images, never on cached frames
    in place. Requires the viewer's optional ``undistort`` extra.
    """

    def __init__(self, calibration: FactoryCalibration):
        try:
            import cv2
        except ModuleNotFoundError as e:
            if e.name != "cv2":
                raise
            raise RuntimeError(
                "Undistortion requires OpenCV. Restart with: "
                "uv run --project viewer --extra undistort svo2-viewer"
            ) from e
        self._cv2 = cv2
        self._size = (calibration.width, calibration.height)
        self._maps = [
            cv2.initUndistortRectifyMap(
                camera.camera_matrix, camera.dist_coeffs, np.eye(3),
                camera.camera_matrix, self._size, cv2.CV_32FC1,
            )
            for camera in (calibration.intrinsics.left, calibration.intrinsics.right)
        ]

    def apply(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        width, height = self._size
        if image.shape != (height, width * 2, 3):
            raise ValueError("Image dimensions do not match the calibration.")
        return np.asarray(np.concatenate([
            self._cv2.remap(
                camera_image, map_x, map_y, interpolation=self._cv2.INTER_LINEAR,
                borderMode=self._cv2.BORDER_CONSTANT,
            )
            for camera_image, (map_x, map_y) in zip(
                (image[:, :width], image[:, width:]), self._maps, strict=True)
        ], axis=1), dtype=np.uint8)
