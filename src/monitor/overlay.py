"""The control node's state drawn into the camera images on the laptop (F-VLT-38; S7 part 2, D-63, D-64).

The monitor keeps the control node's slot records of the last 1 s (arrival time, laptop clock). A
camera image gets the slot that fused this very frame (`used` holds the camera and its
`frame_seq`; the newest such slot); without one, the slot whose `t_slot_ns` is nearest to the
image's exposure. The fused ball, the predicted aim point and the measured spot of that slot are
projected with the camera's mirrored CameraCalibration — pinhole and the 5-parameter
Brown–Conrady model, the same as `CameraModel.project` (OpenCV), in plain Python because the laptop
needs no NumPy or OpenCV — and scaled from the sensor (camera profile) to the image size.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Sequence

_S = 1_000_000_000


def project(cal: dict[str, Any], p: Sequence[float]) -> tuple[float, float, float] | None:
    """Cube point (mm) → (u, v) in sensor pixels and the depth in mm; None behind the camera.
    `cal`: a CameraCalibration as JSON (K, distortion, R camera → cube, t_mm)."""
    R, t = cal["R"], cal["t_mm"]
    d = [p[i] - t[i] for i in range(3)]
    x, y, z = (sum(R[3 * r + c] * d[r] for r in range(3)) for c in range(3))     # Rᵀ · (p − t)
    if z <= 1e-9:
        return None
    x, y = x / z, y / z
    k1, k2, p1, p2, k3 = cal["distortion"]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    K = cal["K"]
    return K[0] * xd + K[1] * yd + K[2], K[4] * yd + K[5], z


def project_markers(
    cal: dict[str, Any] | None,
    markers_3d: Sequence[dict[str, Any]],
    sensor_px: tuple[int, int],
    image_px: tuple[int, int],
) -> list[dict[str, Any]] | None:
    """Project known 3D cube markers into preview image coordinates using mirrored CameraCalibration."""
    if cal is None or not markers_3d:
        return None
    sw, sh = sensor_px
    iw, ih = image_px
    sx, sy = iw / sw, ih / sh
    cal_ids = set(cal.get("marker_ids") or ())
    out: list[dict[str, Any]] = []
    margin = 80.0
    for m in markers_3d:
        corners_mm = m.get("corners_mm") or ()
        if len(corners_mm) != 4:
            continue
        pts_sensor: list[tuple[float, float]] = []
        for corner in corners_mm:
            q = project(cal, corner)
            if q is None:
                pts_sensor = []
                break
            pts_sensor.append((q[0], q[1]))
        if len(pts_sensor) != 4:
            continue
        cu = sum(p[0] for p in pts_sensor) * 0.25
        cv = sum(p[1] for p in pts_sensor) * 0.25
        if not (-margin <= cu <= sw + margin and -margin <= cv <= sh + margin):
            continue
        mid = int(m["id"])
        out.append({
            "id": mid,
            "plane": str(m.get("plane", "")),
            "u": round(cu * sx, 2),
            "v": round(cv * sy, 2),
            "corners": [[round(px * sx, 2), round(py * sy, 2)] for px, py in pts_sensor],
            "sensor_u": round(cu, 1),
            "sensor_v": round(cv, 1),
            "in_calibration": mid in cal_ids,
        })
    out.sort(key=lambda item: item["id"])
    return out


class FusedOverlay:
    def __init__(self, sensor_px: tuple[int, int], ball_radius_mm: float, keep_ns: int = _S) -> None:
        self._sensor = sensor_px
        self._radius = ball_radius_mm
        self._keep = keep_ns
        self._slots: deque[tuple[int, dict[str, Any]]] = deque()      # (arrival, payload), oldest first

    def add_slot(self, payload: dict[str, Any], t_arrival: int) -> None:
        self._slots.append((t_arrival, payload))
        self._drop(t_arrival)

    def _drop(self, t_now: int) -> None:
        while self._slots and t_now - self._slots[0][0] > self._keep:
            self._slots.popleft()

    def _match(self, camera_id: int, frame_seq: int, t_exposure: int) -> tuple[dict[str, Any], str] | None:
        for _, s in reversed(self._slots):
            if any(u.get("camera_id") == camera_id and u.get("seq") == frame_seq for u in s.get("used", ())):
                return s, "frame"
        if not self._slots:
            return None
        return min((s for _, s in self._slots), key=lambda s: abs(int(s["t_slot_ns"]) - t_exposure)), "time"

    def for_image(self, cal: dict[str, Any] | None, camera_id: int, img: dict[str, Any], t_now: int) -> dict | None:
        """What to draw into this image (image pixels), or None."""
        self._drop(t_now)
        if cal is None:
            return None
        t_exp = int(img["t_exposure_ns"])
        found = self._match(camera_id, img["frame_seq"], t_exp)
        if found is None:
            return None
        s, how = found
        sx, sy = img["width"] / self._sensor[0], img["height"] / self._sensor[1]

        def point(p: Sequence[float] | None) -> dict[str, float] | None:
            q = None if p is None else project(cal, p)
            return None if q is None else {"u": round(q[0] * sx, 2), "v": round(q[1] * sy, 2)}

        ball = None
        if s.get("ball") is not None:
            q = project(cal, s["ball"]["pos_mm"])
            if q is not None:
                ball = {"u": round(q[0] * sx, 2), "v": round(q[1] * sy, 2),
                        "radius_px": round(cal["K"][0] * self._radius / q[2] * (sx + sy) / 2, 2)}
        own = (img.get("overlay") or {}).get("ball")
        offset = None if ball is None or own is None else round(math.hypot(ball["u"] - own["u"], ball["v"] - own["v"]), 2)
        return {"slot_seq": s["slot_seq"], "match": how, "dt_ms": round((t_exp - int(s["t_slot_ns"])) / 1e6, 3),
                "ball": ball, "aim": point((s.get("prediction") or {}).get("aim_mm")),
                "spot": point(s.get("spot_mm")), "offset_px": offset}
