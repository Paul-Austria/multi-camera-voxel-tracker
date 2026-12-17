"""Continuous runtime pose verification against visible ArUco markers (PoseChecker)."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
from typing import Any

import cv2
import numpy as np

from camera.calibrator import _aruco_detector, detect_markers_debug
from common.camera_model import CameraModel
from common.messages import CameraCalibration
from camera.marker_map import MarkerMap
from common.types import Px


def empty_marker_report(marker_map: MarkerMap | None = None) -> dict[str, Any]:
    """Default empty marker-detection snapshot before the first frame is inspected."""
    planes = {"floor": 0, "far_x": 0, "far_y": 0}
    if marker_map is not None:
        for m in marker_map.markers.values():
            planes.setdefault(m.plane, 0)
    return {
        "markers": [],
        "unknown_markers": [],
        "plane_counts": planes,
        "rejected_count": 0,
    }


def build_marker_report(
    info: dict[str, Any],
    marker_map: MarkerMap,
    cal: CameraCalibration | None = None,
) -> tuple[bool, Px, dict[str, Any], list[float]]:
    """Build JSON-serializable 2D marker positions (and per-marker reprojection RMS when calibrated)."""
    model = CameraModel(cal) if cal is not None else None
    corner_errors: list[float] = []
    known: list[dict[str, Any]] = []

    for mid, observed in zip(info["matched_ids"], info["matched_corners"]):
        mdef = marker_map.markers[mid]
        pts = np.asarray(observed, dtype=np.float64).reshape(4, 2)
        reproj_px: float | None = None
        if model is not None:
            pts_3d = np.asarray(mdef.corners_mm, dtype=np.float64)
            try:
                projected = model.project_many(pts_3d)
                dists = np.linalg.norm(pts - projected, axis=1)
                corner_errors.extend(float(d) for d in dists)
                reproj_px = round(float(np.sqrt(np.mean(dists ** 2))), 2)
            except Exception:
                reproj_px = None
        known.append({
            "id": int(mid),
            "plane": mdef.plane,
            "u": round(float(pts[:, 0].mean()), 1),
            "v": round(float(pts[:, 1].mean()), 1),
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
            "reproj_px": reproj_px,
        })
    known.sort(key=lambda m: m["id"])

    unknown: list[dict[str, Any]] = []
    seen_unk: set[int] = set()
    for mid, observed in zip(info["unknown_ids"], info["unknown_corners"]):
        imid = int(mid)
        if imid in seen_unk:
            continue
        seen_unk.add(imid)
        pts = np.asarray(observed, dtype=np.float64).reshape(4, 2)
        unknown.append({
            "id": imid,
            "u": round(float(pts[:, 0].mean()), 1),
            "v": round(float(pts[:, 1].mean()), 1),
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
        })
    unknown.sort(key=lambda m: m["id"])

    plane_counts = {"floor": 0, "far_x": 0, "far_y": 0}
    for m in marker_map.markers.values():
        plane_counts.setdefault(m.plane, 0)
    for plane, cnt in (info.get("plane_counts") or {}).items():
        plane_counts[str(plane)] = int(cnt)

    report = {
        "markers": known,
        "unknown_markers": unknown,
        "plane_counts": plane_counts,
        "rejected_count": int(info.get("rejected_count", 0)),
    }
    if model is None or not corner_errors:
        return False, float("inf"), report, corner_errors
    median_err = float(np.median(np.asarray(corner_errors, dtype=np.float64)))
    return True, median_err, report, corner_errors


class PoseChecker:
    """Check camera pose residual every 1 s; flag moved if > max_error_px, and report visible marker positions."""

    def __init__(self, marker_map: MarkerMap, max_error_px: Px = 2.0) -> None:
        self.marker_map = marker_map
        self.max_error_px = float(max_error_px)
        self._detector = _aruco_detector()

    def inspect(
        self,
        image: np.ndarray,
        cal: CameraCalibration | None = None,
    ) -> tuple[bool, Px, dict[str, Any]]:
        """Detect visible markers, return (pose_ok, median_residual_px, marker_report)."""
        info = detect_markers_debug(image, self.marker_map, self._detector)
        has_err, err_px, report, _ = build_marker_report(info, self.marker_map, cal)
        if not has_err:
            return False, float("inf"), report
        return (err_px <= self.max_error_px), err_px, report

    def check(self, image: np.ndarray, cal: CameraCalibration) -> tuple[bool, Px]:
        """Return (ok, residual_px) for visible markers against cal."""
        ok, err_px, _ = self.inspect(image, cal)
        return ok, err_px


def _pose_worker_main(
    marker_map: MarkerMap,
    max_error_px: float,
    in_q: Any,
    out_q: Any,
    cpu: int | None,
) -> None:
    if cpu is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(cpu)})
        except OSError:
            pass
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    checker = PoseChecker(marker_map, max_error_px=max_error_px)
    while True:
        item = in_q.get()
        if item is None:
            break
        image, cal = item
        ok, err_px, report = checker.inspect(image, cal)
        try:
            out_q.put_nowait((ok, err_px, report, cal is not None))
        except queue.Full:
            pass


class PoseCheckWorker:
    """Run PoseChecker + marker detection in a separate low-priority process (core 2) outside camera_action."""

    def __init__(self, marker_map: MarkerMap, max_error_px: Px = 2.0, cpu: int | None = 2) -> None:
        self._marker_map = marker_map
        self._max_error_px = float(max_error_px)
        self._cpu = cpu
        self._ctx = mp.get_context("spawn")
        self._in_q: Any = self._ctx.Queue(maxsize=1)
        self._out_q: Any = self._ctx.Queue(maxsize=8)
        self._proc: Any = None
        self.dropped: int = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._proc = self._ctx.Process(
            target=_pose_worker_main,
            args=(self._marker_map, self._max_error_px, self._in_q, self._out_q, self._cpu),
            name="vlt-pose-check",
            daemon=True,
        )
        self._proc.start()

    def submit(self, image: np.ndarray, cal: CameraCalibration | None = None) -> bool:
        """Non-blocking snapshot submit; False if worker is still busy."""
        if self._proc is None or not self._proc.is_alive():
            self.start()
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        try:
            self._in_q.put_nowait((gray, cal))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def poll_inspection(self) -> tuple[bool, Px, dict[str, Any], bool] | None:
        """Non-blocking check for the newest (ok, residual_px, marker_report, checked_cal) result."""
        latest: tuple[bool, Px, dict[str, Any], bool] | None = None
        while True:
            try:
                latest = self._out_q.get_nowait()
            except queue.Empty:
                break
        return latest

    def poll_result(self) -> tuple[bool, Px] | None:
        """Non-blocking check for the newest pose-check (ok, residual_px) result."""
        res = self.poll_inspection()
        return None if res is None else (res[0], res[1])

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._in_q.put_nowait(None)
            except Exception:
                pass
            self._proc.join(timeout=1.5)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None
