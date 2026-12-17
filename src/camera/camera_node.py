"""CameraNode main loop orchestrating calibration, detection, pose checking, and UDP output.

Runs on the control team's shared package `common/` (20-concept.v3.md §11.8). Observation goes to
the control node's observation port, CameraCalibration to its calibration port (D-1, port-map.md).
"""

from __future__ import annotations

import os

# Test branch: NumPy's OpenBLAS (and OpenMP) worker threads busy-wait between calls. On the rig
# that cost the Pi 3 a whole core of system time and starved ptp4l (clock offset 0.4-0.6 ms instead
# of < 0.1 ms). One thread each; must be set before NumPy and OpenCV are imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import base64
import json
import secrets
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from camera.calibrator import CalibrationFailed, Calibrator, _aruco_detector, detect_markers_debug
from camera.detector import Detection, Detector
from camera.frame_source import Frame, FrameSource
from camera.marker_map import MarkerMap
from camera.monitor_image_worker import MonitorImageWorker
from camera.pose_checker import PoseCheckWorker, PoseChecker, empty_marker_report
from common.camera_model import CameraModel
from common.clock_status import ClockStatus
from common.config import Config, calibration_limit_px, debug_limit_warning, pose_check_limit_px
from common.event_log import EventLog
from common.messages import BallObservation, CameraCalibration, MessageCodec, Observation, SpotObservation
from common.monitor_link import MonitorLink
from common.node_health import NodeHealth
from common.rt_loop import RtLoop
from common.sequence import SequenceTracker
from common.setup_identity import SetupIdentity
from common.trace_pin import TracePin
from common.udp_link import StateLink
from common.types import MonoNs, Ns

# Camera-team values that are not configuration keys yet (OQ-19): the concept's numbers.
# Calibration timeout, reprojection limit and announce period are configuration keys (§10, OQ-19).
STATUS_PERIOD_NS = 50_000_000                    # status ≤ 20 Hz (§11.1)
HEALTH_PERIOD_NS = 1_000_000_000                 # health every 1 s (§11.1); diagnostics: MonitorLink


class CameraNode:
    """Camera node orchestrator (ground state -> calibrate -> frame-paced loop + pose check)."""

    def __init__(
        self,
        config: Config,
        setup: SetupIdentity,
        clock: ClockStatus,
        link: StateLink,
        log: EventLog,
        monitor: MonitorLink,
        profile: dict[str, Any],
        marker_map: MarkerMap,
        session_id: str,
        frame_source: Any | None = None,
        trace_pin: TracePin | None = None,
        camera_id: int | None = None,
        use_pose_worker: bool = False,
        calibration_out_path: Path | None = None,
        save_images_dir: Path | None = None,
        verbose: bool = False,
        dump_obs_path: Path | None = None,
        debug_markers: bool = False,
        use_image_worker: bool = False,
    ) -> None:
        self.config = config
        self.setup = setup
        self.clock = clock
        self.link = link
        self.log = log
        self.monitor = monitor
        self.camera_id = int(camera_id if camera_id is not None else config.node.removeprefix("camera"))
        self.profile = profile
        self.marker_map = marker_map
        self.session_id: str = session_id  # 32 hex, shared with MonitorLink (MonitorMessage envelope)
        self.calibration_out_path = calibration_out_path
        self.save_images_dir = save_images_dir
        self.verbose = bool(verbose)
        self.debug_markers = bool(debug_markers)
        self._dump_obs_fh = None
        if dump_obs_path is not None:
            dump_obs_path.parent.mkdir(parents=True, exist_ok=True)
            self._dump_obs_fh = dump_obs_path.open("w", encoding="utf-8")
        if self.save_images_dir is not None:
            self.save_images_dir.mkdir(parents=True, exist_ok=True)

        self.frame_source = frame_source or FrameSource(profile, clock)
        self.detector = Detector(profile, ball_colour=config.get("debug_ball_colour"))
        self.calibrator = Calibrator(
            marker_map=marker_map,
            profile=profile,
            camera_id=self.camera_id,
            clock=clock,
            session_id=self.session_id,
            setup_revision=setup.revision,
            max_reprojection_px=calibration_limit_px(config),
        )
        max_pose_err = pose_check_limit_px(config)
        warning = debug_limit_warning(config)
        if warning:
            print(f"[cam{self.camera_id}] {warning}", flush=True)
        self.pose_checker = PoseChecker(marker_map=marker_map, max_error_px=max_pose_err)
        self.use_pose_worker = bool(use_pose_worker)
        self._pose_worker: PoseCheckWorker | None = (
            PoseCheckWorker(marker_map, max_error_px=max_pose_err, cpu=2) if self.use_pose_worker else None
        )
        self.trace_pin = trace_pin or TracePin(config.get("trace_pin"), clock=clock)
        self.health = NodeHealth(clock, setup.revision)
        frame_period_ns = int(float(profile.get("capture", {}).get("maximum_frame_period_ms", 13)) * 1_000_000)
        self.rt_loop = RtLoop(clock, period_ns=frame_period_ns, phase_ns=0, priority=50, cpu=3,
                              trace_pin=self.trace_pin)
        self._codec = MessageCodec()

        # Ground state (F-VLT-28)
        self.calibrated: bool = False
        self.pose_ok: bool = False
        self._moved_latched: bool = False
        self._pose_warn_only: bool = bool(config.get("debug_pose_check_warn_only"))
        self.calibration: CameraCalibration | None = None
        self.last_pose_error_px: float = 0.0
        self._frame_seq: int = 0
        self._skipped_frames: int = 0
        self._last_src_seq: int | None = None
        self._last_cal_announce_mono: MonoNs = 0
        self._last_cal_retry_mono: MonoNs = 0
        self._last_cal_fail_event_mono: MonoNs = 0
        self._cal_retry_period_ns: int = 1_000_000_000  # retry calibration at 1 Hz until calibrated
        self._last_pose_check_mono: MonoNs = 0
        self._last_image_push_mono: MonoNs = 0
        self._last_marker_debug_mono: MonoNs = 0
        self._cached_marker_debug: dict[str, Any] | None = None
        self._latest_marker_report: dict[str, Any] = empty_marker_report(marker_map)
        self._last_cal_failure_text: str = ""
        self._last_cal_rms_px: float | None = None
        self._last_status_push_mono: MonoNs = 0
        self._last_health_mono: MonoNs = 0
        self._recent_frame_monos: list[MonoNs] = []
        self.observations_sent: int = 0
        self.calibrations_sent: int = 0
        self.balls_detected: int = 0
        self.spots_detected: int = 0

        self._cal_timeout_ns = int(float(config.get("calibration_timeout_s")) * 1_000_000_000)
        self._cal_announce_period_ns = int(config.get("calibration_announce_period_ms")) * 1_000_000
        self._pose_period_ns = int(float(config.get("pose_check_period_s")) * 1_000_000_000)
        self._status_period_ns = STATUS_PERIOD_NS
        img_rate = float(config.get("monitor_image_rate_hz"))
        self._image_period_ns = int(1_000_000_000 / img_rate) if img_rate > 0 else 0
        self._monitor_w, self._monitor_h = [int(x) for x in config.get("monitor_image_size")]
        # DEBUG BRANCH: the preview JPEG (12-14 ms on a Pi 3) is made in a thread, not in camera_action.
        # Its marker overlay uses its own ArUco detector: the calibrator's is used by the loop.
        self._preview_aruco = _aruco_detector()
        self._image_worker: MonitorImageWorker | None = (
            MonitorImageWorker(self._render_monitor_image, avoid_cpu=3)
            if use_image_worker and self._image_period_ns > 0 else None
        )

    def _record_event(self, kind: str, **fields: Any) -> None:
        self.log.event(kind, **fields)
        self.monitor.push("event", {
            "name": kind,
            "t_mono_ns": str(self.clock.mono()),
            "reason": fields.get("reason"),
            "details": {k: v for k, v in fields.items() if k != "reason"},
        })

    def _install_marker_regions(self, cal: CameraCalibration, reference: np.ndarray) -> None:
        model = CameraModel(cal)
        polys: list[np.ndarray] = []
        margin_frac = self.marker_map.white_margin_mm / self.marker_map.coded_square_mm
        for mid in cal.marker_ids:
            mdef = self.marker_map.markers.get(mid)
            if mdef is None:
                continue
            try:
                pts = model.project_many(np.asarray(mdef.corners_mm, dtype=np.float64))
            except Exception:
                continue
            center = pts.mean(axis=0, keepdims=True)
            padded = center + (pts - center) * (1.0 + 2.2 * margin_frac)
            polys.append(np.round(padded).astype(np.int32))
        self.detector.set_marker_regions(polys, reference)

    def _adopt_calibration(self, cal: CameraCalibration, reference_image: np.ndarray) -> CameraCalibration:
        """Install a validated CameraCalibration, persist it, and announce it to peers/monitor."""
        self.calibration = cal
        self.calibrated = True
        self.pose_ok = True
        self._moved_latched = False
        self.last_pose_error_px = cal.reprojection_error_px
        self._last_cal_failure_text = ""
        self._last_cal_rms_px = cal.reprojection_error_px
        _, _, self._latest_marker_report = self.pose_checker.inspect(reference_image, cal)
        self._install_marker_regions(cal, reference_image)
        if self.calibration_out_path is not None:
            self.setup.store(self.calibration_out_path, cal)
        self.announce_calibration()
        summary = (
            f"rms={cal.reprojection_error_px:.3f}px ids={list(cal.marker_ids)} "
            f"pos=({cal.t_mm[0]:.0f},{cal.t_mm[1]:.0f},{cal.t_mm[2]:.0f})mm"
        )
        self._record_event(
            "calibration_ok",
            reason=summary,
            camera_id=self.camera_id,
            reprojection_px=round(cal.reprojection_error_px, 3),
            marker_ids=list(cal.marker_ids),
        )
        print(f"[cam{self.camera_id}] calibrated OK: {summary}", flush=True)
        return cal

    def _retry_calibration(self, image: np.ndarray, now_mono: MonoNs) -> None:
        """Keep attempting calibration at 1 Hz until calibrated (unless camera moved after calibrating)."""
        self._last_cal_retry_mono = now_mono
        try:
            cal = self.calibrator.try_calibrate_frame(image)
        except CalibrationFailed as exc:
            if self._pose_worker is None:
                _, _, self._latest_marker_report = self.pose_checker.inspect(image, None)
            summary = Calibrator.format_debug(exc.details) if exc.details else exc.reason
            self._last_cal_failure_text = f"{exc.reason} ({summary})" if exc.details else exc.reason
            self._last_cal_rms_px = exc.details.get("best_rms_px")
            # Emit residual/PnP failure events at most every 5 s so the dashboard shows why PnP failed
            if exc.reason == "residual" and (now_mono - self._last_cal_fail_event_mono >= 5_000_000_000):
                self._last_cal_fail_event_mono = now_mono
                extra = {k: v for k, v in exc.details.items() if k != "reason"}
                self._record_event("calibration_failed", reason=self._last_cal_failure_text, camera_id=self.camera_id, **extra)
                print(f"[cam{self.camera_id}] calibration retry failed: {self._last_cal_failure_text}", flush=True)
            return
        self._adopt_calibration(cal, image)

    def start_and_calibrate(self) -> CameraCalibration | None:
        """Start FrameSource and execute automatic start-up calibration within timeout."""
        self.frame_source.start()
        if self._pose_worker is not None:
            self._pose_worker.start()
        deadline = self.clock.mono() + self._cal_timeout_ns
        last_image: list[np.ndarray] = []  # newest calibration frame = Detector reference (ADR-VLT-028)

        def _frame_iter():
            while self.clock.mono() <= deadline:
                fr = self.frame_source.next_frame(timeout_ms=20)
                if fr is not None:
                    last_image[:] = [fr.image]
                    yield fr.image

        try:
            cal = self.calibrator.calibrate(_frame_iter(), deadline=deadline)
        except CalibrationFailed as exc:
            self.calibrated = False
            self.pose_ok = False
            self.calibration = None
            if last_image:
                _, _, self._latest_marker_report = self.pose_checker.inspect(last_image[0], None)
            summary = Calibrator.format_debug(exc.details) if exc.details else ""
            reason_str = f"{exc.reason} ({summary})" if summary else exc.reason
            self._last_cal_failure_text = reason_str
            self._last_cal_rms_px = exc.details.get("best_rms_px")
            self._last_cal_retry_mono = self.clock.mono()
            self._last_cal_fail_event_mono = self._last_cal_retry_mono
            exp_us = getattr(self.frame_source, "_locked_exposure_us", None)
            gain = getattr(self.frame_source, "_locked_gain", None)
            extra = {k: v for k, v in exc.details.items() if k != "reason"}
            if exp_us is not None:
                extra["exposure_us"] = exp_us
            if gain is not None:
                extra["analogue_gain"] = round(float(gain), 2)
            self._record_event("calibration_failed", reason=reason_str, camera_id=self.camera_id, **extra)
            print(f"[cam{self.camera_id}] calibration_failed (will keep retrying): {reason_str} exp={exp_us}us gain={gain}", flush=True)
            return None

        return self._adopt_calibration(cal, last_image[0])

    def announce_calibration(self) -> bool:
        if self.calibration is None or not self.calibrated:
            return False
        ok = self.link.send("calibration", self.calibration)
        if ok:
            self.calibrations_sent += 1
        try:
            self.monitor.push("CameraCalibration", self._codec.encode(self.calibration))
        except ValueError:
            pass
        self._last_cal_announce_mono = self.clock.mono()
        return ok

    def _apply_pose_result(self, ok: bool, err_px: float) -> bool:
        self.last_pose_error_px = err_px
        self.pose_ok = ok
        if not ok and self._pose_warn_only:
            # DEBUG (test branch): report, but keep the calibration (debug_pose_check_warn_only)
            self._record_event(
                "camera_moved",
                reason="pose_error_exceeded",
                camera_id=self.camera_id,
                reprojection_px=round(err_px, 3) if np.isfinite(err_px) else None,
                ignored=True,
            )
            print(f"[cam{self.camera_id}] DEBUG pose check {err_px:.2f} px over the limit: ignored", flush=True)
            return ok
        if not ok:
            self.calibrated = False
            self._moved_latched = True
            self._record_event(
                "camera_moved",
                reason="pose_error_exceeded",
                camera_id=self.camera_id,
                reprojection_px=round(err_px, 3) if np.isfinite(err_px) else None,
            )
        return ok

    def run_pose_check(self, image: np.ndarray) -> bool:
        """Run one pose check inline against the calibrated model; mark uncalibrated on > 2 px shift."""
        if not self.calibrated or self.calibration is None:
            return False
        ok, err_px, report = self.pose_checker.inspect(image, self.calibration)
        self._latest_marker_report = report
        self._last_pose_check_mono = self.clock.mono()
        return self._apply_pose_result(ok, err_px)

    def _draw_marker_debug(self, bgr: np.ndarray, sx: float, sy: float, image: np.ndarray, now_mono: MonoNs) -> None:
        """Draw live ArUco marker boxes, IDs, plane counts, and luma HUD on the monitor preview."""
        if self._cached_marker_debug is None or (now_mono - self._last_marker_debug_mono >= 1_000_000_000):
            self._last_marker_debug_mono = now_mono
            info = detect_markers_debug(image, self.marker_map, self._preview_aruco)
            self._cached_marker_debug = info
            if self.debug_markers or self.verbose:
                pc = info["plane_counts"]
                print(
                    f"[cam{self.camera_id} markers] known={sorted(info['matched_ids'])} "
                    f"unknown={sorted(set(info['unknown_ids']))} "
                    f"planes=fl:{pc.get('floor',0)}/fx:{pc.get('far_x',0)}/fy:{pc.get('far_y',0)} "
                    f"rej={info['rejected_count']} Y={info['luma_mean']:.0f}/{info['luma_p95']:.0f}",
                    flush=True,
                )

        info = self._cached_marker_debug
        # Rejected candidate quads (thin red)
        for pts in info["rejected_corners"][:20]:
            poly = np.round(pts * np.array([sx, sy])).astype(np.int32)
            cv2.polylines(bgr, [poly], True, (0, 0, 210), 1, cv2.LINE_AA)
        # Unknown ArUco IDs (orange)
        for mid, pts in zip(info["unknown_ids"], info["unknown_corners"]):
            poly = np.round(pts * np.array([sx, sy])).astype(np.int32)
            cv2.polylines(bgr, [poly], True, (0, 165, 255), 1, cv2.LINE_AA)
            cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
            cv2.putText(bgr, f"?{mid}", (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1, cv2.LINE_AA)
        # Known ArUco markers in marker_map (bright green + ID)
        for mid, pts in zip(info["matched_ids"], info["matched_corners"]):
            poly = np.round(pts * np.array([sx, sy])).astype(np.int32)
            cv2.polylines(bgr, [poly], True, (0, 240, 0), 2, cv2.LINE_AA)
            cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
            cv2.putText(bgr, str(mid), (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        # Compact HUD banner at bottom of preview (always visible even on scrolled narrow viewports)
        pc = info["plane_counts"]
        ids_str = ",".join(str(x) for x in sorted(info["matched_ids"])) or "none"
        line1 = f"IDs:[{ids_str}] fl:{pc.get('floor',0)} fx:{pc.get('far_x',0)} fy:{pc.get('far_y',0)}"
        gain = getattr(self.frame_source, "_locked_gain", 0.0)
        rms_px = self._last_cal_rms_px
        rms_part = f" rms:{rms_px:.2f}px" if rms_px is not None else ""
        line2 = f"rej:{info['rejected_count']} Y:{info['luma_mean']:.0f}/{info['luma_p95']:.0f} g:{gain:.1f}{rms_part}"
        h_img = bgr.shape[0]
        cv2.rectangle(bgr, (0, h_img - 28), (bgr.shape[1], h_img), (15, 15, 20), -1)
        cv2.putText(bgr, line1[:46], (4, h_img - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 255, 120) if info["matched_ids"] else (80, 180, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, line2[:46], (4, h_img - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 220), 1, cv2.LINE_AA)

    def _push_monitor_image(self, frame_seq: int, t_exp_ns: Ns, image: np.ndarray, det: Detection) -> None:
        if self._image_period_ns <= 0:
            return
        now_mono = self.clock.mono()
        if now_mono - self._last_image_push_mono < self._image_period_ns:
            return
        self._last_image_push_mono = now_mono
        # Marker boxes and status bar only with --debug-markers (test branch): they cost a second full
        # ArUco detection per second; the journal's calibration line carries the same numbers.
        job = (frame_seq, t_exp_ns, image, det, self.debug_markers, now_mono, self._latest_marker_report)
        if self._image_worker is not None:
            self._image_worker.submit(job)       # frame images are fresh arrays per capture: no copy needed
        else:
            self._render_monitor_image(job)

    @staticmethod
    def _scale_markers(markers: list[dict[str, Any]], sx: float, sy: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in markers:
            entry: dict[str, Any] = {
                "id": m["id"],
                "u": round(m["u"] * sx, 2),
                "v": round(m["v"] * sy, 2),
                "corners": [[round(pt[0] * sx, 2), round(pt[1] * sy, 2)] for pt in m["corners"]],
                "sensor_u": m["u"],
                "sensor_v": m["v"],
            }
            if "plane" in m:
                entry["plane"] = m["plane"]
            if "reproj_px" in m:
                entry["reproj_px"] = m["reproj_px"]
            out.append(entry)
        return out

    def _render_monitor_image(self, job: tuple) -> None:
        """Scale, annotate, JPEG-encode and push one preview (in the image worker thread when it runs)."""
        frame_seq, t_exp_ns, image, det, show_markers, now_mono, marker_rep = job
        h, w = image.shape[:2]
        tw = min(self._monitor_w, w)
        th = min(self._monitor_h, h)
        resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
        sx, sy = tw / float(w), th / float(h)
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        if show_markers:
            self._draw_marker_debug(bgr, sx, sy, image, now_mono)

        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
        if len(b64) > 40_000:
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
            if not ok:
                return
            b64 = base64.b64encode(enc.tobytes()).decode("ascii")
            if len(b64) > 40_000:
                return

        overlay = {
            "ball": None if det.ball is None else {
                "u": round(det.ball[0] * sx, 2),
                "v": round(det.ball[1] * sy, 2),
                "radius_px": round(det.ball[2] * ((sx + sy) * 0.5), 2),
            },
            "spot": None if det.spot is None else {
                "u": round(det.spot[0] * sx, 2),
                "v": round(det.spot[1] * sy, 2),
            },
            "markers": self._scale_markers(marker_rep["markers"], sx, sy),
            "unknown_markers": self._scale_markers(marker_rep["unknown_markers"], sx, sy),
            "marker_planes": dict(marker_rep["plane_counts"]),
            "marker_rejected": int(marker_rep["rejected_count"]),
            "markers_baked": bool(show_markers),
        }
        self.monitor.push("image", {
            "frame_seq": frame_seq,
            "t_exposure_ns": str(t_exp_ns),
            "width": tw,
            "height": th,
            "jpeg_b64": b64,
            "overlay": overlay,
        })

    def step_once(self, timeout_ms: int = 20) -> Observation | None:
        """Capture one frame and process it (tests and tools; the node loop is run())."""
        frame = self.frame_source.next_frame(timeout_ms=timeout_ms)
        if frame is None:
            return None
        return self.process_frame(frame)

    def process_frame(self, frame: Frame) -> Observation:
        """Detect, send Observation, and perform periodic auxiliary work (the camera action)."""
        if self._last_src_seq is not None:
            gap = (frame.seq - self._last_src_seq - 1) & 0xFFFFFFFF
            if 0 < gap < 1_000_000:
                self._skipped_frames += gap
        self._last_src_seq = frame.seq

        det = self.detector.detect(frame, self.frame_source.row_time_ns)
        t_detected_ns = self.clock.now()
        sync = self.clock.sync()

        cal_id = self.calibration.calibration_id if self.calibration is not None else "0" * 64
        seq = self._frame_seq
        self._frame_seq = (self._frame_seq + 1) & 0xFFFFFFFF
        t_sent_ns = self.clock.now()

        obs = Observation(
            camera_id=self.camera_id,
            session_id=self.session_id,
            frame_seq=seq,
            setup_revision=self.setup.revision,
            calibration_id=cal_id,
            t_exposure_ns=frame.t_exposure_ns,
            t_ball_sample_ns=det.t_ball_sample_ns,
            t_spot_sample_ns=det.t_spot_sample_ns,
            t_readout_ns=frame.t_readout_ns,
            t_detected_ns=t_detected_ns,
            t_sent_ns=t_sent_ns,
            exposure_us=frame.exposure_us,
            analogue_gain=frame.analogue_gain,
            ball=None if det.ball is None else BallObservation(det.ball[0], det.ball[1], det.ball[2]),
            spot=None if det.spot is None else SpotObservation(det.spot[0], det.spot[1]),
            clock_offset_ns=sync.offset_ns,
            synced=sync.synced,
            calibration_valid=self.calibrated and self.calibration is not None,   # OQ-18 option 1
        )

        if self.link.send("observation", obs):
            self.observations_sent += 1
        self.trace_pin.pulse()

        try:
            self.monitor.push("Observation", self._codec.encode(obs))
        except ValueError:
            pass

        now_mono = self.clock.mono()
        if not self.calibrated and not self._moved_latched and (now_mono - self._last_cal_retry_mono >= self._cal_retry_period_ns):
            self._retry_calibration(frame.image, now_mono)

        if self.calibrated and (now_mono - self._last_cal_announce_mono >= self._cal_announce_period_ns):
            self.announce_calibration()

        if self._pose_worker is not None:
            worker_res = self._pose_worker.poll_inspection()
            if worker_res is not None:
                ok, err_px, report, checked_cal = worker_res
                self._latest_marker_report = report
                if checked_cal and self.calibrated:
                    self._apply_pose_result(ok, err_px)
            if now_mono - self._last_pose_check_mono >= self._pose_period_ns:
                self._last_pose_check_mono = now_mono
                self._pose_worker.submit(frame.image, self.calibration if self.calibrated else None)
        elif self.calibrated and (now_mono - self._last_pose_check_mono >= self._pose_period_ns):
            self.run_pose_check(frame.image)
        elif not self.calibrated and self._moved_latched and (now_mono - self._last_pose_check_mono >= self._pose_period_ns):
            self._last_pose_check_mono = now_mono
            _, _, self._latest_marker_report = self.pose_checker.inspect(frame.image, None)

        if det.ball is not None:
            self.balls_detected += 1
        if det.spot is not None:
            self.spots_detected += 1

        if self._dump_obs_fh is not None:
            try:
                self._dump_obs_fh.write(self._codec.encode(obs).decode("utf-8") + "\n")
            except ValueError:
                pass

        if self.verbose:
            b_str = f"({det.ball[0]:.1f}, {det.ball[1]:.1f}, r={det.ball[2]:.1f})" if det.ball else "None"
            s_str = f"({det.spot[0]:.1f}, {det.spot[1]:.1f})" if det.spot else "None"
            print(f"[cam{self.camera_id} seq={seq}] ball={b_str} spot={s_str} cal={self.calibrated} synced={sync.synced}")

        if self.save_images_dir is not None:
            out_png = self.save_images_dir / f"cam{self.camera_id}_{seq:06d}.png"
            bgr_raw = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_png), bgr_raw)

        if self.save_images_dir is not None and self.debug_markers:   # annotated copy: debug only
            overlay_img = bgr_raw.copy()
            if det.ball is not None:
                bx, by, br = int(round(det.ball[0])), int(round(det.ball[1])), max(2, int(round(det.ball[2])))
                cv2.circle(overlay_img, (bx, by), br, (0, 220, 0), 2, cv2.LINE_AA)
                cv2.drawMarker(overlay_img, (bx, by), (0, 220, 0), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            if det.spot is not None:
                sx, sy = int(round(det.spot[0])), int(round(det.spot[1]))
                cv2.drawMarker(overlay_img, (sx, sy), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
            hud = f"cam{self.camera_id} seq={seq} ball={'yes' if det.ball else 'no'} spot={'yes' if det.spot else 'no'} cal={self.calibrated}"
            cv2.putText(overlay_img, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(self.save_images_dir / f"cam{self.camera_id}_{seq:06d}_detected.png"), overlay_img)

        self._push_monitor_image(seq, frame.t_exposure_ns, frame.image, det)

        self._recent_frame_monos.append(now_mono)
        cutoff = now_mono - 1_000_000_000
        while len(self._recent_frame_monos) > 1 and self._recent_frame_monos[0] < cutoff:
            self._recent_frame_monos.pop(0)
        if len(self._recent_frame_monos) >= 2:
            span_s = max(1e-6, (self._recent_frame_monos[-1] - self._recent_frame_monos[0]) / 1e9)
            fps_est = round((len(self._recent_frame_monos) - 1) / span_s, 2)
        else:
            fps_est = 0.0

        if now_mono - self._last_status_push_mono >= self._status_period_ns:
            self._last_status_push_mono = now_mono
            reproj_val = float(self.last_pose_error_px) if np.isfinite(self.last_pose_error_px) else 999.0
            marker_rep = self._latest_marker_report
            self.monitor.push("status", {
                "calibrated": self.calibrated,
                "calibration_id": self.calibration.calibration_id if self.calibration is not None else None,
                "pose_ok": self.pose_ok,
                "reprojection_px": round(reproj_val, 3),
                "frame_rate_fps": fps_est,
                "ball_seen": det.ball is not None,
                "spot_seen": det.spot is not None,
                "exposure_us": frame.exposure_us,
                "analogue_gain": frame.analogue_gain,
                "synced": sync.synced,
                "clock_offset_ns": str(sync.offset_ns),
                "markers": marker_rep["markers"],
                "unknown_markers": marker_rep["unknown_markers"],
                "marker_planes": dict(marker_rep["plane_counts"]),
                "marker_rejected": int(marker_rep["rejected_count"]),
            })

        if now_mono - self._last_health_mono >= HEALTH_PERIOD_NS:
            self._last_health_mono = now_mono
            self.health.loops["camera_action"] = {
                "wcet_hwm_ms": round(self.rt_loop.stats.wcet_hwm_ns / 1e6, 3),
                "overruns": self.rt_loop.stats.overruns,
                "iterations": self.rt_loop.stats.slots,
            }
            self.monitor.push("health", self.health.sample())

        return obs

    def run(self, max_frames: int | None = None) -> None:
        """Calibrate, then the frame-paced loop on RtLoop (SCHED_FIFO, core 3, gen-0 GC in the slack)."""
        self.start_and_calibrate()
        self.rt_loop.run_paced(
            lambda: self.frame_source.next_frame(timeout_ms=20),
            lambda _i, frame: self.process_frame(frame),
            max_steps=max_frames,
        )

    def close(self) -> None:
        if self._dump_obs_fh is not None:
            self._dump_obs_fh.close()
            self._dump_obs_fh = None
        if self._pose_worker is not None:
            self._pose_worker.close()
        if self._image_worker is not None:
            self._image_worker.close()
        if hasattr(self.frame_source, "close"):
            self.frame_source.close()
        if hasattr(self.trace_pin, "close"):
            self.trace_pin.close()


def load_setup_or_log(
    config_path: Path,
    node: str,
    marker_map_path: Path,
    profile_path: Path,
    log: EventLog,
) -> tuple[Config, SetupIdentity, dict[str, Any], MarkerMap] | None:
    """Validate installation config, marker map, and camera profile; log setup_invalid on failure."""
    from common.config import ConfigError
    from common.setup_identity import SetupError

    try:
        cfg = Config.load(config_path, node=node)
        setup = SetupIdentity(cfg, marker_map_path, profile_path)
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        marker_map = MarkerMap.load(marker_map_path)
        return cfg, setup, profile, marker_map
    except ConfigError as exc:
        log.event("setup_invalid", reason=f"{exc.key}: {exc.rule}", file=str(config_path), rule=exc.rule)
        return None
    except SetupError as exc:
        log.event("setup_invalid", reason=exc.reason, file=exc.file, rule=exc.reason)
        return None


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (`vlt-camera`) supporting both hardware mode and `--sim` mode."""
    import argparse

    base_cfg_dir = Path(__file__).resolve().parents[1] / "config"
    parser = argparse.ArgumentParser(description="VLT Camera Node")
    parser.add_argument("--sim", action="store_true", help="Run without camera/Pi/PTP hardware using SimFrameSource + SimClock")
    parser.add_argument("--config", type=Path, default=base_cfg_dir / "config.toml")
    parser.add_argument("--marker-map", type=Path, default=base_cfg_dir / "marker_map_400mm.json")
    parser.add_argument("--profile", type=Path, default=base_cfg_dir / "camera_profile.json")
    parser.add_argument("--camera-id", type=int, choices=(0, 1, 2), default=0, help="Node camera0/1/2 of the configuration")
    parser.add_argument("--frames", type=int, default=None, help="Stop cleanly after N loop frames (useful in --sim)")
    parser.add_argument("--fps", type=float, default=100.0, help="Simulated frame rate in Hz (--sim only)")
    parser.add_argument("--no-ball", action="store_true", help="Inject no-ball fault in --sim mode")
    parser.add_argument("--moved-after", type=int, default=None, help="Inject >2 px camera shift after N frames in --sim mode")
    parser.add_argument("--trace-pin", type=int, default=None, help="Override GPIO BCM pin for TracePin")
    parser.add_argument("--inline-pose", action="store_true", help="Run PoseChecker inline instead of separate core-2 worker")
    parser.add_argument("--save-images", action="store_true", help="Save raw and annotated *_detected.png frames under <log-dir>/frames")
    parser.add_argument("--dump-obs", action="store_true", help="Write emitted Observation JSON lines to <log-dir>/camera<id>_observations.jsonl")
    parser.add_argument("--verbose", action="store_true", help="Print per-frame ball/spot detections to stdout")
    parser.add_argument("--debug-markers", action="store_true", help="Draw the ArUco marker boxes and status bar into the monitor image, log 1 Hz marker stats, "
                             "and save annotated *_detected.png copies with --save-images (all off by default)")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    args = parser.parse_args(argv)

    cam_id = int(args.camera_id)
    node_name = f"camera{cam_id}"
    boot_log = EventLog(args.log_dir / "startup.jsonl", ClockStatus(), max_mb=50)   # before the config exists
    loaded = load_setup_or_log(args.config, node_name, args.marker_map, args.profile, boot_log)
    boot_log.close()
    if loaded is None:
        return 2
    cfg, setup, profile, marker_map = loaded
    sync_limit_ns = int(cfg.get("clock_sync_limit_ms") * 1_000_000)

    if args.sim:
        from camera.sim_camera import ImageFaults, SimFrameSource
        from common.sim_clock import SimClock
        from sim.scenario import Scenario

        clock: Any = SimClock(sync_limit_ns=sync_limit_ns)
        scenario = Scenario.swing(release_mm=130.0, duration_s=60.0, seed=1, t0_ns=clock.now(), setup_revision=setup.revision)
        faults = ImageFaults(no_ball=args.no_ball)
        frame_source: Any = SimFrameSource(
            scenario=scenario,
            camera_id=cam_id,
            profile=profile,
            clock=clock,
            marker_map=marker_map,
            faults=faults,
            frame_rate_hz=args.fps,
        )
        trace = TracePin(None, clock=clock)
    else:
        clock = ClockStatus(sync_limit_ns=sync_limit_ns,
                            status_max_age_ns=int(cfg.get("sync_status_max_age_ms") * 1_000_000))
        clock.start()
        frame_source = FrameSource(profile, clock)
        pin = args.trace_pin if args.trace_pin is not None else cfg.get("trace_pin")
        trace = TracePin(pin, clock=clock)
    use_worker = not args.inline_pose

    addresses, ports = cfg.get("addresses"), cfg.get("ports")
    control_host = addresses["control"]
    link = StateLink(
        (addresses[node_name], 0),            # a sender binds any local port (port-map.md rule 2)
        {"observation": (control_host, ports["observation"]), "calibration": (control_host, ports["calibration"])},
        MessageCodec(),
        SequenceTracker(),
    )
    log = EventLog(args.log_dir / f"{node_name}.jsonl", clock, max_mb=cfg.get("log_max_mb"))
    session_id = secrets.token_hex(16)
    monitor = MonitorLink(cfg, node_name, clock, session_id)

    save_dir = (args.log_dir / "frames") if (args.save_images or cfg.get("store_images")) else None
    dump_obs = (args.log_dir / f"camera{cam_id}_observations.jsonl") if (args.dump_obs or args.save_images) else None
    node = CameraNode(
        cfg,
        setup,
        clock,
        link,
        log,
        monitor,
        profile=profile,
        marker_map=marker_map,
        session_id=session_id,
        frame_source=frame_source,
        trace_pin=trace,
        camera_id=cam_id,
        use_pose_worker=use_worker,
        use_image_worker=use_worker,
        calibration_out_path=args.log_dir / f"camera{cam_id}_calibration.json",
        save_images_dir=save_dir,
        verbose=args.verbose,
        dump_obs_path=dump_obs,
        debug_markers=args.debug_markers,
    )
    try:
        if args.sim and args.moved_after is not None:
            node.start_and_calibrate()
            limit = args.frames if args.frames is not None else (args.moved_after + 120)
            for idx in range(limit):
                if idx == args.moved_after:
                    frame_source.faults.moved_camera_px = 4.0
                node.step_once()
        else:
            node.run(max_frames=args.frames)
        if args.sim or args.verbose:
            cal_err = f"{node.calibration.reprojection_error_px:.3f}px" if node.calibration else "none"
            print(
                f"[cam{cam_id} summary] calibrated={node.calibrated} cal_err={cal_err} "
                f"frames={node.observations_sent} balls={node.balls_detected} spots={node.spots_detected}"
            )
    finally:
        if not args.sim:
            clock.stop()
        node.close()
        log.close()
        monitor.close()
        link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
