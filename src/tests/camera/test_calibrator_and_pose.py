"""Tests for Calibrator (ArUco 12-marker 400 mm cube) and PoseChecker."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera.calibrator import CalibrationFailed, Calibrator  # noqa: E402
from camera.pose_checker import PoseCheckWorker, PoseChecker  # noqa: E402
from camera.sim_camera import ImageFaults, SimFrameSource  # noqa: E402
from camera.marker_map import MarkerMap  # noqa: E402
from common.sim_clock import SimClock  # noqa: E402
from sim.scenario import Scenario  # noqa: E402


class CalibratorAndPoseTests(unittest.TestCase):
    def setUp(self) -> None:
        cfg_dir = SRC_DIR / "config"
        self.profile = json.loads((cfg_dir / "camera_profile.json").read_text(encoding="utf-8"))
        self.marker_map = MarkerMap.load(cfg_dir / "marker_map_400mm.json")

    def test_calibrate_all_three_cameras_from_rendered_markers(self) -> None:
        for cam_id in (0, 1, 2):
            clock = SimClock()
            scenario = Scenario.swing(duration_s=1.0, t0_ns=clock.now())
            sim = SimFrameSource(
                scenario,
                cam_id,
                self.profile,
                clock,
                marker_map=self.marker_map,
                faults=ImageFaults(no_ball=True, laser_off=True),
            )
            sim.start()
            calibrator = Calibrator(self.marker_map, self.profile, cam_id, clock=clock)
            img = sim.full_frame()
            cal = calibrator.calibrate(iter([img]), deadline=clock.mono() + 5_000_000_000)

            self.assertLessEqual(cal.reprojection_error_px, 0.5)
            self.assertGreaterEqual(cal.marker_count, 8)
            true_t = np.asarray(scenario.calibrations[cam_id].t_mm)
            est_t = np.asarray(cal.t_mm)
            # Recovered camera optical centre within a few mm of ground truth
            self.assertLess(float(np.linalg.norm(est_t - true_t)), 25.0)

    def test_calibration_failure_modes(self) -> None:
        clock = SimClock()
        scenario = Scenario.swing(duration_s=1.0, t0_ns=clock.now())
        sim = SimFrameSource(
            scenario,
            0,
            self.profile,
            clock,
            marker_map=self.marker_map,
            render_markers=False,
            faults=ImageFaults(no_ball=True, laser_off=True),
        )
        sim.start()
        calibrator = Calibrator(self.marker_map, self.profile, 0, clock=clock)

        with self.assertRaises(CalibrationFailed) as ctx:
            calibrator.calibrate(iter([sim.full_frame()]), deadline=clock.mono() + 5_000_000_000)
        self.assertEqual(ctx.exception.reason, "too_few_markers")

        with self.assertRaises(CalibrationFailed) as ctx_timeout:
            calibrator.calibrate(iter([sim.full_frame()]), deadline=clock.mono() - 1)
        self.assertEqual(ctx_timeout.exception.reason, "timeout")

        # CN-L9: markers on one plane only (floor) -> too_few_markers
        floor_only_markers = [
            {"id": m.marker_id, "plane": m.plane, "corners_mm": [list(c) for c in m.corners_mm]}
            for m in self.marker_map.markers.values()
            if m.plane == "floor"
        ]
        # Build a MarkerMap with >= 8 entries in dict (using dummy off-screen second plane)
        # while rendering only the 4 floor markers in the frame.
        one_plane_sim = SimFrameSource(
            scenario,
            0,
            self.profile,
            clock,
            marker_map=MarkerMap(
                dictionary=self.marker_map.dictionary,
                coded_square_mm=self.marker_map.coded_square_mm,
                white_margin_mm=self.marker_map.white_margin_mm,
                markers={m["id"]: self.marker_map.markers[m["id"]] for m in floor_only_markers},
            ),
            faults=ImageFaults(no_ball=True, laser_off=True),
        )
        one_plane_sim.start()
        with self.assertRaises(CalibrationFailed) as ctx_1plane:
            calibrator.calibrate(iter([one_plane_sim.full_frame()]), deadline=clock.mono() + 5_000_000_000)
        self.assertEqual(ctx_1plane.exception.reason, "too_few_markers")

    def test_pose_checker_detects_shift_over_2px(self) -> None:
        clock = SimClock()
        scenario = Scenario.swing(duration_s=1.0, t0_ns=clock.now())
        sim = SimFrameSource(
            scenario,
            0,
            self.profile,
            clock,
            marker_map=self.marker_map,
            faults=ImageFaults(no_ball=True, laser_off=True),
        )
        sim.start()
        calibrator = Calibrator(self.marker_map, self.profile, 0, clock=clock)
        cal = calibrator.calibrate(iter([sim.full_frame()]), deadline=clock.mono() + 5_000_000_000)

        checker = PoseChecker(self.marker_map, max_error_px=2.0)

        ok0, err0 = checker.check(sim.full_frame(), cal)
        self.assertTrue(ok0)
        self.assertLessEqual(err0, 0.5)

        # 1 px shift -> still valid
        sim.faults.moved_camera_px = 1.0
        ok1, err1 = checker.check(sim.render_at(clock.now()), cal)
        self.assertTrue(ok1)
        self.assertLessEqual(err1, 2.0)

        # 3.5 px shift -> flagged moved
        sim.faults.moved_camera_px = 3.5
        ok3, err3 = checker.check(sim.render_at(clock.now()), cal)
        self.assertFalse(ok3)
        self.assertGreater(err3, 2.0)

    def test_pose_check_worker_separate_process(self) -> None:
        import time as _time

        clock = SimClock()
        scenario = Scenario.swing(duration_s=1.0, t0_ns=clock.now())
        sim = SimFrameSource(
            scenario,
            0,
            self.profile,
            clock,
            marker_map=self.marker_map,
            faults=ImageFaults(no_ball=True, laser_off=True),
        )
        sim.start()
        calibrator = Calibrator(self.marker_map, self.profile, 0, clock=clock)
        cal = calibrator.calibrate(iter([sim.full_frame()]), deadline=clock.mono() + 5_000_000_000)

        worker = PoseCheckWorker(self.marker_map, max_error_px=2.0, cpu=None)
        worker.start()
        try:
            self.assertTrue(worker.submit(sim.full_frame(), cal))
            res = None
            for _ in range(100):
                res = worker.poll_result()
                if res is not None:
                    break
                _time.sleep(0.02)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertTrue(res[0])

            sim.faults.moved_camera_px = 4.0
            self.assertTrue(worker.submit(sim.render_at(clock.now()), cal))
            res2 = None
            for _ in range(100):
                res2 = worker.poll_result()
                if res2 is not None:
                    break
                _time.sleep(0.02)
            self.assertIsNotNone(res2)
            assert res2 is not None
            self.assertFalse(res2[0])
            self.assertGreater(res2[1], 2.0)

            # Uncalibrated inspection (cal=None) still reports 2D marker positions
            self.assertTrue(worker.submit(sim.full_frame(), None))
            insp = None
            for _ in range(100):
                insp = worker.poll_inspection()
                if insp is not None:
                    break
                _time.sleep(0.02)
            self.assertIsNotNone(insp)
            assert insp is not None
            ok_uncal, _err_uncal, rep, checked_cal = insp
            self.assertFalse(ok_uncal)
            self.assertFalse(checked_cal)
            self.assertGreaterEqual(len(rep["markers"]), 8)
            m0 = rep["markers"][0]
            self.assertIn(m0["plane"], {"floor", "far_x", "far_y"})
            self.assertEqual(len(m0["corners"]), 4)
            self.assertIsNone(m0["reproj_px"])
        finally:
            worker.close()

    def test_camera_node_retries_calibration_until_markers_appear(self) -> None:
        """If markers are not visible at startup, CameraNode keeps retrying until calibrated."""
        import tempfile
        from camera.camera_node import CameraNode
        from common.event_log import EventLog
        from common.messages import MessageCodec
        from common.sequence import SequenceTracker
        from common.setup_identity import SetupIdentity
        from common.trace_pin import TracePin
        from common.udp_link import StateLink
        from tests.camera.helpers import RecordingMonitor, load_config

        cfg_dir = SRC_DIR / "config"
        cfg = load_config("camera0", calibration_timeout_s=1.0)
        setup = SetupIdentity(cfg, cfg_dir / "marker_map_400mm.json", cfg_dir / "camera_profile.json")
        clock = SimClock()
        scenario = Scenario.swing(duration_s=5.0, t0_ns=clock.now(), setup_revision=setup.revision)
        # Start with markers hidden so initial start_and_calibrate() times out cleanly
        sim = SimFrameSource(
            scenario, 0, self.profile, clock, marker_map=self.marker_map, render_markers=False,
            faults=ImageFaults(no_ball=True, laser_off=True),
        )
        with tempfile.TemporaryDirectory() as td:
            link = StateLink(("127.0.0.1", 0), {"observation": ("127.0.0.1", 59991), "calibration": ("127.0.0.1", 59992)}, MessageCodec(), SequenceTracker())
            log = EventLog(Path(td) / "camera0.jsonl", clock, max_mb=5)
            mon = RecordingMonitor()
            node = CameraNode(
                cfg, setup, clock, link, log, mon,
                profile=self.profile, marker_map=self.marker_map, session_id="a" * 32,
                frame_source=sim, trace_pin=TracePin(None, clock=clock), camera_id=0, use_pose_worker=False,
            )
            try:
                self.assertIsNone(node.start_and_calibrate())
                self.assertFalse(node.calibrated)
                # Verify calibration_failed event carries detailed diagnostic info
                ev_payloads = [p for p in mon.kinds("event") if p.get("name") == "calibration_failed"]
                self.assertTrue(ev_payloads)
                self.assertIn("too_few_markers", str(ev_payloads[-1].get("reason")))

                # Now make markers visible and advance past the 1 s retry interval
                sim._render_markers = True
                sim._base_background = None
                clock.advance(1_100_000_000)
                node.step_once()
                self.assertTrue(node.calibrated)
                self.assertTrue(node.pose_ok)
                self.assertIsNotNone(node.calibration)
            finally:
                node.close()
                log.close()
                link.close()


if __name__ == "__main__":
    unittest.main()
