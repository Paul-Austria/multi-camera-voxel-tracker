"""Fused position, aim point and spot drawn into the camera images (S7 part 2 slice 2; F-VLT-38, D-63, D-64)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from monitor.monitor_server import MonitorServer
from monitor.overlay import project, project_markers
from tests.common import fixtures as fx
from tests.monitor.helpers import MS, S, config, image, monitor

T = 10 * S
CTRL = "c" * 32
T_EXP = int(fx.OBSERVATION["t_exposure_ns"])          # the image helper's exposure time
CAM = fx.CAMERA_CALIBRATION["camera_id"]
SIMPLE = {"K": [1000.0, 0.0, 320.0, 0.0, 1000.0, 240.0, 0.0, 0.0, 1.0], "distortion": [0.0] * 5,
          "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "t_mm": [0.0, 0.0, 0.0]}
HAVE_CV = all(importlib.util.find_spec(m) for m in ("numpy", "cv2"))


def slot(seq: int, t_slot: int, used=(), ball=(200.0, 200.0, 150.0), aim=(205.0, 200.0, 150.0), spot=None) -> dict:
    return {"slot_seq": seq, "t_slot_ns": str(t_slot), "t_start_ns": str(t_slot), "t_end_ns": str(t_slot + MS),
            "received": [], "discarded": [], "used": [{"camera_id": c, "seq": s} for c, s in used],
            "ball": None if ball is None else {"pos_mm": list(ball), "vel_mm_s": [0.0, 0.0, 0.0],
                                               "acc_mm_s2": [0.0, 0.0, 0.0], "residual_px": 0.3},
            "prediction": None if aim is None else {"t_place_ns": str(t_slot + 5 * MS), "aim_mm": list(aim),
                                                    "horizon_ms": 15.0},
            "spot_mm": None if spot is None else list(spot), "mode": "TRACKING", "laser_request": True,
            "target_seq": seq, "overrun": False}


class ProjectionTest(unittest.TestCase):
    def test_pinhole(self) -> None:
        u, v, z = project(SIMPLE, (10.0, 20.0, 1000.0))
        self.assertAlmostEqual(u, 330.0)
        self.assertAlmostEqual(v, 260.0)
        self.assertAlmostEqual(z, 1000.0)
        self.assertIsNone(project(SIMPLE, (0.0, 0.0, -5.0)))             # behind the camera

    @unittest.skipUnless(HAVE_CV, "needs numpy and opencv-python")
    def test_matches_camera_model(self) -> None:
        """D-64: the stdlib projection equals CameraModel.project (OpenCV) with distortion."""
        from common.camera_model import CameraModel
        from common.messages import MessageCodec
        n = (0.349 ** 2 + 0.937 ** 2) ** 0.5                       # the fixture's R is rounded: make it a rotation
        c, s = 0.349 / n, 0.937 / n
        raw = {**fx.CAMERA_CALIBRATION, "R": [1.0, 0.0, 0.0, 0.0, -c, s, 0.0, -s, -c]}
        cal = MessageCodec().decode(json.dumps(raw).encode())
        model = CameraModel(cal)
        for p in [(0.0, 0.0, 0.0), (400.0, 400.0, 400.0), (200.0, 200.0, 150.0), (50.0, 380.0, 300.0)]:
            u, v = model.project(p)
            mine = project(raw, p)
            self.assertAlmostEqual(mine[0], u, places=6)
            self.assertAlmostEqual(mine[1], v, places=6)


class OverlayViewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.server = MonitorServer(config(), ("127.0.0.1", 0), ("127.0.0.1", 0), session_dir=Path(self.tmp.name))
        self.cseq = 0

    def tearDown(self) -> None:
        self.server.close()
        self.tmp.cleanup()

    def slot(self, payload: dict, t: int = T) -> None:
        self.server.feed(monitor("control", "slot", payload, seq=self.cseq, session=CTRL), t)
        self.cseq += 1

    def fused(self, t: int = T) -> dict | None:
        return self.server.view(t)["nodes"][f"camera{CAM}"]["fused"]

    def with_image(self, frame_seq: int = 7) -> None:
        self.server.feed(fx.raw(fx.CAMERA_CALIBRATION), T)
        self.server.feed(monitor(f"camera{CAM}", "image", {**image(frame_seq)}, seq=0), T)

    def test_slot_that_used_the_frame_wins(self) -> None:
        """D-63: the slot whose `used` holds this camera's frame, even if another is closer in time."""
        self.with_image(frame_seq=7)
        self.slot(slot(1, T_EXP + 9 * MS, used=[(CAM, 7)], ball=(200.0, 200.0, 150.0)))
        self.slot(slot(2, T_EXP + 1 * MS, used=[(CAM, 6)], ball=(100.0, 100.0, 100.0)))
        f = self.fused()
        self.assertEqual((f["slot_seq"], f["match"]), (1, "frame"))
        u, v, _ = project(fx.CAMERA_CALIBRATION, (200.0, 200.0, 150.0))
        self.assertAlmostEqual(f["ball"]["u"], u * 320 / 640, places=2)       # sensor 640 × 480 → image 320 × 240
        self.assertAlmostEqual(f["ball"]["v"], v * 240 / 480, places=2)
        self.assertGreater(f["ball"]["radius_px"], 1.0)
        au, av, _ = project(fx.CAMERA_CALIBRATION, (205.0, 200.0, 150.0))
        self.assertAlmostEqual(f["aim"]["u"], au / 2, places=2)
        self.assertIsNone(f["spot"])
        # the camera's own detection (image helper: u 160, v 120) vs the drawn ball
        self.assertAlmostEqual(f["offset_px"], ((f["ball"]["u"] - 160) ** 2 + (f["ball"]["v"] - 120) ** 2) ** 0.5,
                               places=2)
        json.dumps(self.server.view(T))

    def test_nearest_slot_in_time_without_frame_match(self) -> None:
        self.with_image(frame_seq=7)
        self.slot(slot(1, T_EXP - 20 * MS, spot=(210.0, 190.0, 160.0)))
        self.slot(slot(2, T_EXP + 3 * MS, spot=(211.0, 190.0, 160.0)))
        f = self.fused()
        self.assertEqual((f["slot_seq"], f["match"], f["dt_ms"]), (2, "time", -3.0))
        su, _, _ = project(fx.CAMERA_CALIBRATION, (211.0, 190.0, 160.0))
        self.assertAlmostEqual(f["spot"]["u"], su / 2, places=2)

    def test_slots_older_than_1s_are_dropped(self) -> None:
        self.with_image(frame_seq=7)
        self.slot(slot(1, T_EXP, used=[(CAM, 7)]), t=T - 1100 * MS)
        self.assertIsNone(self.fused())

    def test_nothing_without_calibration_or_ball_state(self) -> None:
        self.server.feed(monitor(f"camera{CAM}", "image", image(7), seq=0), T)
        self.slot(slot(1, T_EXP, used=[(CAM, 7)]))
        self.assertIsNone(self.fused())                                     # no calibration mirrored yet
        self.server.feed(fx.raw(fx.CAMERA_CALIBRATION), T)
        self.slot(slot(2, T_EXP, used=[(CAM, 7)], ball=None, aim=None))
        f = self.fused()
        self.assertEqual(f["slot_seq"], 2)
        self.assertIsNone(f["ball"])
        self.assertIsNone(f["offset_px"])

    def test_projected_markers_available_with_calibration_even_without_control_slots(self) -> None:
        self.server.feed(monitor(f"camera{CAM}", "image", image(7), seq=0), T)
        self.assertIsNone(self.server.view(T)["nodes"][f"camera{CAM}"]["projected_markers"])
        self.server.feed(fx.raw(fx.CAMERA_CALIBRATION), T)
        proj = self.server.view(T)["nodes"][f"camera{CAM}"]["projected_markers"]
        self.assertIsNotNone(proj)
        self.assertGreater(len(proj), 0)
        self.assertEqual(len(proj[0]["corners"]), 4)
        # Behind-camera marker is excluded by project_markers
        behind = [{"id": 99, "plane": "floor", "corners_mm": [[0.0, 0.0, -10.0]] * 4}]
        self.assertEqual(project_markers(SIMPLE, behind, (640, 480), (320, 240)), [])


if __name__ == "__main__":
    unittest.main()
