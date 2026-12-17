"""Start-up diagnosis on the laptop (monitor.diagnosis): hints from the control node's view next to
what the laptop hears itself. Notify only."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from monitor.diagnosis import diagnose
from monitor.monitor_server import MonitorServer
from tests.monitor.helpers import MS, S, camera_status, config, monitor

T = 1_000 * S
CFG = {"addresses": {"camera0": "10.0.0.11", "camera1": "10.0.0.12", "camera2": "10.0.0.13",
                     "control": "10.0.0.10", "galvo": "10.0.0.20"},
       "ports": {"observation": 5010, "calibration": 5011, "target": 5020, "galvo_status": 5030}}


def node(seen=True, stale=False, status=None, health=None, highlights=None) -> dict:
    latest = {}
    if status is not None:
        latest["status"] = status
    if health is not None:
        latest["health"] = health
    return {"seen": seen, "stale": stale, "age_s": 0.1 if seen else None, "latest": latest,
            "highlights": highlights or {}}


def usable() -> dict:
    return {"state": "usable", "status": "present_ball", "reason": None,
            "calibration": {"known": True, "rx_age_ms": 100.0, "refused": None},
            "observation": {"exposure_age_ms": 12.0}}


def control_status(**changes) -> dict:
    s = {"mode": "START", "camera_status": {"0": usable(), "1": usable(), "2": usable()},
         "galvo": {"age_ms": 10.0, "synced": True, "kill_switch_pressed": False, "setup_match": True,
                   "applied_ours": True},
         "links": {"targets_sent": 100, "target_send_drops": 0},
         "readiness": {"mode": "START", "next": "READY", "blocking": [], "items": []}}
    s.update(changes)
    return s


def nodes(control=None, **others) -> dict:
    out = {n: node(status=camera_status()) for n in ("camera0", "camera1", "camera2")}
    out["galvo"] = node(status={"target_age_ms": 5.0})
    out["control"] = control if control is not None else node(status=control_status(), health={"config": CFG})
    out.update(others)
    return out


def texts(hints, severity="bad") -> list[str]:
    return [h["text"] for h in hints if h["severity"] == severity]


class DiagnoseTest(unittest.TestCase):
    def test_all_good_no_bad_hints(self) -> None:
        self.assertEqual(texts(diagnose(nodes())), [])

    def test_no_control_node(self) -> None:
        hints = diagnose(nodes(control=node(seen=False)))
        self.assertIn("No data from the control node", hints[0]["text"])

    def test_camera_heard_by_laptop_but_not_by_control(self) -> None:
        st = control_status()
        st["camera_status"]["1"] = {"state": "absent", "reason": "no_data", "observation": None, "calibration": {}}
        hints = diagnose(nodes(control=node(status=st, health={"config": CFG})))
        [t] = texts(hints)
        self.assertIn("The laptop hears camera1", t)
        self.assertIn("10.0.0.10:5010", t)

    def test_camera_heard_by_nobody(self) -> None:
        st = control_status()
        st["camera_status"]["2"] = {"state": "absent", "reason": "no_data", "observation": None, "calibration": {}}
        [t] = texts(diagnose(nodes(control=node(status=st), camera2=node(seen=False))))
        self.assertIn("Neither the laptop nor the control node hears camera2", t)

    def test_refused_and_missing_calibration(self) -> None:
        st = control_status()
        st["camera_status"]["0"] = {"state": "absent", "reason": "calibration_unknown", "observation": {},
                                    "calibration": {"known": False, "rx_age_ms": 50.0,
                                                    "refused": {"reason": "setup_mismatch", "count": 3}}}
        st["camera_status"]["1"] = {"state": "absent", "reason": "calibration_unknown", "observation": {},
                                    "calibration": {"known": False, "rx_age_ms": None, "refused": None}}
        t = texts(diagnose(nodes(control=node(status=st, health={"config": CFG}))))
        self.assertTrue(any("refuses camera0's calibration: setup_mismatch (3×)" in x for x in t))
        self.assertTrue(any("no CameraCalibration" in x and "10.0.0.10:5011" in x for x in t))

    def test_uncalibrated_camera_and_gate_reasons(self) -> None:
        st = control_status()
        st["camera_status"]["2"] = {"state": "absent", "reason": "too_old", "observation": {"exposure_age_ms": 80.0},
                                    "calibration": {"known": True}}
        hints = diagnose(nodes(control=node(status=st), camera0=node(status=camera_status(calibrated=False))))
        self.assertTrue(any("camera0 is not calibrated" in x for x in texts(hints, "warn")))
        self.assertTrue(any("80.0 ms after exposure" in x for x in texts(hints)))

        hints_mk = diagnose(nodes(control=node(status=st), camera0=node(status=camera_status(
            calibrated=False, markers=[{"id": 4}] * 7, marker_planes={"floor": 0, "far_x": 4, "far_y": 3}))))
        self.assertTrue(any("7 markers seen: fl:0 fx:4 fy:3" in x for x in texts(hints_mk, "warn")))

    def test_camera_reaches_control_but_not_the_laptop(self) -> None:
        hints = diagnose(nodes(camera1=node(seen=False)))
        self.assertEqual(texts(hints), [])
        self.assertTrue(any("never heard from it" in x and "monitor_host in camera1" in x
                            for x in texts(hints, "warn")))

    def test_galvo_heard_by_laptop_not_by_control(self) -> None:
        [t] = texts(diagnose(nodes(control=node(status=control_status(galvo=None), health={"config": CFG}))))
        self.assertIn("The laptop hears the galvo node", t)
        self.assertIn("10.0.0.10:5030", t)

    def test_galvo_never_applied_our_target(self) -> None:
        st = control_status(galvo={"age_ms": 10.0, "synced": False, "kill_switch_pressed": True,
                                   "setup_match": True, "applied_ours": False})
        t = texts(diagnose(nodes(control=node(status=st, health={"config": CFG}),
                                 galvo=node(status={"target_age_ms": None}))))
        self.assertTrue(any("not synced" in x for x in t))
        self.assertTrue(any("Kill switch pressed" in x for x in t))
        self.assertTrue(any("has not applied a target" in x and "10.0.0.20:5020" in x for x in t))

    def test_latch_and_exhausted_scans_from_the_checklist(self) -> None:
        st = control_status(mode="SAFE", readiness={"mode": "SAFE", "next": "READY", "safe_reason": "ball_lost",
                                                   "blocking": ["not_latched"], "items": [
            {"key": "not_latched", "state": "blocked", "detail": "latched by ball_lost — press and release"},
            {"key": "scan_attempts_left", "state": "blocked", "detail": "2/2 scans failed — restart"}]})
        hints = diagnose(nodes(control=node(status=st)))
        self.assertIn("latched by ball_lost — press and release", texts(hints))
        self.assertIn("2/2 scans failed — restart", texts(hints))
        self.assertIn("SAFE because of ball_lost", texts(hints, "info"))

    def test_laser_safety_shutdown_off_is_flagged(self) -> None:
        hints = diagnose(nodes(control=node(status=control_status(laser_safety_shutdown=False))))
        self.assertTrue(any("laser_safety_shutdown = false" in x for x in texts(hints, "warn")))
        self.assertFalse(any("laser_safety_shutdown" in h["text"] for h in diagnose(nodes())))

    def test_bad_first(self) -> None:
        hints = diagnose(nodes(camera0=node(status=camera_status(calibrated=False), highlights={
            "software_version": {"value": "aaaa", "limit": "bbbb"}}), control=node(seen=False)))
        sev = [h["severity"] for h in hints]
        self.assertEqual(sev, sorted(sev, key={"bad": 0, "warn": 1, "info": 2}.get))


class ServerDiagnosisTest(unittest.TestCase):
    def test_view_carries_the_hints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = MonitorServer(config(), ("127.0.0.1", 0), ("127.0.0.1", 0), session_dir=Path(tmp))
            try:
                st = control_status(galvo=None)
                server.feed(monitor("control", "status", st, session="c" * 32), T)
                server.feed(monitor("galvo", "status", {"target_age_ms": 3.0}, session="d" * 32), T + MS)
                server.feed(monitor("control", "event", {"name": "readiness", "reason": "galvo_status",
                                                         "details": {}}, seq=1, session="c" * 32), T + 2 * MS)
                server.feed(monitor("control", "event", {"name": "run_start", "reason": "release", "details": {}},
                                    seq=2, session="c" * 32), T + 3 * MS)
                view = server.view(T + 4 * MS)
                self.assertTrue(any("The laptop hears the galvo node" in h["text"] for h in view["diagnosis"]))
                self.assertEqual([e["name"] for e in view["control_timeline"]], ["readiness"])
            finally:
                server.close()


if __name__ == "__main__":
    unittest.main()
