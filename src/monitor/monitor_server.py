"""Monitoring laptop: receive pushes, keep the latest per node, flag stale nodes, serve the dashboard.

MonitorServer (§11, F-VLT-18/34/37/40, NF-VLT-11; S7 part 1, D-17 … D-26). It receives
MonitorMessages and the mirror stream on one UDP port and decodes them by `type` (D-13). It keeps
the newest payload per node and kind, flags a node stale after 2 s without data, marks gaps in its
own input as "monitor data incomplete" (D-19), runs PlausibilityChecker on the rest, highlights
values outside their limits (D-21), and writes a session file without images (D-24). The
dashboard gets the whole view as a server-sent event every 250 ms (D-22). Arrival times are the
laptop's monotonic clock (D-18). Nothing is ever sent to the nodes.

S7 part 2: the control and galvo values with their limits (D-59); the last run results and events
of all nodes are kept, not only the newest (D-60). Each camera image gets the fused ball, aim point
and spot of the matching control slot, projected on the laptop (F-VLT-38, D-63, D-64). Chain
statistics are recomputed from the mirror stream and the slot records with the control node's own
ChainStats; each run's and, at close, the session's go into the session file (F-VLT-39, D-66, D-67).
The cross-node checks run on everything that arrives complete; incidents are also counted per check
(D-68 … D-70).

Start-up diagnosis: the control node's readiness checklist next to what the laptop hears from every
node, turned into hints (monitor.diagnosis) for the dashboard's Diagnostics tab.
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from common.config import Config, pose_check_limit_px
from common.messages import NODES, CameraCalibration, GalvoStatus, MessageCodec, MonitorMessage, Observation, \
    Rejected, Target
from monitor.chain import LaptopChain
from monitor.diagnosis import diagnose
from monitor.overlay import FusedOverlay, project_markers
from monitor.plausibility import MIN_FRAME_RATE, WCET_MS, Incident, PlausibilityChecker

_S = 1_000_000_000
_INCOMPLETE_NS = _S                      # D-19: incomplete for 1 s after the last gap
_UINT32 = 0xFFFFFFFF
_EVENT_PERIOD_S = 0.25                   # D-22
_INCIDENTS_MAX = 200
_RUNS_MAX = 20                           # D-60
_EVENTS_MAX = 50
_TIMELINE_MAX = 100                      # control node's mode, blocker and fault events (Diagnostics tab)
TIMELINE_EVENTS = frozenset({"readiness", "mode_change", "safe", "safety_fault", "latched", "latch_cleared",
                             "scan_start", "scan_failed", "scan_ok", "check_start", "check_failed", "armed",
                             "disarmed", "diagnostic", "alarm", "effect_watchdog_expired",
                             "galvo_calibration_stored", "kill_switch"})
GALVO_STATUS_MAX_AGE_MS = 100.0          # F-VLT-25, D-50: two galvo status periods, then "status lost"
_DASHBOARD = Path(__file__).resolve().parent / "dashboard" / "index.html"
_PROFILE = Path(__file__).resolve().parent.parent / "config" / "camera_profile.json"
_MARKER_MAP = Path(__file__).resolve().parent.parent / "config" / "marker_map_400mm.json"


def _node_of(msg: object) -> str:
    if isinstance(msg, MonitorMessage):
        return msg.node
    if isinstance(msg, (Observation, CameraCalibration)):
        return f"camera{msg.camera_id}"
    return "control" if isinstance(msg, Target) else "galvo"


def _seq_of(msg: object) -> int | None:
    if isinstance(msg, MonitorMessage):
        return msg.monitor_seq
    if isinstance(msg, Observation):
        return msg.frame_seq
    if isinstance(msg, (Target, GalvoStatus)):
        return msg.seq
    return None                          # CameraCalibration has no sequence number


class MonitorServer:
    def __init__(self, config: Config, bind_udp: tuple[str, int], bind_http: tuple[str, int],
                 session_dir: Path = Path("monitor_sessions"), stale_after_s: float = 2.0,
                 camera_profile: Path = _PROFILE, marker_map: Path | None = _MARKER_MAP) -> None:
        self._stale_ns = int(stale_after_s * _S)
        image = json.loads(camera_profile.read_text())["image"]              # D-64: sensor size
        self._sensor_px = (int(image["width_px"]), int(image["height_px"]))
        self._markers_3d: list[dict[str, Any]] = []
        if marker_map is not None and Path(marker_map).exists():
            try:
                raw_mm = json.loads(Path(marker_map).read_text(encoding="utf-8"))
                if isinstance(raw_mm, dict) and isinstance(raw_mm.get("markers"), list):
                    self._markers_3d = list(raw_mm["markers"])
            except (OSError, ValueError):
                self._markers_3d = []
        self._overlay = FusedOverlay(self._sensor_px, config.get("ball_radius_mm"))
        self._offset_limit_ms = config.get("clock_sync_limit_ms")
        self._pose_limit_px = pose_check_limit_px(config)
        self._store_images = config.get("store_images")
        self._aim_limit_mm = config.get("aiming_error_max_mm")
        self._laser_timeout_ms = float(config.get("laser_timeout_ms"))
        self._codec = MessageCodec()
        self._checker = PlausibilityChecker(config, WCET_MS)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._nodes: dict[str, dict[str, Any]] = {
            n: {"last_ns": None, "session_id": None, "latest": {}, "mirror": {}, "first_clock": None}
            for n in sorted(NODES)}
        self._seqs: dict[tuple[str, str], tuple[str, int]] = {}      # (node, stream) → (session, last seq)
        self._incomplete_until: dict[str, int] = {}
        self._incidents: deque[dict[str, Any]] = deque(maxlen=_INCIDENTS_MAX)
        self._runs: deque[dict[str, Any]] = deque(maxlen=_RUNS_MAX)
        self._events: deque[dict[str, Any]] = deque(maxlen=_EVENTS_MAX)
        self._timeline: deque[dict[str, Any]] = deque(maxlen=_TIMELINE_MAX)
        self._chain = LaptopChain()
        self._incident_counts: Counter[str] = Counter()
        self._rejected: Counter[str] = Counter()

        session_dir.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S")
        path, n = session_dir / f"{stem}.jsonl", 1
        while path.exists():
            n += 1
            path = session_dir / f"{stem}-{n}.jsonl"
        self.session_file = path
        self._file = path.open("x", encoding="utf-8")

        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.bind(bind_udp)
        self._udp.settimeout(0.2)
        self._httpd = ThreadingHTTPServer(bind_http, self._handler())
        self._httpd.daemon_threads = True
        self._serving = False

    @property
    def udp_address(self) -> tuple[str, int]:
        return self._udp.getsockname()

    @property
    def http_address(self) -> tuple[str, int]:
        return self._httpd.server_address[:2]

    # --- input --------------------------------------------------------------------------------
    def feed(self, data: bytes, t_arrival: int) -> None:
        """One datagram as received at laptop monotonic time `t_arrival` (D-17)."""
        msg = self._codec.decode(data)
        with self._lock:
            if isinstance(msg, Rejected):
                self._rejected[msg.reason] += 1
                self._write({"t_arrival_ns": t_arrival, "rejected": msg.reason})
                return
            raw = json.loads(data)
            node = _node_of(msg)
            state = self._nodes[node]
            state["last_ns"] = t_arrival
            if state["session_id"] != msg.session_id:
                state["session_id"] = msg.session_id
                state["first_clock"] = None
            self._track_seq(node, msg, t_arrival)
            if node == "control" and msg.session_id != self._chain.session_id and self._chain.session_id is not None:
                self._checker.reset_session()
            entry = self._feed_chain(node, msg)

            if isinstance(msg, MonitorMessage):
                state["latest"][msg.kind] = msg.payload
                if msg.kind == "slot":
                    self._overlay.add_slot(msg.payload, t_arrival)
                elif msg.kind == "run_result":
                    self._runs.appendleft({**msg.payload, "node": node, "session_id": msg.session_id})
                elif msg.kind == "event":
                    p = msg.payload
                    ev = {"node": node, "t_ns": str(msg.t_ns), "name": p.get("name"),
                          "reason": p.get("reason"), "details": p.get("details")}
                    self._events.appendleft(ev)
                    if node == "control" and ev["name"] in TIMELINE_EVENTS:
                        self._timeline.appendleft(ev)
                if msg.kind == "health" and state["first_clock"] is None:
                    clock = msg.payload.get("clock", {})
                    state["first_clock"] = (clock.get("steps"), clock.get("stopped"))
                if msg.kind == "image":
                    if self._store_images:
                        self._store_image(node, msg.payload)
                    return                                     # NF-VLT-11: never in the session file
            else:
                state["mirror"][msg.type] = raw
            self._write({"t_arrival_ns": t_arrival, "datagram": raw})

            incidents, stages = [], {}
            if t_arrival >= self._incomplete_until.get(node, 0):
                incidents += self._checker.feed(node, msg, t_arrival)
                if entry is not None:
                    chained = self._checker.chain_entry(entry, msg.t_applied_ns, msg.applied_target_seq)
                    stages = {id(i): {k: round(v, 3) for k, v in entry.items()} for i in chained}
                    incidents += chained
                if node == "control" and isinstance(msg, MonitorMessage) and msg.kind == "status":
                    incidents += self._camera_status(msg, t_arrival)
            incomplete = {n for n, until in self._incomplete_until.items() if t_arrival < until}
            incidents += self._checker.tick(t_arrival, incomplete)
            for inc in incidents:
                rec = {**inc._asdict(), "seqs": list(inc.seqs), "t_arrival_ns": t_arrival,
                       "stages": stages.get(id(inc))}                 # drill-down: the update's stage times (ms)
                self._incidents.appendleft(rec)
                self._incident_counts[inc.check] += 1
                self._write({"t_arrival_ns": t_arrival, "incident": rec})

    def _camera_status(self, msg: MonitorMessage, t_arrival: int) -> list[Incident]:
        """D-68: the control node counts a camera usable that the laptop has not heard from for 2 s."""
        out = []
        for cid, st in (msg.payload.get("camera_status") or {}).items():
            cam = self._nodes.get(f"camera{cid}")
            if cam is None or (st.get("state") if isinstance(st, dict) else st) != "usable":
                continue
            if cam["last_ns"] is not None and t_arrival - cam["last_ns"] >= self._stale_ns:
                out.append(Incident(msg.t_ns, "camera_status", None, None, "control", (), (t_arrival - cam["last_ns"]) / 1e6,
                                    self._stale_ns / 1e6))
        return out

    def _feed_chain(self, node: str, msg: object) -> dict | None:
        """D-66: the inputs of ChainStats, rebuilt from the mirror stream and the control node's records."""
        c = self._chain
        if node == "control":
            c.control_session(msg.session_id)
        if isinstance(msg, Observation):
            c.observation(msg)
        elif isinstance(msg, Target):
            c.target(msg)
        elif isinstance(msg, GalvoStatus):
            return c.galvo_status(msg)
        elif isinstance(msg, MonitorMessage) and node == "control":
            if msg.kind == "slot":
                c.slot(msg.payload)
            elif msg.kind == "event" and msg.payload.get("name") == "run_start":
                c.run_start()
            elif msg.kind == "run_result":
                self._write({"chain_run": c.run_end(msg.payload.get("run_id"))})
        return None

    def _track_seq(self, node: str, msg: object, t_arrival: int) -> None:
        seq = _seq_of(msg)
        if seq is None:
            return
        key = (node, "monitor" if isinstance(msg, MonitorMessage) else msg.type)
        last = self._seqs.get(key)
        if last is None or last[0] != msg.session_id:
            self._seqs[key] = (msg.session_id, seq)            # a new session is no gap
            return
        diff = (seq - last[1]) & _UINT32
        if 0 < diff <= _UINT32 // 2:                           # newer; older and duplicates are ignored
            if diff > 1:
                self._incomplete_until[node] = t_arrival + _INCOMPLETE_NS
            self._seqs[key] = (msg.session_id, seq)

    def _store_image(self, node: str, payload: dict[str, Any]) -> None:
        try:
            jpeg = base64.b64decode(payload.get("jpeg_b64", ""), validate=True)
        except ValueError:
            return
        name = f"{self.session_file.stem}-{node}-{payload.get('frame_seq')}.jpg"
        (self.session_file.parent / name).write_bytes(jpeg)

    def _write(self, line: dict[str, Any]) -> None:
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")

    def flush(self) -> None:
        with self._lock:
            self._file.flush()

    # --- output -------------------------------------------------------------------------------
    def view(self, t_now: int) -> dict[str, Any]:
        """Everything the dashboard shows, as plain JSON data (D-17)."""
        with self._lock:
            nodes = {}
            for name, s in self._nodes.items():
                seen = s["last_ns"] is not None
                age_s = (t_now - s["last_ns"]) / _S if seen else None
                nodes[name] = {
                    "seen": seen,
                    "stale": seen and t_now - s["last_ns"] >= self._stale_ns,
                    "age_s": age_s,
                    "incomplete": t_now < self._incomplete_until.get(name, 0),
                    "session_id": s["session_id"],
                    "latest": dict(s["latest"]),
                    "mirror": dict(s["mirror"]),
                    "highlights": self._own_highlights(s),
                }
                if name.startswith("camera"):
                    img = s["latest"].get("image")
                    cal = s["mirror"].get("CameraCalibration")
                    nodes[name]["fused"] = None if img is None else self._overlay.for_image(
                        cal, int(name[len("camera"):]), img, t_now)
                    img_px = (int(img["width"]), int(img["height"])) if img is not None else self._sensor_px
                    nodes[name]["projected_markers"] = project_markers(cal, self._markers_3d, self._sensor_px, img_px)
            self._mismatch(nodes, "software_version")
            self._mismatch(nodes, "setup_revision")
            return {
                "nodes": nodes,
                "clock": self._worst_offset(nodes),
                "incidents": list(self._incidents),
                "incident_counts": dict(self._incident_counts),
                "runs": list(self._runs),
                "chain": self._chain.view(t_now),
                "events": list(self._events),
                "diagnosis": diagnose(nodes),
                "control_timeline": list(self._timeline),
                "rejected": dict(self._rejected),
                "limits": {"frame_rate_fps": MIN_FRAME_RATE, "clock_offset_ms": self._offset_limit_ms,
                           "pi_ms": 2 * self._offset_limit_ms, "reprojection_px": self._pose_limit_px,
                           "camera_action_hwm_ms": WCET_MS["T1"]["camera_action"],
                           "aiming_error_mm": self._aim_limit_mm, "galvo_age_ms": GALVO_STATUS_MAX_AGE_MS,
                           "target_age_ms": self._laser_timeout_ms},
                "sensor_px": {"w": self._sensor_px[0], "h": self._sensor_px[1]},
                "session_file": self.session_file.name,
            }

    @staticmethod
    def _clock_of(latest: dict[str, Any]) -> tuple[bool, float] | None:
        """(synced, offset ms) from the newest status, else from health."""
        if "status" in latest and "clock_offset_ns" in latest["status"]:
            s = latest["status"]
            return bool(s.get("synced")), int(s["clock_offset_ns"]) / 1e6
        clock = latest.get("health", {}).get("clock")
        if clock and "offset_ns" in clock:
            return bool(clock.get("synced")), int(clock["offset_ns"]) / 1e6
        return None

    def _own_highlights(self, s: dict[str, Any]) -> dict[str, dict[str, Any]]:
        hl: dict[str, dict[str, Any]] = {}
        status, health = s["latest"].get("status", {}), s["latest"].get("health", {})

        def check(field: str, value: Any, limit: Any, bad: bool) -> None:
            if bad:
                hl[field] = {"value": value, "limit": limit}

        if "frame_rate_fps" in status:
            check("frame_rate_fps", status["frame_rate_fps"], MIN_FRAME_RATE,
                  status["frame_rate_fps"] < MIN_FRAME_RATE)
        if "reprojection_px" in status:
            check("reprojection_px", status["reprojection_px"], self._pose_limit_px,
                  status["reprojection_px"] > self._pose_limit_px)
        clock = self._clock_of(s["latest"])
        if clock is not None:
            synced, offset_ms = clock
            check("synced", synced, True, not synced)
            check("clock_offset_ms", abs(offset_ms), self._offset_limit_ms, abs(offset_ms) > self._offset_limit_ms)
        aim = status.get("aiming_error_mm")                            # control (F-VLT-26)
        if aim is not None:
            check("aiming_error_mm", aim, self._aim_limit_mm, aim > self._aim_limit_mm)
        galvo_age = (status.get("galvo") or {}).get("age_ms")           # control's view of the galvo (F-VLT-25)
        if galvo_age is not None:
            check("galvo_age_ms", galvo_age, GALVO_STATUS_MAX_AGE_MS, galvo_age > GALVO_STATUS_MAX_AGE_MS)
        if status.get("target_age_ms") is not None:                     # galvo (F-VLT-10)
            check("target_age_ms", status["target_age_ms"], self._laser_timeout_ms,
                  status["target_age_ms"] > self._laser_timeout_ms)
        if "underruns" in status:                                       # galvo (F-VLT-15)
            check("underruns", status["underruns"], 0, status["underruns"] > 0)
        overruns = sum(loop.get("overruns", 0) for loop in health.get("loops", {}).values())
        check("overruns", overruns, 0, overruns > 0)                    # any periodic action (NF-VLT-33)
        hwm = health.get("loops", {}).get("camera_action", {}).get("wcet_hwm_ms")
        if hwm is not None:
            limit = WCET_MS["T1"]["camera_action"]
            check("camera_action_hwm_ms", hwm, limit, hwm > limit)
        if s["first_clock"] is not None and "clock" in health:
            steps0, stopped0 = s["first_clock"]
            check("clock_steps", health["clock"].get("steps"), steps0, health["clock"].get("steps") != steps0)
            check("clock_stopped", health["clock"].get("stopped"), stopped0,
                  health["clock"].get("stopped") != stopped0)
        return hl

    @staticmethod
    def _mismatch(nodes: dict[str, dict[str, Any]], field: str) -> None:
        values = {n: v["latest"]["health"][field] for n, v in nodes.items()
                  if not v["stale"] and field in v["latest"].get("health", {})}
        if len(set(values.values())) < 2:
            return
        majority = Counter(values.values()).most_common(1)[0][0]
        for n, value in values.items():
            if value != majority:
                nodes[n]["highlights"][field] = {"value": value, "limit": majority}

    def _worst_offset(self, nodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
        offsets = []
        for v in nodes.values():
            clock = self._clock_of(v["latest"]) if v["seen"] and not v["stale"] else None
            if clock is not None and clock[0]:
                offsets.append(clock[1])
        worst = max(offsets) - min(offsets) if len(offsets) > 1 else None
        pi_ms = 2 * self._offset_limit_ms
        return {"worst_offset_ms": worst, "pi_ms": pi_ms, "flag": worst is not None and worst > pi_ms}

    # --- serving ------------------------------------------------------------------------------
    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:                       # noqa: N802 (http.server API)
                if self.path == "/":
                    body = _DASHBOARD.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while not server._stop.is_set():
                            data = json.dumps(server.view(time.monotonic_ns()), separators=(",", ":"))
                            self.wfile.write(f"data: {data}\n\n".encode())
                            self.wfile.flush()
                            server._stop.wait(_EVENT_PERIOD_S)
                    except OSError:                         # browser closed the stream
                        pass
                else:
                    self.send_error(404)

            def log_message(self, format: str, *args: Any) -> None:     # quiet
                pass

        return Handler

    def serve_forever(self) -> None:
        """Receive datagrams and serve the dashboard until shutdown()."""
        self._serving = True
        http_thread = threading.Thread(target=self._httpd.serve_forever, name="vlt-monitor-http", daemon=True)
        http_thread.start()
        try:
            while not self._stop.is_set():
                try:
                    data = self._udp.recv(65535)
                except socket.timeout:
                    continue
                except OSError:
                    break
                self.feed(data, time.monotonic_ns())
        finally:
            self._httpd.shutdown()
            http_thread.join(2)
            self._serving = False

    def shutdown(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self.shutdown()
        self._httpd.server_close()
        self._udp.close()
        with self._lock:
            if not self._file.closed:
                self._write({"chain_session": self._chain.stats.snapshot("session")})   # D-67
                self._file.close()


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parent.parent / "config"
    parser = argparse.ArgumentParser(description="VLT monitoring laptop: MonitorServer and dashboard")
    parser.add_argument("--config", type=Path, default=base / "config.toml")
    parser.add_argument("--http", default="127.0.0.1:8080", help="dashboard address (D-23: local browser only)")
    parser.add_argument("--session-dir", type=Path, default=Path("monitor_sessions"))
    parser.add_argument("--profile", type=Path, default=base / "camera_profile.json", help="camera profile (sensor size)")
    parser.add_argument("--marker-map", type=Path, default=base / "marker_map_400mm.json",
                        help="3D cube marker map for projecting expected marker positions")
    args = parser.parse_args(argv)
    config = Config.load(args.config, "control")                    # D-26: shared keys only
    if config.get("monitor_host") is None:
        parser.error("the configuration has no monitor_host")
    _, udp_port = config.get("monitor_host")
    http_host, _, http_port = args.http.rpartition(":")
    server = MonitorServer(config, ("0.0.0.0", udp_port), (http_host, int(http_port)), session_dir=args.session_dir,
                           camera_profile=args.profile, marker_map=args.marker_map)
    print(f"monitor: UDP {udp_port}, dashboard http://{args.http}/, session file {server.session_file}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
