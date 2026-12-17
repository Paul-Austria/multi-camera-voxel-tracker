"""Start-up diagnosis on the laptop: what keeps the system from starting, and where to look.

The control node reports, per condition its ModeMachine checks, whether it holds (`status.readiness`)
and what it knows of each camera and the galvo node. The laptop also hears every node itself. This
module puts both side by side and turns the differences into hints: a camera the laptop hears but
the control node does not points at addresses, ports or a firewall, not at the camera. Pure function
of the dashboard view; notify only, nothing is sent to the nodes.
"""

from __future__ import annotations

from typing import Any

CAMERAS = ("camera0", "camera1", "camera2")

_GATE_HINT = {
    "calibration_invalid": "{cam} reports its own calibration invalid (not calibrated yet, or the pose check "
                           "failed: camera moved?)",
    "setup_mismatch": "{cam} runs another setup (config.toml, marker map or camera profile differ from the "
                      "control node's) — compare the setup column in the Health tab",
    "unsynced": "{cam} reports its clock not synced — check ptp4l on {cam}",
    "too_old": "{cam} observations are too old at the fusion step ({age} ms after exposure) — clock offset "
               "between {cam} and control, or network delay",
    "future": "{cam} timestamps lie in the future at the control node — clock offset between {cam} and control",
    "skew": "{cam} exposure is too far from the other cameras' — clock offset or a stalled camera",
}


def _hint(out: list[dict[str, str]], severity: str, node: str, text: str, key: str | None = None) -> None:
    out.append({"severity": severity, "node": node, "text": text, "key": key or ""})


def _alive(v: dict[str, Any]) -> bool:
    return bool(v.get("seen")) and not v.get("stale")


def _endpoint(cfg: dict[str, Any], node: str, port: str) -> str:
    addr = (cfg.get("addresses") or {}).get(node)
    p = (cfg.get("ports") or {}).get(port)
    return f"{addr}:{p}" if addr is not None and p is not None else f"ports.{port}"


def diagnose(nodes: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """Hints, most important first: severity bad (blocks the start) · warn · info."""
    out: list[dict[str, str]] = []
    ctl = nodes.get("control", {})
    if not ctl.get("seen"):
        _hint(out, "bad", "control", "No data from the control node — is vlt-control running, and does its "
                                     "monitor_host name this laptop?")
    elif ctl.get("stale"):
        _hint(out, "bad", "control", f"Control node silent for {ctl.get('age_s') or 0:.1f} s — crashed or "
                                     "network down; its last values are not current")
    status = (ctl.get("latest") or {}).get("status") or {}
    cfg = ((ctl.get("latest") or {}).get("health") or {}).get("config") or {}
    readiness = status.get("readiness") or {}
    cams = status.get("camera_status") or {}
    ctl_alive = _alive(ctl)

    # -- cameras ------------------------------------------------------------------------------
    for i, cam in enumerate(CAMERAS):
        v = nodes.get(cam, {})
        cs = (v.get("latest") or {}).get("status") or {}
        c = cams.get(str(i)) or {}
        reason = c.get("reason")
        obs = c.get("observation")
        cal = c.get("calibration") or {}
        if v.get("seen") and cs.get("calibrated") is False:
            mp = cs.get("marker_planes")
            mk = cs.get("markers")
            if isinstance(mp, dict):
                cnt = len(mk) if isinstance(mk, list) else sum(int(x) for x in mp.values())
                plane_str = f" ({cnt} markers seen: fl:{mp.get('floor', 0)} fx:{mp.get('far_x', 0)} fy:{mp.get('far_y', 0)})"
            else:
                plane_str = ""
            _hint(out, "warn", cam, f"{cam} is not calibrated yet{plane_str} — it needs enough cube markers on at least two "
                                    "planes in view; see its events for the marker counts", "calibration")
        if ctl_alive and obs is not None and not v.get("seen"):
            _hint(out, "warn", cam, f"The control node receives {cam}, but the laptop never heard from it — check "
                                    f"monitor_host in {cam}'s config", "monitor")
        if not ctl_alive or reason is None:
            if not v.get("seen") and not ctl_alive:
                _hint(out, "warn", cam, f"{cam}: no data from it yet")
            continue
        if reason == "no_data" or obs is None:
            if _alive(v):
                _hint(out, "bad", cam, f"The laptop hears {cam}, but the control node receives no observations "
                                       f"from it — check addresses.control and ports.observation on {cam} "
                                       f"(control listens on {_endpoint(cfg, 'control', 'observation')}) and the "
                                       "firewall on the control node", "network")
            elif not v.get("seen"):
                _hint(out, "bad", cam, f"Neither the laptop nor the control node hears {cam} — is vlt-camera@{i} "
                                       "running, is the node on the network?", "network")
            else:
                _hint(out, "bad", cam, f"{cam} has gone silent ({v.get('age_s') or 0:.1f} s) — node crashed or "
                                       "network down", "network")
            continue
        if reason == "calibration_unknown":
            refused = cal.get("refused")
            if refused:
                _hint(out, "bad", cam, f"The control node refuses {cam}'s calibration: {refused.get('reason')} "
                                       f"({refused.get('count')}×)", "calibration")
            elif cal.get("rx_age_ms") is None:
                _hint(out, "bad", cam, f"The control node gets observations from {cam} but no CameraCalibration — "
                                       f"check ports.calibration on {cam} (control listens on "
                                       f"{_endpoint(cfg, 'control', 'calibration')})"
                                       + ("" if cs.get("calibrated") is not False else "; the camera is not "
                                          "calibrated yet either"), "calibration")
            else:
                _hint(out, "bad", cam, f"{cam}'s observations do not match the calibration the control node holds "
                                       "(camera restarted or recalibrated — the new one should arrive within one "
                                       "announce period)", "calibration")
        elif reason in _GATE_HINT:
            _hint(out, "bad", cam, _GATE_HINT[reason].format(cam=cam, age=(obs or {}).get("exposure_age_ms")),
                  reason)

    # -- galvo --------------------------------------------------------------------------------
    glv = nodes.get("galvo", {})
    gs = (glv.get("latest") or {}).get("status") or {}
    g = status.get("galvo")
    if ctl_alive:
        if g is None:
            if _alive(glv):
                _hint(out, "bad", "galvo", "The laptop hears the galvo node, but the control node has received no "
                                           "GalvoStatus — check the galvo node's control address and "
                                           f"ports.galvo_status (control listens on "
                                           f"{_endpoint(cfg, 'control', 'galvo_status')}) and the firewall",
                      "network")
            else:
                _hint(out, "bad", "galvo", "The control node has received no GalvoStatus and the laptop does not "
                                           "hear the galvo node either — is it running?", "network")
        else:
            if (g.get("age_ms") or 0) > 100:
                _hint(out, "bad", "galvo", f"Galvo status at the control node is {g.get('age_ms'):.0f} ms old — "
                                           "galvo node stopped or link lost", "network")
            if not g.get("synced", True):
                _hint(out, "bad", "galvo", "The galvo node reports its clock not synced — check ptp4l on it", "sync")
            if g.get("kill_switch_pressed"):
                _hint(out, "bad", "galvo", "Kill switch pressed — release it", "kill")
            if g.get("setup_match") is False:
                _hint(out, "warn", "galvo", "The galvo node runs another setup revision than the control node")
            if status.get("mode") == "START" and not g.get("applied_ours"):
                sent = (status.get("links") or {}).get("targets_sent", 0)
                age = gs.get("target_age_ms")
                text = (f"The galvo node has not applied a target of this control session ({sent} sent)")
                if _alive(glv) and (age is None or age > 1000):
                    text += (" and it reports no recent target — check addresses.galvo and ports.target in the "
                             f"control config (sending to {_endpoint(cfg, 'galvo', 'target')}) and the firewall "
                             "on the galvo node")
                _hint(out, "bad", "galvo", text, "network")
        drops = (status.get("links") or {}).get("target_send_drops")
        if drops:
            _hint(out, "warn", "control", f"{drops} targets could not be sent to the galvo node (socket error "
                                          "or no route)")

    # -- the mode machine's own blockers that no hint above explains ---------------------------
    items = {it.get("key"): it for it in readiness.get("items") or []}
    latch = items.get("not_latched")
    if latch and latch.get("state") == "blocked":
        _hint(out, "bad", "control", latch.get("detail", "safe state latched"), "latch")
    scan = items.get("scan_attempts_left")
    if scan and scan.get("state") == "blocked":
        _hint(out, "bad", "control", scan.get("detail", "galvo scan attempts exhausted"), "scan")
    gcal = items.get("galvo_calibration")
    if gcal and gcal.get("state") == "warn":
        _hint(out, "info", "control", gcal.get("detail", "no galvo calibration"), "scan")
    if readiness.get("mode") == "SAFE" and readiness.get("safe_reason"):
        _hint(out, "info", "control", f"SAFE because of {readiness['safe_reason']}")

    if status.get("laser_safety_shutdown") is False:
        _hint(out, "warn", "control", "Debug option laser_safety_shutdown = false: the laser is not switched off "
                                      "automatically after faults, ball loss or in SAFE — only the kill switch and "
                                      "dry_run switch it off", "safety")

    # -- deployment ---------------------------------------------------------------------------
    for n, v in nodes.items():
        for field, what in (("software_version", "software version"), ("setup_revision", "setup revision")):
            hl = (v.get("highlights") or {}).get(field)
            if hl:
                _hint(out, "warn", n, f"{n} runs another {what} ({str(hl.get('value'))[:8]}) than most nodes "
                                      f"({str(hl.get('limit'))[:8]}) — redeploy?", "deploy")
    order = {"bad": 0, "warn": 1, "info": 2}
    out.sort(key=lambda h: order[h["severity"]])
    return out
