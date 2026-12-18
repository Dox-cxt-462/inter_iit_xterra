#!/usr/bin/env python3
"""Drive the policy with an RC transmitter in USB-joystick mode.

The transmitter (Radiomaster Boxer / any OpenTX or EdgeTX radio, a Radiolink,
or a USB simulator dongle) shows up on Linux as a game controller,
/dev/input/js0. This module reads it with the kernel joystick API (pure
Python, no extra packages) and turns the sticks into the policy's velocity
command (vx, vy, wz). Use the project venv: .venv/bin/python.

    # 1. see that it is detected and which axis moves with which stick
    python scripts/rc_teleop.py monitor          # live line (Ctrl-C to stop)
    python scripts/rc_teleop.py log --seconds 60 # one line per stick/switch change

    # 2. stick layout. OpenTX / EdgeTX radios (name contains OpenTX, EdgeTX,
    #    Radiomaster) work WITHOUT setup: the built-in "opentx" preset is used
    #    when there is no rc_config.json (channel order AETR, any stick mode):
    #      forward/back = elevator (CH1-4 order A,E,T,R -> axis 1), spring stick
    #      sideways     = aileron  (axis 0)
    #      turn         = rudder   (axis 3)
    #      no ARM switch (CH5+ are often unassigned): let go of the spring
    #      stick and the robot slows to a stop; `setup` can add an ARM switch
    #    Any other radio / layout: one-time wizard -> rc_config.json
    python scripts/rc_teleop.py setup

    # 3. check the command it produces (no simulator)
    python scripts/rc_teleop.py test

    # 4. drive the CURRENT submission in the MuJoCo viewer (wheel max 35 rad/s
    #    robot, the droop/quadratic motor from deploy.yaml):
    RC=1 scripts/eval_hs_dhav1w.sh                # WHEEL=33 for the worst-case wheel
    #    which runs
    .venv/bin/python scripts/sim2sim_mujoco_dhav1w.py \
        --model xterra_loco/mjlab/assets/dhav1w/xmls_w35/scene_flat.xml \
        --policy submission/final.pt --deploy-cfg submission/deploy.yaml \
        --viewer --rc

Safety, in this order:
  * joystick unplugged / read error          -> command 0 (robot stands)
  * ARM switch configured and OFF            -> command 0
  * throttle-style forward stick: nothing moves until the throttle has been
    seen at the bottom once after start (classic RC arming)
  * deadband around centre, expo on sideways/turn
  * limits = the policy's declared command box (deploy.yaml twist_command;
    the submission: vx up to 8.3, vy +-1, wz +-1) and the final.pt reverse cap
    (-1.0 m/s), never more
  * forward ramps = the final.pt safety layer's (2026-12-05 submission):
    speed-up at most 4 m/s^2, slow-down at most 6 m/s^2 (final.pt shapes the
    stop itself as a jerk-limited S-curve); sideways 4 m/s^2, turn 4 rad/s^2
  * turn limit at speed, as in training: |wz| <= 0.3 g / vx (1 rad/s up to
    2.9 m/s, 0.62 at 4.75, 0.35 at 8.3)
Note: some USB dongles keep sending the last stick values when the
transmitter is switched OFF -- use the ARM switch, or centre the sticks.
"""

from __future__ import annotations

import argparse
import array
import errno
import fcntl
import json
import os
import select
import struct
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DEVICE = "/dev/input/js0"
DEFAULT_CONFIG = str(REPO / "rc_config.json")

# Linux joystick API (linux/joystick.h)
_JS_EVENT = struct.Struct("IhBB")          # time (ms), value, type, number
_JS_BUTTON, _JS_AXIS, _JS_INIT = 0x01, 0x02, 0x80
_JSIOCGAXES = 0x80016A11
_JSIOCGBUTTONS = 0x80016A12


def _jsiocgname(n: int) -> int:
    return 0x80006A13 + (n << 16)


def device_name(device: str = DEFAULT_DEVICE) -> str | None:
    """The joystick's name (e.g. 'OpenTX Radiomaster Boxer Joystick'), None if it is not there."""
    try:
        fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        buf = array.array("B", [0] * 128)
        fcntl.ioctl(fd, _jsiocgname(len(buf)), buf)
        return buf.tobytes().split(b"\0", 1)[0].decode(errors="replace") or "?"
    except OSError:
        return "?"
    finally:
        os.close(fd)


# ---------------------------------------------------------------- reader
class Joystick:
    """Background thread that keeps the latest axis / button values.

    Axis values are raw -32767..32767; ``connected`` turns False on a read
    error (unplugged), and the reader keeps trying to reopen the device.
    """

    def __init__(self, device: str = DEFAULT_DEVICE) -> None:
        self.device = device
        self.name = "?"
        self.axes: dict[int, int] = {}
        self.buttons: dict[int, int] = {}
        self.connected = False
        self.last_event = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._fd: int | None = None
        self._open()
        self._thread = threading.Thread(target=self._run, daemon=True, name="rc-joystick")
        self._thread.start()

    def _open(self) -> bool:
        try:
            fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            self.connected = False
            return False
        buf = array.array("B", [0] * 128)
        try:
            fcntl.ioctl(fd, _jsiocgname(len(buf)), buf)
            self.name = buf.tobytes().split(b"\0", 1)[0].decode(errors="replace") or "?"
            n = array.array("B", [0])
            fcntl.ioctl(fd, _JSIOCGAXES, n)
            na = n[0]
            fcntl.ioctl(fd, _JSIOCGBUTTONS, n)
            nb = n[0]
        except OSError:
            na = nb = 0
        with self._lock:
            self._fd = fd
            self.axes = {i: 0 for i in range(na)}
            self.buttons = {i: 0 for i in range(nb)}
            self.connected = True
        return True

    def _close(self) -> None:
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
            self._fd = None
            self.connected = False

    def _run(self) -> None:
        while not self._stop.is_set():
            fd = self._fd
            if fd is None:
                time.sleep(0.5)
                self._open()
                continue
            try:
                r, _, _ = select.select([fd], [], [], 0.1)
                if not r:
                    continue
                data = os.read(fd, _JS_EVENT.size * 64)
            except OSError as e:
                if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    continue
                self._close()   # unplugged (ENODEV) or similar
                continue
            if not data:
                self._close()
                continue
            now = time.monotonic()
            with self._lock:
                for off in range(0, len(data) - _JS_EVENT.size + 1, _JS_EVENT.size):
                    _, value, typ, num = _JS_EVENT.unpack_from(data, off)
                    t = typ & ~_JS_INIT
                    if t == _JS_AXIS:
                        self.axes[num] = value
                    elif t == _JS_BUTTON:
                        self.buttons[num] = value
                self.last_event = now

    def snapshot(self) -> tuple[dict[int, int], dict[int, int], bool]:
        with self._lock:
            return dict(self.axes), dict(self.buttons), self.connected

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._close()


# ---------------------------------------------------------------- config
@dataclass
class Channel:
    axis: int = -1            # joystick axis number, -1 = unused
    sign: float = 1.0         # +1 / -1 so that the wizard's direction is positive
    center: float = 0.0       # raw value at rest
    lo: float = -32767.0      # raw minimum seen
    hi: float = 32767.0       # raw maximum seen
    throttle: bool = False    # non-centring stick: bottom = 0, top = +max

    def norm(self, raw: float) -> float:
        """raw -> -1..1 (centre 0), or 0..1 for a throttle (bottom 0)."""
        if self.throttle:
            lo, hi = (self.lo, self.hi) if self.sign > 0 else (self.hi, self.lo)
            span = hi - lo
            return float(np.clip((raw - lo) / span, 0.0, 1.0)) if abs(span) > 1 else 0.0
        d = raw - self.center
        span = (self.hi - self.center) if d >= 0 else (self.center - self.lo)
        v = d / span if span > 1 else 0.0
        return float(np.clip(v * self.sign, -1.0, 1.0))


@dataclass
class RCConfig:
    vx: Channel = field(default_factory=lambda: Channel(axis=1, sign=-1.0))
    vy: Channel = field(default_factory=lambda: Channel(axis=0, sign=-1.0))
    wz: Channel = field(default_factory=lambda: Channel(axis=3, sign=-1.0))
    # ARM switch: axis or button; armed when its value is on the 'on' side
    arm_axis: int = -1
    arm_button: int = -1
    arm_on_value: float = 32767.0
    deadband: float = 0.05     # fraction of stick travel
    expo: float = 0.3          # 0 = linear, 1 = cubic (vy and wz only)
    vx_max: float = 8.3        # submission deploy.yaml top command (2026-12-05, speed gain); clamped to deploy.yaml too
    vx_min: float = -1.0       # final.pt reverse cap (--vx-min -1.0)
    vy_max: float = 1.0
    wz_max: float = 1.0
    slew_vx: float = 4.0       # m/s per s while |vx| grows (= final.pt --accel-up 4), 0 = no limit
    slew_vx_down: float = 6.0  # m/s per s while |vx| shrinks (= final.pt S-curve stop's peak, --scurve 6 20)
    slew_vy: float = 4.0       # m/s per s
    slew_wz: float = 4.0       # rad/s per s
    # same centrifugal cap as training (env_cfg MAX_CENTRIPETAL_ACCEL, commands
    # centripetal_min_speed): |wz| <= a / max(|vx|, 1 m/s). 0 = off.
    lat_accel_max: float = 0.30 * 9.81

    @staticmethod
    def load(path: str | None) -> "RCConfig":
        cfg = RCConfig()
        if path and Path(path).exists():
            d = json.loads(Path(path).read_text())
            for k in ("vx", "vy", "wz"):
                if k in d:
                    setattr(cfg, k, Channel(**d.pop(k)))
            for k, v in d.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg

    @staticmethod
    def preset(name: str) -> "RCConfig":
        """Built-in stick layouts. ``opentx``: OpenTX / EdgeTX radio in USB-joystick mode, channel order AETR
        (the radio sends its channels 1-8 as axes 0-7, stick up / right = +32767), so elevator = forward,
        aileron = sideways, rudder = turn, whatever the stick mode. No ARM switch: on the user's Boxer no switch
        moves CH5-CH8 (2026-12-05), and an unassigned ARM channel kept the robot DISARMED for good."""
        if name != "opentx":
            raise ValueError(f"unknown preset {name!r}")
        return RCConfig(vx=Channel(axis=1, sign=1.0), vy=Channel(axis=0, sign=-1.0), wz=Channel(axis=3, sign=-1.0))

    @staticmethod
    def for_device(path: str | None, device: str = DEFAULT_DEVICE) -> tuple["RCConfig", str]:
        """The config to drive with: ``path`` if it exists (written by ``setup``), else the built-in preset for
        the connected radio (OpenTX / EdgeTX by name), else the generic layout. Returns (config, source)."""
        if path and Path(path).exists():
            return RCConfig.load(path), path
        name = device_name(device) or ""
        if any(k in name.lower() for k in ("opentx", "edgetx", "radiomaster")):
            return RCConfig.preset("opentx"), f"built-in 'opentx' preset ({name})"
        return RCConfig(), "generic layout (no rc_config.json: run `rc_teleop.py setup`)"

    def save(self, path: str) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")

    def limits_from_deploy(self, deploy: str | dict | None) -> None:
        """Clamp the limits to the command ranges the policy was trained on
        (``deploy`` = a deploy.yaml path or its already-parsed dict)."""
        if not deploy:
            return
        try:
            if not isinstance(deploy, dict):
                import yaml
                deploy = yaml.safe_load(Path(deploy).read_text()) or {}
            tw = deploy.get("twist_command") or {}
        except Exception:  # noqa: BLE001
            return
        if "lin_vel_x" in tw:
            self.vx_min = max(self.vx_min, float(tw["lin_vel_x"][0]))
            self.vx_max = min(self.vx_max, float(tw["lin_vel_x"][1]))
        if "lin_vel_y" in tw:
            self.vy_max = min(self.vy_max, float(max(abs(v) for v in tw["lin_vel_y"])))
        if "ang_vel_z" in tw:
            self.wz_max = min(self.wz_max, float(max(abs(v) for v in tw["ang_vel_z"])))


# ---------------------------------------------------------------- command
class RCCommand:
    """Sticks -> (vx, vy, wz) with deadband, expo, limits, slew and safety."""

    def __init__(self, cfg: RCConfig, device: str = DEFAULT_DEVICE, max_scale: float = 1.0) -> None:
        self.cfg = cfg
        self.js = Joystick(device)
        self.max_scale = float(np.clip(max_scale, 0.0, 1.0))
        self.cmd = np.zeros(3, dtype=np.float32)
        self.throttle_ok = not cfg.vx.throttle   # throttle must be seen low once
        self.state = "init"
        self._t = time.monotonic()

    def _shape(self, v: float, expo: float) -> float:
        db = self.cfg.deadband
        if abs(v) <= db:
            return 0.0
        v = np.sign(v) * (abs(v) - db) / (1.0 - db)
        return float((1.0 - expo) * v + expo * v ** 3)

    def armed(self, axes: dict[int, int], buttons: dict[int, int]) -> bool:
        c = self.cfg
        if c.arm_button >= 0:
            return bool(buttons.get(c.arm_button, 0)) == bool(c.arm_on_value)
        if c.arm_axis >= 0:
            v = axes.get(c.arm_axis, 0)
            return (v > 0) == (c.arm_on_value > 0) and abs(v) > 16000
        return True

    def target(self) -> np.ndarray:
        c = self.cfg
        axes, buttons, ok = self.js.snapshot()
        if not ok:
            self.state = "NO JOYSTICK"
            return np.zeros(3, dtype=np.float32)
        if not self.armed(axes, buttons):
            self.state = "DISARMED"
            return np.zeros(3, dtype=np.float32)
        raw = {k: axes.get(getattr(c, k).axis, getattr(c, k).center) for k in ("vx", "vy", "wz")}
        if c.vx.throttle:
            t = c.vx.norm(raw["vx"])
            if not self.throttle_ok:
                if t < 0.05:
                    self.throttle_ok = True
                else:
                    self.state = "LOWER THROTTLE"
                    return np.zeros(3, dtype=np.float32)
            vx = (0.0 if t < c.deadband else (t - c.deadband) / (1 - c.deadband)) * c.vx_max
        else:
            s = self._shape(c.vx.norm(raw["vx"]), 0.0)
            vx = s * c.vx_max if s >= 0 else -s * c.vx_min
        vy = self._shape(c.vy.norm(raw["vy"]), c.expo) * c.vy_max if c.vy.axis >= 0 else 0.0
        wz = self._shape(c.wz.norm(raw["wz"]), c.expo) * c.wz_max if c.wz.axis >= 0 else 0.0
        self.state = "ARMED"
        # --max-scale caps FORWARD speed only (practice); reverse keeps its -1.5
        if vx > 0:
            vx *= self.max_scale
        return np.array([vx, vy, wz], dtype=np.float32)

    def update(self, dt: float | None = None) -> np.ndarray:
        """Call once per policy step; returns the slewed command."""
        now = time.monotonic()
        if dt is None:
            dt = min(now - self._t, 0.1)
        self._t = now
        tgt = self.target()
        # forward channel: speeding up (|vx| grows, same direction) at slew_vx, slowing down at slew_vx_down
        up = float(tgt[0]) * float(self.cmd[0]) >= 0.0 and abs(float(tgt[0])) > abs(float(self.cmd[0]))
        rates = np.array([self.cfg.slew_vx if up else self.cfg.slew_vx_down, self.cfg.slew_vy, self.cfg.slew_wz],
                         dtype=np.float32)
        step = np.where(rates > 0, rates * float(dt), np.inf)
        self.cmd = (self.cmd + np.clip(tgt - self.cmd, -step, step)).astype(np.float32)
        # Training never asks for more yaw than a_lat / v_x (0.31 rad/s at
        # 9.5 m/s); a full turn stick at speed would be outside everything the
        # policy has seen (cl 47).
        if self.cfg.lat_accel_max > 0:
            wz_cap = self.cfg.lat_accel_max / max(abs(float(self.cmd[0])), 1.0)
            self.cmd[2] = float(np.clip(self.cmd[2], -wz_cap, wz_cap))
        return self.cmd.copy()

    def status(self) -> str:
        return (f"RC {self.state:14s} vx {self.cmd[0]:+5.2f}  vy {self.cmd[1]:+5.2f}  "
                f"wz {self.cmd[2]:+5.2f}")

    def close(self) -> None:
        self.js.close()


# ---------------------------------------------------------------- CLI tools
def _wait_device(device: str) -> Joystick:
    js = Joystick(device)
    t0 = time.monotonic()
    while not js.connected and time.monotonic() - t0 < 5:
        time.sleep(0.1)
    if not js.connected:
        sys.exit(f"[rc] {device} not found. Plug in the transmitter / USB dongle (USB joystick or "
                 "simulator mode), check `ls /dev/input/js*`, and that your user is in the "
                 "'input' group if permission is denied.")
    time.sleep(0.3)   # let the INIT events arrive
    print(f"[rc] {device}: '{js.name}', {len(js.axes)} axes, {len(js.buttons)} buttons")
    return js


def cmd_monitor(a: argparse.Namespace) -> None:
    js = _wait_device(a.device)
    print("[rc] move each stick / switch and watch which number changes. Ctrl-C to stop.")
    try:
        while True:
            axes, buttons, ok = js.snapshot()
            s = "  ".join(f"a{k}:{v:+6d}" for k, v in sorted(axes.items()))
            b = "".join(str(v) for _, v in sorted(buttons.items()))
            print(f"\r{s}  btn {b}  {'' if ok else 'DISCONNECTED'}   ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        js.close()


def _sample(js: Joystick, secs: float, track_range: dict | None = None) -> dict[int, float]:
    t0, acc, n = time.monotonic(), {}, 0
    while time.monotonic() - t0 < secs:
        axes, _, _ = js.snapshot()
        for k, v in axes.items():
            acc[k] = acc.get(k, 0.0) + v
            if track_range is not None:
                lo, hi = track_range.get(k, (v, v))
                track_range[k] = (min(lo, v), max(hi, v))
        n += 1
        time.sleep(0.01)
    return {k: s / max(n, 1) for k, s in acc.items()}


def _pick(js: Joystick, centers: dict[int, float], prompt: str, exclude: set[int]) -> tuple[int, float]:
    input(f"\n  {prompt}\n  hold it there and press Enter ")
    now = _sample(js, 0.4)
    dev = {k: now[k] - centers.get(k, 0.0) for k in now if k not in exclude}
    if not dev:
        return -1, 1.0
    k = max(dev, key=lambda i: abs(dev[i]))
    if abs(dev[k]) < 8000:
        print("  (no stick moved far enough -- skipped)")
        return -1, 1.0
    print(f"  -> axis {k}, {'+' if dev[k] > 0 else '-'} direction")
    return k, (1.0 if dev[k] > 0 else -1.0)


def cmd_setup(a: argparse.Namespace) -> None:
    js = _wait_device(a.device)
    cfg = RCConfig.load(a.config)
    print("\n[rc] setup wizard (Mode 1 or Mode 2, any stick layout).")
    input("\n  1/6  Put ALL sticks in the middle (throttle too, if it stays put) and press Enter ")
    centers = _sample(js, 0.6)
    print("\n  2/6  Now move EVERY stick to all its corners, slowly, for 6 seconds...")
    input("       press Enter to start ")
    rng: dict[int, tuple[float, float]] = {}
    _sample(js, 6.0, rng)
    print("       done.")
    used: set[int] = set()
    ax, sg = _pick(js, centers, "3/6  Push the FORWARD stick fully FORWARD (up).", used)
    if ax < 0:
        sys.exit("[rc] forward stick is required")
    thr = input("  Is that the THROTTLE (does not spring back to the middle)? [y/N] ").strip().lower() == "y"
    lo, hi = rng.get(ax, (-32767, 32767))
    cfg.vx = Channel(axis=ax, sign=sg, center=centers.get(ax, 0.0), lo=lo, hi=hi, throttle=thr)
    used.add(ax)
    for key, prompt in (("vy", "4/6  Push the SIDEWAYS stick fully LEFT (or press Enter with sticks centred to skip)."),
                        ("wz", "5/6  Push the TURN stick fully LEFT (or press Enter with sticks centred to skip).")):
        ax, sg = _pick(js, centers, prompt, used)
        lo, hi = rng.get(ax, (-32767, 32767))
        setattr(cfg, key, Channel(axis=ax, sign=sg, center=centers.get(ax, 0.0), lo=lo, hi=hi))
        if ax >= 0:
            used.add(ax)
    s = input("\n  6/6  ARM switch: flip the switch you want as ARM to ON and press Enter "
              "(or type s + Enter to skip) ").strip().lower()
    cfg.arm_axis, cfg.arm_button = -1, -1
    if s != "s":
        axes, buttons, _ = js.snapshot()
        pressed = [k for k, v in buttons.items() if v]
        moved = {k: axes[k] - centers.get(k, 0.0) for k in axes if k not in used}
        if pressed:
            cfg.arm_button, cfg.arm_on_value = pressed[0], 1.0
            print(f"  -> button {pressed[0]}")
        elif moved and max(abs(v) for v in moved.values()) > 8000:
            k = max(moved, key=lambda i: abs(moved[i]))
            cfg.arm_axis, cfg.arm_on_value = k, float(np.sign(axes[k]) * 32767)
            print(f"  -> axis {k} ({'+' if axes[k] > 0 else '-'} = ON)")
        else:
            print("  (no switch change seen -- no ARM switch; the robot moves whenever the sticks do)")
    cfg.save(a.config)
    print(f"\n[rc] saved {a.config}. Check it with:  python scripts/rc_teleop.py test")
    js.close()


def cmd_test(a: argparse.Namespace) -> None:
    cfg, src = RCConfig.for_device(a.config, a.device)
    cfg.limits_from_deploy(a.deploy_cfg)
    rc = RCCommand(cfg, a.device, a.max_scale)
    print(f"[rc] layout: {src}")
    print(f"[rc] limits vx {cfg.vx_min}..{cfg.vx_max * rc.max_scale:.2f}  vy +-{cfg.vy_max}  wz +-{cfg.wz_max}"
          f"   ({'throttle' if cfg.vx.throttle else 'spring stick'} for forward). Ctrl-C to stop.")
    t_end = time.monotonic() + a.seconds if a.seconds else None
    last = ""
    try:
        while t_end is None or time.monotonic() < t_end:
            rc.update(0.02)
            if a.seconds:   # timed / non-interactive: one line per change of the shown command
                line = rc.status()
                if line != last:
                    print(f"{time.monotonic() - (t_end - a.seconds):6.2f}s {line}", flush=True)
                    last = line
            else:
                print("\r" + rc.status() + "   ", end="", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print()
    finally:
        rc.close()


def cmd_log(a: argparse.Namespace) -> None:
    """Non-interactive monitor: one timestamped line per axis move (> 10 % of travel) or button change."""
    js = _wait_device(a.device)
    axes0, btn0, _ = js.snapshot()
    print("[rc] start: " + "  ".join(f"a{k}:{v:+6d}" for k, v in sorted(axes0.items()))
          + "  btn " + "".join(str(v) for _, v in sorted(btn0.items())), flush=True)
    shown, t0 = dict(axes0), time.monotonic()
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            axes, buttons, ok = js.snapshot()
            t = time.monotonic() - t0
            for k, v in sorted(axes.items()):
                if abs(v - shown.get(k, 0)) > 3300:
                    print(f"{t:6.2f}s axis {k}: {shown.get(k, 0):+6d} -> {v:+6d}", flush=True)
                    shown[k] = v
            for k, v in sorted(buttons.items()):
                if v != btn0.get(k, 0):
                    print(f"{t:6.2f}s button {k}: {v}", flush=True)
                    btn0[k] = v
            if not ok:
                print(f"{t:6.2f}s DISCONNECTED", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        js.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("monitor", "log", "setup", "test"))
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--deploy-cfg", default=str(REPO / "submission" / "deploy.yaml"),
                    help="limits are clamped to this policy's trained command ranges")
    ap.add_argument("--max-scale", type=float, default=1.0,
                    help="fraction of the forward top speed allowed (e.g. 0.5 while practising); reverse is not scaled")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="log / test: stop after this many seconds and print one line per change (0 = until Ctrl-C)")
    a = ap.parse_args()
    {"monitor": cmd_monitor, "log": cmd_log, "setup": cmd_setup, "test": cmd_test}[a.mode](a)


if __name__ == "__main__":
    main()
