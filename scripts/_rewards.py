"""Reward recomputation for sim2sim, using the REAL training reward functions.

Shims a one-env ``ManagerBasedRlEnv`` out of MuJoCo state and calls the actual
functions from ``xterra_loco.mjlab.tasks.velocity.mdp``, so the numbers cannot
drift from training when a weight or formula changes.

* mjlab must be importable in the environment you run under; when it is
  missing the analysis says so instead of reporting zeros.
* Terms needing sensors the sim2sim MJCF has no equivalent for
  (``feet_ground_contact``, ``terrain_scan``, ``base_height_scan``) are marked
  UNAVAILABLE with the reason, not reported as zero -- zero reads as "this cost
  me nothing", the opposite of "I could not measure this".

Weights come from the checkpoint's own ``params/env.yaml`` -- what the run
really trained with -- not from importing today's task cfg.
"""

from __future__ import annotations

import importlib
import re

import numpy as np

try:  # torch is present in both envs; mjlab is not
    import torch
except Exception:  # pragma: no cover
    torch = None


# --------------------------------------------------------------------------- #
# env.yaml loading                                                             #
# --------------------------------------------------------------------------- #
def _lenient_yaml(path: str) -> dict:
    """Load env.yaml without dying on stale python tags.

    mjlab dumps the whole cfg with python object tags; a class that has since
    moved makes a strict UnsafeLoader fail the whole document, rewards
    included. This maps every python tag onto plain data so rewards survive.
    """
    import yaml

    class _Loader(yaml.UnsafeLoader):
        pass

    def _obj(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    def _name(loader, suffix, node):
        return suffix  # dotted path, resolved later

    for tag in ("tag:yaml.org,2002:python/object:",
                "tag:yaml.org,2002:python/object/new:",
                "tag:yaml.org,2002:python/object/apply:"):
        _Loader.add_multi_constructor(tag, _obj)
    for tag in ("tag:yaml.org,2002:python/name:",
                "tag:yaml.org,2002:python/module:"):
        _Loader.add_multi_constructor(tag, _name)
    _Loader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda l, n: tuple(l.construct_sequence(n, deep=True)))

    with open(path) as f:
        return yaml.load(f, Loader=_Loader) or {}


def _resolve(dotted: str):
    mod, _, attr = str(dotted).rpartition(".")
    return getattr(importlib.import_module(mod), attr)


# --------------------------------------------------------------------------- #
# one-env shim                                                                 #
# --------------------------------------------------------------------------- #
class _NS:
    pass


class _EntityCfg:
    """Stand-in for SceneEntityCfg: reward funcs use .name/.joint_ids only."""

    def __init__(self, name="robot", joint_ids=slice(None), site_ids=slice(None)):
        self.name = name
        self.joint_ids = joint_ids
        self.site_ids = site_ids
        self.body_ids = slice(None)


class _Entity:
    def __init__(self, joint_names=()):
        self.data = _NS()
        self._joint_names = list(joint_names)

    def find_joints(self, name_expr, preserve_order: bool = False):
        """Entity.find_joints: (indices, names) for a regex over joint names."""
        pats = [name_expr] if isinstance(name_expr, str) else list(name_expr)
        ids, names = [], []
        for i, n in enumerate(self._joint_names):
            if any(re.fullmatch(p, n) for p in pats):
                ids.append(i)
                names.append(n)
        if not ids:
            raise ValueError(f"no joint matches {name_expr!r}")
        return ids, names


class _Scene(dict):
    def __getitem__(self, k):
        return dict.__getitem__(self, k)


class _ContactSensor:
    """Stand-in for mjlab's ContactSensor over the sim2sim contact probe.

    Supplies what the contact reward terms use: a short history of per-foot
    force vectors (index 0 = most recent, matching mjlab) and
    compute_first_contact(), the touchdown edge.
    """

    def __init__(self, n_feet: int, history: int = 3, device="cpu") -> None:
        self.data = _NS()
        self.data.force_history = torch.zeros(1, n_feet, history, 3,
                                              device=device)
        self._prev = torch.zeros(1, n_feet, dtype=torch.bool, device=device)
        self._first = torch.zeros(1, n_feet, dtype=torch.bool, device=device)

    def push(self, forces) -> None:
        f = torch.as_tensor(np.asarray(forces, dtype=np.float32)).reshape(1, -1, 3)
        fh = self.data.force_history
        fh[:, :, 1:, :] = fh[:, :, :-1, :].clone()
        fh[:, :, 0, :] = f
        now = f.norm(dim=-1) > 1.0
        self._first = now & (~self._prev)
        self._prev = now

    def compute_first_contact(self, dt):
        return self._first


class _CmdMgr:
    def __init__(self):
        self._c = {}

    def get_command(self, name):
        if name not in self._c:
            raise KeyError(f"no command {name!r} in sim2sim")
        return self._c[name]


class _ActMgr:
    def __init__(self):
        self.action = None
        self.prev_action = None
        self.prev_prev_action = None


class _TermMgr:
    def __init__(self):
        self.terminated = None


class RewardRecomputer:
    """Evaluates the run's reward terms per policy step from MuJoCo state."""

    def __init__(self, env_yaml_path, joint_names, default_joint_pos,
                 step_dt, device="cpu", foot_names=None) -> None:
        self.foot_names = list(foot_names or [])
        self._sensor_names: list[str] = []
        self.names = list(joint_names)
        self.n = len(self.names)
        self.step_dt = float(step_dt)
        self.device = device
        self.terms: dict[str, tuple] = {}       # name -> (func, weight, params)
        self.unavailable: dict[str, str] = {}   # name -> reason
        self.totals: dict[str, float] = {}
        self.history: dict[str, list] = {}
        self.error: str | None = None
        self._t_prev_jv = None

        if torch is None:
            self.error = "torch unavailable"
            return
        try:
            importlib.import_module("mjlab")
        except Exception:
            self.error = ("mjlab is not importable in this environment -- run "
                          "sim2sim in an environment with mjlab installed to "
                          "recompute rewards")
            return
        try:
            cfg = _lenient_yaml(env_yaml_path)
        except Exception as exc:
            self.error = f"could not read {env_yaml_path}: {exc}"
            return
        rcfg = cfg.get("rewards") or {}
        if not rcfg:
            self.error = f"no 'rewards' block in {env_yaml_path}"
            return

        for nm, spec in rcfg.items():
            if not isinstance(spec, dict):
                continue
            w = spec.get("weight")
            fn = spec.get("func")
            if w is None or fn is None:
                self.unavailable[nm] = "no weight/func in env.yaml"
                continue
            try:
                func = _resolve(fn)
            except Exception as exc:
                self.unavailable[nm] = f"cannot import {fn}: {exc}"
                continue
            params = dict(spec.get("params") or {})
            params = self._fix_params(nm, params)
            if params is None:
                continue
            self.terms[nm] = (func, float(w), params)
            self.totals[nm] = 0.0
            self.history[nm] = []

        if not self.terms:
            # Every term failed to resolve, usually the reward module importing
            # mjlab in an env that lacks it (surfaces per-term, not above).
            why = next(iter(self.unavailable.values()), "no usable terms")
            self.error = (f"no reward term could be resolved from "
                          f"{env_yaml_path} ({why}). Run under the mjlab env "
                          f"with mjlab installed to recompute rewards.")

        self._env = self._build_env(default_joint_pos)

    def _fix_params(self, nm, params):
        """Turn env.yaml param blobs into what the reward funcs expect."""
        out = {}
        for k, v in params.items():
            if k.endswith("asset_cfg") and isinstance(v, dict):
                jn = v.get("joint_names")
                ids = slice(None)
                if jn:
                    pats = [jn] if isinstance(jn, str) else list(jn)
                    ids = [i for i, n in enumerate(self.names)
                           if any(re.fullmatch(p, n) for p in pats)]
                    if not ids:
                        self.unavailable[nm] = f"no joints match {pats}"
                        return None
                sids = slice(None)
                sn = v.get("site_names")
                if sn and self.foot_names:
                    pats = [sn] if isinstance(sn, str) else list(sn)
                    sids = [i for i, n in enumerate(self.foot_names)
                            if any(re.fullmatch(p, n) for p in pats)]
                    if not sids:
                        sids = list(range(len(self.foot_names)))
                out[k] = _EntityCfg(v.get("name", "robot"), ids, sids)
            elif k == "sensor_name" and self.foot_names:
                # Contact sensor: sim2sim reads real per-foot forces from
                # MuJoCo, so register the name and expose a shim sensor.
                if v not in self._sensor_names:
                    self._sensor_names.append(v)
                out[k] = v
            elif k.endswith("sensor_name") or k == "sensor_names":
                # Contact / height sensors have no sim2sim equivalent. An empty
                # sensor tuple is the cfg's own "flat terrain" path, so fine.
                if v in (None, (), []):
                    out[k] = v
                else:
                    self.unavailable[nm] = (
                        f"needs the {v!r} sensor, which the sim2sim MJCF has no "
                        "equivalent for")
                    return None
            else:
                out[k] = v
        return out

    def _build_env(self, default_joint_pos):
        env = _NS()
        robot = _Entity(self.names)
        d = robot.data
        z1 = lambda k: torch.zeros(1, k, device=self.device)  # noqa: E731
        for f in ("root_link_lin_vel_b", "root_link_ang_vel_b",
                  "projected_gravity_b", "root_link_pos_w",
                  "root_link_lin_vel_w", "root_com_pos_w"):
            setattr(d, f, z1(3))
        d.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device)
        for f in ("joint_pos", "joint_vel", "joint_acc", "qfrc_actuator"):
            setattr(d, f, z1(self.n))
        d.default_joint_pos = torch.as_tensor(
            np.asarray(default_joint_pos, dtype=np.float32), device=self.device
        ).reshape(1, -1)
        d.heading_w = torch.zeros(1, device=self.device)

        if self.foot_names:
            d.site_lin_vel_w = torch.zeros(1, len(self.foot_names), 3,
                                           device=self.device)
            d.site_pos_w = torch.zeros(1, len(self.foot_names), 3,
                                       device=self.device)
        env.scene = _Scene(robot=robot)
        for sname in self._sensor_names:
            env.scene[sname] = _ContactSensor(len(self.foot_names),
                                              device=self.device)
        env.command_manager = _CmdMgr()
        env.action_manager = _ActMgr()
        env.termination_manager = _TermMgr()
        env.termination_manager.terminated = torch.zeros(
            1, dtype=torch.bool, device=self.device)
        env.step_dt = self.step_dt
        env.num_envs = 1
        env.device = self.device
        env.episode_length_buf = torch.zeros(1, dtype=torch.long, device=self.device)
        self._robot = robot
        return env

    @property
    def available(self) -> bool:
        return bool(self.terms)

    def step(self, *, lin_vel_b, ang_vel_b, proj_grav, joint_pos, joint_vel,
             torque, action, prev_action, prev_prev_action, base_pos_w,
             base_quat_wxyz, cmd_twist, cmd_pose, episode_step, terminated,
             contact_forces=None, foot_site_vel_w=None):
        """Evaluate every live term for this policy step. Returns weighted values."""
        if not self.available:
            return {}
        T = lambda a, k=None: torch.as_tensor(  # noqa: E731
            np.asarray(a, dtype=np.float32), device=self.device).reshape(1, -1)
        d = self._robot.data
        d.root_link_lin_vel_b = T(lin_vel_b)
        d.root_link_ang_vel_b = T(ang_vel_b)
        d.projected_gravity_b = T(proj_grav)
        d.root_link_pos_w = T(base_pos_w)
        d.root_com_pos_w = d.root_link_pos_w
        d.root_link_quat_w = T(base_quat_wxyz)
        jp, jv = T(joint_pos), T(joint_vel)
        if self._t_prev_jv is None:
            d.joint_acc = torch.zeros_like(jv)
        else:
            d.joint_acc = (jv - self._t_prev_jv) / max(self.step_dt, 1e-9)
        self._t_prev_jv = jv.clone()
        d.joint_pos, d.joint_vel = jp, jv
        d.qfrc_actuator = T(torque)

        am = self._env.action_manager
        am.action, am.prev_action = T(action), T(prev_action)
        am.prev_prev_action = T(prev_prev_action)
        self._env.command_manager._c = {
            "twist": T(cmd_twist), "base_pose": T(cmd_pose),
        }
        self._env.episode_length_buf = torch.tensor(
            [int(episode_step)], dtype=torch.long, device=self.device)
        self._env.termination_manager.terminated = torch.tensor(
            [bool(terminated)], dtype=torch.bool, device=self.device)

        if contact_forces is not None:
            for sname in self._sensor_names:
                self._env.scene[sname].push(contact_forces)
        if foot_site_vel_w is not None and self.foot_names:
            self._robot.data.site_lin_vel_w = torch.as_tensor(
                np.nan_to_num(np.asarray(foot_site_vel_w, dtype=np.float32))
            ).reshape(1, len(self.foot_names), 3).to(self.device)

        out = {}
        for nm in list(self.terms):
            func, w, params = self.terms[nm]
            try:
                with torch.no_grad():
                    val = float(func(self._env, **params).reshape(-1)[0])
            except Exception as exc:
                # Fail the term once, permanently, with the reason -- never 0.
                self.unavailable[nm] = f"{type(exc).__name__}: {exc}"
                self.terms.pop(nm, None)
                self.totals.pop(nm, None)
                self.history.pop(nm, None)
                continue
            wv = w * val
            out[nm] = wv
            self.totals[nm] += wv * self.step_dt
            self.history[nm].append(wv)
        return out

    def report(self) -> dict:
        return {
            "available": self.available,
            "error": self.error,
            "weights": {k: v[1] for k, v in self.terms.items()},
            "return_by_term": dict(self.totals),
            "total_return": float(sum(self.totals.values())),
            "mean_by_term": {k: float(np.mean(v)) if v else 0.0
                             for k, v in self.history.items()},
            "unavailable": dict(self.unavailable),
        }
