"""Actor-critic runner for the xTerra mjlab velocity tasks.

The rollout loop is inherited unchanged from ``mjlab.rl.MjlabOnPolicyRunner``
-> ``rsl_rl.runners.OnPolicyRunner``; the actor class and PPO variant are
chosen by name in the task's ``rl_cfg.py`` (see ``rl/models.py``). The actor
consumes the env's ``actor`` obs group verbatim: mjlab flattens each obs
term's history buffer oldest->newest and concatenates per term, so the 360-d
input is TERM-MAJOR (6 frames of a 60-d one-step obs, each term holding its
own 6 frames contiguously).

Added on top of the stock runner:

1. ``params/deploy.yaml`` at construction, refreshed on every checkpoint save
   (so ``twist_command.lin_vel_x`` is the speed cap that checkpoint trained
   against), so the sim2sim driver and the eval suite read this run's true
   action, obs and gain contract instead of guessing it.
2. The speed curriculum state (the env's ``_xt_speed*`` attributes) is
   carried through save/load, or a ``--resume`` silently restarts the speed
   ramp at its floor while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a class
   swap that keeps every upstream TB/W&B tag and adds cumulative-reward tags.
4. ``--warm_start``: actor + critic weights from another run, fresh everything
   else (see :meth:`XTerraOnPolicyRunner.warm_start`).
"""

from __future__ import annotations

import os

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"

# Weights only: a fresh optimizer, iteration 0, and no curriculum state. This
# is what separates a warm start from a resume.
_WARM_START_LOAD_CFG = {
    "actor": True,
    "critic": True,
    "optimizer": False,
    "iteration": False,
    "rnd": False,
}

# Env attributes that hold curriculum state. ``curriculums.py`` names
# everything it persists with this prefix precisely so a checkpoint can
# round-trip it without enumeration.
_CURRICULUM_PREFIXES = ("_xt_speed",)


class XTerraOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock actor-critic runner + deploy descriptor + curriculum persistence."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # Deploy descriptor (shared deploy.yaml schema). Non-fatal: without it
        # the run simply has no deploy.yaml, and the eval suite says so.
        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                self._deploy_args = {
                    "log_dir": log_dir,
                    "num_one_step_obs": self._num_one_step_obs(),
                    "raw_action_clip": _tc.get("clip_actions"),
                }
                dump_deploy_descriptor(self.env.unwrapped, **self._deploy_args)
            except Exception as e:  # noqa: BLE001
                self._deploy_args = None
                print(f"[WARN] deploy.yaml not written: {e}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        self._apply_fixed_std()
        self._install_std_anneal()
        self._install_positive_reward_clip(
            int(float(os.environ.get("XTERRA_POSITIVE_REWARD_ITERS", "0") or 0)))
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)
            self._install_actor_freeze(int(float(os.environ.get("XTERRA_ACTOR_FREEZE_ITERS", "0") or 0)))

    def _apply_fixed_std(self, iteration: int | None = None) -> None:
        """Write XTERRA_FIXED_ACTION_STD (1 or 4 values, rl_cfg) into the
        actor's fixed std, per action dimension (changelog 65). With
        XTERRA_STD_ANNEAL the value at ``iteration`` follows the schedule
        (init until ``start``, linear to the target until ``end``)."""
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
            fixed_action_std_vector, std_anneal_schedule)

        vec = fixed_action_std_vector()
        if vec is None:
            return
        distribution = self.alg.get_policy().distribution
        if distribution is None or distribution.std_param.requires_grad:
            return
        target = torch.tensor(vec, dtype=distribution.std_param.dtype,
                              device=distribution.std_param.device)
        sched = std_anneal_schedule()
        if sched is not None:
            init, start, end = sched
            it = int(getattr(self, "current_learning_iteration", 0) if iteration is None else iteration)
            frac = min(max((it - start) / float(end - start), 0.0), 1.0)
            target = init + frac * (target - init)
        with torch.no_grad():
            distribution.std_param.copy_(target)

    def _install_std_anneal(self) -> None:
        """Re-apply the annealed std after every PPO update, so each rollout
        uses one std (the ratio's old and new log-probs share it)."""
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import std_anneal_schedule

        if std_anneal_schedule() is None:
            return
        self._std_iter = None
        orig_update = self.alg.update

        def update(*args, **kwargs):
            out = orig_update(*args, **kwargs)
            if self._std_iter is None:   # first update: start where the run starts (resume-safe)
                self._std_iter = int(getattr(self, "current_learning_iteration", 0))
            self._std_iter += 1
            self._apply_fixed_std(self._std_iter)
            return out

        self.alg.update = update
        print(f"[INFO] action std annealed {std_anneal_schedule()} (init, start iter, end iter)")

    def _install_positive_reward_clip(self, iters: int) -> None:
        """Changelog 65: for the first ``iters`` PPO iterations, clip each
        step's total reward at zero, EXCLUDING ``termination_penalty``
        (legged_gym's ``only_positive_rewards``).

        Why: from scratch at std 1.0, the action-rate / smoothness / limit
        penalties make the per-step total negative, so ending the episode
        (one -300 x dt = -6 penalty) beats living (24 s of a negative rate).
        The local check of param7 C learned exactly that: by iteration 140
        every episode ended in self-collision (157 per iteration, 0 time-outs).
        With the clip, living is never worth less than 0 and the termination
        penalty is always a loss. After ``iters`` the full signed reward
        applies, so the posture limits keep their full strength.
        """
        if iters <= 0:
            return
        uenv = getattr(self.env, "unwrapped", self.env)
        rm = uenv.reward_manager
        names = list(rm.active_terms)
        # Kept OUTSIDE the clip: the termination penalty (it must always be a
        # loss) and every SIGNED term. speed_error_closure, long_slope_progress
        # and stance_dwell take both signs (measured, param7_reward_probe.py);
        # speed_error_closure is a potential difference whose gains are paid
        # back by later losses. Inside the clip a policy that surges and backs
        # off keeps the gains and drops the losses: the local C check under a
        # clip that included it collected +9.3/s with a raw total of -8.7/s
        # while rolling backwards at every command.
        keep = (os.environ.get("XTERRA_POSITIVE_REWARD_EXCLUDE", "") or
                "termination_penalty speed_error_closure long_slope_progress stance_dwell").replace(",", " ").split()
        idx = [names.index(n) for n in keep if n in names]
        self._posclip_iter = 0
        orig_compute = rm.compute

        # The clip fades out linearly over iters +- blend (a hard switch would
        # jump the reward scale and the critic's targets at once).
        blend = int(float(os.environ.get("XTERRA_POSITIVE_REWARD_BLEND", "500") or 0))
        lo, hi = max(iters - blend, 0), iters + blend

        def compute(dt: float):
            buf = orig_compute(dt)
            it = self._posclip_iter
            if it < hi:
                w = 0.0 if it < lo else (it - lo) / float(max(hi - lo, 1))   # 0 = full clip, 1 = raw
                scale = dt if getattr(rm, "_scale_by_dt", True) else 1.0
                outside = rm._step_reward[:, idx].sum(dim=1) * scale if idx else 0.0
                inside = buf - outside
                buf.copy_(outside + (1.0 - w) * inside.clamp(min=0.0) + w * inside)
            return buf

        rm.compute = compute
        orig_update = self.alg.update

        def update(*args, **kwargs):
            out = orig_update(*args, **kwargs)
            self._posclip_iter += 1
            if self._posclip_iter == hi:
                print(f"[INFO] positive-reward clip faded out (iterations {lo}-{hi})")
            return out

        self.alg.update = update
        print(f"[INFO] per-step reward clipped at 0 until iteration {lo}, faded out by {hi}; "
              f"outside the clip: {', '.join(names[i] for i in idx)}")

    # --------------------------------------------------- critic warm-up
    def _install_actor_freeze(self, iters: int) -> None:
        """Changelog 65: hold the actor still for the first ``iters`` PPO
        updates of a warm start while the critic learns the new rewards.

        With a changed reward set the donor critic's values are wrong, so the
        first advantages are biased and the policy update damages a good
        policy (big_bad: 14 % training falls vs param6's 3.7 %). The actor's
        gradients are zeroed by a hook (Adam's moments stay at zero, so it
        does not move), and the adaptive learning rate is restored after each
        frozen update: the actor's KL is ~0 then, which would otherwise
        multiply the rate by 1.5 per mini-batch up to 1e-2.
        """
        if iters <= 0:
            return
        self._actor_freeze_left = int(iters)
        params = [p for p in self.alg.actor.parameters() if p.requires_grad]
        for p in params:
            p.register_hook(lambda g: g * 0.0 if self._actor_freeze_left > 0 else g)
        orig_update = self.alg.update

        def update(*args, **kwargs):
            lr = self.alg.learning_rate
            out = orig_update(*args, **kwargs)
            if self._actor_freeze_left > 0:
                self.alg.learning_rate = lr
                for group in self.alg.optimizer.param_groups:
                    group["lr"] = lr
                self._actor_freeze_left -= 1
                if self._actor_freeze_left == 0:
                    print("[INFO] critic warm-up done: actor unfrozen")
            return out

        self.alg.update = update
        print(f"[INFO] warm start: actor frozen for {iters} updates (critic warm-up)")

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        """Transfer actor + critic weights from another run, then train fresh.

        A warm start is NOT a resume. Only the two networks cross over; the
        optimizer, the iteration counter, ``common_step_counter`` and the
        curriculum all begin at zero, so every schedule in the new task runs
        its full length against the donated policy.

        The point is staged training: converge something easy, then raise one
        difficulty at a time, each stage starting from a policy that already
        knows how to stand and roll. Each stage spends its gradient on the new
        difficulty instead of rediscovering locomotion.

        The donor must have the SAME observation and action widths. Loading is
        strict, so a mismatch raises here rather than silently half-loading a
        network -- a partially transferred policy is worse than a fresh one.
        """
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        print(f"[INFO] warm start from {path}")
        try:
            self.load(path, load_cfg=dict(_WARM_START_LOAD_CFG), strict=True)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(
                f"[ERROR] --warm_start: {path} does not fit this task's "
                f"networks.\n        {e}\n"
                "        Warm start requires identical observation and action "
                "widths. Check that the donor run used the same obs terms, "
                "history length and action space."
            ) from e

        # `MjlabOnPolicyRunner.load` restores `common_step_counter` from the
        # checkpoint's infos regardless of load_cfg, which is right for a
        # resume and wrong here: it would start every iteration-keyed schedule
        # mid-way through. Reset both counters so this run starts at zero.
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0

        print(
            "[INFO] warm start: actor + critic transferred; optimizer, "
            "iteration counter and curriculum start fresh"
        )
        # Changelog 31: XTERRA_STD_SCALE < 1 shrinks the donor's exploration
        # noise for a low-noise polish (ROB ended at std 0.55-0.66 on the legs
        # and 1.35-1.40 on the wheels, entropy bonus 0.005).
        scale = float(os.environ.get("XTERRA_STD_SCALE", "1") or 1.0)
        if scale != 1.0 and "XTERRA_FIXED_ACTION_STD" not in os.environ:
            with torch.no_grad():
                n = 0
                for name, p in self.alg.actor.named_parameters():
                    if name.endswith("std_param"):
                        p.mul_(scale)
                        n += 1
                    elif name.endswith("log_std_param"):
                        p.add_(float(torch.log(torch.tensor(scale))))
                        n += 1
            print(f"[INFO] warm start: action std x{scale} ({n} tensor)")
        # cl 66i: extra exploration on the hip-abduction actions only (dims 0, 4,
        # 8, 12): sideways stepping needs ~0.2 rad hip swings that a std of
        # ~0.5 x 0.125 rad never finds.
        hip_scale = float(os.environ.get("XTERRA_STD_SCALE_HIP", "1") or 1.0)
        if hip_scale != 1.0 and "XTERRA_FIXED_ACTION_STD" not in os.environ:
            with torch.no_grad():
                for name, p in self.alg.actor.named_parameters():
                    if name.endswith("std_param") and p.numel() == 16:
                        p[0::4] = p[0::4] * hip_scale
                    elif name.endswith("log_std_param") and p.numel() == 16:
                        p[0::4] = p[0::4] + float(torch.log(torch.tensor(hip_scale)))
            print(f"[INFO] warm start: hip action std x{hip_scale}")

    # ------------------------------------------------------------------ obs
    def _num_one_step_obs(self) -> int:
        """Width of ONE frame of the actor group (360 / 6 = 60 for dhav1w).

        Derived from the env rather than pinned, so an obs-term edit cannot
        leave deploy.yaml describing a stale frame width.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(
                f"actor obs group dim {total} is not divisible by "
                f"history_length={history} — non-uniform history is unsupported."
            )
        return total // history

    # ----------------------------------------------------------- curriculum
    def _curriculum_state(self) -> dict:
        """The env's curriculum attributes, CPU-side and JSON/torch-saveable.

        Tensors with ndim > 1 are skipped: nothing the curriculum owns is wider
        than per-env, so a 2-D attribute is someone else's buffer.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        return {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in vars(uenv).items()
            if k.startswith(_CURRICULUM_PREFIXES)
            and (not torch.is_tensor(v) or v.ndim <= 1)
        }

    def _restore_curriculum(self, xt: dict) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        skipped = []
        for k, v in xt.items():
            if torch.is_tensor(v) and v.ndim == 1:
                # Per-env buffer: only valid at the same fleet size, so drop it
                # when --num_envs changed.
                if v.shape[0] != uenv.num_envs:
                    skipped.append(k)
                    continue
                v = v.to(self.device)
            elif torch.is_tensor(v):
                v = v.to(self.device)
            setattr(uenv, k, v)
        shown = {
            k: (
                float(v)
                if torch.is_tensor(v) and v.ndim == 0
                else f"<tensor{tuple(v.shape)}>"
                if torch.is_tensor(v)
                else v
            )
            for k, v in xt.items()
            if k not in skipped
        }
        print(f"[INFO] restored speed-curriculum state: {shown}")
        if skipped:
            print(
                "[WARN] curriculum per-env buffers dropped (num_envs changed): "
                f"{skipped}"
            )

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        # Refresh deploy.yaml so twist_command.lin_vel_x is the forward
        # envelope THIS checkpoint trained against (the live speed cap), not
        # the step-0 floor. Quiet and non-fatal.
        args = getattr(self, "_deploy_args", None)
        if args:
            try:
                import contextlib
                import io

                with contextlib.redirect_stdout(io.StringIO()):
                    dump_deploy_descriptor(getattr(self.env, "unwrapped", self.env), **args)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not refreshed: {e}")
        xt = self._curriculum_state()
        if not xt:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["xt_curriculum"] = xt
        torch.save(ckpt, path)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        self._apply_fixed_std()
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        return infos
