"""Organized console logging for the xTerra mjlab runners.

:class:`OrganizedLogger` overrides only the console block of rsl-rl 5.4's
``Logger.log``, giving it deterministic sections and correct labels. Every
TensorBoard/W&B tag, value, buffer update and side effect stays byte-identical
to upstream (pinned rsl-rl-lib==5.4.0).

Installed by ``XTerraOnPolicyRunner`` via a state-preserving class swap
(``self.logger.__class__ = OrganizedLogger``), so construction stays upstream's.

On top of upstream it tracks TOTAL CUMULATIVE REWARD, shown every iteration in
a "Reward" console section and written to TensorBoard:

* ``Train/episode_return``        mean cumulative reward of finished episodes
                                  (same number as upstream's mean reward)
* ``Train/iteration_total_reward`` sum of every reward collected this
                                  iteration, over all envs and steps
* ``Train/mean_step_reward``      that sum / (envs x steps)
* ``Train/cumulative_total_reward`` running sum since this process started
"""

from __future__ import annotations

import datetime
import pathlib
import statistics

import torch
from rsl_rl.utils.logger import Logger

try:  # wandb writer only exists when the wandb extra is installed
    from rsl_rl.utils.logger import LogWriter
except ImportError:  # pragma: no cover
    LogWriter = ()  # isinstance(x, ()) is always False

# Console labels for loss_dict entries that are not losses. TB tags unaffected.
_NON_LOSS_LABELS = {
    "learning_rate": "learning rate",
    "diag/obs_clip_saturation": "obs clip saturation (peak)",
    "diag/obs_abs_max": "obs |max| (post-clip)",
}
_EXTRA_GROUPS = (
    "Episode_Reward/",
    "Episode_Termination/",
    "Episode_Metrics/",
    "Curriculum/",
    "Metrics/",
)


class OrganizedLogger(Logger):
    """Upstream Logger with a deterministic, sectioned console block."""

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict,
        intrinsic_rewards: torch.Tensor | None = None,
    ) -> None:
        # Attributes are created lazily: the class swap skips __init__.
        step_sum = float(rewards.sum().item())
        self._iter_reward_sum = getattr(self, "_iter_reward_sum", 0.0) + step_sum
        self._iter_reward_count = getattr(self, "_iter_reward_count", 0) + rewards.numel()
        super().process_env_step(rewards, dones, extras, intrinsic_rewards)

    def log(
        self,
        it: int,
        start_it: int,
        total_it: int,
        collect_time: float,
        learn_time: float,
        loss_dict: dict,
        learning_rate: float,
        action_std: torch.Tensor,
        rnd_weight: float | None,
        print_minimal: bool = False,
        width: int = 80,
        pad: int = 46,
    ) -> None:
        if self.writer is None:
            return
        # ------------------------- TB/W&B section: verbatim upstream 5.4 --
        collection_size = self.cfg["num_steps_per_env"] * self.num_envs * self.gpu_world_size
        iteration_time = collect_time + learn_time
        self.tot_timesteps += collection_size
        self.tot_time += iteration_time

        extras: dict[str, float] = {}
        if self.ep_extras:
            for key in {k for ep_info in self.ep_extras for k in ep_info}:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in self.ep_extras:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                if "/" in key:
                    self.writer.add_scalar(key, value, it)
                else:
                    self.writer.add_scalar("Episode/" + key, value, it)
                extras[key] = float(value)

        for key, value in loss_dict.items():
            self.writer.add_scalar(f"Loss/{key}", value, it)
        self.writer.add_scalar("Loss/learning_rate", learning_rate, it)
        # Per-dimension action std: std is a per-dim vector (rsl_rl
        # ``std_type="scalar"`` names the linear parameterization, not the
        # shape), so ``Policy/mean_std`` alone hides a per-axis blow-up. On
        # dhav1w the 4 wheel dims ran to 84 with the 12 leg dims at 0.68, and
        # mean_std read 21.5 -- looks like a uniform drift.
        std_vec = action_std.detach()
        if std_vec.dim() > 1:  # (B, N) broadcast -> per-dim
            std_vec = std_vec.reshape(-1, std_vec.shape[-1]).mean(dim=0)
        self.writer.add_scalar("Policy/mean_std", action_std.mean().item(), it)
        self.writer.add_scalar("Policy/std_min", std_vec.min().item(), it)
        self.writer.add_scalar("Policy/std_max", std_vec.max().item(), it)
        self.writer.add_scalar("Policy/std_p50", std_vec.median().item(), it)
        # std_max/std_min: 1.0 means uniform, >>1 means one group ran away.
        self.writer.add_scalar(
            "Policy/std_spread",
            (std_vec.max() / std_vec.min().clamp(min=1e-8)).item(),
            it,
        )
        for i, v in enumerate(std_vec.tolist()):
            self.writer.add_scalar(f"Policy/std/dim_{i:02d}", v, it)

        fps = int(collection_size / (collect_time + learn_time))
        self.writer.add_scalar("Perf/total_fps", fps, it)
        self.writer.add_scalar("Perf/collection_time", collect_time, it)
        self.writer.add_scalar("Perf/learning_time", learn_time, it)

        if len(self.rewbuffer) > 0:
            if self.cfg["algorithm"]["rnd_cfg"]:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(self.erewbuffer), it)
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(self.irewbuffer), it)
                self.writer.add_scalar("Rnd/weight", rnd_weight, it)
            self.writer.add_scalar("Train/mean_reward", statistics.mean(self.rewbuffer), it)
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(self.lenbuffer), it)
            if self.logger_type != "WandbLogWriter":
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(self.rewbuffer), int(self.tot_time))
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(self.lenbuffer), int(self.tot_time)
                )

        # Total cumulative reward (this iteration and since the run started).
        iter_total = float(getattr(self, "_iter_reward_sum", 0.0))
        iter_count = int(getattr(self, "_iter_reward_count", 0))
        self._cum_total_reward = getattr(self, "_cum_total_reward", 0.0) + iter_total
        mean_step_reward = iter_total / max(iter_count, 1)
        self._iter_reward_sum, self._iter_reward_count = 0.0, 0
        self.writer.add_scalar("Train/iteration_total_reward", iter_total, it)
        self.writer.add_scalar("Train/mean_step_reward", mean_step_reward, it)
        self.writer.add_scalar("Train/cumulative_total_reward", self._cum_total_reward, it)
        if len(self.rewbuffer) > 0:
            self.writer.add_scalar("Train/episode_return", statistics.mean(self.rewbuffer), it)

        # ------------------------------------ console: organized sections --
        def row(label: str, value: str) -> str:
            return f"{label + ':':>{pad}} {value}\n"

        def section(title: str) -> str:
            return f"{' ' + title + ' ':-^{width}}\n"

        s = f"{'#' * width}\n"
        s += f"\033[1m{f' Learning iteration {it}/{total_it} '.center(width)}\033[0m\n\n"
        run_name = self.cfg.get("run_name")
        if run_name:
            s += row("Run name", str(run_name))
        s += row("Total steps", f"{self.tot_timesteps:,}")
        s += row("Steps per second", f"{fps:,}")
        s += row("Collection / learning time", f"{collect_time:.3f}s / {learn_time:.3f}s")

        def loss_row(key: str) -> str:
            label = _NON_LOSS_LABELS.get(key)
            if label is None:
                label = f"mean {key.split('/', 1)[-1]} loss"
            return row(label, f"{loss_dict[key]:.4f}")

        core = [k for k in ("value", "surrogate", "entropy") if k in loss_dict]
        diag = sorted(k for k in loss_dict if k.startswith("diag/"))
        shown = set(core) | set(diag)
        rest = [k for k in loss_dict if k not in shown]

        s += section("PPO")
        for k in core + rest:
            s += loss_row(k)
        s += row("learning rate", f"{learning_rate:.2e}")
        s += row("mean action std", f"{action_std.mean().item():.2f}")
        # Range, not just the mean: a wide spread flags one actuator group
        # running away while the mean still looks survivable.
        _sv = action_std.detach()
        if _sv.dim() > 1:
            _sv = _sv.reshape(-1, _sv.shape[-1]).mean(dim=0)
        s += row(
            "action std min/med/max",
            f"{_sv.min().item():.2f} / {_sv.median().item():.2f} / {_sv.max().item():.2f}",
        )
        if len(self.rewbuffer) > 0:
            if self.cfg["algorithm"]["rnd_cfg"]:
                s += row("mean extrinsic reward", f"{statistics.mean(self.erewbuffer):.2f}")
                s += row("mean intrinsic reward", f"{statistics.mean(self.irewbuffer):.2f}")
            s += row("mean reward", f"{statistics.mean(self.rewbuffer):.2f}")
            s += row("mean episode length", f"{statistics.mean(self.lenbuffer):.2f}")
        s += section("Reward")
        if len(self.rewbuffer) > 0:
            s += row("episode return (cumulative/episode)", f"{statistics.mean(self.rewbuffer):.3f}")
        s += row("total reward this iteration", f"{iter_total:,.2f}")
        s += row("mean reward per env-step", f"{mean_step_reward:.4f}")
        s += row("TOTAL CUMULATIVE REWARD", f"{self._cum_total_reward:,.2f}")
        if diag:
            s += section("Diagnostics")
            for k in diag:
                s += loss_row(k)

        if extras and not print_minimal:
            remaining = dict(sorted(extras.items()))
            for prefix in _EXTRA_GROUPS:
                keys = [k for k in remaining if k.startswith(prefix)]
                if not keys:
                    continue
                s += section(prefix.rstrip("/").replace("_", " "))
                for k in keys:
                    s += row(k[len(prefix):], f"{remaining.pop(k):.4f}")
            if remaining:
                s += section("Other")
                for k, v in remaining.items():
                    s += row(k, f"{v:.4f}")

        done_it = it + 1 - start_it
        remaining_it = total_it - start_it - done_it
        eta = self.tot_time / done_it * remaining_it
        s += (
            f"{'-' * width}\n"
            + row("Iteration time", f"{iteration_time:.2f}s")
            + row("Time elapsed", str(datetime.timedelta(seconds=int(self.tot_time))))
            + row("ETA", str(datetime.timedelta(seconds=int(eta))))
        )
        print(s)

        # ------------------------------- side effects: verbatim upstream --
        if isinstance(self.writer, LogWriter):
            for video in pathlib.Path(self.log_dir).rglob("*.mp4"):
                self.writer.save_video(video, it)
        self.ep_extras.clear()
