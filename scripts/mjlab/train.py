#!/usr/bin/env python3
"""Train an xTerra locomotion policy (mjlab backend).

Two CLI modes:

**IsaacLab-parity mode** — activated by ``--task``; underscore flag names, so
the same command shape drives either backend::

    python scripts/mjlab/train.py \
        --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 \
        --sim_dt 0.01 --decimation 2 --device cuda:3 --headless \
        --max_iterations 50000 --num_steps_per_env 24 --num_mini_batches 4 \
        --base_contact_termination true

**tyro mode** — positional task id, full mjlab config surface (underscore
style)::

    python scripts/mjlab/train.py xTerra-Mjlab-Velocity-Flat-Dhav1 \
        --agent.max_iterations 5000 --env.scene.num_envs 4096

Parity notes: mjlab training is always headless (``--headless`` is a no-op).
The estimator flags the HIM era carried (``--use_film``, ``--encoder_type``,
``--enc_hidden_dims``, ``--bootstrap_estimator``, ``--freeze_estimator``) are
gone with the HIM stack; training is stock PPO on a plain MLP actor-critic.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2])) #so that the env resolves to the current pwd
                
import argparse
import dataclasses
import json
import os
import re
import sys

# Log-root directory under ``logs/``. A legacy name (the HIM stack it was
# chosen for is gone; training is stock PPO) kept so banked run dirs, the
# launcher scripts and the README paths all keep resolving. See _launch.
_LOG_BACKEND_DIR = "him_rsl_rl"


def _str2bool(value: str) -> bool:
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def _build_parity_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an xTerra mjlab locomotion policy (IsaacLab-parity CLI)."
    )
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Number of parallel envs (default 4096, matching the "
                             "IsaacLab scene default; the raw mjlab cfg default is 1).")
    parser.add_argument("--task", type=str, required=True,
                        help="mjlab task ID (e.g. "
                             "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1).")
    parser.add_argument("--agent", type=str, default="him_rsl_rl_cfg",
                        choices={"him_rsl_rl_cfg", "rsl_rl_cfg"},
                        help="Accepted for CLI parity; ignored — the mjlab registry "
                             "binds the agent cfg to the task id.")
    parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
    parser.add_argument("--max_iterations", type=int, default=None,
                        help="Override agent max_iterations.")
    parser.add_argument("--sim_dt", type=float, default=None,
                        help="Override physics step-size (s). Benchmarking knob; "
                             "keep --sim_dt * --decimation = control period (0.02s).")
    parser.add_argument("--decimation", type=int, default=None,
                        help="Override control decimation (physics substeps per "
                             "control step). Benchmarking knob; see --sim_dt.")
    parser.add_argument("--num_learning_epochs", type=int, default=None,
                        help="Override PPO num_learning_epochs (benchmarking knob).")
    parser.add_argument("--num_mini_batches", type=int, default=None,
                        help="Override PPO num_mini_batches (benchmarking knob).")
    parser.add_argument("--num_steps_per_env", type=int, default=None,
                        help="Override rollout length per env.")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Override PPO learning_rate (benchmarking/sweep knob).")
    parser.add_argument("--clip_param", type=float, default=None,
                        help="Override PPO clip_param (benchmarking/sweep knob).")
    parser.add_argument("--entropy_coef", type=float, default=None,
                        help="Override PPO entropy_coef (benchmarking/sweep knob).")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Override PPO discount factor gamma (benchmarking/sweep knob).")
    parser.add_argument("--lam", type=float, default=None,
                        help="Override PPO GAE lambda (benchmarking/sweep knob).")
    parser.add_argument("--desired_kl", type=float, default=None,
                        help="Override PPO desired_kl (benchmarking/sweep knob).")
    parser.add_argument("--max_grad_norm", type=float, default=None,
                        help="Override PPO max_grad_norm (benchmarking/sweep knob).")
    parser.add_argument("--value_loss_coef", type=float, default=None,
                        help="Override PPO value_loss_coef (benchmarking/sweep knob).")
    parser.add_argument("--max_delay", type=int, default=None,
                        help="Override the delayed-PD actuator max action delay (in "
                             "physics steps) for every delayed actuator group. "
                             "min lag is forced to 0. Omit to use the asset default.")
    parser.add_argument("--base_contact_termination", type=_str2bool, default=None,
                        metavar="true|false",
                        help="Override base/trunk-contact termination. true = a trunk "
                             "contact ends the episode and fires termination_penalty; "
                             "false = disable it. Omit to use the task default "
                             "(minimal envs: enabled).")
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="Override agent experiment_name (log folder).")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Suffix for the run directory name.")
    parser.add_argument("--warm_start", type=str, default=None,
                        metavar="checkpoint.pt",
                        help="Start from another run's actor+critic weights, with "
                             "a fresh optimizer, iteration counter and curriculum. "
                             "Use this to train in stages: converge something easy, "
                             "then raise one difficulty at a time. Differs from "
                             "--resume, which continues the SAME run and restores "
                             "the optimizer and iteration count too. Requires "
                             "identical obs and action widths.")
    parser.add_argument("--resume", type=_str2bool, default=None,
                        metavar="true|false", help="Resume from a checkpoint.")
    parser.add_argument("--load_run", type=str, default=None,
                        help="Run directory to resume from (with --resume true).")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint file to resume from (with --resume true).")
    parser.add_argument("--logger", type=str, default=None,
                        choices=["wandb", "tensorboard"],
                        help="Override the agent logger backend.")
    parser.add_argument("--log_project_name", type=str, default=None,
                        help="Override the wandb project name.")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Compute device: cuda:N, cuda, or cpu.")
    parser.add_argument("--headless", action="store_true", default=False,
                        help="Accepted for CLI parity; mjlab training is always headless.")
    parser.add_argument("--distributed", action="store_true", default=False,
                        help="Multi-GPU training (torchrunx).")
    parser.add_argument("--distributed_gpu_ids", "--distributed-gpu-ids", type=str,
                        default=None,
                        help="Comma-separated physical GPU IDs for --distributed "
                             "(e.g. 2,3). Omit to use all visible GPUs.")
    return parser


def _parse_device(args: argparse.Namespace):
    """Map IsaacLab --device / --distributed flags to mjlab gpu_ids."""
    if args.distributed:
        if args.distributed_gpu_ids:
            return [int(x) for x in args.distributed_gpu_ids.split(",") if x.strip()]
        return "all"
    dev = (args.device or "cuda:0").strip().lower()
    if dev == "cpu":
        return None
    if dev == "cuda":
        return [0]
    if dev.startswith("cuda:"):
        return [int(dev.split(":", 1)[1])]
    raise SystemExit(f"[ERROR] unrecognized --device {args.device!r} (cuda:N | cuda | cpu)")


def _reject_removed_flags(args: argparse.Namespace) -> None:
    """Fail loudly on flags whose implementation went with the HIM stack.

    They used to travel to the runner through ``XTERRA_HIM_OVERRIDES`` /
    ``XTERRA_WARM_START``; nothing reads those env vars now, so accepting the
    flags would silently change nothing — the worst possible outcome for a
    knob someone passes on purpose.
    """
    # --warm_start is implemented (see xterra_loco/mjlab/rl/runner.py); it
    # reaches the runner through XTERRA_WARM_START because mjlab constructs
    # runners as runner_cls(env, train_cfg, log_dir, device) with no route for
    # extra arguments. Handled in _parity_main, not here.
    return


def _apply_max_delay(env_cfg, max_delay: int | None) -> None:
    """Force every delayed actuator group's lag range to [0, --max_delay]."""
    if max_delay is None:
        return
    n_set = 0
    for entity in (env_cfg.scene.entities or {}).values():
        articulation = getattr(entity, "articulation", None)
        actuators = getattr(articulation, "actuators", None)
        if not actuators:
            continue
        new_actuators = []
        for act in actuators:
            if hasattr(act, "delay_min_lag") and hasattr(act, "delay_max_lag"):
                try:
                    act.delay_min_lag = 0
                    act.delay_max_lag = max_delay
                except dataclasses.FrozenInstanceError:
                    act = dataclasses.replace(
                        act, delay_min_lag=0, delay_max_lag=max_delay
                    )
                n_set += 1
            new_actuators.append(act)
        try:
            articulation.actuators = tuple(new_actuators)
        except dataclasses.FrozenInstanceError:
            pass  # actuators were mutated in place above
    print(f"[INFO][benchmark] actuator delay override: min_lag=0, "
          f"max_lag={max_delay} steps ({n_set} delayed actuator group(s))")


def _assert_runtime_invariants(env_cfg, agent_cfg) -> None:
    """Fail fast on configurations our custom runners cannot honor.

    * ``auto_reset`` must stay True: the rsl-rl learn loop assumes
      ``env.step`` returns post-reset observations for done envs and has no
      manual-reset path.
    * ``clip_actions`` deviates from the parity contract (deploy applies
      per-joint clips from the descriptor, not a global box) — warn loudly.

    Also logs the resolved dependency line so run logs pin the physics
    substrate a checkpoint was trained on.
    """
    if getattr(env_cfg, "auto_reset", True) is not True:
        raise SystemExit(
            "[ERROR] auto_reset=False is unsupported: the rsl-rl runner "
            "assumes in-step resets (no manual reset path)."
        )
    clip = getattr(agent_cfg, "clip_actions", None)
    if clip is not None:
        print(f"[WARN] clip_actions={clip}: deploy applies per-joint clips "
              "from deploy.yaml, NOT this global box — sim and robot will "
              "differ unless the controller mirrors it.")
    import importlib.metadata as _md

    vers = {}
    for p in ("mjlab", "mujoco-warp", "warp-lang", "rsl-rl-lib"):
        try:
            vers[p] = _md.version(p)
        except _md.PackageNotFoundError:
            vers[p] = "unknown"  # source/PYTHONPATH installs have no dist
    print("[INFO] substrate: " + ", ".join(f"{k}={v}" for k, v in vers.items()))


def _sync_contact_sensor_history(env_cfg) -> None:
    """Contact-sensor history must cover the decimation window.

    Sensor ``history_length`` counts PHYSICS SUBSTEPS; with decimation > 1 a
    brief contact can appear and vanish inside the substep loop, so a shorter
    history silently misses transients for soft_landing / feet_slide / contact
    terminations. Task cfgs size theirs from the default decimation, so a CLI
    ``--sim_dt``/``--decimation`` override needs them re-raised. Only sensors
    with history ALREADY ENABLED are raised (one configured without history,
    e.g. ``front_limb_touch``, is an instantaneous current-contact gate), and
    longer-than-window histories are never shrunk.
    """
    from mjlab.sensor import ContactSensorCfg

    dec = int(env_cfg.decimation)
    for sensor in env_cfg.scene.sensors or ():
        if isinstance(sensor, ContactSensorCfg):
            hist = getattr(sensor, "history_length", None) or 0
            if 0 < hist < dec:
                print(f"[INFO] sensor {sensor.name!r}: history_length "
                      f"{hist} -> {dec} (decimation window)")
                sensor.history_length = dec


def _apply_base_contact_termination(env_cfg, val: bool | None) -> None:
    """Enable/disable the base (trunk) contact termination.

    ``true`` ensures the ``base_contact`` term is active (adding it from the
    trunk contact sensor if the task disabled it); ``false`` removes it. No-op
    when the flag is omitted or the task has no trunk sensor to build it from.
    """
    if val is None:
        return
    terms = env_cfg.terminations
    if val:
        if "base_contact" not in terms:
            has_trunk = any(
                s.name == "trunk_ground_touch" for s in env_cfg.scene.sensors or ()
            )
            if not has_trunk:
                print("[INFO] --base_contact_termination ignored: task has no "
                      "base_contact termination or trunk_ground_touch sensor")
                return
            from mjlab.managers import TerminationTermCfg
            from mjlab.tasks.velocity import mdp

            terms["base_contact"] = TerminationTermCfg(
                func=mdp.illegal_contact,
                params={"sensor_name": "trunk_ground_touch", "force_threshold": 1.0},
            )
    else:
        terms.pop("base_contact", None)
    print(f"[INFO] base_contact termination = {'ENABLED' if val else 'DISABLED'} "
          "(--base_contact_termination)")


def _launch(task_id: str, cfg) -> None:
    """mjlab's ``launch_training`` with the xTerra log-root convention.

    mjlab hardcodes ``logs/rsl_rl`` as the log root; xTerra runs go under
    ``logs/him_rsl_rl`` instead::

        logs/him_rsl_rl/mjlab/<robot>/<env>/<run>/

    The ``him_`` prefix is now only a legacy directory name — the HIM stack is
    gone and training is stock PPO. It is kept so banked runs, the launcher
    scripts (``scripts/train_hs_dhav1w.sh``) and the README paths all keep
    resolving; renaming it would orphan every existing run dir.

    Body otherwise verbatim from ``mjlab.scripts.train.launch_training``;
    ``run_train`` derives its resume search root from ``log_dir.parent``, so
    ``--resume``/``--load_run`` follow the new root automatically.
    """
    # Checked here, after all mutations and for both CLI paths (parity argparse
    # and tyro) — the single choke point before workers.
    _assert_runtime_invariants(cfg.env, cfg.agent)

    import logging
    from datetime import datetime
    from pathlib import Path

    from mjlab.scripts.train import run_train
    from mjlab.tasks.registry import load_runner_cls
    from mjlab.utils.gpu import select_gpus

    load_runner_cls(task_id)  # fail fast on an unregistered task
    # Log layout: <backend>/<robot>/<env>/<run>. experiment_name is robot-only,
    # so the env is split out of the task_id
    # (xTerra-Mjlab-Velocity-<ENV>-...-<ROBOT>[-Minimal]). ``--resume``/
    # ``--load_run`` search log_dir.parent (run_train), so this also scopes
    # resume to the same robot+env.
    #
    # Exception — a ``PhaseN`` variant names its own bucket:
    # ``...-HighSpeed-Dhav1w-Phase1`` logs to ``dhav1w/phase1``, not
    # ``dhav1w/flat``, because a phase's identity is the curriculum stage, not
    # the terrain it sits on. Every other variant (``Minimal``, …) keeps the
    # terrain bucket.
    backend = _LOG_BACKEND_DIR
    exp_parts = str(cfg.agent.experiment_name).split("/")
    backend_seg = exp_parts[0] if len(exp_parts) > 1 else "mjlab"
    robot_seg = exp_parts[-1].split("_")[0]
    toks = task_id.split("-")
    env_seg = None
    if len(toks) > 3 and toks[2].lower() == "velocity":
        variant = toks[-1].lower()
        env_seg = variant if re.fullmatch(r"phase\d+", variant) else toks[3].lower()
    # Agent-launched runs get their own bucket (XTERRA_LOG_BUCKET, e.g.
    # "agent/phase3") so autonomous runs never mix with hand-launched ones.
    bucket = os.environ.get("XTERRA_LOG_BUCKET", "").strip().strip("/")
    if bucket:
        env_seg = bucket
    if env_seg:
        log_root_path = Path("logs") / backend / backend_seg / robot_seg / env_seg
    else:
        # Unrecognized task_id shape — fall back to the old flat layout.
        log_root_path = Path("logs") / backend / cfg.agent.experiment_name
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if cfg.agent.run_name:
        log_dir_name += f"_{cfg.agent.run_name}"
    log_dir = log_root_path / log_dir_name

    selected_gpus, num_gpus = select_gpus(cfg.gpu_ids)
    if selected_gpus is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
    os.environ["MUJOCO_GL"] = "egl"

    if num_gpus <= 1:
        run_train(task_id, cfg, log_dir)
    else:
        import torchrunx

        logging.basicConfig(level=logging.INFO)
        if "TORCHRUNX_LOG_DIR" not in os.environ:
            if cfg.torchrunx_log_dir is not None:
                os.environ["TORCHRUNX_LOG_DIR"] = cfg.torchrunx_log_dir
            else:
                os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")
        print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
        torchrunx.Launcher(
            hostnames=["localhost"],
            workers_per_host=num_gpus,
            backend=None,  # Let rsl_rl handle process group initialization.
            copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
        ).run(run_train, task_id, cfg, log_dir)


def _parity_main(argv: list[str]) -> None:
    args = _build_parity_parser().parse_args(argv)

    import mjlab.tasks  # noqa: F401 — register built-in MJLab tasks
    import xterra_loco.mjlab.tasks  # noqa: F401 — register xTerra tasks

    from mjlab.scripts.train import TrainConfig
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

    if args.task not in list_tasks():
        matches = [t for t in list_tasks() if args.task.lower() in t.lower()]
        hint = f" Did you mean: {matches}?" if matches else ""
        raise SystemExit(f"[ERROR] unknown task {args.task!r}.{hint}")

    env_cfg = load_env_cfg(args.task)
    agent_cfg = load_rl_cfg(args.task)

    # ---- env overrides ----
    env_cfg.scene.num_envs = args.num_envs if args.num_envs is not None else 4096
    if args.seed is not None:
        agent_cfg.seed = args.seed
    if args.sim_dt is not None or args.decimation is not None:
        new_dt = args.sim_dt if args.sim_dt is not None else env_cfg.sim.mujoco.timestep
        new_dec = args.decimation if args.decimation is not None else env_cfg.decimation
        env_cfg.sim.mujoco.timestep = new_dt
        env_cfg.decimation = new_dec
        period = new_dt * new_dec
        print(f"[INFO][benchmark] sim.dt={new_dt}, decimation={new_dec}, "
              f"control period={period:.4f}s")
        if abs(period - 0.02) > 1e-9:
            print(f"[WARN] control period {period:.4f}s != 0.02s — the policy rate "
                  "differs from the deployment assumption.")
    _apply_max_delay(env_cfg, args.max_delay)
    _apply_base_contact_termination(env_cfg, args.base_contact_termination)
    _sync_contact_sensor_history(env_cfg)

    # ---- agent overrides ----
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.num_steps_per_env is not None:
        agent_cfg.num_steps_per_env = args.num_steps_per_env
    if args.num_learning_epochs is not None:
        agent_cfg.algorithm.num_learning_epochs = args.num_learning_epochs
    if args.num_mini_batches is not None:
        agent_cfg.algorithm.num_mini_batches = args.num_mini_batches
    if args.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args.learning_rate
    if args.clip_param is not None:
        agent_cfg.algorithm.clip_param = args.clip_param
    if args.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = args.entropy_coef
    if args.gamma is not None:
        agent_cfg.algorithm.gamma = args.gamma
    if args.lam is not None:
        agent_cfg.algorithm.lam = args.lam
    if args.desired_kl is not None:
        agent_cfg.algorithm.desired_kl = args.desired_kl
    if args.max_grad_norm is not None:
        agent_cfg.algorithm.max_grad_norm = args.max_grad_norm
    if args.value_loss_coef is not None:
        agent_cfg.algorithm.value_loss_coef = args.value_loss_coef
    if args.experiment_name is not None:
        agent_cfg.experiment_name = args.experiment_name
    if args.run_name is not None:
        agent_cfg.run_name = args.run_name
    if args.resume is not None:
        agent_cfg.resume = args.resume
    if args.load_run is not None:
        agent_cfg.load_run = args.load_run
    if args.checkpoint is not None:
        agent_cfg.load_checkpoint = args.checkpoint
    if args.logger is not None:
        agent_cfg.logger = args.logger
    if args.log_project_name is not None:
        agent_cfg.wandb_project = args.log_project_name

    # ---- flags whose implementation went with the HIM stack ----
    _reject_removed_flags(args)

    # Warm start: hand the donor checkpoint to the runner. Resolved to an
    # absolute path because run_train may chdir, and checked here so a typo
    # fails before the sim spins up rather than after.
    if args.warm_start:
        import os
        ws = os.path.abspath(os.path.expanduser(args.warm_start))
        if not os.path.isfile(ws):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {ws}")
        if args.resume:
            raise SystemExit(
                "[ERROR] --warm_start and --resume are mutually exclusive: "
                "one starts a NEW run from donated weights, the other "
                "continues an existing run."
            )
        os.environ["XTERRA_WARM_START"] = ws
        print(f"[INFO] warm start requested: {ws}")

    cfg = TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=_parse_device(args))
    _launch(args.task, cfg)


def _tyro_main() -> None:
    """mjlab's stock tyro CLI, with underscore-style option names."""
    import tyro

    import mjlab
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401

    from mjlab.scripts.train import TrainConfig
    from mjlab.tasks.registry import list_tasks

    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
        use_underscores=True,
    )
    args = tyro.cli(
        TrainConfig,
        args=remaining_args,
        default=TrainConfig.from_task(chosen_task),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
        use_underscores=True,
    )
    _launch(chosen_task, args)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if any(a == "--task" or a.startswith("--task=") for a in argv):
        _parity_main(argv)
    else:
        _tyro_main()
