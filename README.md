# xterra_team_quadruped

> **Team 7532 final submission: [`final_submission/`](final_submission/README.md).** It holds `final.pt` (with its
> `deploy.yaml`), `runners/`, `train/`, `configs/`, `logs/`, `report/7532_technical_report.pdf`,
> `presentation/7532_novelty_presentation.pdf` and a `README.md` with the setup, training and evaluation commands to
> reproduce `final.pt`.

=======
# DHAV-Hy — High-Speed Locomotion

Starter code for **Inter IIT Tech Meet 15.0 — High speed locomotion policy for a
wheeled quadruped** (xTerra Robotics).

Your job: train a blind RL locomotion policy that drives DHAV-Hy as fast as it can, without falling, while staying controllable. This repo
gives you a working train → evaluate loop so you don't start from zero. The
interesting work — architecture, reward design, curriculum, training
methodology — is yours.

Read `xTerra Robotics.pdf` in this repo for the full problem statement.

---

## Leaderboard

_Updated 2026-11-10 · 22 teams · 19 evaluated._

**xTerra baseline** is the organisers' reference policy, shown for scale. It is not an entrant: it takes no rank and is not counted in the totals above.

### Ranked

No fall and no self-collision in any evaluation scenario.

| Team | Fell | Self-collision | Max vx (m/s) |
| --- | :-: | :-: | --: |
| 1960 | no | no | 6.21 |
| xTerra baseline | no | no | 5.54 |
| 4389 | no | no | 0.54 |
| 9786 | no | no | 0.52 |
| IIT_2477 | no | no | 0.51 |
| 3962 | no | no | 0.47 |

### Not ranked

Fell or self-collided in at least one evaluation scenario. The speed reached is still shown.

| Team | Fell | Self-collision | Max vx (m/s) |
| --- | :-: | :-: | --: |
| IIT_8511 | no | yes | 6.87 |
| 2152 | yes | yes | 6.03 |
| 7669 | yes | yes | 5.96 |
| 6522 | yes | yes | 5.88 |
| 7882 | yes | yes | 5.72 |
| 6621 | yes | no | 5.63 |
| 5624 | yes | yes | 5.61 |
| 7114 | yes | yes | 5.31 |
| 2259 | no | yes | 5.03 |
| 9309 | yes | yes | 3.26 |
| 6739 | yes | yes | 3.14 |
| 4860 | yes | yes | 3.12 |
| 5709 | yes | yes | 2.98 |
| 8914 | yes | no | 2.59 |

### Not evaluated

| Team |
| --- |
| 3089 |
| 7532 |
| 9984 |

---

## 1. Submission contract — read this first

**The architecture in your committed code must match the weights in your
`final.pt`, at every commit.**

We reconstruct your policy from the runner/model files in your repo and load
your checkpoint into it. If the code at that commit builds a different network
than the one your weights were trained in, the load fails or — worse — silently
succeeds with the wrong shape and your policy behaves like noise. Either way we
cannot score you.

### What you submit: the `submission/` folder

```
submission/
  final.pt           your policy as TorchScript
  final_weights.pt   the raw checkpoint, weights only
  deploy.yaml        the contract the evaluator reads your policy through
  agent.yaml         the runner config it trained under
  MODEL_CARD.md      what the policy is and what it cannot do
```

All from the same run. `final.pt` must be **TorchScript** — we do not import
code from your repository, so a bare checkpoint only loads while your
architecture matches ours.

`scripts/export_final.py` produces both files and copies the two yamls:

```bash
python scripts/export_final.py logs/.../<run>/model_<N>.pt
python scripts/export_final.py --check submission/final.pt
```

It only knows the stock MLP actor, so if you changed the architecture you will
need to adapt it. Its docstring has the three-line recipe and the input/output
contract.

Replace the example that ships here.

Practically:

- Commit the architecture change **in the same commit** as the checkpoint it
  produced. Never push a `final.pt` from an architecture you have since edited.
- If you add layers, change widths, change the observation layout, change the
  history length, or swap the activation — that is an architecture change.
- Anything needed to reproduce your result end-to-end belongs in the repo.

**Check `deploy.yaml` before every push.** Open it and confirm the **velocity
limits** are what you actually trained against, along with the joint order,
action scales, PD gains and per-joint clips. A stale or wrong velocity limit
means your policy is replayed against a different actuator envelope than it
learned in, and it will underperform for reasons that have nothing to do with
your policy. Cheap check, expensive class of mistake.

Sanity check before you push: in a clean checkout of that exact commit, run

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```

If that works, we can score it.

---

## 2. Setup

```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions we develop against — a known-good
set rather than a hard floor. Install **torch from the PyTorch index** for your
own CUDA version rather than from that file; ours is a CUDA 12.8 build.

Verify:

```bash
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
```

Everything runs on MuJoCo via [mjlab](https://github.com/mujocolab/mjlab) with
`rsl_rl` PPO. No Isaac Sim required. We are not limiting you to mjlab though, feel free to try isaaclab

---

## 3. Quick start

**Train:**

```bash
scripts/train_hs_dhav1w.sh                        # background, nohup
FOREGROUND=1 scripts/train_hs_dhav1w.sh           # watch it
NUM_ENVS=1024 MAX_ITER=5000 scripts/train_hs_dhav1w.sh
scripts/train_hs_dhav1w.sh --seed 7               # extra args pass through
```

Checkpoints and `params/deploy.yaml` land under
`logs/him_rsl_rl/<experiment>/<run>/`.

**Watch training with TensorBoard.** Every run logs there by default:

```bash
tensorboard --logdir logs/
```

Then open <http://localhost:6006>. Point `--logdir` at `logs/` rather than a
single run and you get every run overlaid on the same axes, which is how you
compare two ideas. The curves worth watching first are the episode reward, the
per-term reward breakdown (which term is actually paying, and which is just
noise), episode length (are episodes ending early because the robot is
falling?), the action-noise standard deviation, and your curriculum level. A
run that has gone flat on all of them is finished — see the training guidance
below.

**Warm-start from an earlier policy** to train in stages:

```bash
python scripts/mjlab/train.py --task <task> --warm_start logs/.../model_500.pt
```

That transfers the actor and critic weights only; the optimizer, iteration
counter and curriculum all start fresh, so the new stage runs its full
schedule against an already-competent policy. It is different from `--resume`,
which continues the *same* run and restores the optimizer and iteration count
as well. The donor must have the same observation and action widths — loading
is strict, so a mismatch fails immediately rather than half-loading.

**Evaluate:**

```bash
scripts/eval_hs_dhav1w.sh <path/to/model_N.pt>
VIEWER=1 scripts/eval_hs_dhav1w.sh <ckpt.pt>      # watch it live
TERRAIN=1 scripts/eval_hs_dhav1w.sh <ckpt.pt>     # + terrain pass
```

This sweeps the command box and writes `runs.csv`, `summary.csv` and figures
under `analysis/hs_dhav1w/`. It reads the run's own `deploy.yaml`, so it
replays your policy with exactly the gains, action scales, joint order and
clips it trained with.

**Look at the robot:**

```bash
python -m xterra_loco.mjlab.assets.dhav1w.dhav1w_constants
```

---

## 4. Layout

```
scripts/
  train_hs_dhav1w.sh            training entry point (ignoreable)
  eval_hs_dhav1w.sh             evaluation entry point
  mjlab/train.py                the trainer the wrapper calls
  eval_policy_dhav1w.py         command-sweep evaluator
  sim2sim_mujoco_dhav1w.py      single-rollout MuJoCo driver (viewer, video, analytics)
  _runtime.py                   shared policy loader + obs/action contract
  _*.py                         helpers: actuator model, scenes, contacts, analytics

xterra_loco/mjlab/
  assets/dhav1w/                MJCF, meshes, robot constants
  rl/                           the runner (architecture lives here)
  tasks/velocity/
    config/dhav1w/              env + PPO configs for the task
    mdp/                        rewards, curricula, observations, terminations,
                                domain randomization
  terrains/                     terrain generators
  deploy/                       writes deploy.yaml (the policy contract)
```

The files you will spend most of your time in are
`tasks/velocity/config/dhav1w/env_cfg.py` (env, curriculum, terrain),
`tasks/velocity/config/dhav1w/rewards_cfg.py` (reward weights) and
`tasks/velocity/mdp/rewards.py` (reward implementations).

---

## 5. Know the robot

Most wasted weeks come from fighting a limit that is in the hardware, not the
reward table.

**Rolling tops out at ~3.44 m/s — the robot does not.** Wheels cannot exceed
40 rad/s, so rolling gives `40 × 0.086 m = 3.44 m/s`. That bounds the *wheels*.
This is a wheeled quadruped: past that point the wheels contribute no
propulsion and the legs have to. Whether you go there, and how, is the
interesting part of the problem.

(45 rad/s is the no-load intercept, where torque is zero — not a reachable
speed. `45 × 0.086 = 3.87 m/s` is a trap.)

What matters more than the ceiling is the **surplus torque left at the speed
you command**, which falls to zero as the wheels approach 40 rad/s. Budget for
that: near the top there is little left for slopes or acceleration.

**Legs:** hip and thigh 40 N·m at 19.03 rad/s no-load, the knee 80 N·m at
9.52 rad/s (same motor, 2:1 reduction). Leg limits rarely bind. The wheel is
what constrains you.

### Actuator torque falls with speed

**A motor's available torque is not constant.** A policy that assumes full
torque at full speed fails exactly where it matters — at the top of the dash,
where margin is thinnest.

**The endpoints are real; the curve between them is an approximation.** Max
torque and max speed per joint are correct. What the simulator draws between
them is a linear droop — the standard first-order BLDC model, not a measured
characterisation, and we may refine it. You do not need a perfect curve. You
do need something BLDC-shaped. Modelling *no* curve is what hurts: a flat cap
lets the policy believe in acceleration it cannot have.

Curves live in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` —
`saturation_effort` (stall torque), `velocity_limit` (no-load speed),
`effort_limit` (flat cap on top). The simulator and `deploy.yaml` both read
from there, so a change reaches training and evaluation together. Note the
wheel's joint damping is derived from the two wheel speeds and must stay
consistent with `xmls/dhav1w.xml`.

### At zero command, stand in the robot's actual stance

When the velocity command is zero, your policy should settle into the stance
the hardware is calibrated to — `INIT_STATE`, recorded in `deploy.yaml` as
`default_joint_pos`:

```
hip 0.0 · thigh 0.65 front / 0.87 rear · calf −1.44 front / −1.37528 rear
→ base at 0.44049 m, all four wheels level
```

Nothing stops a policy drifting off it: a reward table that pays for progress
and says nothing about posture will happily settle into a crouch. That costs
you on the day — **we hand you the robot zero-calibrated in its standing pose,
and the dash starts from standing.** A policy whose "at rest" is lower and
splayed lurches into its own stance before the run begins, with 10 kg on top.

Check it: command zero, let it settle, compare against `default_joint_pos`. If
they disagree, add a posture penalty gated on near-zero command.

### Operating envelope

- payload ≥10 kg on top; COM shifts ±7 cm in x/y, +14 cm in z
- lateral push 250 N for 0.1 s
- surface friction unknown — part of the sim-to-real gap
- obstacles to ~10 cm, uneven terrain
- 70° pitch/roll = fall = run over

### These numbers may change, and some you should ask about

We are still developing DHAV-Hy; masses, inertias and actuator parameters may
be updated, and we will tell you when they are. Do not build anything that
depends on the third decimal place. If a model update breaks your policy
outright, it was overfitted to the characterisation — which is what fails on
hardware too.

PD gains, action scales, torque and velocity limits, joint limits, masses and
inertias are **characterisations, not hyperparameters**. Tuning them to make a
simulated policy faster just makes your simulation a worse model. Leave them
alone by default, and **ask us** before changing anything hardware-coupled.

## 6. Training guidance

**Any time you are not training a policy is wasted GPU time.** Queue the next
experiment before you analyse the last one.

**Warm-starting helps a lot.** Train something that works at modest difficulty,
warm-start from it, raise one thing, repeat. Two catches: observation and
action widths must be unchanged between stages, and anything scheduled on
iteration count restarts from zero.

**Stop once the reward and curriculum have converged.** Training on in hope of
improvement wastes resources. **~2 hours is usually enough to see whether an
idea works.**

**Tune PPO when you make big changes** — a new architecture, for instance.
Sweeping it against a fixed setup is rarely where the wins are.

**Keep decimation at 2 or 4.** We use 2.

**Too much domain randomisation hurts.** Randomise too hard and the policy
hedges across every world you showed it, which means slow.

**Curriculum design will be vital**, in our experience. What ships is
deliberately simple; we expect you to replace it.

## 7. Evaluation guidance

**Know the physics behind any number you quote.** Measured top speed is a
function of the ground it was measured on — wheel friction above all, then
payload, terrain and spawn height. When comparing two policies, confirm you
are comparing them on the same world; most surprising regressions are a
changed eval setting.

**Evaluate the whole command range, not your best point.** Good mean tracking
hides a failing high-command tail. A policy that tracks 1 m/s beautifully and
freezes above 2.5 m/s looks fine on average and scores badly in the dash.

**Low action-noise σ means smooth motion.** A converged policy drives σ down;
one still thrashing, or chasing a reward it cannot satisfy, keeps it high —
and high σ shows up as jitter on hardware.

**Remember what is scored.** Speed is the main criterion, but cost of
transport, yaw control at speed, push recovery and not falling all count, and
the real run is 60%. A great top speed with one fall scores zero on that run.

## 8. Things that will cost you time if you don't know them

- **The policy is blind.** No terrain information reaches the actor. If you add
  a privileged observation, it can only go to the critic — anything the actor
  sees must exist on the real robot from joint encoders and the IMU.
- **The critic may see more than the actor.** That asymmetry is free and useful.
- **The robot starts the dash from a standing pose.** Acceleration off the line
  is part of your time.
- **Only two attempts on hardware**, best counted. No re-run if the policy falls
  through its own fault.
- **`deploy.yaml` is the contract.** The trainer writes it next to every
  checkpoint — joint order, action scales, PD gains, per-joint clips, observation
  layout. The evaluator reads it. If you change the action or observation
  structure, make sure that file still describes it, or your eval silently grades
  something other than what you trained.
- **Change the history length if you want; do not change the ordering.** The
  number of frames the actor sees is yours to tune — more history gives the
  policy more to infer contact and slip from, at the cost of input width. The
  *layout* is not: the observation is term-major, each term holding its own
  frames contiguously, oldest first. If you rebuild that vector anywhere
  yourself, match it exactly. A wrong ordering raises no error at all — it just
  produces a policy that behaves like noise.
- **Check your GPU is not throttling.** If iterations are slower than you expect,
  look at clocks and memory before optimizing code.
- **Keep checkpoints you care about.** Copy a good `model_N.pt` somewhere safe,
  along with its `params/` directory — the architecture and activation cannot
  always be recovered from the weights alone.

---

## 9. Where to look in the code

| I want to... | File |
|---|---|
| change rewards / weights | `tasks/velocity/config/dhav1w/rewards_cfg.py` |
| write a new reward term | `tasks/velocity/mdp/rewards.py` |
| change the command range or curriculum | `config/dhav1w/env_cfg.py` → `speed_levels` |
| change terrain | `config/dhav1w/env_cfg.py` → `_terrain_generator`, `mjlab/terrains/` |
| change domain randomization | `tasks/velocity/mdp/domain_randomization.py` |
| change PPO hyperparameters | `tasks/velocity/config/dhav1w/rl_cfg.py` |
| change the network architecture | `xterra_loco/mjlab/rl/` and `rl_cfg.py` |
| change robot masses / actuators | `assets/dhav1w/dhav1w_constants.py`, `assets/dhav1w/xmls/dhav1w.xml` |
| understand the obs/action contract | `scripts/_runtime.py` (module docstring) |

## 10. Read the papers — recent ones

Blind high-speed locomotion is a fast-moving area, and the published work on
velocity curricula, history encoders, state estimation from proprioception and
terrain-robust reward design applies almost directly to this problem.

**Restrict yourself to work from 2023 onward, and prefer the newest.** The
field moved substantially after 2023, and a 2020-era paper will send you down
an approach that has since been superseded — you will spend a week
reimplementing something that a later paper shows is unnecessary. If you find
two papers solving the same problem, read the more recent one first and work
backwards through its references only if you need the background.

When you read, look for what the authors did about the things you are stuck
on: how they scheduled command difficulty, what went into the actor versus the
critic, how they kept a blind policy stable at speed, and what they randomized
and by how much. Those details are usually in the appendix, not the abstract.

Good luck.
