# Model card: DHAV-Hy high-speed policy "S9H3-2600 + S-curve stop + command calibration + descent limiter + 4 m/s² speed-up limit + rear-left hip limit + speed gain + low-speed heading hold + low-speed wheel-rolling network, forward and reverse" (2026-12-06)

A blind PPO velocity-tracking policy for DHAV-Hy.
- **Network:** unchanged from the previous submissions; only the weights are fine-tuned:
  - a HIM-style proprioceptive history estimator over a 20-frame history (strided 1-D conv encoder);
  - an internal 4.3 Hz gait clock.
- **Leg PD:** Kp 40 / Kd 1.
- **Robot contract (unchanged):**
  - 60 inputs, 16 actions;
  - stateful TorchScript `final.pt` with `reset()`;
  - the gait clock is generated inside `final.pt`.
- **Call `reset()` at the start of each run.**

## Summary

Simulation, quadratic torque curve on the leg motors, droop braking, wheel max speed 35 rad/s unless noted. Speeds are 12 s runs, mean
over t = 7–12 s; body displacement and body velocity agree within 0.01 m/s.

| | WLSaC2000 (original) | S9A2-2200 (previous) | **this submission** |
|---|---|---|---|
| top speed (wheel 35) | 7.64 m/s | 7.81 m/s | **8.32 m/s** (8.11 without the speed gain) |
| top speed (wheel 33) | 7.51 m/s | 7.67 m/s | **8.20 m/s** (7.98 without it) |
| hips, max inward swing at top speed | — | — | rear-left 0.22–0.23, front-right 0.25–0.26, others ≤ 0.23 rad (rear-left was 0.30 before its limit) |
| speed tracking, commands 1–8.3 m/s | +0.05 to +0.66 too fast | within ±0.13 | **within ±0.03** |
| low-speed drift, 12 s straight runs at −1…3 m/s: worst heading change / sideways offset | — | — | **1.4° / 0.32 m** (6.6° / 1.01 m before the low-speed heading hold) |
| forward 0.25–2.5 m/s: legs or wheels | walks | walks | **rolls on the wheels**, thigh motion 0.01–0.05 rad/s (was 1–4 rad/s) |
| declared top command (`deploy.yaml`) | 9.5 m/s | 8.0 m/s | **8.3 m/s** |
| stop from top speed: time / distance | 2.30–2.32 s / 11.3–11.6 m | 2.12–2.18 s / 10.4–10.9 m | **2.12–2.14 s / 10.7–11.2 m** |
| nose-down max while braking | 4.0–4.2° | 4.7–4.8° | **3.3–4.6°** |
| first 10 m from standing | 2.36 s | — | **2.72 s** (2.38 s without the speed-up limit) |
| lowest knee point above the ground (launch to top speed) | — | — | **16.3 cm** (12.4 cm without the speed-up limit) |

## Full gate (droop motor, wheel max 35 rad/s)

| check | result |
|---|---|
| 133-case scorecard (organisers' flat and terrain passes, 8 cm stairs, sideways, yaw, push, payload, friction) | **ranked: 0 falls, 0 self-collisions** |
| tracking gate (sideways, spin) | pass |
| dash + push robustness | pass |
| review checklist, incl. stopping from 9 m/s | pass |
| perturbed robots: gains ×0.8, gains ×1.2, Kd ×0.5, motors ×0.85 | **0 falls / 0 self-collisions in all four** |
| wheel–hip clearance after sudden commands | pass, min front gap **+9.1 cm** (+5.4 cm without the speed-up limit) |
| first 10 m from standing / scorecard max speed (short window) | 2.72 s / 7.92 m/s (7.66 m/s without the speed gain) |
| braking from 9 m/s at 6 moments | 0 falls, nose-down 3.3–4.6° (mean 3.8°), 0/6 above 5° |
| slope test 15° / 25°, 24 runs | **0 falls, 0 self-contact** (with the descent limiter + rear-knee clamp; before: 2 falls) |
| 22 long slopes (15° and 25° uphill at vx 4.5–9.5, reverse, yaw ±1) | **0 falls, 0 self-collisions** (all 22 are uphill cases) |

**Slopes:** the first version of this network fell on 2 of the 24 slope runs, both descents at a 9.5 m/s command:
- the 15° descent fell after 108 m at 6.7 m/s;
- the 25° descent fell at 4.1 s.

The 25° descent at vx 5 also had 0.13 % self-contact: the policy folded the rear knee to −2.88 rad at the slope edge,
and the rear calf hit its hip at about 110 N.

Two safety-layer additions fixed all three, with no retraining (see below). Descents now run at the following speeds:

| descent | command | speed |
|---|---|---|
| 15° | 9.5 | 4.27 m/s |
| 15° | 5 | 4.10 m/s |
| 25° | 9.5 | 3.55 m/s |
| 25° | 5 | 3.28 m/s |

All uphill, reverse, turning and sideways slope runs are unchanged. On flat ground the outputs of `final.pt` are identical to
the version without the additions (difference 0.0), and the 133-case, perturbed-robot, braking and long-slope results
above were measured with the additions in place. The whole gate was re-run with the 4 m/s² speed-up limit in place
(log `speed9/out/gate_ACC4.log`): 133 cases 0/0, 4 perturbed robots 0/0, 24 slope runs 0 falls / 0 self-contact,
braking 0/6 above 5°, 22 long slopes 0/0. It was run again with the rear-left hip limit in place (this version, log
`speed9/out/gate_RLHIP_ENV.log`): the same results, 0 falls and 0 self-collisions everywhere, braking max 4.4°. And
again with the speed gain (this version, log `speed9/out/gate_GAIN_T108W115.log`): 133 cases 0/0, 4 perturbed robots
0/0, 24 slope runs 0 falls / 0 self-contact, braking max 4.6° (0/6 above 5°), 22 long slopes 0/0. And with the
low-speed heading hold (this version, log `speed9/out/gate_HOLDLOW2.log`): 133 cases 0/0, 4 perturbed robots 0/0,
24 slope runs 0 falls / 0 self-contact, braking max 4.5° (0/6 above 5°), 22 long slopes 0/0.

## Speed vs command (wheel max 35)

| command (m/s) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 7.5 | 8 | 8.1 | 8.2 | 8.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **this submission** | 1.00 | 2.00 | 3.03 | 4.01 | 4.97 | 6.00 | 7.02 | 7.53 | 8.00 | 8.10 | 8.19 | **8.32** |
| before the speed gain and the hip limit | 1.00 | 2.00 | 3.03 | 4.01 | 5.00 | 6.02 | 7.09 | 7.50 | 8.01 | 8.14 | — | — |
| same network, no calibration, no gain | 1.00 | 2.00 | 3.20 | 4.17 | 5.13 | 6.45 | 7.51 | 7.79 | 7.96 | (cmd 9.5) 8.15 | | |

With wheel max 33: cmd 8.3 → 8.20 m/s. 20 s runs at the top command, mean over t = 7–20 s: 8.312 (wheel 35) and 8.190
(wheel 33) m/s, against 8.118 / 7.994 without the speed gain and 8.154 / 8.024 before the rear-left hip limit. Side drift
over 20 s about 5 m, as before the gain.

**Posture:**
- **At top speed (cmd 8.3):** body height 0.493 m, mean pitch +0.7°, nose-down max 4.6–4.7°, roll max 5.3–5.9°,
  closest self-clearance 4.0–4.2 cm (front vs rear wheel on the same side).
- **Around cmd 6** (gait change-over): the nose dips more, mean +3.6°, max 6.2°.

## Gait

**The gait clock.** The policy has a fixed-frequency, time-based phase clock.
- **Signal:** (sin, cos) of 2π · 4.3 Hz · t, t = time since `reset()`. One cycle is 232.6 ms (11.6 policy steps).
- **Generated inside `final.pt`:** appended as the last 2 values of every frame; the robot sends only its 60 inputs.
- **Open-loop:** it does not react to contacts or speed.
- **History:** it was part of every training stage, from the teammate's from-scratch run (S8C) on.

**The reward that uses it.** In training, `gait_schedule` (+0.5) pays the wheels for touching down in a gallop pattern
timed by the clock:
- touchdown offsets FL 0, FR 0.15, RL 0.57, RR 0.65 of a cycle (a gallop found by an offline gait search under the
  real motor limits);
- each wheel loaded for 25 % of the cycle;
- active only at fast commands (from 3.3 m/s, full from 3.8 m/s) when the robot reaches at least 2.9 m/s.

**The gait the robot actually uses** (from the wheel contact forces of this `final.pt`: a wheel counts as loaded
above 30 N, a touchdown needs ≥ 30 ms in the air before it):

| command | gait | stride | touchdown timing (fraction of a stride after FL) | time with no wheel loaded |
|---|---|---|---|---|
| ≤ 2.5 m/s, forward and reverse | rolls on all four wheels (low-speed network) | — | — | — |
| 4 m/s | trot | 3.24 Hz (309 ms) | FL 0.00, RR 0.03, RL 0.49, FR 0.52 | 28 % |
| 6 m/s | flying trot | 4.00 Hz (250 ms) | FL 0.00, RR 0.14, FR 0.53, RL 0.61 | 47 % |
| 8.3 m/s (top) | flying trot | 3.70 Hz (270 ms) | FL 0.00, RR 0.10, FR 0.48, RL 0.62 | 56 % |

- **Why it is a trot:** the diagonal legs land together, FL with RR, then FR with RL half a stride later.
- **Flying trot:** at 6 m/s and above each diagonal pair is slightly split (the front foot 27–35 ms before its
  diagonal rear). The robot is in the air for about half of every stride, and each wheel is loaded only 11–17 % of the
  time.
- **Not the gallop the reward asks for:** the front legs land half a stride apart, not 0.15. The stride does not lock
  to the clock either (3.7 Hz at top speed against 4.3 Hz).
- **Consistent with earlier work:** as in the team's earlier gallop attempts (changelog entries 34, 38, 44 and 49), the
  network keeps a flying trot.

## Low-speed wheel rolling, forward and reverse (updated 2026-12-06, 15:24)

Below about 3 m/s the robot ROLLS on its four wheels with its legs held still, forwards AND backwards (to ±2.5 m/s).
At 4 m/s and above nothing changes: launches, cruising and the braking phase of stops run the main network alone.

- **Two networks in `final.pt`, both run every step on the same input:**
  - **Main network:** the submission's (model_2600), unchanged. It drives every command of 4 m/s and above, sideways
    commands (|vy| above 0.2–0.4 m/s, blended), and stops from those speeds.
  - **Low-speed network:** speed9 run S9L5b (B200 job 18147), checkpoint `model_5299`. It drives straight commands below
    3.2 m/s (network command), forward and reverse; blend between 3.2 and 3.8.
    - Lineage: S9R → S9L → S9L2 → S9L3 (it3600) → S9L5 (B200 job 18145, it4100) → S9L5b (job 18147, it5299).
    - Training on top of S9L3: a penalty on the leg joints leaving the stance (hips ×4), a penalty on the wheels leaving
      their stance positions (side-to-side and front-to-back, 1.5 cm free), a reverse wheel feed-forward, reverse
      commands to −2.5 m/s with a 25 % reverse lane.
- **Which network drives** (safety-layer rules, all new today):
  - `--blend-req`: the low-speed network drives only while BOTH the request and the command being served are below
    the band. A launch to a fast command runs the main network from the first step.
  - `--blend-hold 1.0`: once the main network drives, it keeps driving while the S-curve stop is braking, then hands
    back over 1 s. The robot lags its stop command by 0.5–1 s; without this, the low-speed network took a stop from
    8.3 m/s over at 6 m/s (nose-down 5.7°).
  - `--rev-ff 2.6 3.4 0.3`: the reverse wheel feed-forward the low-speed network was trained with: + min(c_x, 0)/r on
    every wheel target. The previous step's feed-forward is taken back out of the last-action input.
  - Calibration: the low-speed points (0.25→0.318 … 3.5→3.53) for the low-speed network; from 4 m/s up exactly the
    main network's points (4→3.825, 5→4.865, … 8.3→9.5).
- **Identical to the non-rolling version at 4 m/s and above** (same input sequence, largest output difference ≤ 5e-7,
  float rounding): standing starts to 4.0 / 4.5 / 5 / 6 / 8.3 m/s, and the stop from 8.3 m/s for its whole braking
  phase (1.58 s). Rolling, low-speed stops and slow commands are the low-speed network's.
- **Measured** (12 s runs, wheel max 35, mean over t = 4–12 s; displacement and body velocity agree within 0.01 m/s):

  | command (m/s) | −2.5 | −2 | −1 | −0.5 | 0.5 | 1 | 2 | 2.5 |
  |---|---|---|---|---|---|---|---|---|
  | speed (m/s) | −2.67 | −2.15 | −1.09 | −0.53 | 0.51 | 0.89 | 1.95 | 2.45 |
  | thigh / knee motion (rad/s RMS) | 0.04 / 0.06 | 0.04 / 0.06 | 0.02 / 0.04 | 0.02 / 0.03 | 0.02 / 0.04 | 0.03 / 0.05 | 0.02 / 0.07 | 0.03 / 0.07 |
  | sideways offset after 12 s (m) | +0.10 | +0.07 | +0.01 | +0.01 | +0.02 | +0.03 | +0.05 | +0.03 |

  Heading change ≤ 0.2° in every run. Reverse overshoots by 6–9 %; forward 1 m/s is 11 % slow (calibration not yet
  refitted for this network).
- **Leg gap while rolling** (wheel positions from the logged joints, `speed9/leg_gap.py`; stance: tracks 39.5 cm,
  wheelbase 53.7 cm):

  | command (m/s) | −2.5 | −1 | 1 | 2.5 |
  |---|---|---|---|---|
  | front track | −1.2 cm | +0.9 cm | −3.6 cm | −6.6 cm |
  | rear track | −8.4 cm | −3.2 cm | +5.4 cm | +5.3 cm |
  | wheelbase | −1.2 cm | −0.9 cm | −0.4 cm | +0.3 cm |

  Yesterday's rolling network: front track −9 to −12 cm, rear +10 cm, wheelbase +6 to +14 cm. The wheelbase is now
  held; the track widths are better but still off by 5–8 cm on one axle at the faster rolling speeds.
- **Stops:** from ±2.5 m/s rolling 0.8–0.9 s / 1.4–1.5 m, nose-down ≤ 1.5°; from top speed 2.08–2.12 s /
  10.6–11.2 m, nose-down 3.5–4.0°.
- **Top speed:** 8.313 m/s (wheel 35) / 8.193 m/s (wheel 33) on 20 s runs, unchanged; first 10 m from standing 2.72 s
  (yesterday's rolling version: 2.80 s).
- **Full gate** (log `speed9/out/gate_L5D.log`, 14:53–15:24):
  - 133 cases: 0 falls, 0 self-collisions;
  - tracking gate: pass;
  - 4 perturbed robots: 0/0 each;
  - review checklist: pass;
  - 24 slope runs: 0 falls;
  - braking: max 4.5° (mean 3.8°), 0/6 above 5°;
  - 22 long slopes: 0/0;
  - wheel–hip gap after sudden commands: min +9.1 cm.
- **`deploy.yaml`:** `twist_command.lin_vel_x` = [−2.5, 8.3] (reverse to −2.5 m/s; was −1.5). Everything else unchanged.
- **Not run on hardware.**

## What this submission contains

1. **Weights `model_2600`** (run `S9H3_height_trainscale`): 400 PPO iterations from the previous submission's weights
   (`model_2200`).
   - **Leg motors:** drive on the quadratic torque curve τ(ω) = min(38.71, 53.34 − 0.9759ω − 0.04997ω²) for hip/thigh
     (`deploy.yaml` `drive_curve: quadratic`; wheels `dc_line`); the knee
     gets ×2 torque at ½ speed.
   - **Braking:** droop. Full torque up to 25 % of no-load speed, then linear down to 50 % at no-load. The wheels brake with
     the same droop.
   - **Wheel:** each training robot's maximum wheel speed is drawn in 33–35 rad/s (the organisers' actual maximum).
   - **Rewards:** speed reward ×2, more top-speed commands, the mean-pitch hold, and a riding-height term at fast commands.
     The height term lowered the training fleet by ~2 cm; on flat ground the body rides ~0.49–0.50 m.
   - **Action std:** fixed at 0.25 hip / 0.30 thigh / 0.30 knee / 0.30 wheel (mean 0.29).
2. **Safety layer in `final.pt`:**
   - **Kept from the previous submission:**
     - the front-knee clamp;
     - heading hold;
     - the turn limiter on steep ground;
     - the sideways-command limit ±1.0 m/s;
     - the reverse cap, now −2.5 m/s (−1.0 m/s before the reverse rolling network).
   - **S-curve stop:**
     - deceleration rises smoothly to at most 6 m/s², then eases off (jerk ≤ 20 m/s³);
     - the curve starts from min(current command, 8.0 m/s).
   - **Descent speed limiter (new):** caps the forward command on descents. It reads the 0.5 s moving average of the
     nose-down pitch (projected gravity).
     - No cap below 6.5°; the cap falls from 9.5 at 6.5° to 5.0 m/s at 9°, then to 3.0 m/s at 18° and beyond.
     - The cap rises again at most 2 m/s per second, so stride pitch rocking can't release it.
     - It sits after the calibration and before the S-curve stop, so a cap is reached smoothly.
     - On flat ground that average stays at or below 4.4° at every command and in every stop.
   - **Rear-knee clamp on descents (new):** the rear calf target can't go below −2.50 rad.
     - It ramps in between 8° and 11° of instantaneous nose-down pitch.
     - Flat ground never exceeds 6.4°.
   - **Speed-up limit (new):** a rising forward (or reverse) command reaches the policy at most 4 m/s² instead of as a
     step; stops keep the S-curve.
     - It removes the launch crouch: lowest knee point 12.4 → 17.0 cm on a standing start to cmd 8.1. Measured from the
       robot's kinematics, which put loaded wheel centres at 7.99 cm against the 8.6 cm wheel radius.
     - About 16–17 cm remains the gait's own knee height at 2–4 m/s.
     - Cost: the first 10 m take 2.72 s instead of 2.38 s; top speed 8.14 m/s.
   - **Rear-left hip limit (new, 2026-12-05):** at top speed the rear-left hip swung inward up to 0.30 rad, against 0.16–0.24
     rad for the other three hips; its mean sat 0.08 rad inward. The layer now keeps the rear-left hip target within
     −0.23 rad (inward) to +0.19 rad (outward), the range the other three hips use at top speed.
     - It fades in between 3 and 4 m/s of served forward command and is fully off below 3 m/s, so sideways moves,
       turns and slow driving are untouched.
     - Measured at cmd 8.1 (20 s runs): rear-left max inward 0.23–0.24 rad (others 0.14–0.23), mean −0.06 rad.
     - Cost: −0.036 m/s (wheel 35) and −0.030 m/s (wheel 33) top speed. A retrain with the same limit on all four
       hips was tried and was slower (7.80 m/s), so it was not used.
     - Only the rear-left hip output changes; every other joint's output is identical.
   - **Low-speed heading hold (new, 2026-12-05):** the heading hold (it integrates the yaw-rate error on straight
     commands and steers it back) now works harder at low speed. Gain 3.0 below 2.6 m/s of served command, fading to
     the original 1.0 by 3.4 m/s and above; engaged from 0.3 m/s (was 1.0).
     - While a stop is braking (served speed above the request), it uses the original gain and engages only above
       1.0 m/s, as before. The first version without that exception dipped the nose to 14.5° at the end of stops.
     - Effect (12 s straight runs, −1 to 3 m/s): worst heading change 6.6° → 0.7°, worst sideways offset
       1.01 → 0.55 m.
     - Top speed unchanged: 8.313 / 8.192 m/s against 8.312 / 8.190 on the 20 s runs.
     - Stops unchanged: nose-down 3.7 / 3.5 / 4.0° against 3.7 / 3.3 / 4.1°.
   - **Speed gain (new, 2026-12-05):** at high speed the layer multiplies the network's raw thigh actions by 1.08 and
     its raw wheel actions by 1.15; hip and knee actions are unchanged.
     - It fades in with the served forward command: gain 1 below 5.5 m/s, full gain above 7.5 m/s. Below 5.5 m/s the
       outputs are identical to the version without it.
     - It acts right after the network, so every clamp above (front knee, rear-left hip, rear knee) still bounds the
       targets. Kp/Kd, motors and `deploy.yaml` actuator block are unchanged. On descents the descent limiter keeps
       the command low, so the gain stays off.
     - Effect: top speed 8.11 → 8.32 m/s (wheel 35), 7.98 → 8.20 m/s (wheel 33).
     - Tuning: the gains from another network's note (thigh 1.40 / calf 1.15 / wheel 1.05) made this network slower
       (7.70 m/s), with 18 m of side drift and hips at 0.47 rad. Small gains were swept instead: the wheel gain stops
       helping at 1.15, and knee gain pushed the front-right hip out.
     - Side effect: the front-right hip's max inward swing rises to 0.25–0.26 rad. Limiting it too doubled the side
       drift, so it is not limited.
   - **Command calibration**, refitted with the speed gain in place:
     - points (command → policy command): 1→1, 2→2, 3→2.833, 4→3.825, 5→4.865, 6→5.633, 7→6.312, 7.5→6.767,
       7.8→7.217, 8→7.769, 8.1→8.167, 8.2→8.625, 8.3→9.5;
     - flat above 8.3;
     - reverse commands are unchanged.
3. **`deploy.yaml`:** identical to the previous submission's, except the top command `twist_command.lin_vel_x` = 8.3 m/s.
   The actuator block declares the droop / quadratic motor.

## Files and reproduction

- `final.pt`: the TorchScript policy with the safety layer.
- `old/`: the previous submission, kept at the user's request (2026-12-06). It has no low-speed rolling network and walks
  below 3 m/s; it is otherwise the same (`old/final.pt` md5 45d5119a after the machine paths were removed from its debug info, outputs unchanged; its own `old/deploy.yaml` and `old/MODEL_CARD.md`).
  `final.pt` here is the active one.
- `final_weights.pt`: the raw training checkpoint `model_2600` (actor and critic, optimizer dropped), without the safety
  layer.
- `agent.yaml`: the config of run `S9H3_height_trainscale`, resumed from
  `2026-12-04_16-10-03_S9A2_droop_w3335_from_sub/model_2200.pt`.
- **Training:** `speed9/train_s9.sh` with `VARIANT=H`, `XTERRA_HEIGHT_RAMP="0.44 0.39 500"`, weight 1.0.
- **Export:**
  1. `scripts/export_final_fused.py model_2600.pt`;
  2. `jobs/clamp_export_yt.py <raw> <out> --lo -2.40 --gate 2 3 --pitch 6 10 --hold 1.0 0.5 --hold-min-vx 0.3 --hold-low 3.0 2.6 3.4 --hold-brake-min-vx 1.0 --scurve 6 20 --brake-start-cap 8.0 --yaw-tilt 12 22 0.25 --vy-clip 1.0 --vx-min -2.5 --vx-map "0.25:0.318,0.5:0.513,0.75:0.695,1:0.855,1.5:1.233,2:1.774,2.5:2.359,3:3.217,3.5:3.530,4:3.825,5:4.865,6:5.633,7:6.312,7.5:6.767,7.8:7.217,8:7.769,8.1:8.167,8.2:8.625,8.3:9.5" --descent 6.5 9 5.0 18 3.0 0.5 --descent-vtop 9.5 --descent-rate 2.0 --rear-clamp -2.50 8 11 --accel-up 4 --joint-limit RL_hip_joint -0.23 0.19 3 4 --speed-gain 1.08 1.00 1.15 1.0 5.5 7.5 --low-net <raw export of S9L5b model_5299> --blend 3.2 3.8 --blend-lat 0.2 0.4 --blend-req --blend-hold 1.0 --rev-ff 2.6 3.4 0.3` (built with `speed9/export_sub.sh`, candidate `speed9/out/blend/CAND_L5D`; md5 of `final.pt` 9fd385ef, after the machine paths were removed from its debug info; outputs unchanged);
  3. in `deploy.yaml`, set `lin_vel_x` to [−2.5, 8.3] and remove `actuator.brake_law`.

  The export checks itself against a step-by-step reference (max difference 2.6e-5; the check sweeps pitch 0–25° so the
  limiter and clamp are exercised). `final.pt` at command 8.3 runs the network at policy command 9.5 with full gain.
- **Gate:** `speed9/gate.sh`.
  - Logs: `speed9/out/gate_CAND_H3_2600.log` (before the descent fix), `speed9/out/gate_CAND_DL2.log`,
    `speed9/out/gate_ACC4.log`, `speed9/out/gate_RLHIP_ENV.log`, `speed9/out/gate_GAIN_T108W115.log` and `speed9/out/gate_HOLDLOW2.log` (this version).
  - Slope runs: `speed9/out/slope_CAND_DL2.log`.
- **Training with the gain in the loop:** `xterra_train_speed_gain.zip` (`train_s9.sh VARIANT=G`, B200 job included).
- **Previous submissions:**
  - yesterday's rolling version (forward only, leg gap not held): `speed9/out/backup_submission_roll36l_*`;
  - without the low-speed rolling network: `speed9/out/backup_submission_hold_norolling_*`;
  - this network without the low-speed heading hold: `speed9/out/backup_submission_gain_nohold_*`;
  - this network without the speed gain (top command 8.1): `speed9/out/backup_submission_it2600_nogain_*`;
  - this network without the rear-left hip limit: `speed9/out/backup_submission_it2600_norlhip_*`;
  - this network without the speed-up limit: `speed9/out/backup_submission_it2600_noaccel_*`;
  - this network without the descent limiter: `speed9/out/backup_submission_it2600_nodescent_*`;
  - S9A2-2200 with calibration: `speed9/out/backup_submission_it2200cal_*`;
  - WLSaC2000: `submission_WLSaC2000.zip`.
- **Not run:** nothing has been run on hardware.
