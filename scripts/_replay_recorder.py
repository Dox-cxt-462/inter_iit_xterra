"""CSV replay-stream recorder shared by the sim2sim drivers.

One row per POLICY step (not physics substep). Columns, in order::

    step, reset,
    quat_w, quat_x, quat_y, quat_z,        # base orientation (wxyz)
    gyro_x, gyro_y, gyro_z,                # body-frame ang vel [rad/s]
    q_0..q_{N-1}, dq_0..dq_{N-1},          # joints, POLICY order
    cmd_vx, cmd_vy, cmd_vyaw,
    pose_h, pose_pitch, pose_roll,         # zeros for policies without pose cmd
    obs_0..obs_{O-1},                      # assembled one-step obs
    hist_0..hist_{H*O-1},                  # full policy input (newest first)
    act_0..act_{N-1},                      # policy output AFTER raw clip
    tgt_0..tgt_{N-1}                       # final per-joint q / dq targets

``reset`` is 1 on the first row after a (re)initialisation. A downstream replay
harness feeds the sensor/command columns through its own inference pipeline and
compares each stage against the recorded obs / hist / act / tgt columns.
"""

from __future__ import annotations

import os

import numpy as np


class ReplayRecorder:
    def __init__(self, path: str, num_joints: int, num_one_step: int, num_hist: int):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "w")
        cols = (
            ["step", "reset"]
            + ["quat_w", "quat_x", "quat_y", "quat_z"]
            + ["gyro_x", "gyro_y", "gyro_z"]
            + [f"q_{i}" for i in range(num_joints)]
            + [f"dq_{i}" for i in range(num_joints)]
            + ["cmd_vx", "cmd_vy", "cmd_vyaw", "pose_h", "pose_pitch", "pose_roll"]
            + [f"obs_{i}" for i in range(num_one_step)]
            + [f"hist_{i}" for i in range(num_hist)]
            + [f"act_{i}" for i in range(num_joints)]
            + [f"tgt_{i}" for i in range(num_joints)]
        )
        self._f.write(",".join(cols) + "\n")
        self._rows = 0

    def record(self, step, reset, quat_wxyz, gyro, q, dq, cmd_vel, cmd_pose,
               one_step_obs, obs_history, actions, targets) -> None:
        row = np.concatenate([
            np.array([step, 1.0 if reset else 0.0], dtype=np.float64),
            np.asarray(quat_wxyz, dtype=np.float64),
            np.asarray(gyro, dtype=np.float64),
            np.asarray(q, dtype=np.float64),
            np.asarray(dq, dtype=np.float64),
            np.asarray(cmd_vel, dtype=np.float64),
            np.asarray(cmd_pose, dtype=np.float64),
            np.asarray(one_step_obs, dtype=np.float64),
            np.asarray(obs_history, dtype=np.float64),
            np.asarray(actions, dtype=np.float64),
            np.asarray(targets, dtype=np.float64),
        ])
        self._f.write(",".join(f"{v:.9g}" for v in row) + "\n")
        self._rows += 1

    def close(self) -> None:
        self._f.close()
        print(f"[INFO] Replay stream written: {self._rows} policy steps.")
