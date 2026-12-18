#!/usr/bin/env python3
"""Changelog 67: status of the LSTM-20 cluster runs (newest iteration block + rule checks).

    python scripts/monitor_lstm20.py                 # default jobs below
    python scripts/monitor_lstm20.py 17747:~/Inter_IIT/lstm20g:lstm20g

Each job is JOBID:BUNDLE_DIR:JOB_NAME on the B200 (ssh host ``B200``, SLURM
client /opt/slurm/bin). Prints the latest training numbers, the newest
[speed-probe] line, the gate results so far and FLAGS for anything that breaks
a run rule (job gone, errors, NaN, std > 0.30 after it 3000, speed cap <= 4.5
at it 4000, self-collision or fall share high after it 2000).
"""
import re
import subprocess
import sys

DEFAULT = ["17808:~/Inter_IIT/speed8q:speed8q"]   # cl 67p 8_speed + quadlin fine-tune (Kp 100 / Kd 2)
KEYS = ["speed_levels/speed_cap_x", "mean action std", "mean reward", "mean episode length", "learning rate",
        "Iteration time", "self_collision", "fell_over", "base_contact", "soft_tilt", "bad_root_state",
        "nan_detection", "time_out", "track_lin_vel_x", "track_lin_vel_y", "track_ang_vel_z", "speed_bonus",
        "speed_surplus", "speed_band", "nose_dive_limit", "wheel_slip", "wheel_mode", "hip_barrier",
        "knee_fold_barrier", "height_band", "height_floor", "joint_deviation_hip", "flat_orientation", "standstill_drift", "turn_yaw_tracking", "termination_penalty"]


def main() -> int:
    jobs = [j.split(":") for j in (sys.argv[1:] or DEFAULT)]
    cmd = "S=/opt/slurm/bin; "
    for jid, d, name in jobs:
        log = f"{d}/logs/{name}_{jid}"
        cmd += (f"echo '@@JOB {jid}'; $S/squeue -j {jid} -h -o '%T %M' 2>/dev/null; echo; "
                f"tail -c 400000 {log}.out | awk '/Learning iteration/{{blk=\"\"}} {{blk=blk\"\\n\"$0}} END{{print blk}}'; "
                f"echo '@@PROBE'; grep -a 'speed-probe' {log}.out | tail -2; "
                f"echo '@@ERR'; grep -aE 'Traceback|Error' {log}.err | grep -v Warn | tail -3; "
                f"echo '@@GATES'; cat {d}/logs/param7_fleet/{jid}/gates.txt 2>/dev/null | tail -9; ")
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "B200", cmd],
                         capture_output=True, text=True, timeout=180).stdout
    for part in out.split("@@JOB ")[1:]:
        job, rest = part.split("\n", 1)
        state = rest.split("\n", 1)[0].strip()
        blk, probe = rest.split("@@PROBE", 1)
        probe, err = probe.split("@@ERR", 1)
        err, gates = err.split("@@GATES", 1)
        it = re.search(r"Learning iteration (\d+)/(\d+)", blk)
        vals = {}
        for k in KEYS:
            m = re.search(re.escape(k) + r":\s*(-?[\d.,]+(?:e[-+]?\d+)?)", blk)
            if m:
                vals[k] = float(m.group(1).replace(",", ""))
        n = int(it.group(1)) if it else -1
        print(f"=== job {job} [{state or 'NOT IN QUEUE'}] iteration {n}")
        print("  " + "  ".join(f"{k.split('/')[-1]}={v:.4g}" for k, v in vals.items()))
        if probe.strip():
            print("  probe: " + probe.strip().splitlines()[-1][:240])
        if gates.strip():
            print("  gates:\n    " + "\n    ".join(gates.strip().splitlines()))
        flags = []
        if not state.startswith("RUNNING"):
            flags.append("job not running")
        if err.strip():
            flags.append("errors in .err: " + err.strip().splitlines()[-1][:150])
        if vals.get("nan_detection", 0) > 0.001:
            flags.append("NaN terminations")
        if n >= 3200 and vals.get("mean action std", 0) > 0.30 + 1e-3:
            flags.append(f"action std {vals['mean action std']:.3f} > 0.30 after it 3000")
        if n >= 4000 and vals.get("speed_levels/speed_cap_x", 9) <= 4.5:
            flags.append(f"speed cap {vals['speed_levels/speed_cap_x']:.2f} <= 4.5 at it {n} (stop rule)")
        if n >= 2000 and vals.get("self_collision", 0) > 0.05:
            flags.append(f"self-collision terminations {vals['self_collision']:.3f}")
        print("  FLAGS: " + ("; ".join(flags) if flags else "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
