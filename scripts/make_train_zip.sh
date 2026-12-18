#!/usr/bin/env bash
# Changelog 41: a SLIM zip with only what the training pipeline needs
# (package + robot assets, the pipeline / train / export / evaluator scripts,
# setup files) plus the Manish warm-start checkpoint (cl 44). No other checkpoints, docs, results, PDFs or .slurm files.
#   scripts/make_train_zip.sh   -> dist/xterra_train_<date>.zip
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
if [[ "${1:-}" == --0510 || "${1:-}" == --0510-fixes || "${1:-}" == --launch-support ||
      "${1:-}" == --param6 || "${1:-}" == --param7 || "${1:-}" == --optgait ||
      "${1:-}" == --lstm20 ]]; then
  mkdir -p dist
  python - "$1" <<'PY'
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

assets = Path("xterra_loco/mjlab/assets/dhav1w")
launch = sys.argv[1] == "--launch-support"
optgait = sys.argv[1] == "--optgait"      # cl 66: fresh optimal-gait run, no checkpoints
lstm20 = sys.argv[1] == "--lstm20"        # cl 67: fresh LSTM-20 run, no checkpoints
param7 = sys.argv[1] == "--param7" or optgait or lstm20
param6 = sys.argv[1] == "--param6" or param7
checkpoint = ("new_flip/please/model_799.pt" if launch
              else "new_flip/pipeline_20261130_0510/params/model_2999.pt")
files = sorted(Path("xterra_loco").rglob("*.py"))
files += sorted(p for p in (assets / "meshes").iterdir() if p.is_file())
files += [assets / "xmls/dhav1w.xml", assets / "LICENSE"]
files += [Path(name) for name in (
    "scripts/train_hs_dhav1w.sh", "scripts/mjlab/train.py",
    "pyproject.toml", "requirements.txt", ".python-version", "LICENSE",
)]
files += sorted(p for p in Path("licenses").iterdir() if p.is_file())
if param6:
    if not (optgait or lstm20):
        files += [Path("param6/model_11099.pt")]
    files += [Path("scripts") / name for name in (
        "train_param6.sh", "eval_param6.sh", "eval_scorecard_dhav1w.py", "eval_policy_dhav1w.py",
        "sim2sim_mujoco_dhav1w.py", "stance_stats.py", "export_final_fused.py",
        "_actuator.py", "_analytics.py", "_chase_cam.py", "_contacts.py", "_hud.py",
        "_pose_frame.py", "_replay_recorder.py", "_rewards.py", "_scene_builder.py", "_scene_load.py",
    )]
    files += [assets / "xmls/scene_flat.xml"]
    readme = "docs/train_param6.md"
    out = Path("dist/xterra_train_param6.zip")
    if param7:   # cl 65
        files += [Path("scripts") / name for name in (
            "train_param7.sh", "launch_param7_fleet.sh", "gate_param7.py",
            "gate_watch_param7.sh", "launch_geometry.py", "param7_reward_probe.py", "train_g_curriculum.py",
            "param7_track_probe.py",
        )]
        files += [Path("xterra_loco/mjlab/assets/dhav1w/xmls") / n for n in sorted(
            p.name for p in (assets / "xmls").iterdir() if p.suffix == ".xml" and p.name.startswith("scene"))]
        if lstm20:
            files += [Path("job_lstm20.sh"), Path("scripts/train_lstm20.sh"), Path("job_speed8q.sh"), Path("jobs/gtrack_env.sh"),
                      Path("scripts/add_heading_hold.py")]
            files = sorted(set(files))
            readme = "docs/train_lstm20.md"
            out = Path("dist/xterra_train_lstm20.zip")
        elif optgait:
            files += [Path("job_optgait.sh"), Path("scripts/train_optgait.sh"),
                      Path("scripts/optimal_gait.py"), Path("scripts/gait_physics_bound.py"),
                      assets / "gaits/optimal_gait.json", assets / "gaits/optimal_gait_pace.json"]
            files = sorted(set(files))
            readme = "docs/train_optgait.md"
            out = Path("dist/xterra_train_optgait.zip")
        else:
            files += [Path("job.sh"), Path("job_g.sh"), Path("job_bal.sh"), Path("submit_param7.sh"),
                      Path("8_speed/model_3000.pt"), Path("warm_a1/model_599.pt")]   # G, balanced fine-tune
            files = sorted(set(files))
            readme = "docs/train_param7.md"
            out = Path("dist/xterra_train_param7.zip")
else:
    files += [Path("scripts/train_0510.sh"), Path(checkpoint)]
    suffix = "fixes" if sys.argv[1] == "--0510-fixes" else "propulsion"
    out = Path("dist/xterra_train_launch_support.zip" if launch else f"dist/xterra_train_0510_{suffix}.zip")
    readme = "docs/train_launch_support.md" if launch else "docs/train_0510.md"
with ZipFile(out, "w", ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path)
    archive.write(readme, "README.md")
print(f"[zip] {len(files) + 1} files -> {out} ({out.stat().st_size / 1024**2:.1f} MiB)")
PY
  exit 0
fi
OUT="dist/xterra_train_$(date +%Y%m%d_%H%M).zip"
mkdir -p dist
SCRIPTS=(
  run_pipeline.sh train_hs_dhav1w.sh eval_hs_dhav1w.sh
  pipeline.py pipeline_v2.py pipeline_v5.py pipeline_free.py pipeline_trot.py pipeline_gallop.py pipeline_gtrack.py pipeline_speed.py pipeline_g60.py
  mjlab/train.py export_final_fused.py eval_scorecard_dhav1w.py eval_policy_dhav1w.py
  sim2sim_mujoco_dhav1w.py stance_stats.py turn_check.py ckpt_speed_scan.py review_check.py
  _actuator.py _analytics.py _chase_cam.py _contacts.py _hud.py _pose_frame.py
  _replay_recorder.py _rewards.py _scene_builder.py _scene_load.py
)
LIST="$(mktemp)"
{
  find xterra_loco -type f
  for s in "${SCRIPTS[@]}"; do echo "scripts/$s"; done
  find manish_ckpt speed_ckpt g60_ckpt -type f
  echo TRAIN.md; echo README.md; echo pyproject.toml; echo requirements.txt
  echo .python-version; echo LICENSE; find licenses -type f 2>/dev/null
} | grep -vE '(^|/)__pycache__/|\.pyc$|\.slurm$' | sort -u > "$LIST"
missing=0
while read -r f; do [[ -f "$f" ]] || { echo "[zip] MISSING $f" >&2; missing=1; }; done < "$LIST"
[[ $missing -eq 0 ]] || exit 1
python - "$OUT" "$LIST" <<'PY'
import sys, zipfile
out, lst = sys.argv[1], sys.argv[2]
files = [l.strip() for l in open(lst) if l.strip()]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f)
print(f"[zip] {len(files)} files -> {out}")
PY
rm -f "$LIST"
ls -lh "$OUT"
