#!/usr/bin/env bash
# Changelog 30: pack everything the cloud pipeline needs into one zip.
#   scripts/make_cloud_zip.sh            -> dist/xterra_cloud_<date>.zip
# Contents: all tracked + new (non-ignored) files of the working tree, boba/,
# submission/, rob_ckpt/ (pipeline v2 donor), and test T's checkpoint.
# Not included: cloud result folders copied back (rl*/, ROB/, FINAL/).
# Not included: .venv, logs/ (except T), analysis/, dist/.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
T_RUN="logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-19_09-12-17_plan_20261119_wall_T"
OUT="dist/xterra_cloud_$(date +%Y%m%d_%H%M).zip"
mkdir -p dist
LIST="$(mktemp)"
{
  git ls-files
  git ls-files --others --exclude-standard
  find boba submission rob_ckpt free_ckpt -type f 2>/dev/null
  find "$T_RUN/params" -type f 2>/dev/null
  echo "$T_RUN/model_1499.pt"
} | grep -vE '^(\.venv/|analysis/|dist/|rl?[0-9]+/|ROB/|FINAL/|logs/him_rsl_rl/.*/events\.out)' \
  | grep -vE '(^|/)__pycache__/|\.pyc$|\.slurm$' \
  | sort -u | while read -r f; do [[ -f "$f" ]] && echo "$f"; done > "$LIST"
python - "$OUT" "$LIST" <<'EOF'
import sys, zipfile
out, lst = sys.argv[1], sys.argv[2]
files = [l.strip() for l in open(lst) if l.strip()]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f)
print(f"[zip] {len(files)} files -> {out}")
EOF
rm -f "$LIST"
ls -lh "$OUT"
