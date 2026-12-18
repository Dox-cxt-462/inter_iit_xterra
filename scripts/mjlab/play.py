#!/usr/bin/env python3
"""Play (visualize) a trained xTerra locomotion policy.

Usage:
    python scripts/mjlab/play.py xTerra-Mjlab-Velocity-Rough-Dhav1 --checkpoint-file logs/rsl_rl/dhav1_velocity/.../model_5000.pt
    python scripts/mjlab/play.py xTerra-Mjlab-Velocity-Flat-Dhav1 --agent zero  # test with zero actions
    python scripts/mjlab/play.py xTerra-Mjlab-Velocity-Rough-Dhav1 --agent random --num-envs 4
"""

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401

from mjlab.scripts.play import main

if __name__ == "__main__":
    main()
