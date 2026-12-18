"""Shared normalization for the ``deploy.yaml`` ``pose_command`` block.

The base-pose height command is a DEVIATION from the nominal stance height
(0 = nominal); ``height_range`` is in that same frame, and the descriptor
records the reference as ``nominal_height``.

Three descriptor generations, and how to read each:

1. **pre-2026-07-22** — ``nominal: [h, 0, 0]`` with a non-negative
   ``height_range`` (e.g. ``[0.25, 0.45]``): the ABSOLUTE terrain-relative
   height. Not convertible; rejected.
2. **2026-07-22 .. 2026-07-25** — deviation-frame ranges (negative lower
   bound) still written under the old ``nominal`` key. Converted here.
3. **since 2026-07-25** — ``nominal_height`` written by
   ``deploy/mjlab_writer.py``. Passed through.

The absolute/deviation discriminator is the sign of ``height_range[0]``: an
absolute terrain-relative height is strictly positive, so a negative lower
bound can only be a deviation — which is what makes generation 2 recoverable.
"""

from __future__ import annotations


def normalize_pose_command(pose: dict | None) -> dict | None:
    """Return ``pose_command`` in the deviation frame, or None if absent.

    Raises ``ValueError`` for an absolute-frame (generation 1) block: feeding
    its 0.38 to a deviation-frame policy would command a 0.38 m crouch on top
    of nominal.
    """
    if not pose:
        return None
    pose = dict(pose)
    if "nominal_height" not in pose:
        nominal = pose.pop("nominal", None)
        lo = float(pose["height_range"][0])
        if lo >= 0.0:
            raise ValueError(
                "deploy.yaml pose_command uses the pre-2026-07-22 ABSOLUTE "
                f"height frame (height_range={pose['height_range']} has no "
                "negative bound). Height is now a DEVIATION from nominal "
                "(0 = nominal), and the two cannot be reconciled after the "
                "fact. Use a policy trained with the deviation-frame "
                "base-pose command."
            )
        if nominal is None:
            raise ValueError(
                "deploy.yaml pose_command has neither nominal_height nor "
                "nominal — cannot determine the height command's reference."
            )
        pose["nominal_height"] = float(nominal[0])
    return {
        "nominal_height": float(pose["nominal_height"]),
        "height_range": [float(v) for v in pose["height_range"]],
        "pitch_range": [float(v) for v in pose["pitch_range"]],
        "roll_range": [float(v) for v in pose["roll_range"]],
    }
