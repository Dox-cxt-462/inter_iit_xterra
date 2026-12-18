"""Performance-gated forward speed curriculum for the DHAV-1W velocity task.

:func:`speed_from_tracking_performance` (research plan Stage 4) raises the
forward speed cap when the fleet tracks commands near the current cap well, and
lowers it when it does not. It reads the per-axis band accumulators
``XTerraVelocityCommand`` already maintains (``band_x_err/mag/cnt`` and
``lo_x_err/mag/cnt``), and publishes the band-adaptive tracking-kernel
coefficients (``env._xt_speed_stdk_*``) that ``mdp/rewards.py::_axis_band_k``
reads. (The terrain-level-coupled curriculum it replaced is in git history.)

Every piece of curriculum state is stored on the env under an ``_xt_speed``
prefix, so ``XTerraOnPolicyRunner`` round-trips it through checkpoints and a
``--resume`` continues the ramp where it stopped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# Band accumulators pooled across resets between two curriculum decisions.
_POOL_KEYS = ("band_x", "lo_x")
# Episode-outcome counters pooled the same way (failure terminations / resets).
_OUTCOME_KEYS = ("_xt_speed_pool_falls", "_xt_speed_pool_resets")


def _rel_err_bars(
    cap: float,
    x_max: float,
    fast_from: float | None,
    promote: float,
    demote: float,
    promote_fast: float,
    demote_fast: float,
) -> tuple[float, float]:
    """Promotion / demotion relative-error bars at the current cap.

    Strict (``promote``, ``demote``) up to ``fast_from``, then linear in the
    cap up to (``promote_fast``, ``demote_fast``) at ``x_max``.
    """
    if fast_from is None or cap <= fast_from or x_max <= fast_from:
        return promote, demote
    t = min(1.0, (cap - fast_from) / (x_max - fast_from))
    return (
        promote + t * (promote_fast - promote),
        demote + t * (demote_fast - demote),
    )


def speed_from_tracking_performance(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    command_name: str = "twist",
    x_min: float = 0.8,
    x_max: float = 3.4,
    reverse_max: float = 1.5,
    step_up: float = 0.05,
    step_down: float = 0.05,
    promote_rel_err: float = 0.22,
    demote_rel_err: float = 0.40,
    fast_from: float | None = None,
    promote_rel_err_fast: float = 0.45,
    demote_rel_err_fast: float = 0.65,
    min_band_samples: float = 2000.0,
    decision_every_steps: int = 1000,
    promote_max_fall_frac: float = 0.20,
    demote_fall_frac: float = 0.40,
    kappa: float = 1.5,
    k_min: float = 0.25,
    k_max: float = 0.45,
    std_scaled_terms: tuple[tuple[str, float, float], ...] = (
        ("track_lin_vel_x", 0.40, 0.40),
        ("track_avg_lin_vel_xy", 0.30, 0.27),
    ),
    progress_term: str | None = "directional_progress",
    lin_track_term: str | None = "track_lin_vel_x_lin",
    lin_track_floor: float = 5.0,
    lin_track_margin: float = 2.0,
    pool_terrain_cols: tuple[int, ...] | None = None,
    step_up_slow: float | None = None,
    start_cap: float | None = None,
) -> dict[str, torch.Tensor]:
    """Performance-gated forward speed cap (Tao et al. 2026; Mishra et al. 2026).

    Called by mjlab on every reset, BEFORE the command manager zeroes its
    per-episode metrics, so the episode-level band sums of the resetting envs
    are still intact here. Those sums are pooled across calls; once at least
    ``decision_every_steps`` env steps have passed AND the pool holds at least
    ``min_band_samples`` high-band steps, one decision is taken:

    * pooled relative error ``rel = sum|v_x - c_x| / sum|c_x|`` over the high
      band (``|c_x| > max(0.75 cap, 0.5)``);
    * ``rel < promote_rel_err`` AND fall fraction < ``promote_max_fall_frac``
      -> ``cap += step_up`` (up to ``x_max``);
    * ``rel > demote_rel_err`` OR fall fraction > ``demote_fall_frac``
      -> ``cap -= step_down`` (down to ``x_min``);
    * the high- and low-band kernel coefficients ``k = clip(kappa * rel)`` are
      published for ``_axis_band_k`` so the tracking std follows how hard the
      band currently is.

    The fall fraction is failure terminations / episodes ended, pooled over
    the same window. Tracking error alone is survivor-biased: envs that tip
    over early contribute few high-band samples, so the cap kept climbing
    (0.8 -> 3.4 in ~500 iterations) while 90% of episodes ended in a tilt
    termination.

    Above the wheel ceiling (``cap > fast_from``) the error bars loosen
    linearly with the cap, reaching ``promote_rel_err_fast`` /
    ``demote_rel_err_fast`` at ``x_max``. Rolling tops out near 3.1 m/s, so
    every m/s past it has to come from the legs and the robot lags the command
    while it learns to; with the strict 0.22 bar the cap stalled near 4 m/s
    and ``x_max`` (7 m/s) was never reached. The fall gates are NOT loosened:
    the cap only climbs while the fleet stays upright. ``fast_from=None``
    keeps the strict bars everywhere.

    A RELATIVE error is used because an absolute threshold silently tightens
    as the cap grows (0.35 m/s is 35% of 1 m/s but 10% of 3.4 m/s).

    Decoupled from terrain level on purpose: the drop column is no longer
    allowed to hold flat-ground top speed hostage.

    Also keeps the reward terms that must scale with the cap in sync:
    ``std_max`` of each ``(name, ratio, floor)`` in ``std_scaled_terms`` is set
    to ``max(floor, ratio * cap)``, and ``progress_term``'s
    ``max_progress_rate`` to ``max(1.0, cap)`` so the top of the box is paid,
    and ``lin_track_term``'s ``scale`` to ``max(lin_track_floor, cap -
    lin_track_margin)``: the linear kernel has no gradient past an error of
    ``scale``, so with a fixed 5.0 a robot rolling at ~3.1 m/s would get
    nothing from it at commands above 8.1.

    ``pool_terrain_cols``: terrain columns (``terrain.terrain_types``, in
    ``sub_terrains`` order) whose episodes feed the decision -- both the band
    error and the fall fraction. ``None`` pools every env. Slope and drop
    tiles slow the robot and end more episodes for reasons unrelated to
    flat-ground top speed; pooling them held the cap down. Ignored when the
    scene has no terrain-type table or fewer columns than listed (flat-only
    play scenes).

    ``step_up_slow``: promotion step while the cap is at or below
    ``fast_from`` (``None`` = ``step_up``). One decision needs
    ``decision_every_steps`` env steps, so at 0.05 m/s per decision the walk
    from 0.8 to 3.4 m/s alone costs 52 decisions = 52,000 steps = 2,170
    iterations of 24 steps, all of it rolling the robot learns in the first
    few hundred. 0.10 halves that.

    ``start_cap``: where the cap starts on a fresh run instead of ``x_min``
    (clipped to ``[x_min, x_max]``). For ``--warm_start`` from a policy that
    already tracks that speed: a warm start resets the curriculum, and without
    this the donor spends thousands of iterations being re-promoted through
    speeds it already holds. A ``--resume`` restores the saved cap and ignores
    this.
    """
    term = env.command_manager.get_term(command_name)
    assert term is not None
    device = env.device

    # ---- lazy state init (survives checkpoint round-trips via _xt_speed*) ----
    if getattr(env, "_xt_speed_cap_x", None) is None:
        first = float(x_min) if start_cap is None else float(start_cap)
        env._xt_speed_cap_x = min(float(x_max), max(float(x_min), first))
    if getattr(env, "_xt_speed_last_decision", None) is None:
        env._xt_speed_last_decision = int(env.common_step_counter)
    for key in _POOL_KEYS:
        for stat in ("err", "mag", "cnt"):
            name = f"_xt_speed_pool_{key}_{stat}"
            if getattr(env, name, None) is None:
                setattr(env, name, 0.0)
    for name in _OUTCOME_KEYS:
        if getattr(env, name, None) is None:
            setattr(env, name, 0.0)

    # ---- pool the resetting envs' episode sums ----
    if env_ids is not None and len(env_ids) > 0 and pool_terrain_cols is not None:
        terrain = getattr(env.scene, "terrain", None)
        types = getattr(terrain, "terrain_types", None)
        origins = getattr(terrain, "terrain_origins", None)
        if (types is not None and origins is not None
                and origins.shape[1] > max(pool_terrain_cols)):
            cols = torch.as_tensor(pool_terrain_cols, device=types.device)
            env_ids = env_ids[torch.isin(types[env_ids], cols)]
    if env_ids is not None and len(env_ids) > 0:
        m = term.metrics
        for key in _POOL_KEYS:
            for stat in ("err", "mag", "cnt"):
                name = f"_xt_speed_pool_{key}_{stat}"
                val = float(m[f"{key}_{stat}"][env_ids].sum().item())
                setattr(env, name, getattr(env, name) + val)
        # The startup reset (episode_length_buf == 0) is not an outcome.
        ended = env.episode_length_buf[env_ids] > 0
        falls = env.termination_manager.terminated[env_ids] & ended
        env._xt_speed_pool_falls += float(falls.sum().item())
        env._xt_speed_pool_resets += float(ended.sum().item())

    cap = float(env._xt_speed_cap_x)
    rel_err = float("nan")
    steps_since = int(env.common_step_counter) - int(env._xt_speed_last_decision)
    band_cnt = float(env._xt_speed_pool_band_x_cnt)
    resets = float(env._xt_speed_pool_resets)
    fall_frac = float(env._xt_speed_pool_falls) / resets if resets > 0 else 0.0
    if steps_since >= decision_every_steps and band_cnt >= min_band_samples:
        band_mag = float(env._xt_speed_pool_band_x_mag)
        env._xt_speed_fall_frac = fall_frac
        if band_mag > 1e-3:
            rel_err = float(env._xt_speed_pool_band_x_err) / band_mag
            env._xt_speed_stdk_x = float(min(k_max, max(k_min, kappa * rel_err)))
            env._xt_speed_rel_err_x = rel_err
            promote_bar, demote_bar = _rel_err_bars(
                cap, x_max, fast_from, promote_rel_err, demote_rel_err,
                promote_rel_err_fast, demote_rel_err_fast,
            )
            env._xt_speed_promote_bar = promote_bar
            if rel_err < promote_bar and fall_frac < promote_max_fall_frac:
                slow = (step_up_slow is not None and fast_from is not None
                        and cap < fast_from)
                # Never step over fast_from: the loosened bars and the leg
                # gait terms start there.
                up = min(float(step_up_slow), fast_from - cap) if slow else step_up
                cap = min(x_max, cap + max(up, 1e-6))
            elif rel_err > demote_bar or fall_frac > demote_fall_frac:
                cap = max(x_min, cap - step_down)
        lo_cnt = float(env._xt_speed_pool_lo_x_cnt)
        lo_mag = float(env._xt_speed_pool_lo_x_mag)
        if lo_cnt >= 0.25 * min_band_samples and lo_mag > 1e-3:
            lo_rel = float(env._xt_speed_pool_lo_x_err) / lo_mag
            env._xt_speed_stdk_lo_x = float(min(k_max, max(k_min, kappa * lo_rel)))
        # Kernel blend: low band centred at 0.35 m/s, high band at the cap.
        env._xt_speed_c_lo_x = 0.35
        env._xt_speed_c_hi_x = max(0.5, 0.875 * cap)
        env._xt_speed_last_decision = int(env.common_step_counter)
        for key in _POOL_KEYS:
            for stat in ("err", "mag", "cnt"):
                setattr(env, f"_xt_speed_pool_{key}_{stat}", 0.0)
        for name in _OUTCOME_KEYS:
            setattr(env, name, 0.0)

    env._xt_speed_cap_x = cap
    term.cfg.ranges.lin_vel_x = (-min(reverse_max, cap), cap)

    # ---- keep cap-dependent reward params in sync ----
    rm = env.reward_manager
    active = set(rm.active_terms)
    for name, ratio, floor in std_scaled_terms:
        if name in active:
            rm.get_term_cfg(name).params["std_max"] = max(floor, ratio * cap)
    if progress_term is not None and progress_term in active:
        rm.get_term_cfg(progress_term).params["max_progress_rate"] = max(1.0, cap)
    if lin_track_term is not None and lin_track_term in active:
        rm.get_term_cfg(lin_track_term).params["scale"] = max(
            lin_track_floor, cap - lin_track_margin
        )

    out = {
        "speed_cap_x": torch.tensor(cap, device=device),
        "band_samples_pooled": torch.tensor(band_cnt, device=device),
    }
    last = getattr(env, "_xt_speed_rel_err_x", None)
    if last is not None:
        out["band_rel_err_x"] = torch.tensor(float(last), device=device)
    ff = getattr(env, "_xt_speed_fall_frac", None)
    if ff is not None:
        out["fall_frac"] = torch.tensor(float(ff), device=device)
    bar = getattr(env, "_xt_speed_promote_bar", None)
    if bar is not None:
        out["promote_bar"] = torch.tensor(float(bar), device=device)
    stdk = getattr(env, "_xt_speed_stdk_x", None)
    if stdk is not None:
        out["stdk_x"] = torch.tensor(float(stdk), device=device)
    return out


def speed_probe(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | slice | None,
    command_name: str = "twist",
    report_every_steps: int = 1200,
    steps_per_iter: int = 24,
) -> dict[str, float]:
    """cl 49: report the top-speed probe of ``XTerraVelocityCommand``. Read-only.

    Changes nothing: no command, cap or reward reads it. Every
    ``report_every_steps`` env steps (1200 = 50 iterations) it turns the
    command term's window sums into one line in the training log::

        [speed-probe] it 3000  flat dash: v 8.12 +-0.41 / cmd 9.31 (87 %)  >=8.0 61 %  >=8.5 22 %  legs 812: p50 8.15 p90 8.62 max 9.05  dash falls 1.2 %

    and returns the same numbers, which the runner writes to TensorBoard as
    ``Curriculum/speed_probe/<key>`` every iteration (the last report repeats
    until the next one). "flat dash" = flat-column envs commanded straight
    ahead at >= 0.9 of their cap, 2 s into the command (see the cfg fields
    ``probe_*``); ``legs`` are those dash legs of >= 2 s, ``p50/p90/max``
    their per-leg mean speed. ``dash falls`` = dash legs ended by a failure
    termination / all dash legs that ended (fall, reset, or a new command).
    """
    term = env.command_manager.get_term(command_name)
    if not hasattr(term, "probe_win"):
        return {}
    # Dash legs that end in this reset (curriculum runs BEFORE the command
    # term's reset closes them).
    if env_ids is not None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=term.device)[env_ids]
        if env_ids.numel() > 0:
            ended = env.episode_length_buf[env_ids] > 0
            dashing = (term.probe_leg_n[env_ids] > 0) & ended
            fell = env.termination_manager.terminated[env_ids] & dashing
            term.probe_win[8] += fell.sum()   # the leg itself is closed (and
            # counted in probe_win[9]) by the command term's reset right after
    step = int(env.common_step_counter)
    last = getattr(env, "_xt_probe_last", None)
    if last is None or step < last:
        env._xt_probe_last = last = step
    if step - last >= int(report_every_steps):
        w = term.probe_win.detach().cpu().tolist()
        h = term.probe_hist.detach().cpu()
        n = w[0]
        st: dict[str, float] = {"steps": n, "legs": w[6]}
        if n > 0:
            mean = w[1] / n
            st["v_mean"] = mean
            st["v_std"] = max(0.0, w[2] / n - mean * mean) ** 0.5
            st["cmd_mean"] = w[3] / n
            st["track"] = mean / max(1e-6, st["cmd_mean"])
            st["frac_ge8"] = w[4] / n
            st["frac_ge85"] = w[5] / n
        if w[6] > 0:
            cdf = torch.cumsum(h, 0) / h.sum()
            mid = lambda i: term.probe_hist_lo + (i + 0.5) * term.probe_hist_dv  # noqa: E731
            st["leg_p50"] = mid(int(torch.searchsorted(cdf, 0.5)))
            st["leg_p90"] = mid(int(torch.searchsorted(cdf, 0.9)))
            st["leg_max"] = mid(int(h.nonzero().max()))
        st["dash_fall_frac"] = w[8] / w[9] if w[9] > 0 else 0.0
        it = step // max(1, int(steps_per_iter))
        if n > 0:
            line = (f"[speed-probe] it {it}  flat dash: v {st['v_mean']:.2f} +-{st['v_std']:.2f} / "
                    f"cmd {st['cmd_mean']:.2f} ({st['track'] * 100:.0f} %)  "
                    f">=8.0 {st['frac_ge8'] * 100:.0f} %  >=8.5 {st['frac_ge85'] * 100:.0f} %  ")
            if "leg_p50" in st:
                line += (f"legs {int(w[6])}: p50 {st['leg_p50']:.2f} p90 {st['leg_p90']:.2f} "
                         f"max {st['leg_max']:.2f}  ")
            line += f"dash falls {st['dash_fall_frac'] * 100:.1f} %"
        else:
            line = f"[speed-probe] it {it}  no flat dash steps in this window (cap < 3 m/s?)"
        print(line, flush=True)
        env._xt_probe_stats = st
        env._xt_probe_last = step
        term.probe_win.zero_()
        term.probe_hist.zero_()
    return dict(getattr(env, "_xt_probe_stats", {}) or {})


def brake_blend(env, env_ids, iter_start: float = 100.0, iter_full: float = 1100.0,
                steps_per_iter: int = 24):
    """cl 67p: walk the quadlin braking line in over training iterations.

    Sets ``dhav1w_constants.BRAKE_BLEND["alpha"]`` from 0 (old flat law: full-force
    braking) at ``iter_start`` to 1 (pure quadlin) at ``iter_full``, so a policy trained
    on the flat law (8_speed) learns to brake earlier as the braking torque shrinks
    instead of self-colliding from the first update. A warm start begins at 0."""
    import torch
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as dc
    it = float(env.common_step_counter) / float(steps_per_iter)
    a = min(max((it - float(iter_start)) / max(float(iter_full) - float(iter_start), 1e-6), 0.0), 1.0)
    dc.BRAKE_BLEND["alpha"] = a
    return torch.tensor(a, device=env.device)
