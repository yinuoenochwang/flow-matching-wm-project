"""Simulator distances at the start and after each executed action block."""

import math
import statistics


def distances(state, goal):
    if len(state) == 4:
        q, g = state[:2], goal[:2]
        angles = [(a - b + math.pi) % (2 * math.pi) - math.pi for a, b in zip(q, g)]

        def tip(a):
            return [12 * (f(a[0]) + f(a[0] + a[1])) for f in (math.cos, math.sin)]

        return {
            "joint_l2_radians": math.hypot(*angles),
            "fingertip_xy_cm": math.dist(tip(q), tip(g)),
        }
    return {"agent_xy_maze_units": 20 * math.dist(state[:2], goal[:2])}


def summarize(cases, outcomes):
    measurements = {}
    for case, run in zip(cases, outcomes, strict=True):
        if case["initial_success"]:
            continue
        trace = [case["initial_state"], *[p["end_state"] for p in run["plans"]]]
        series = [distances(s, case["goal_state"]) for s in trace]
        for metric, initial in series[0].items():
            closest = min(row[metric] for row in series)
            final = series[-1][metric]
            rows = measurements.setdefault(metric, [])
            rows.append(
                (
                    initial,
                    closest,
                    final,
                    100 * (initial - final) / initial if initial > 1e-12 else None,
                )
            )
    return {
        name: dict(
            median_initial_distance=statistics.median(r[0] for r in rows),
            median_closest_distance=statistics.median(r[1] for r in rows),
            median_final_distance=statistics.median(r[2] for r in rows),
            median_pct_initial_distance_closed_at_final=statistics.median(
                r[3] for r in rows if r[3] is not None
            ),
        )
        for name, rows in measurements.items()
    }
