"""Rebuild the two poster tables from the archived CSVs using the standard library."""

import argparse
import csv
import hashlib
from poster.paths import PROTOCOL, RESULTS, read

DISPLAY = {
    "dino": "DINO-WM",
    "flow_jepa": "Flow-JEPA",
    "ts": "TS",
    "lewm": "LeWM",
    "tdmpc2": "TD-MPC2",
}

ORDER = ("Flow-JEPA", "LeWM", "DINO-WM", "TS", "TD-MPC2")
CONDITIONS = ("original", "walls", "hidden")


def rows(name):
    with (RESULTS / "tables" / name).open() as stream:
        return list(csv.DictReader(stream))


def tables(verify=False):
    planned = {}
    for r in rows("planning.csv"):
        if r["mode"] != "latent":
            continue
        key = r["condition"], r["task"], r["model"]
        outcome = int(r["successes"]), int(r["total_cases"])
        if key in planned and planned[key] != outcome:
            raise ValueError(
                "The two Reacher distance rows disagree on planning success"
            )
        planned[key] = outcome
    tasks = set(read(PROTOCOL / "suite.json")["conditions"])
    expected = {
        (c, t, m) for c, t in (task.split("/") for task in tasks) for m in ORDER
    }
    if set(planned) != expected or any(n != 60 for _, n in planned.values()):
        raise ValueError("Incomplete 55-condition planning comparison")
    probe = rows("state-probes-per-layout.csv")
    for r in probe:
        r["model"] = DISPLAY[r["model"]]
    if {(r["condition"], r["task"], r["model"]) for r in probe} != expected:
        raise ValueError("Incomplete probe table")
    hashes = {
        (r["condition"], r["task"], r["model"]): r["sha256"]
        for r in rows("checkpoints.csv")
    }
    banks = read(PROTOCOL / "suite.json")["conditions"]
    for r in rows("planning.csv"):
        key = r["condition"], r["task"], r["model"]
        if (
            r["checkpoint_sha256"] != hashes[key]
            or r["test_bank"] != banks["/".join(key[:2])]["test_bank"]
        ):
            raise ValueError(f"Planning identities do not match {key}")
    print("| Model | Original mazes | Video-wall mazes | Hidden Reacher |")
    print("|---|---:|---:|---:|")
    for m in ORDER:
        rates = []
        for c in CONDITIONS:
            vals = [v for (cc, _, mm), v in planned.items() if (cc, mm) == (c, m)]
            wins = sum(s for s, _ in vals)
            n = sum(n for _, n in vals)
            rates.append(f"{wins}/{n} ({100 * wins / n:.1f}%)")
        print("| " + " | ".join([m, *rates]) + " |")
    print(
        "\n| Model | Original maze XY | Wall maze XY | Reacher tip (cm) | Reacher joints (°) |"
    )
    print("|---|---:|---:|---:|---:|")
    for m in ORDER:
        values = []
        for c, metric in (
            ("original", "agent_xy_maze_units"),
            ("walls", "agent_xy_maze_units"),
            ("hidden", "fingertip_xy_cm"),
            ("hidden", "joint_mae_deg"),
        ):
            group = [
                float(r["forecast_15"])
                for r in probe
                if (r["model"], r["condition"], r["metric"]) == (m, c, metric)
            ]
            values.append(f"{sum(group) / len(group):.2f}")
        print("| " + " | ".join([m, *values]) + " |")
    if verify:
        outcomes = {}
        for row in rows("planning-by-case.csv"):
            if row["mode"] != "latent":
                continue
            key = row["condition"], row["task"], row["model"]
            cases = outcomes.setdefault(key, {})
            index, won = int(row["case"]), row["success"] == "True"
            if not (0 <= index < 60) or cases.setdefault(index, won) != won:
                raise ValueError(f"Inconsistent case {index} in {key}")
        if {key: (sum(c.values()), len(c)) for key, c in outcomes.items()} != planned:
            raise ValueError("Per-case success counts disagree with the planning table")
        for row in rows("state-probes-full.csv"):
            key = row["condition"], row["task"], DISPLAY[row["model"]]
            if row["checkpoint_sha256"] != hashes[key] or (
                row["test_cases"],
                row["windows"],
            ) != ("60", "240"):
                raise ValueError(f"Probe checkpoint or sample count mismatch: {key}")
        panels = rows("panels.csv")
        if (
            len(panels) != 22
            or len(list((RESULTS / "native-tiles").glob("*/*.png"))) != 440
        ):
            raise ValueError("Poster image set is incomplete")
        for r in panels:
            p = RESULTS / r["file"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != r["panel_sha256"]:
                raise ValueError(f"PNG checksum mismatch: {p}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Verify every full-size PNG against the recorded digest",
    )
    tables(p.parse_args().verify)
