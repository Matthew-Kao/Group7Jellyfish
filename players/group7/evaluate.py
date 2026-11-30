"""Seeded headless evaluation sweep for group 7.

Runs `main.py --json` for every combination of seed x memory x lifetime x
initial population (optionally against other groups), in parallel, and
writes one CSV row per group per run to players/group7/results/.

    uv run python players/group7/evaluate.py --seeds 1-10 --memory 8 1024
    uv run python players/group7/evaluate.py --players 7 3 --days 1800 -J 100
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"

COLUMNS = [
    "group",
    "seed",
    "memory",
    "lifetime",
    "initial",
    "days",
    "map",
    "final_population",
    "peak_population",
    "births",
    "deaths_predator",
    "deaths_age",
    "eat_days",
    "day_reached_10J",
    "day_reached_100J",
    "extinct_day",
    "time_used_s",
    "error",
]


def parse_seeds(text: str) -> list[int]:
    """'1-5' -> [1..5]; '3,7,9' -> [3, 7, 9]."""
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",")]


def run_one(config: dict) -> list[dict]:
    cmd = [sys.executable, "main.py", "--json", "--players", *config["players"]]
    cmd += ["--seed", str(config["seed"]), "-T", str(config["days"])]
    cmd += ["-M", str(config["memory"]), "-S", str(config["lifetime"])]
    cmd += ["-J", str(config["initial"])]
    cmd += ["--max_population", str(config["cap"])]
    if config["map"]:
        cmd += ["--map_path", config["map"]]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout)
    rows = []
    for name, g in result["groups"].items():
        row = {k: g.get(k) for k in COLUMNS}
        row.update(
            group=name,
            **{
                k: config[k]
                for k in ("seed", "memory", "lifetime", "initial", "days", "map")
            },
        )
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--players", nargs="+", default=["7"])
    p.add_argument("--seeds", default="1-10")
    p.add_argument("--memory", nargs="+", type=int, default=[8, 16, 24, 1024])
    p.add_argument("--lifetime", nargs="+", type=float, default=[3.0])
    p.add_argument("-J", "--initial", nargs="+", type=int, default=[10])
    p.add_argument("--days", type=int, default=1800)
    p.add_argument("--cap", type=int, default=2000)
    p.add_argument(
        "--maps", nargs="*", default=[""], help="map JSON paths ('' = random)"
    )
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    configs = [
        {
            "players": args.players,
            "seed": s,
            "memory": m,
            "lifetime": life,
            "initial": j,
            "days": args.days,
            "cap": args.cap,
            "map": mp,
        }
        for s, m, life, j, mp in itertools.product(
            parse_seeds(args.seeds), args.memory, args.lifetime, args.initial, args.maps
        )
    ]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"eval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(run_one, configs), 1):
            rows.extend(batch)
            print(f"\r{i}/{len(configs)} runs", end="", file=sys.stderr)
    print(file=sys.stderr)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    print(f"wrote {path}")


def summarize(rows: list[dict]) -> None:
    """Median final population and 10J day per group and memory size."""
    from statistics import median

    keys = sorted({(r["group"], r["memory"]) for r in rows})
    print(
        f"{'group':10} {'M':>5} {'runs':>5} {'extinct':>8} {'med final':>10} {'med 10J day':>12}"
    )
    for group, mem in keys:
        rs = [r for r in rows if r["group"] == group and r["memory"] == mem]
        extinct = sum(r["final_population"] == 0 for r in rs)
        tenj = [
            r["day_reached_10J"] if r["day_reached_10J"] is not None else 99999
            for r in rs
        ]
        print(
            f"{group:10} {mem:>5} {len(rs):>5} {extinct:>8} "
            f"{median(r['final_population'] for r in rs):>10} {median(tenj):>12}"
        )


if __name__ == "__main__":
    main()
