"""Robot scenario on a chosen backend. Saves a CSV log, a summary and a GIF.

Simulated (fast, no account):
    python3 examples/robot_demo.py --backend simulated

Cloud QPU (IBM Open Plan, needs the saved IBM account on this machine):
    python3 examples/robot_demo.py --backend ibm --ibm-name ibm_fez --duration 240 --batch 1

Hardware jobs take far longer than a simulated one, so the hardware run must last long enough
for results to arrive. A result that arrives after its deadline is discarded, and the robots
keep the greedy plan, which the summary reports as "late results".

The GIF is an illustration of the plans the robots acted on: each robot moves from its position
at the request toward the waypoint it was assigned, over one batch. It is not a physics model.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from quantum_ros.backends.simulator import SimulatedBackend  # noqa: E402
from quantum_ros.gate import Queue  # noqa: E402
from quantum_ros.planner import AsyncPlanner  # noqa: E402
from quantum_ros.problem import Instance, greedy, is_valid, optimum, total_cost  # noqa: E402

TICK_S = 0.05  # 20 Hz control loop
N_ROBOTS = 3
COLORS = ["tab:blue", "tab:orange", "tab:green"]


def make_scenario(seed: int, count: int):
    """List of (robot positions, waypoint positions, Instance) for each request."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        robots = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(N_ROBOTS)]
        waypoints = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(N_ROBOTS)]
        costs = tuple(tuple(math.dist(r, w) for w in waypoints) for r in robots)
        out.append((robots, waypoints, Instance(costs)))
    return out


def make_backend(args):
    if args.backend == "simulated":
        return SimulatedBackend(latency_s=args.sim_latency, shots=128, seed=args.seed)
    from quantum_ros.backends.ibm_runtime import IBMRuntimeBackend

    return IBMRuntimeBackend(backend_name=args.ibm_name, shots=args.shots, reps=1)


def run(args):
    scenario = make_scenario(args.seed, args.requests)
    backend = make_backend(args)
    if args.backend == "ibm":
        # Train each instance's angles before the live loop. Training inside submit() would
        # block the robots for minutes and make every result miss its deadline.
        for i, (_, _, inst) in enumerate(scenario):
            print(f"training angles for request {i} (cached ones are instant)...", flush=True)
            backend.precompute(inst)
    planner = AsyncPlanner(backend, batch_duration_s=args.batch, queue=Queue.PARALLEL)
    out_dir = ROOT / "results" / f"robot_demo_{args.backend}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []  # one per tick: what the robots acted on
    request_times = []
    decisions = []  # one per request: how the planner chose to run it
    t, k, next_request = 0.0, 0, 0.0
    current = 0
    # Simulated backend: time advances in steps. Hardware: time is the wall clock, so that
    # real job latency and the planner's deadlines mean what they do on the robot.
    live = args.backend == "ibm"
    start_wall = time.monotonic()
    while t <= args.duration + 1e-9:
        if live:
            t = time.monotonic() - start_wall
        if k < len(scenario) and t + 1e-9 >= next_request:
            planner.request(scenario[k][2], now=t)
            request_times.append(t)
            d = planner.decision
            decisions.append({"request": k, "t_s": round(t, 2), "mode": str(d.mode),
                              "lookahead": d.lookahead, "deadline_in_s": round(planner._pending.deadline - t, 2)
                              if planner._pending else None})
            current = k
            k += 1
            next_request += args.request_every
        plan = planner.tick(now=t)
        inst = scenario[current][2]
        best = total_cost(inst, optimum(inst))
        rows.append({
            "t_s": round(t, 3),
            "request": current,
            "source": plan.source,
            "assignment": " ".join(str(a) for a in plan.assignment),
            "plan_cost": round(plan.cost, 6),
            "optimum_cost": round(best, 6),
            "greedy_cost": round(total_cost(inst, greedy(inst)), 6),
            "valid": is_valid(inst, plan.assignment),
        })
        if live:
            time.sleep(TICK_S)  # keep the 20 Hz control rate
        else:
            t += TICK_S

    with open(out_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    quantum = [r for r in rows if r["source"] == "quantum"]
    summary = {
        "backend": args.backend,
        "ibm_device": args.ibm_name if args.backend == "ibm" else None,
        "seed": args.seed,
        "requests": len(scenario),
        "duration_s": args.duration,
        "batch_s": args.batch,
        "ticks": len(rows),
        "all_plans_valid": all(r["valid"] for r in rows),
        "plans_applied": {"greedy": sum(r["source"] == "greedy" for r in rows), "quantum": len(quantum)},
        "late_results_discarded": len(planner.late_results),
        "mean_gap_to_optimum": round(sum(r["plan_cost"] - r["optimum_cost"] for r in rows) / len(rows), 4),
        "mean_greedy_gap_to_optimum": round(sum(r["greedy_cost"] - r["optimum_cost"] for r in rows) / len(rows), 4),
        "quantum_plans_at_optimum": sum(abs(r["plan_cost"] - r["optimum_cost"]) < 1e-9 for r in quantum),
        "observed_latencies_s": [round(x, 2) for x in planner.monitor.samples],
        "decisions": decisions,
        "results": planner.results_log,
    }
    if args.backend == "ibm":
        summary["ibm_job_timings"] = backend.job_timings
    if args.backend == "ibm":
        summary["qpu_budget_remaining_s"] = round(backend.remaining_budget_s(), 2)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_gif(out_dir / "robot_demo.gif", scenario, rows, request_times, args)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_dir}")


def make_gif(path: Path, scenario, rows, request_times, args):
    step = max(1, int(round(max(0.25, args.duration / 200) / TICK_S)))
    frames = rows[::step]
    fig, ax = plt.subplots(figsize=(6, 6))

    def draw(i):
        ax.clear()
        row = frames[i]
        k = row["request"]
        robots, waypoints, _ = scenario[k]
        assign = [int(x) for x in row["assignment"].split()]
        start_t = request_times[k]
        frac = min(1.0, max(0.0, (row["t_s"] - start_t) / args.batch))
        for w, (x, y) in enumerate(waypoints):
            ax.plot(x, y, marker="*", markersize=16, color="black")
            ax.annotate(f"W{w}", (x, y), textcoords="offset points", xytext=(8, 8))
        for r, (sx, sy) in enumerate(robots):
            wx, wy = waypoints[assign[r]]
            x, y = sx + (wx - sx) * frac, sy + (wy - sy) * frac
            ax.plot([x, wx], [y, wy], linestyle=":", color=COLORS[r], alpha=0.6)
            ax.plot(x, y, marker="o", markersize=12, color=COLORS[r])
            ax.annotate(f"R{r}", (x, y), textcoords="offset points", xytext=(-14, -14), color=COLORS[r])
        ax.set_xlim(-1, 11)
        ax.set_ylim(-1, 11)
        ax.set_aspect("equal")
        ax.set_title(
            f"t = {row['t_s']:.1f} s  request {k}\n"
            f"plan: {row['source']}  cost {row['plan_cost']:.2f}  optimum {row['optimum_cost']:.2f}",
            fontsize=10,
        )

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=125)
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["simulated", "ibm"], default="simulated")
    p.add_argument("--ibm-name", default="ibm_fez")
    p.add_argument("--shots", type=int, default=512)
    p.add_argument("--requests", type=int, default=5)
    p.add_argument("--request-every", type=float, default=1.0, help="seconds between requests")
    p.add_argument("--duration", type=float, default=6.0, help="scenario length in seconds")
    p.add_argument("--batch", type=float, default=1.0, help="batch duration T in seconds")
    p.add_argument("--sim-latency", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=2)
    run(p.parse_args())


if __name__ == "__main__":
    main()
