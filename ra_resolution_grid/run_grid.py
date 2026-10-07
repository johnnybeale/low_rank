#!/usr/bin/env python3
"""Resolution x number-of-delays and resolution x activation grids, with
realistic measurement errors, 10 replicates per point.

Every (grid point, replicate) is one task with a fixed index.  A SLURM array
job runs --tasks-per-job consecutive tasks (by default the 10 replicates of one
grid point, so the structure factors for that resolution are computed once).
Each task writes results/<grid>/<task>.json; finished tasks are skipped, so the
array can simply be resubmitted after a failure or timeout.

Usage:
  python run_grid.py --list                    # print the task table and counts
  python run_grid.py --job 0                   # run array element 0 (tasks 0..9)
  python run_grid.py --task 123                # run one task
  python run_grid.py --job $SLURM_ARRAY_TASK_ID   (what submit_ra.sh does)
"""
import argparse
import json
import os
import platform
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PM = os.path.join(HERE, "pdb_modelling")
sys.path.insert(0, PM)
sys.path.insert(0, HERE)

RESOLUTIONS = [1.5, 1.8, 2.0, 2.3, 2.6, 3.0]
DELAYS = [6, 7, 8, 9, 10, 12, 15, 20, 28, 40]
ACTIVATIONS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
SEEDS = list(range(10))
BASE = dict(n_delays=28, f=0.3, dmin=1.5, noise=True)
RESULTS = os.path.join(HERE, "results")


def task_table():
    """Deterministic list of (grid, params, seed); index = task id."""
    tasks = []
    for d in RESOLUTIONS:
        for n in DELAYS:
            for s in SEEDS:
                tasks.append(("res_x_delays", {**BASE, "dmin": d, "n_delays": n}, s))
    for d in RESOLUTIONS:
        for f in ACTIVATIONS:
            for s in SEEDS:
                tasks.append(("res_x_activation", {**BASE, "dmin": d, "f": f}, s))
    return tasks


def out_path(i, grid):
    return os.path.join(RESULTS, grid, f"task_{i:05d}.json")


def run_task(i, tasks):
    grid, params, seed = tasks[i]
    path = out_path(i, grid)
    if os.path.exists(path):
        print(f"task {i}: already done", flush=True)
        return
    import sweep  # imported here so --list works without the scientific stack
    t0 = time.time()
    try:
        res = sweep.run_point(params, seed=seed)
        status = "ok"
    except Exception as e:  # noqa: BLE001 -- record and continue with the next task
        res, status = dict(error=repr(e)), "failed"
    res.update(task=i, grid=grid, seed=seed, **params, status=status,
               runtime_s=round(time.time() - t0, 1), host=socket.gethostname(),
               python=platform.python_version())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, default=float)
    os.replace(tmp, path)                     # atomic: no half-written results
    msg = (f"life {res['life_err_pct']:.1f}% pop {res['pop_err']:.3f} dmap {res['dmap_cc']:.3f} "
           f"S/N {res.get('snr_dF', float('nan')):.2f}") if status == "ok" else res["error"]
    print(f"task {i} [{grid} {params} seed {seed}] {status} in {res['runtime_s']:.0f} s: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--task", type=int)
    ap.add_argument("--job", type=int, help="array element; runs tasks job*K .. job*K+K-1")
    ap.add_argument("--tasks-per-job", type=int, default=len(SEEDS))
    a = ap.parse_args()
    tasks = task_table()
    K = a.tasks_per_job
    n_jobs = (len(tasks) + K - 1) // K
    if a.list:
        done = sum(os.path.exists(out_path(i, g)) for i, (g, _, _) in enumerate(tasks))
        print(f"{len(tasks)} tasks, {done} done; {n_jobs} array jobs of {K} tasks "
              f"(sbatch --array=0-{n_jobs - 1})")
        for j in range(0, len(tasks), K):
            g, p, _ = tasks[j]
            print(f"  job {j // K:4d}: tasks {j}-{min(j + K, len(tasks)) - 1}  {g}  "
                  f"dmin {p['dmin']}  delays {p['n_delays']}  f {p['f']}")
        return
    if a.task is not None:
        run_task(a.task, tasks)
    elif a.job is not None:
        for i in range(a.job * K, min((a.job + 1) * K, len(tasks))):
            run_task(i, tasks)
    else:
        ap.error("give --list, --task or --job")


if __name__ == "__main__":
    main()
