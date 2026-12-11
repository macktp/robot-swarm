#!/usr/bin/env python3
"""Compare routing strategies on BIG_ORDER-style instances, order by order.

Each order is routed independently from the same start cell with every pallet full, so
the numbers compare route quality only (no stock effects, no carry-over of positions).

    python tools/compare_routing.py data/BIG_ORDER.txt --orders 100 --hk-trials 30

Reports, per strategy, the mean true grid travel (moves) per order:
  v0          items in order-line order, each from the nearest pallet (v0 dispatcher)
  seed        aisle-DP visit order on the seed assignment (floor-distance heuristic)
  seed+LS     aisle-DP visit order after local search over pallet assignments
and, on random sub-orders small enough for exact search, the gap between seed+LS and the
exact optimum (Held-Karp over SKU subsets x pallet choice, true grid distances).
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from warehouse.layout import AisleLayout  # noqa: E402
from warehouse.planner import StaticGridPlanner  # noqa: E402
from warehouse.problem import load_problem  # noqa: E402
from warehouse.router import AisleRouter  # noqa: E402


# Travel of the v0 policy for one order (baseline).
def v0_travel(router, start, order, stock):
    """Travel of the v0 policy: items in list order, nearest stocked pallet each time."""
    pos, total = start, 0
    left = list(stock)
    for sku in order:
        best = None
        for p in router.pallets_by_sku[sku]:
            if left[p] <= 0:
                continue
            d = router.dist(pos, router.stand(p))
            if best is None or d < best[0]:
                best = (d, p)
        d, p = best
        left[p] -= 1
        total += d
        pos = router.stand(p)
    return total + router.dist_to_fulfill(pos)


# Exact optimum for a small sub-order (Held-Karp over SKUs x pallets).
def exact_travel(router, start, skus):
    """Exact optimum: visit one pallet of each SKU in some order, then the fulfillment row."""
    cands = [router.pallets_by_sku[s] for s in skus]
    n = len(skus)
    stands = {p: router.stand(p) for c in cands for p in c}
    INF = float("inf")
    dp = [dict() for _ in range(1 << n)]
    for i, c in enumerate(cands):
        for p in c:
            dp[1 << i][p] = router.dist(start, stands[p])
    for mask in range(1, 1 << n):
        for p, cost in dp[mask].items():
            for i, c in enumerate(cands):
                if mask & (1 << i):
                    continue
                nm = mask | (1 << i)
                row = dp[nm]
                for q in c:
                    v = cost + router.dist(stands[p], stands[q])
                    if v < row.get(q, INF):
                        row[q] = v
    return min(cost + router.dist_to_fulfill(stands[p]) for p, cost in dp[(1 << n) - 1].items())


# Command-line entry point.
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--orders", type=int, default=100, help="number of orders to route")
    ap.add_argument("--start", default="14,0", help="start cell x,y for every order")
    ap.add_argument("--hk-trials", type=int, default=30)
    ap.add_argument("--hk-size", type=int, default=10, help="SKUs per sub-order for the exact comparison")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    problem = load_problem(args.instance)
    parked = {problem.robot_starts[r] for r in range(1, problem.num_robots)}
    planner = StaticGridPlanner(problem.width, problem.height, {p.pos for p in problem.pallets} | parked)
    layout = AisleLayout.from_problem(problem, planner)
    full = [problem.capacities[p.sku] for p in problem.pallets]
    start = tuple(int(v) for v in args.start.split(","))
    with_ls = AisleRouter(problem, layout, planner, local_search=True)
    seed_only = AisleRouter(problem, layout, planner, local_search=False)

    rows = []
    t_seed = t_ls = 0.0
    evals = []
    for order in problem.orders[: args.orders]:
        demand = Counter(order)
        t = time.perf_counter()
        r_seed = seed_only.route(start, demand, full)
        t_seed += time.perf_counter() - t
        t = time.perf_counter()
        r_ls = with_ls.route(start, demand, full)
        t_ls += time.perf_counter() - t
        evals.append(r_ls.evaluations)
        rows.append((v0_travel(with_ls, start, order, full), r_seed.travel, r_ls.travel,
                     r_seed.model_cost, r_ls.model_cost, len(order), len(demand)))

    n = len(rows)
    mean = lambda k: statistics.mean(r[k] for r in rows)
    print(f"{n} orders from start {start}, all pallets full")
    print(f"  items/order {mean(5):.1f}, distinct SKUs/order {mean(6):.1f}")
    print(f"  mean travel per order (true grid moves):")
    print(f"    v0 (per item, list order)  {mean(0):8.1f}")
    print(f"    seed + aisle DP            {mean(1):8.1f}   (model cost {mean(3):.1f})")
    print(f"    seed + LS + aisle DP       {mean(2):8.1f}   (model cost {mean(4):.1f})")
    print(f"  local search gain over seed: {100 * (1 - mean(2) / mean(1)):.1f}% travel")
    print(f"  routing time per order: seed {t_seed / n:.2f}s, seed+LS {t_ls / n:.2f}s "
          f"(mean {statistics.mean(evals):.0f} DP solves)")
    per_order_turns = lambda travel: travel + mean(5) + 1
    print(f"  single-robot turns per order (travel + picks + fulfill): "
          f"v0 {per_order_turns(mean(0)):.0f}, v1 {per_order_turns(mean(2)):.0f}")

    if args.hk_trials:
        rng = random.Random(args.seed)
        gaps = []
        t = time.perf_counter()
        for _ in range(args.hk_trials):
            order = rng.choice(problem.orders)
            skus = rng.sample(sorted(set(order)), min(args.hk_size, len(set(order))))
            demand = Counter({s: 1 for s in skus})
            routed = with_ls.route(start, demand, full).travel
            exact = exact_travel(with_ls, start, skus)
            gaps.append((routed - exact) / exact)
        print(f"\nexact comparison: {args.hk_trials} random sub-orders of {args.hk_size} SKUs "
              f"({time.perf_counter() - t:.0f}s)")
        print(f"  gap of seed+LS over exact optimum: mean {100 * statistics.mean(gaps):.1f}%, "
              f"median {100 * statistics.median(gaps):.1f}%, max {100 * max(gaps):.1f}%, "
              f"optimal in {sum(g == 0 for g in gaps)}/{len(gaps)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
