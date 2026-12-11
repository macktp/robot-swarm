"""Command-line entry point.

    python run.py data/BIG_ORDER.txt --out moves.txt --task-log tasks.txt

Output files are always written, including when the run stops on an error, so a partial
movelist can be inspected or replayed.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from .checker import MoveListError
from .dispatcher import OrderPolicy, RestockPolicy
from .problem import load_problem
from .scheduler import Scheduler
from .spacetime import PlanningError


# Parses --route-polish: "off" (no polishing, -1) or a number of random restarts (0 or more).
def _polish_arg(text: str) -> int:
    if text.lower() == "off":
        return -1
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("use 'off' or a number of restarts (0 or more)")
    return value


# Called by main to define the command-line options.
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="warehouse", description="Warehouse robot-swarm solver.")
    parser.add_argument("instance", help="worklist file, e.g. data/BIG_ORDER.txt")
    r, o = RestockPolicy(), OrderPolicy()
    g = parser.add_argument_group("restocking")
    g.add_argument("--restock-reorder", type=float, default=r.reorder,
                   help=f"reorder point, in multiples of a SKU's mean line quantity (default {r.reorder})")
    g.add_argument("--restock-window", type=int, default=r.window,
                   help=f"a restock mission also takes pallets due within this many pending orders (default {r.window})")
    g.add_argument("--restock-rounds", type=int, default=r.max_rounds,
                   help=f"most refills chained into one mission (default {r.max_rounds})")
    g.add_argument("--restock-fill-cap", type=float, default=r.fill_cap,
                   help=f"never refill a pallet fuller than this fraction (default {r.fill_cap})")
    g.add_argument("--max-restockers", type=int, default=r.max_restockers,
                   help=f"most robots on restock missions at once (default {r.max_restockers})")
    g.add_argument("--endgame-orders", type=int, default=r.endgame_orders,
                   help=f"with fewer pending orders, restock only for blocked orders (default {r.endgame_orders})")
    g = parser.add_argument_group("orders and routing")
    g.add_argument("--choice-window", type=int, default=o.choice_window,
                   help="choose each order among the first K servable pending orders by start position "
                        f"(default {o.choice_window}; 1 = list order)")
    g.add_argument("--congestion-weight", type=float, default=o.congestion_weight,
                   help="order-choice penalty per other robot's reservation near a candidate's pick cells "
                        f"(default {o.congestion_weight})")
    g.add_argument("--balance-fraction", type=float, default=o.balance_fraction,
                   help="with at most this fraction of orders left, take the longest remaining order first "
                        f"(default {o.balance_fraction}; 0 turns it off)")
    g.add_argument("--route-polish", type=_polish_arg, nargs="?", const=0, default=0, metavar="RESTARTS|off",
                   help="polish every order route by local search (on by default, 0 random restarts); "
                        "a number adds that many random restarts; 'off' turns polishing off")
    g.add_argument("--no-row0-picking", action="store_true",
                   help="don't pick from the fulfillment row (row-0 picking is on by default)")
    g = parser.add_argument_group("relocation")
    g.add_argument("--reserve-min-gain", type=int, default=8,
                   help="move a reserve closer only if its detour shrinks by this many moves (default 8)")
    g.add_argument("--seed", type=int, default=None,
                   help="evaluation only: break ties in the relocation matching randomly (default: none)")
    g = parser.add_argument_group("output")
    g.add_argument("--progress-every", type=int, default=1000,
                   help="print a progress line every N turns; 0 turns it off (default 1000)")
    g.add_argument("--out", default="moves.txt", help="movelist (submission) output path (default moves.txt)")
    g.add_argument("--task-log", default="tasks.txt", help="task-label sidecar output path (default tasks.txt)")
    return parser


# Entry point for run.py and `python -m warehouse`; returns the process exit code
# (0: all orders fulfilled, 2: stuck with orders unservable, 3: solver bug or deadlock).
def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    problem = load_problem(args.instance)
    policy = RestockPolicy(reorder=args.restock_reorder, window=args.restock_window,
                           max_rounds=args.restock_rounds, fill_cap=args.restock_fill_cap,
                           max_restockers=args.max_restockers, endgame_orders=args.endgame_orders)
    order_policy = OrderPolicy(choice_window=args.choice_window, congestion_weight=args.congestion_weight,
                               balance_fraction=args.balance_fraction)
    scheduler = Scheduler(problem, policy=policy, order_policy=order_policy,
                          row0_picking=not args.no_row0_picking, route_polish=args.route_polish,
                          reserve_min_gain=args.reserve_min_gain, seed=args.seed,
                          progress_every=args.progress_every)
    started = time.perf_counter()
    exit_code = 0
    try:
        result = scheduler.run()
        print(f"{result.reason}: {result.orders_fulfilled}/{result.orders_total} orders fulfilled "
              f"in {result.turns} turns; {result.orders_pending} never assigned")
        ds = result.dispatch
        print(f"restocking: {ds.missions} missions, {ds.rounds} refills, {ds.pallets_restocked} pallets, "
              f"{ds.items_restocked} items, {ds.cancelled} cancelled")
        print(f"relocation: {scheduler.relocation_moves} pallets moved ({scheduler.reserve_moves} reserves) "
              f"in {scheduler.relocation_turns} turns")
        ps = result.planning
        print(f"planning: {ps.legs} legs, {ps.search_failures} search failures, "
              f"{ps.fallback_waits} fallback waits, {ps.backtracks} backtracks, {ps.expansions} A* expansions")
        if result.reason.startswith("stuck"):
            exit_code = 2
        elif result.orders_fulfilled < result.orders_total:
            exit_code = 3
    except (MoveListError, PlanningError) as err:
        print(f"ERROR (solver bug or deadlock): {err}", file=sys.stderr)
        exit_code = 3
    finally:
        scheduler.log.write_movelist(args.out)
        scheduler.log.write_task_log(args.task_log)
        print(f"wrote {len(scheduler.log)} actions to {args.out} and {args.task_log} "
              f"({time.perf_counter() - started:.1f}s)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
