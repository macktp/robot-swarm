#!/usr/bin/env python3
"""Independent replay of a submission file against a worklist file.

Written from the spec only; it shares no code with the solver package, so the two act as
checks on each other. It reports the first rule violation (if any), the score, and a
per-robot time breakdown by action type, plus by task label when a task log is given.

    python tools/replay.py BIG_ORDER.txt moves.txt [--task-log tasks.txt]

Semantics (confirmed on the official testbench unless noted):
  * all actions in a timestep see the start-of-timestep state (adjacency for picks, docks
    and moves; the fulfillment-row check);
  * no two entities (robots or pallets) may end the timestep on the same square; swaps and
    following into a vacated cell are legal for robots, and between a robot and a pallet;
  * a docked pallet may NOT move into a square that another robot's docked pallet leaves in the
    same timestep (this includes swaps). The official simulator updates its pallet grid robot by
    robot in file order, so the entering pallet can vanish from the grid; it fails later with
    "no pallet at undock target". Robots may follow robots or pallets.
  * picks happen before refills; refill happens at the end of the timestep for every pallet
    docked to a robot standing on the bottom row.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict

WIDTH, HEIGHT = 60, 40
ACTIONS = ("move", "pick", "dock", "undock", "fulfill")


class ReplayError(Exception):
    pass


# Reads a whitespace-separated integer file, comments stripped.
def read_ints(path):
    rows = []
    with open(path) as fh:
        for raw in fh:
            body = raw.split("#", 1)[0].split()
            if body:
                rows.append([int(t) for t in body])
    return rows


# Parses the worklist file (independently of the solver's parser).
def parse_instance(path):
    rows = read_ints(path)
    i = 0

    # Next integer line.
    def take():
        nonlocal i
        row = rows[i]
        i += 1
        return row

    robots = [tuple(take()) for _ in range(take()[0])]
    caps = [take()[0] for _ in range(take()[0])]
    pallets = [tuple(take()) for _ in range(take()[0])]
    orders = [tuple(take()) for _ in range(take()[0])]
    return robots, caps, pallets, orders


# Parses and sanity-checks the submission file's format and ordering.
def parse_moves(path):
    moves = []
    last_t = -1
    seen = set()
    with open(path) as fh:
        for lineno, raw in enumerate(fh, start=1):
            parts = raw.split()
            if not parts:
                continue
            if len(parts) != 5 or parts[2] not in ACTIONS:
                raise ReplayError(f"line {lineno}: malformed: {raw.rstrip()!r}")
            t, rid, x, y = int(parts[0]), int(parts[1]), int(parts[3]), int(parts[4])
            if t < last_t:
                raise ReplayError(f"line {lineno}: timestep {t} after {last_t}")
            if (t, rid) in seen:
                raise ReplayError(f"line {lineno}: second action for robot {rid} at timestep {t}")
            seen.add((t, rid))
            last_t = t
            moves.append((t, rid, parts[2], (x, y)))
    return moves


# Whether two cells are orthogonal neighbours.
def adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


class Simulation:
    # Initial simulation state from the instance.
    def __init__(self, robots, caps, pallets, orders):
        self.rpos = list(robots)
        self.storage = [Counter() for _ in robots]
        self.docked = [set() for _ in robots]
        self.ppos = [(x, y) for x, y, _ in pallets]
        self.psku = [s for _, _, s in pallets]
        self.pcap = [caps[s] for s in self.psku]
        self.pcount = list(self.pcap)
        self.powner = [None] * len(pallets)
        self.occ = {}
        for i, p in enumerate(self.rpos):
            self._place(p, ("R", i))
        for j, p in enumerate(self.ppos):
            self._place(p, ("P", j))
        self.open = Counter(tuple(sorted(o)) for o in orders)
        self.remaining = len(orders)
        self.last_fulfill_t = None

    # Puts an entity on the initial grid, rejecting overlaps.
    def _place(self, cell, ent):
        if cell in self.occ:
            raise ReplayError(f"initial overlap at {cell}")
        self.occ[cell] = ent

    # Index of the pallet on a cell, if any.
    def pallet_at(self, cell):
        ent = self.occ.get(cell)
        return ent[1] if ent and ent[0] == "P" else None

    # Validates and applies one timestep's actions.
    def step(self, t, acts):
        # Raises a ReplayError for the given robot.
        def fail(rid, msg):
            raise ReplayError(f"timestep {t}, robot {rid}: {msg}")

        picks = Counter()
        fulfills = Counter()
        docks, undocks, moves = [], [], []
        for rid, kind, target in acts:
            if not 0 <= rid < len(self.rpos):
                fail(rid, "unknown robot")
            pos = self.rpos[rid]
            if kind == "fulfill":
                if pos[1] != 0:
                    fail(rid, f"fulfill off row 0 (at {pos})")
                key = tuple(sorted(self.storage[rid].elements()))
                fulfills[key] += 1
                if not key or fulfills[key] > self.open[key]:
                    fail(rid, "storage does not exactly match an unfulfilled order")
                continue
            x, y = target
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                fail(rid, f"target {target} out of bounds")
            if kind == "move":
                if not adjacent(pos, target):
                    fail(rid, f"move {pos} -> {target} not adjacent")
                moves.append((rid, (x - pos[0], y - pos[1])))
                continue
            pid = self.pallet_at(target)
            if pid is None:
                fail(rid, f"no pallet at {target}")
            if kind == "pick":
                if not adjacent(pos, target):
                    fail(rid, f"pick from non-adjacent {target}")
                picks[pid] += 1
                if picks[pid] > self.pcount[pid]:
                    fail(rid, f"pallet {pid} has only {self.pcount[pid]} item(s)")
            elif kind == "dock":
                if not adjacent(pos, target):
                    fail(rid, f"dock with non-adjacent {target}")
                if self.powner[pid] is not None:
                    fail(rid, f"pallet {pid} already docked to robot {self.powner[pid]}")
                docks.append((rid, pid))
            else:  # undock
                if self.powner[pid] != rid:
                    fail(rid, f"pallet {pid} is not docked to this robot")
                undocks.append((rid, pid))

        # Moving units (robot plus docked pallets) translate together; afterwards no two
        # entities may share a cell.
        planned = []
        for rid, (dx, dy) in moves:
            old = [("R", rid, self.rpos[rid])] + [("P", p, self.ppos[p]) for p in self.docked[rid]]
            for _, _, (cx, cy) in old:
                nc = (cx + dx, cy + dy)
                if not (0 <= nc[0] < WIDTH and 0 <= nc[1] < HEIGHT):
                    fail(rid, f"footprint would leave the grid at {nc}")
            planned.append((rid, old, dx, dy))
        moving_pallets = {c: (ident, (c[0] + dx, c[1] + dy), rid)
                          for rid, old, dx, dy in planned for kind, ident, c in old if kind == "P"}
        for start, (ident, end, rid) in moving_pallets.items():
            other = moving_pallets.get(end)
            if other is not None and other[2] != rid:
                fail(rid, f"pallet {ident} moves into {end}, which pallet {other[0]} of robot "
                          f"{other[2]} leaves this timestep")
        final = dict(self.occ)
        for _, old, _, _ in planned:
            for _, _, c in old:
                del final[c]
        for rid, old, dx, dy in planned:
            for kind, ident, (cx, cy) in old:
                nc = (cx + dx, cy + dy)
                if nc in final:
                    fail(rid, f"{'robot' if kind == 'R' else 'pallet'} {ident} would end the "
                              f"timestep on {nc}, together with {final[nc]}")
                final[nc] = (kind, ident)

        # Apply: picks, fulfills, dock changes, moves, refills.
        for rid, kind, target in acts:
            if kind == "pick":
                pid = self.pallet_at(target)
                self.pcount[pid] -= 1
                self.storage[rid][self.psku[pid]] += 1
            elif kind == "fulfill":
                key = tuple(sorted(self.storage[rid].elements()))
                self.open[key] -= 1
                self.storage[rid].clear()
                self.remaining -= 1
                self.last_fulfill_t = t
        for rid, pid in docks:
            self.powner[pid] = rid
            self.docked[rid].add(pid)
        for rid, pid in undocks:
            self.powner[pid] = None
            self.docked[rid].discard(pid)
        for _, old, _, _ in planned:
            for _, _, c in old:
                del self.occ[c]
        for rid, old, dx, dy in planned:
            for kind, ident, (cx, cy) in old:
                nc = (cx + dx, cy + dy)
                self.occ[nc] = (kind, ident)
                if kind == "R":
                    self.rpos[ident] = nc
                else:
                    self.ppos[ident] = nc
        for rid, pos in enumerate(self.rpos):
            if pos[1] == HEIGHT - 1:
                for pid in self.docked[rid]:
                    self.pcount[pid] = self.pcap[pid]


# Reads the solver's task-label sidecar file.
def read_task_log(path):
    labels = {}
    with open(path) as fh:
        for raw in fh:
            parts = raw.split()
            if len(parts) == 3:
                labels[(int(parts[0]), int(parts[1]))] = parts[2]
    return labels


# Prints one per-robot time breakdown.
def print_table(title, rows_by_robot, columns, horizon):
    print(f"\n{title} (horizon {horizon} timesteps)")
    header = "robot " + " ".join(f"{c:>17}" for c in columns)
    print(header)
    for rid in sorted(rows_by_robot):
        counts = rows_by_robot[rid]
        cells = [f"{counts.get(c, 0):>8} {100 * counts.get(c, 0) / horizon:>7.1f}%" for c in columns]
        print(f"{rid:>5} " + " ".join(cells))


# Command-line entry point; returns 0 if the submission is valid.
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("instance")
    ap.add_argument("moves")
    ap.add_argument("--task-log")
    args = ap.parse_args(argv)

    robots, caps, pallets, orders = parse_instance(args.instance)
    sim = Simulation(robots, caps, pallets, orders)
    try:
        moves = parse_moves(args.moves)
        by_t = defaultdict(list)
        for t, rid, kind, target in moves:
            by_t[t].append((rid, kind, target))
        for t in sorted(by_t):
            sim.step(t, by_t[t])
    except ReplayError as err:
        print(f"INVALID: {err}")
        return 1

    horizon = (moves[-1][0] + 1) if moves else 0
    total_items = sum(len(o) for o in orders)
    lower = math.ceil((total_items + len(orders)) / len(robots))
    print(f"VALID: {len(moves)} actions over {horizon} timesteps")
    print(f"orders fulfilled: {len(orders) - sim.remaining}/{len(orders)}")
    if sim.remaining == 0:
        print(f"SCORE: {sim.last_fulfill_t + 1} timesteps (last fulfill at timestep {sim.last_fulfill_t})")
    print(f"lower bound (all robots picking or fulfilling every turn): {lower}")

    if horizon:
        per_action = {rid: Counter() for rid in range(len(robots))}
        for _, rid, kind, _ in moves:
            per_action[rid][kind] += 1
        for rid, counts in per_action.items():
            counts["idle"] = horizon - sum(counts.values())
        print_table("Time by action", per_action, list(ACTIONS) + ["idle"], horizon)

        if args.task_log:
            labels = read_task_log(args.task_log)
            per_task = {rid: Counter() for rid in range(len(robots))}
            for t, rid, kind, _ in moves:
                if (t, rid) not in labels:
                    per_task[rid]["unlabelled"] += 1
            for (t, rid), label in labels.items():  # includes deliberate waits (no action)
                if t < horizon:
                    per_task[rid][label] += 1
            names = sorted({k for c in per_task.values() for k in c})
            for rid, counts in per_task.items():
                counts["idle"] = horizon - sum(counts.values())
            print_table("Time by task", per_task, names + ["idle"], horizon)
    return 0


if __name__ == "__main__":
    sys.exit(main())
