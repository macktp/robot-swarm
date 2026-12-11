"""Restock missions: which pallets a robot fetches, how it docks them, and in what order.

Docking geometry. A pallet docks on the side of the robot it is on, and keeps that offset.
A pallet can be docked from any free cell beside it, as WEST (offset (-1, 0)), EAST (1, 0) or
NORTH (0, -1) of the robot. For rack pallets this means: from the pick lane (W or E), and, for
a block's bottom row, also from the cross aisle below (N). For forward-area pallets: from the
lane below (N), and W/E from a gap column.
The SOUTH side is never used: a robot carrying a pallet south of it cannot stand on the
restock row (the pallet would be off the grid), so the pallet could never be refilled.
So a robot carries at most three pallets at a time, one per side W, E, N, and every pallet
goes back to its own slot (the warehouse layout stays fixed).

Chained missions. A mission is a chain of rounds. Each round is a batch of up to three
pallets that are refilled together. After a refill, the robot returns that round's pallets
while already docking the next round's (a pickup must wait only until its side is free), then
refills again, and so on; after the last refill it returns the last round and goes to rest.
"""

from __future__ import annotations

from itertools import permutations
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

from .geometry import Cell
from .planner import StaticGridPlanner
from .problem import Problem
from .spacetime import MissionPallet, Offset

WEST, EAST, NORTH = (-1, 0), (1, 0), (0, -1)
MAX_PALLETS = 3
PIGGYBACK_RADIUS = 20  # max grid distance between docking poses of pallets in one round
LOCAL_RADIUS = 25  # later rounds prefer pallets within this distance of the previous round
ZONE_WIDTH = 8  # column band width of a "zone" (concurrent restockers work in different zones)

Op = Tuple[str, Optional[MissionPallet]]  # ("dock"|"undock"|"move"|"park", m) or ("refill", None)


class RestockPlanner:
    # One planner per run (rebuilt after relocation). `positions` maps a pallet id to its
    # current cell (pallets move during missions); docking options are cached per cell.
    def __init__(self, problem: Problem, static: StaticGridPlanner, *, fulfill_row_ok: bool = False,
                 positions=None) -> None:
        self.problem = problem
        self.fulfill_row_ok = fulfill_row_ok  # carried pallets may cross the fulfillment row (soft holds)
        self.static = static
        initial = {p.pallet_id: p.pos for p in problem.pallets}
        self.positions = positions or (lambda pid: initial[pid])
        self._reach_cache: Dict[tuple, Set[Cell]] = {}
        self._options_at: Dict[Cell, List[Tuple[Offset, Cell]]] = {}
        for p in problem.pallets:
            if not self.options_at(p.pos):
                raise ValueError(f"pallet {p.pallet_id} at {p.pos} cannot be docked from any side")

    # Docking options for a pallet standing at `cell`: (offset, robot pose) for every free side
    # (W, E, N), keeping those from which the robot can reach the restock row when possible.
    def options_at(self, cell: Cell) -> List[Tuple[Offset, Cell]]:
        hit = self._options_at.get(cell)
        if hit is None:
            opts = []
            for offset in (WEST, EAST, NORTH):
                pose = (cell[0] - offset[0], cell[1] - offset[1])
                if self.static.is_passable(pose):
                    opts.append((offset, pose))
            reachable = [o for o in opts if self._reaches_refill([MissionPallet(-1, cell, o[0], o[1])])]
            hit = reachable or opts
            self._options_at[cell] = hit
        return hit

    # Docking options of a pallet where it is now.
    def options(self, pid: int) -> List[MissionPallet]:
        cell = self.positions(pid)
        return [MissionPallet(pid, cell, off, pose) for off, pose in self.options_at(cell)]

    # Which column band a pallet is restocked from; the dispatcher keeps concurrent restockers
    # in different zones.
    def zone(self, pid: int) -> int:
        return self.options(pid)[0].pose[0] // ZONE_WIDTH

    # Grid distance from a cell to the nearest docking pose of a pallet.
    def _reach(self, cell: Cell, pid: int) -> int:
        return min(self.static.distance(cell, o.pose) for o in self.options(pid))

    # Called by the dispatcher for each round of a chain: up to three pallets refilled together.
    # `candidates` are pallet ids, most urgent first; a pallet is only useful while its SKU
    # still has positive `need` (items), which each chosen pallet reduces by its `gain`.
    # The first round anchors on the most urgent candidate outside `busy_zones`; later rounds
    # (local=True) anchor on the most urgent candidate near `near`, to keep the chain compact.
    def select_batch(self, near: Cell, candidates: Sequence[int], need: Dict[int, int],
                     gain: Dict[int, int], busy_zones: Sequence[int], local: bool) -> List[MissionPallet]:
        sku_of = lambda pid: self.problem.pallets[pid].sku
        useful = [p for p in candidates if need.get(sku_of(p), 0) > 0]
        if not useful:
            return []
        if local:
            nearby = [p for p in useful if self._reach(near, p) <= LOCAL_RADIUS]
            first = nearby[0] if nearby else useful[0]
        else:
            first = next((p for p in useful if self.zone(p) not in busy_zones), useful[0])
        anchor = self.options(first)[0]
        chosen = [anchor]
        sides = {anchor.offset}
        need[sku_of(first)] -= gain[first]
        for pid in useful:
            if len(chosen) == MAX_PALLETS:
                break
            if pid == first or need.get(sku_of(pid), 0) <= 0:
                continue
            for opt in self.options(pid):
                if opt.offset in sides or self.static.distance(anchor.pose, opt.pose) > PIGGYBACK_RADIUS:
                    continue
                if not self._compatible(chosen + [opt]):
                    continue
                chosen.append(opt)
                sides.add(opt.offset)
                need[sku_of(pid)] -= gain[pid]
                break
        return chosen

    # Whether pallets docked together never block each other's docking poses: at every pose,
    # each other pallet's cell must be on the grid, off the fulfillment row (robots hold cells
    # there indefinitely between tasks), and passable or one of these pallets' own slots.
    def _compatible(self, opts: Sequence[MissionPallet]) -> bool:
        slots = {o.slot for o in opts}
        w, h = self.problem.width, self.problem.height
        for a in opts:
            for b in opts:
                if a is b:
                    continue
                c = (a.pose[0] + b.offset[0], a.pose[1] + b.offset[1])
                if not (0 <= c[0] < w and 0 <= c[1] < h):
                    return False
                if c[1] == self.problem.fulfill_row and not self.fulfill_row_ok:
                    return False
                if c not in slots and not self.static.is_passable(c):
                    return False
        return self._reaches_refill(opts)

    # Whether a robot carrying all of `opts` can get from each docking pose to the restock row
    # on the static grid (a wide footprint may not fit through narrow passages). Cached.
    def _reaches_refill(self, opts: Sequence[MissionPallet]) -> bool:
        offsets = tuple(sorted(o.offset for o in opts))
        slots = frozenset(o.slot for o in opts)
        key = (offsets, slots)
        reach = self._reach_cache.get(key)
        if reach is None:
            w, h, static = self.problem.width, self.problem.height, self.static

            def fits(cell: Cell) -> bool:
                for dx, dy in ((0, 0),) + offsets:
                    c = (cell[0] + dx, cell[1] + dy)
                    if not (0 <= c[0] < w and 0 <= c[1] < h):
                        return False
                    if c not in slots and not static.is_passable(c):
                        return False
                return True

            row = self.problem.replenish_row
            frontier = [(x, row) for x in range(w) if fits((x, row))]
            reach = set(frontier)
            while frontier:
                x, y = frontier.pop()
                for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if n not in reach and fits(n):
                        reach.add(n)
                        frontier.append(n)
            if len(self._reach_cache) > 8192:
                self._reach_cache.clear()
            self._reach_cache[key] = reach
        return all(o.pose in reach for o in opts)

    # ---- footprint geometry (used by relocation moves) --------------------------

    # Whether a robot at `cell` carrying pallets at `offsets` fits on the static grid: every
    # cell on the grid, and passable or in `allowed` (slots vacated by this mission). Pallet
    # cells may be on the fulfillment row only when `fulfill_row_ok`.
    def _fits(self, cell: Cell, offsets: Tuple[Offset, ...], allowed: FrozenSet[Cell]) -> bool:
        w, h = self.problem.width, self.problem.height
        if not self.static.is_passable(cell):
            return False
        for dx, dy in offsets:
            c = (cell[0] + dx, cell[1] + dy)
            if not (0 <= c[0] < w and 0 <= c[1] < h):
                return False
            if c[1] == self.problem.fulfill_row and not self.fulfill_row_ok:
                return False
            if c not in allowed and not self.static.is_passable(c):
                return False
        return True

    # Static distance from `src` to `dst` for a robot carrying pallets at `offsets`, or None.
    def _fp_distance(self, src: Cell, dst: Cell, offsets: Tuple[Offset, ...], allowed: FrozenSet[Cell],
                     blocked: FrozenSet[Cell] = frozenset()) -> Optional[int]:
        if not self._fits(src, offsets, allowed):
            return None
        dist = {src: 0}
        frontier = [src]
        while frontier:
            nxt = []
            for x, y in frontier:
                if (x, y) == dst:
                    return dist[dst]
                for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if n in dist or n in blocked or not self._fits(n, offsets, allowed):
                        continue
                    if any((n[0] + dx, n[1] + dy) in blocked for dx, dy in offsets):
                        continue
                    dist[n] = dist[(x, y)] + 1
                    nxt.append(n)
            frontier = nxt
        return None

    # Called by the dispatcher once a chain's rounds are chosen: the full sequence of dock,
    # refill and undock operations, starting from `start`.
    def sequence(self, start: Cell, rounds: List[List[MissionPallet]]) -> List[Op]:
        d = self.static.distance
        refill_row = self.problem.replenish_row
        ops: List[Op] = []

        # Grid distance of visiting docking poses in order, from `pos`, optionally on to the restock row.
        def chain_cost(pos: Cell, seq, to_refill: bool) -> int:
            cost = 0
            for m in seq:
                cost += d(pos, m.pose)
                pos = m.pose
            return cost + ((refill_row - pos[1]) if to_refill else 0)

        first = list(min(permutations(rounds[0]), key=lambda s: chain_cost(start, s, True)))
        ops += [("dock", m) for m in first] + [("refill", None)]
        pos = (first[-1].pose[0], refill_row)
        carried = list(first)
        for nxt in rounds[1:]:
            # Interleave returning `carried` with docking `nxt`: always go to the nearest
            # feasible pose. A pickup is feasible once nothing carried occupies its side and the
            # pallets carried with it stay compatible (see _compatible); returns always are.
            to_return, to_dock = list(carried), list(nxt)
            while to_return or to_dock:
                docked = [m for m in nxt if m not in to_dock]
                busy = {m.offset for m in to_return} | {m.offset for m in docked}
                options = [("undock", m) for m in to_return]
                options += [("dock", m) for m in to_dock if m.offset not in busy
                            and self._compatible(to_return + docked + [m])]
                kind, m = min(options, key=lambda km: (d(pos, km[1].pose), km[0] == "dock"))
                ops.append((kind, m))
                pos = m.pose
                (to_return if kind == "undock" else to_dock).remove(m)
            ops.append(("refill", None))
            pos = (pos[0], refill_row)
            carried = list(nxt)
        last = list(min(permutations(carried), key=lambda s: chain_cost(pos, s, False)))
        ops += [("undock", m) for m in last]
        return ops
