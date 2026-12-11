"""Relocation phase: moving one pallet of every SKU from the racks into a forward pick area.

Target layout: horizontal pallet rows near the fulfillment row (FORWARD_ROWS, y=1 and y=4, with
double lanes y=2-3 and y=5-6 so a pallet docked from the lane below can be pulled straight out),
gap columns every GAP_EVERY columns, and 3-wide passages at both ends of every row below the
first (for robots carrying pallets on both sides).

Target assignment (tiered): forward cells are ranked by value (closeness to the centre column,
then row) and SKUs by order frequency. Both lists are cut into tiers of `tier_size`; within a
tier, SKUs are matched to cells by a minimum-cost assignment (Hungarian algorithm) whose cost is the estimated move
cost of the cheapest copy of the SKU. This keeps the frequency ordering coarse (stable if the
order list or inventory changes) while choosing cheap moves.

Moves: each move is a single-pallet mission. The robot docks the pallet from its rack cell, and
if its native side does not fit the target, pivots it (pull it out into the aisle, park it,
re-dock it from the side the target needs), then places it into the target cell. A placed
pallet becomes a permanent obstacle from that turn (the scheduler reserves its cell forever).

Reserve moves: afterwards, the worst-placed reserve of each high-turnover SKU moves into the best
rack slot the forward moves emptied (see reserve_moves), so the detours orders make while a
forward copy is away being refilled stay short.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .geometry import Cell
from .planner import StaticGridPlanner
from .problem import Problem
from .restock import EAST, NORTH, WEST, RestockPlanner
from .spacetime import MissionPallet

PIVOT_COST = 6  # rough extra turns for re-docking a pallet on another side
FORWARD_ROWS = (1, 4)  # pallet rows of the forward area
GAP_EVERY = 10  # a gap column (vertical passage) at every x divisible by this


# Minimum-cost assignment for a square cost matrix (Hungarian algorithm, O(n^3), with
# potentials). Returns col_of_row: row i is matched to column col_of_row[i].
def hungarian(cost: Sequence[Sequence[float]]) -> List[int]:
    n = len(cost)
    INF = float("inf")
    u = [0.0] * (n + 1)  # row potentials (1-based; index 0 is a sentinel)
    v = [0.0] * (n + 1)  # column potentials
    match = [0] * (n + 1)  # match[j] = row matched to column j (0 = none)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:  # grow an alternating tree from row i until a free column is reached
            used[j0] = True
            i0, delta, j1 = match[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:  # augment along the alternating path
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    col_of_row = [0] * n
    for j in range(1, n + 1):
        col_of_row[match[j] - 1] = j - 1
    return col_of_row


# Forward cells of the layout, best first: column distance from the centre, then row. Rows
# below the first keep three columns at each edge free (passages for wide footprints).
def forward_cells(width: int, rows: Sequence[int], gap_every: int) -> List[Cell]:
    cells = [(x, y) for y in rows for x in range(width) if x % gap_every
             and (y == rows[0] or 3 <= x <= width - 4)]
    centre = (width - 1) / 2
    return sorted(cells, key=lambda c: (abs(c[0] - centre), c[1], c[0]))


@dataclass(frozen=True)
class Move:
    pallet_id: int
    target: Cell
    estimate: int  # estimated turns from docking to placing (used for longest-first dispatch)
    kind: str = "forward"  # "forward" (into the forward area) or "reserve" (into an emptied rack slot)


class RelocationPlanner:
    # One planner per run. `static` is the grid of the *initial* layout; `restock` supplies
    # docking options and footprint-aware static distances.
    def __init__(self, problem: Problem, static: StaticGridPlanner, restock: RestockPlanner,
                 tier_size: int = 10, seed: Optional[int] = None) -> None:
        self.problem = problem
        self.static = static
        self.restock = restock
        self.rows = FORWARD_ROWS
        self.gap_every = GAP_EVERY
        self.tier_size = tier_size
        # Evaluation only: a seed breaks ties in the matching differently (tiny cost noise), giving
        # different but equally valid runs, so that changes can be judged over several runs.
        import random
        self._rng = random.Random(seed) if seed is not None else None

    # Called once at the start of the run: one Move per SKU (see the module doc for the tiers).
    def assign(self) -> List[Move]:
        p = self.problem
        skus = sorted(range(len(p.capacities)), key=lambda s: (-self._lines()[s], s))
        cells = forward_cells(p.width, self.rows, self.gap_every)
        occupied = {q.pos for q in p.pallets} | set(p.robot_starts)
        cells = [c for c in cells if c not in occupied]
        if len(cells) < len(skus):
            raise ValueError(f"forward area has {len(cells)} free cells for {len(skus)} SKUs")
        copies: Dict[int, List[int]] = {}
        for q in p.pallets:
            copies.setdefault(q.sku, []).append(q.pallet_id)
        return self._tiered(skus, cells, copies, "forward")

    # Order lines per SKU (cached).
    def _lines(self) -> Counter:
        if not hasattr(self, "_lines_cache"):
            lines: Counter = Counter()
            for order in self.problem.orders:
                lines.update(set(order))
            self._lines_cache = lines
        return self._lines_cache

    # Tiered assignment of `skus` (best first) to `cells` (best first): tiers of `tier_size`,
    # Hungarian matching within a tier on the cheapest candidate pallet's estimated move cost.
    def _tiered(self, skus: Sequence[int], cells: Sequence[Cell], copies: Dict[int, List[int]],
                kind: str) -> List[Move]:
        moves: List[Move] = []
        for start in range(0, len(skus), self.tier_size):
            tier_skus = skus[start:start + self.tier_size]
            tier_cells = cells[start:start + len(tier_skus)]
            best: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (sku idx, cell idx) -> (cost, pallet)
            cost = []
            for i, sku in enumerate(tier_skus):
                row = []
                for j, cell in enumerate(tier_cells):
                    c, pid = min((self.estimate(pid, cell), pid) for pid in copies[sku])
                    best[i, j] = (c, pid)
                    row.append(c + (self._rng.random() * 1e-3 if self._rng else 0))
                cost.append(row)
            for i, j in enumerate(hungarian(cost)):
                c, pid = best[i, j]
                moves.append(Move(pid, tier_cells[j], c, kind))
        return moves

    # Rough move cost: grid distance from the pallet's docking pose to the cell below the target
    # (where an N-side pallet is placed from), plus a pivot penalty unless it docks on N natively.
    def estimate(self, pid: int, target: Cell) -> int:
        cell = self.restock.positions(pid)
        below = (target[0], target[1] + 1)
        best = None
        for off, pose in self.restock.options_at(cell):
            d = self.static.distance(pose, below) + (0 if off == NORTH else PIVOT_COST)
            best = d if best is None else min(best, d)
        return best if best is not None else 10 ** 6

    # Mission ops moving pallet `pid` into `target`, or None if no variant fits. `blocked` are
    # cells already filled (or being filled) that the footprint must avoid. The target may be a
    # slot vacated earlier (a rack slot for a reserve), so the pallet may enter it. If the
    # pallet's native docking side does not fit the target, it is pivoted: pulled out, parked,
    # and re-docked from the side the target needs.
    def ops(self, pid: int, target: Cell, blocked: FrozenSet[Cell]) -> Optional[list]:
        rp, passable = self.restock, self.static.is_passable
        r = rp.positions(pid)
        allowed = frozenset({r, target})
        best = None
        for o_r, p_r in rp.options_at(r):
            variants = [(o_r, p_r, [], 0)]
            for depth in (1, 2, 3):  # pull the pallet `depth` cells out, so both its sides can be free
                q = (p_r[0] - depth * o_r[0], p_r[1] - depth * o_r[1])  # robot
                c = (q[0] + o_r[0], q[1] + o_r[1])  # pallet, parked here
                if any(not passable((p_r[0] - k * o_r[0], p_r[1] - k * o_r[1])) or
                       (p_r[0] - k * o_r[0], p_r[1] - k * o_r[1]) in blocked for k in range(1, depth + 1)):
                    break
                for o_t in (NORTH, WEST, EAST):
                    if o_t == o_r:
                        continue
                    stand = (c[0] - o_t[0], c[1] - o_t[1])  # re-dock from here
                    if stand == q or not passable(stand) or stand in blocked:
                        continue
                    around = rp._fp_distance(q, stand, (), frozenset(), blocked=blocked | {c})
                    if around is None:
                        continue
                    pivot = [("move", MissionPallet(pid, c, o_r, q)),
                             ("park", MissionPallet(pid, c, o_r, q)),
                             ("dock", MissionPallet(pid, c, o_t, stand))]
                    variants.append((o_t, stand, pivot, depth + 2 + around))
            for off, start, pre, pre_cost in variants:
                drop = (target[0] - off[0], target[1] - off[1])
                if not passable(drop) or drop in blocked:
                    continue
                d = rp._fp_distance(start, drop, (off,), allowed, blocked=blocked)
                if d is None:
                    continue
                cost = pre_cost + d
                if best is None or cost < best[0]:
                    ops = ([("dock", MissionPallet(pid, r, o_r, p_r))] + pre +
                           [("place", MissionPallet(pid, target, off, drop))])
                    best = (cost, ops)
        return None if best is None else best[1]

    # Detour cost of a rack cell: twice the distance from its nearest pick cell to the forward
    # area's lowest lane (the row just below the last forward pallet row).
    def detour(self, cell: Cell) -> Optional[int]:
        lane_row = self.rows[-1] + 1
        lane = [(x, lane_row) for x in range(self.problem.width) if self.static.is_passable((x, lane_row))]
        stands = [c for c in ((cell[0] - 1, cell[1]), (cell[0] + 1, cell[1]), (cell[0], cell[1] + 1))
                  if self.static.is_passable(c)]
        if not stands or not lane:
            return None
        return 2 * min(self.static.nearest(s, lane)[1] for s in stands)

    # Turnover weight per SKU: order lines x (demand per capacity). SKUs ordered often and
    # refilled often send the most orders to other pallets while their forward copy is away.
    def weights(self) -> Dict[int, float]:
        p = self.problem
        units: Counter = Counter()
        for order in p.orders:
            units.update(order)
        lines = self._lines()
        return {s: lines[s] * units[s] / p.capacities[s] for s in lines}

    # Called after the forward moves are planned: rack slots emptied by the forward moves are
    # refilled, best slot (smallest detour) first, by the worst-placed reserve of each
    # high-turnover SKU, if that shortens its detour by at least `min_gain` moves (at most one
    # per SKU). SKUs are taken in turnover order.
    def reserve_moves(self, forward_moves: Sequence[Move], min_gain: int = 8) -> List[Move]:
        p = self.problem
        weight = self.weights()
        moved = {m.pallet_id for m in forward_moves}
        initial = {q.pallet_id: q.pos for q in p.pallets}
        slots = []
        for m in forward_moves:
            cell = initial[m.pallet_id]
            d = self.detour(cell)
            if d is not None and cell[1] > self.rows[-1] + 2:
                slots.append((d, cell))
        slots.sort()
        out: List[Move] = []
        for sku in sorted(weight, key=lambda s: -weight[s]):
            if not slots:
                break
            pallets = [q.pallet_id for q in p.pallets if q.sku == sku and q.pallet_id not in moved]
            reserves = [(self.detour(initial[pid]) or 0, pid) for pid in pallets]
            if not reserves:
                continue
            d_now, pid = max(reserves)  # the worst-placed reserve of the SKU
            d_slot, slot = slots[0]
            if d_now - d_slot >= min_gain:
                slots.pop(0)
                out.append(Move(pid, slot, d_now - d_slot, "reserve"))
        return out
