"""Order routing over the warehouse grid.

  1. Pallet choice: for each SKU line, among pallets holding enough unreserved stock, the one
     whose nearest pick cell is closest to the fulfillment row (so forward pallets win while
     they have stock, and the shallowest reserve otherwise). A line is never split across
     pallets.
  2. Visit order: nearest neighbour over (pallet, pick cell) pairs from the start, then
     alternating 2-opt on the visit order and re-selection of each stop's pick cell given its
     neighbours, until neither improves. Costs are true grid distances, ending at the nearest
     fulfillment cell.
  3. Optional polishing (--route-polish, on by default): local search on the finished route
     (see _polish).

Pick cells on the fulfillment row are allowed only with `row0_picking` (the scheduler keeps
holds on that row soft, so no robot blocks a row-0 pick cell indefinitely).

Pallets move during restock missions, so pick cells and floor distances are kept per cell and
looked up from the pallets' current positions (`positions`, a callable pallet id -> cell).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

from .geometry import Cell
from .planner import StaticGridPlanner
from .problem import Problem


class InsufficientStock(RuntimeError):
    # Raised when no single pallet has enough unreserved stock for a SKU line.
    def __init__(self, sku: int, needed: int, available: int) -> None:
        super().__init__(f"SKU {sku}: need {needed}, only {available} in stock")
        self.sku = sku


@dataclass(frozen=True)
class RouteStop:
    pallet_id: int
    sku: int
    qty: int
    pallet_pos: Cell
    stand: Cell  # pick cell the robot stands on


@dataclass(frozen=True)
class Route:
    stops: Tuple[RouteStop, ...]
    fulfill_cell: Cell
    travel: int  # grid moves: start -> stops -> fulfillment cell


MAX_IMPROVEMENT_PASSES = 6


class GridRouter:
    # One router per run (rebuilt after relocation), shared by every order.
    def __init__(self, problem: Problem, planner: StaticGridPlanner, *, row0_picking: bool = False,
                 positions=None, polish_restarts: int = -1) -> None:
        self.problem = problem
        self.planner = planner
        self.row0_picking = row0_picking
        # Route polishing (--route-polish): -1 off; otherwise local search on the final route plus
        # this many random restarts (see _polish).
        self.polish_restarts = polish_restarts
        self._rng = random.Random(0)
        initial = {p.pallet_id: p.pos for p in problem.pallets}
        self.positions = positions or (lambda pid: initial[pid])
        self.pallets_by_sku: Dict[int, List[int]] = {}
        for p in problem.pallets:
            self.pallets_by_sku.setdefault(p.sku, []).append(p.pallet_id)
        self.fulfill_cells = [(x, problem.fulfill_row) for x in range(problem.width)
                              if planner.is_passable((x, problem.fulfill_row))]
        self._stands: Dict[Cell, List[Cell]] = {}
        self._stands_no_row0: Dict[Cell, List[Cell]] = {}
        self._floor: Dict[Cell, int] = {}
        self._use_row0 = row0_picking
        for p in problem.pallets:
            if not self.stands_at(p.pos):
                raise ValueError(f"pallet {p.pallet_id} at {p.pos} has no pick cell")

    # Pick cells of a pallet standing at `cell` (cached per cell).
    def stands_at(self, cell: Cell) -> List[Cell]:
        hit = self._stands.get(cell)
        if hit is None:
            x, y = cell
            row0 = self.problem.fulfill_row
            hit = [c for c in ((x, y + 1), (x, y - 1), (x - 1, y), (x + 1, y))
                   if self.planner.is_passable(c) and (self.row0_picking or c[1] != row0)]
            self._stands[cell] = hit
            self._stands_no_row0[cell] = [c for c in hit if c[1] != row0] or hit
            self._floor[cell] = min((self.dist_to_fulfill(c) for c in hit), default=10 ** 6)
        return hit if self._use_row0 else self._stands_no_row0[cell]

    # Pick cells of a pallet where it is now.
    def stands(self, pid: int) -> List[Cell]:
        return self.stands_at(self.positions(pid))

    # Distance from a pallet's nearest pick cell to the fulfillment row.
    def floor(self, pid: int) -> int:
        cell = self.positions(pid)
        self.stands_at(cell)
        return self._floor[cell]

    # Grid distance between two cells.
    def dist(self, a: Cell, b: Cell) -> int:
        return self.planner.distance(a, b)

    # Distance from a cell to the nearest fulfillment cell.
    def dist_to_fulfill(self, a: Cell) -> int:
        hit = self.planner.nearest(a, self.fulfill_cells)
        assert hit is not None
        return hit[1]

    # Called by the dispatcher for each order. With row-0 picking, the order is routed with and
    # without row-0 pick cells and the shorter route is kept: the heuristic tour can do worse
    # with more pick cells to choose from (nearest neighbour grabs row-0 cells too early).
    def route(self, start: Cell, demand: Mapping[int, int], stock: Sequence[int]) -> Route:
        if not self.row0_picking:
            return self._finish(start, self._route(start, demand, stock))
        self._use_row0 = False
        without = self._route(start, demand, stock)
        self._use_row0 = True
        with_row0 = self._route(start, demand, stock)
        return self._finish(start, with_row0 if with_row0.travel < without.travel else without)

    # Applies route polishing if enabled (pallet choice is kept; only the visit order and pick
    # cells change).
    def _finish(self, start: Cell, route: Route) -> Route:
        if self.polish_restarts < 0 or len(route.stops) < 2:
            return route
        info = {st.pallet_id: st for st in route.stops}
        pids = [st.pallet_id for st in route.stops]
        best_cost, best = self._polish(start, list(pids), [st.stand for st in route.stops])
        for _ in range(self.polish_restarts):
            order = list(pids)
            self._rng.shuffle(order)
            cost, cand = self._polish(start, order, [self._rng.choice(self.stands(q)) for q in order])
            if cost < best_cost:
                best_cost, best = cost, cand
        if best_cost >= route.travel:
            return route
        stops = tuple(RouteStop(pid, info[pid].sku, info[pid].qty, info[pid].pallet_pos, stand)
                      for pid, stand in best)
        fulfill_cell, _ = self.planner.nearest(best[-1][1], self.fulfill_cells)
        return Route(stops, fulfill_cell, best_cost)

    # Local search on a route with fixed pallets: move any one stop to any other position with
    # any of its pick cells (first improvement), and 2-opt, until neither improves. Returns
    # (cost, [(pallet, pick cell), ...]).
    def _polish(self, start: Cell, pids: List[int], pts: List[Cell]):
        d, df = self.dist, self.dist_to_fulfill

        def edge(a, b):  # b None = the end leg to the fulfillment row
            return df(a) if b is None else d(a, b)

        improved = True
        while improved:
            improved = False
            n = len(pts)
            P = [start] + pts + [None]
            for k in range(1, n + 1):
                a, b, c = P[k - 1], P[k], P[k + 1]
                gain = edge(a, b) + edge(b, c) - edge(a, c)
                for j in range(0, n + 1):
                    if j == k or j == k - 1:
                        continue
                    x, y = P[j], P[j + 1]
                    for cell in self.stands(pids[k - 1]):
                        if edge(x, cell) + edge(cell, y) - edge(x, y) < gain:
                            pid = pids.pop(k - 1)
                            pts.pop(k - 1)
                            jj = j if j < k else j - 1
                            pids.insert(jj, pid)
                            pts.insert(jj, cell)
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                continue
            for i in range(0, n - 1):
                for j in range(i + 2, n + 1):
                    if edge(P[i], P[j]) + edge(P[i + 1], P[j + 1]) < edge(P[i], P[i + 1]) + edge(P[j], P[j + 1]):
                        pts[i:j] = pts[i:j][::-1]
                        pids[i:j] = pids[i:j][::-1]
                        improved = True
                        break
                if improved:
                    break
        cost, cur = 0, start
        for cell in pts:
            cost += d(cur, cell)
            cur = cell
        return cost + df(cur), list(zip(pids, pts))

    # One routing pass with the current pick-cell set.
    def _route(self, start: Cell, demand: Mapping[int, int], stock: Sequence[int]) -> Route:
        chosen: List[Tuple[int, int, int]] = []  # (pallet_id, sku, qty)
        for sku, qty in demand.items():
            pallets = self.pallets_by_sku.get(sku, [])
            cands = [p for p in pallets if stock[p] >= qty]
            if not cands:
                raise InsufficientStock(sku, qty, max((stock[p] for p in pallets), default=0))
            chosen.append((min(cands, key=lambda p: (self.floor(p), p)), sku, qty))

        order, stand = self._nearest_neighbour(start, [c[0] for c in chosen])
        cost = self._cost(start, order, stand)
        for _ in range(MAX_IMPROVEMENT_PASSES):
            order = self._two_opt(start, order, stand)
            self._reselect(start, order, stand)
            new = self._cost(start, order, stand)
            if new >= cost:
                break
            cost = new

        info = {pid: (sku, qty) for pid, sku, qty in chosen}
        stops = tuple(RouteStop(pid, info[pid][0], info[pid][1], self.positions(pid), stand[pid]) for pid in order)
        last = stand[order[-1]] if order else start
        fulfill_cell, _ = self.planner.nearest(last, self.fulfill_cells)
        return Route(stops, fulfill_cell, cost)

    # Total grid distance: start -> stops -> nearest fulfillment cell.
    def _cost(self, start: Cell, order: List[int], stand: Dict[int, Cell]) -> int:
        cost, cur = 0, start
        for pid in order:
            cost += self.dist(cur, stand[pid])
            cur = stand[pid]
        return cost + self.dist_to_fulfill(cur)

    # Greedy tour: repeatedly go to the nearest pick cell of a pallet not yet visited.
    def _nearest_neighbour(self, start: Cell, pallets: List[int]) -> Tuple[List[int], Dict[int, Cell]]:
        left, cur = set(pallets), start
        order: List[int] = []
        stand: Dict[int, Cell] = {}
        while left:
            d, pid, cell = min((self.dist(cur, c), p, c) for p in left for c in self.stands(p))
            order.append(pid)
            stand[pid] = cell
            left.discard(pid)
            cur = cell
        return order, stand

    # First-improvement 2-opt on the visit order with the current pick cells.
    def _two_opt(self, start: Cell, order: List[int], stand: Dict[int, Cell]) -> List[int]:
        n = len(order)
        if n < 3:
            return order
        pts = [start] + [stand[p] for p in order]
        d = self.dist
        improved = True
        while improved:
            improved = False
            for i in range(0, n - 1):
                for j in range(i + 2, n + 1):
                    a, b = pts[i], pts[i + 1]
                    c = pts[j]
                    if j == n:  # reversing the tail changes which stop is last
                        delta = d(a, c) + self.dist_to_fulfill(b) - d(a, b) - self.dist_to_fulfill(c)
                    else:
                        e = pts[j + 1]
                        delta = d(a, c) + d(b, e) - d(a, b) - d(c, e)
                    if delta < 0:
                        pts[i + 1:j + 1] = reversed(pts[i + 1:j + 1])
                        order[i:j] = reversed(order[i:j])
                        improved = True
        return order

    # Picks each stop's best pick cell given its neighbours in the visit order.
    def _reselect(self, start: Cell, order: List[int], stand: Dict[int, Cell]) -> None:
        for k, pid in enumerate(order):
            prev = start if k == 0 else stand[order[k - 1]]
            if k + 1 < len(order):
                nxt = stand[order[k + 1]]
                stand[pid] = min(self.stands(pid), key=lambda c: self.dist(prev, c) + self.dist(c, nxt))
            else:
                stand[pid] = min(self.stands(pid), key=lambda c: self.dist(prev, c) + self.dist_to_fulfill(c))
