"""Order router: turns one order into an ordered list of pallet stops.

    route = router.route(start, demand, stock)

A pure function of its inputs (start cell, SKU quantities, stock per pallet; the dispatcher
passes *unreserved* stock); the router keeps only caches between calls.

Pipeline:
 1. Assignment seed: choose one pallet per SKU, never splitting a SKU line across pallets
    (InsufficientStock if no single pallet has enough). SKUs with a single feasible pallet
    are fixed. The rest start at the feasible pallet
    closest to the fixed ones, then go through coordinate descent minimizing the sum of
    floor distances (BFS) to all other chosen pallets.
 2. Local search: single-SKU pallet swaps, accepted when they strictly lower the cost of
    the optimal walk in the centerline model (aisle_dp). Each candidate is solved with
    the incumbent cost as an upper bound, so most rejections are cheap.
 3. Visit order: first visits along the optimal walk.
 4. Exact within-aisle reordering: each maximal run of consecutive stops in the same aisle
    segment is reordered by Held-Karp on true grid distances, with the neighbouring stops
    fixed. This recovers the lane-switching cost the centerline model ignores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .aisle_dp import SweepColumn, SweepSolver
from .geometry import Cell
from .layout import AisleLayout
from .planner import StaticGridPlanner
from .problem import Problem

HELD_KARP_LIMIT = 12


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
    stand: Cell


@dataclass(frozen=True)
class Route:
    stops: Tuple[RouteStop, ...]
    fulfill_cell: Cell
    travel: int  # true grid moves: start -> stops -> fulfill cell
    model_cost: int  # optimal walk cost in the centerline model (start/end offsets excluded)
    seed_model_cost: int  # same, for the seed assignment before local search
    evaluations: int  # DP solves used


Assignment = Dict[int, Tuple[Tuple[int, int], ...]]  # sku -> ((pallet_id, qty), ...)


class AisleRouter:
    # One router per run, shared by every order.
    def __init__(self, problem: Problem, layout: AisleLayout, planner: StaticGridPlanner,
                 *, max_evaluations: int = 150, local_search: bool = True) -> None:
        self.problem = problem
        self.layout = layout
        self.planner = planner
        self.max_evaluations = max_evaluations
        self.local_search = local_search
        self.solver = SweepSolver(layout.lines)
        self.pallets_by_sku: Dict[int, List[int]] = {}
        for p in problem.pallets:
            self.pallets_by_sku.setdefault(p.sku, []).append(p.pallet_id)
        self.fulfill_cells = [
            (x, problem.fulfill_row) for x in range(problem.width)
            if planner.is_passable((x, problem.fulfill_row))
        ]
        self.line_cells = [
            (x, y) for y in layout.lines for x in range(problem.width) if planner.is_passable((x, y))
        ]

    # ---- distances -------------------------------------------------------

    # Grid distance between two cells.
    def dist(self, a: Cell, b: Cell) -> int:
        return self.planner.distance(a, b)

    # Distance from a cell to the nearest fulfillment cell.
    def dist_to_fulfill(self, a: Cell) -> int:
        hit = self.planner.nearest(a, self.fulfill_cells)
        assert hit is not None
        return hit[1]

    # The cell a robot stands on to pick from a pallet.
    def stand(self, pallet_id: int) -> Cell:
        return self.layout.slots[pallet_id].stand

    # ---- step 1: assignment seed ----------------------------------------------

    # Step 1: the initial pallet per SKU (floor-distance heuristic).
    def seed_assignment(self, start: Cell, demand: Mapping[int, int], stock: Sequence[int]
                        ) -> Tuple[Assignment, Dict[int, List[int]]]:
        fixed: Assignment = {}
        flexible: Dict[int, List[int]] = {}
        for sku, qty in demand.items():
            pallets = self.pallets_by_sku.get(sku, [])
            feasible = [p for p in pallets if stock[p] >= qty]
            if not feasible:
                # A SKU line is never split across pallets: a shortage calls for a restock.
                raise InsufficientStock(sku, qty, max((stock[p] for p in pallets), default=0))
            if len(feasible) == 1:
                fixed[sku] = ((feasible[0], qty),)
            else:
                flexible[sku] = feasible

        fixed_stands = [self.stand(p) for parts in fixed.values() for p, _ in parts]
        anchors = fixed_stands or [start]
        choice = {
            sku: min(cands, key=lambda p: (sum(self.dist(self.stand(p), a) for a in anchors), p))
            for sku, cands in flexible.items()
        }
        for _ in range(10):  # coordinate descent on the sum of pairwise floor distances
            changed = False
            for sku, cands in flexible.items():
                others = fixed_stands + [self.stand(p) for s, p in choice.items() if s != sku]
                best = min(cands, key=lambda p: (sum(self.dist(self.stand(p), o) for o in others),
                                                 p != choice[sku], p))
                if best != choice[sku]:
                    choice[sku] = best
                    changed = True
            if not changed:
                break
        assignment = dict(fixed)
        for sku, p in choice.items():
            assignment[sku] = ((p, demand[sku]),)
        return assignment, flexible

    # ---- step 2: model cost and local search -----------------------------------

    # Attaches the robot's start to a cross-aisle line for the DP.
    def _dp_start(self, start: Cell) -> Tuple[Cell, int]:
        hit = self.layout.line_for(start)
        if hit is not None:
            return start, hit[0]
        entry = self.planner.nearest(start, self.line_cells)
        assert entry is not None, "no reachable cross-aisle cell"
        return entry[0], self.layout.line_for(entry[0])[0]  # type: ignore[index]

    # Builds the DP's sweep columns for an assignment.
    def _columns(self, assignment: Assignment, start_x: int) -> Tuple[List[SweepColumn], List[int], int]:
        """Sweep columns, the aisle index of each column (-1 for the start pseudo-column),
        and the start column index."""
        n_seg = len(self.layout.segments)
        picks: Dict[Tuple[int, int], set] = {}
        for parts in assignment.values():
            for p, _ in parts:
                slot = self.layout.slots[p]
                picks.setdefault((slot.aisle, slot.segment), set()).add(slot.y)
        columns: List[Tuple[int, int, SweepColumn]] = []
        start_on_aisle = False
        for a in self.layout.aisles:
            col = SweepColumn(a.center_x, tuple(tuple(sorted(picks.get((a.index, s), ()))) for s in range(n_seg)))
            columns.append((a.center_x, a.index, col))
            start_on_aisle |= a.center_x == start_x
        if not start_on_aisle:
            columns.append((start_x, -1, SweepColumn(start_x, ())))
        columns.sort(key=lambda t: (t[0], t[1]))
        start_col = next(i for i, (x, _, _) in enumerate(columns) if x == start_x)
        return [c for _, _, c in columns], [a for _, a, _ in columns], start_col

    # Optimal centerline walk for an assignment (optionally bounded); the local-search objective.
    def model_cost(self, assignment: Assignment, dp_start: Cell, start_line: int,
                   upper_bound: Optional[int] = None):
        columns, aisle_of, start_col = self._columns(assignment, dp_start[0])
        return self.solver.solve(columns, start_col, start_line, upper_bound), columns, aisle_of

    # ---- the whole pipeline -------------------------------------------------------

    # Entry point used by the dispatcher: the full pipeline for one order.
    def route(self, start: Cell, demand: Mapping[int, int], stock: Sequence[int]) -> Route:
        self.solver.clear_cache()
        assignment, flexible = self.seed_assignment(start, demand, stock)
        dp_start, start_line = self._dp_start(start)
        best, columns, aisle_of = self.model_cost(assignment, dp_start, start_line)
        seed_cost = best.cost
        evaluations = 1

        if self.local_search:
            improved = True
            while improved and evaluations < self.max_evaluations:
                improved = False
                for sku, cands in flexible.items():
                    current = assignment[sku][0][0]
                    for p in cands:
                        if p == current or evaluations >= self.max_evaluations:
                            continue
                        trial = dict(assignment)
                        trial[sku] = ((p, demand[sku]),)
                        sol, cols, aisles = self.model_cost(trial, dp_start, start_line, best.cost)
                        evaluations += 1
                        if sol is not None:
                            assignment, best, columns, aisle_of = trial, sol, cols, aisles
                            current = p
                            improved = True

        stops = self._visit_order(assignment, best.walk, aisle_of)
        stops = self._refine_runs(start, stops)
        travel, fulfill = self._travel(start, stops)
        return Route(tuple(stops), fulfill, travel, best.cost, seed_cost, evaluations)

    # ---- steps 3-4: visit order and refinement -------------------------------------

    # Step 3: stops in order of first visit along the optimal walk.
    def _visit_order(self, assignment: Assignment, walk: List[tuple], aisle_of: List[int]) -> List[RouteStop]:
        at_vertex: Dict[Tuple[int, int, int], List[RouteStop]] = {}
        for sku, parts in assignment.items():
            for p, qty in parts:
                slot = self.layout.slots[p]
                stop = RouteStop(p, sku, qty, self.problem.pallets[p].pos, slot.stand)
                at_vertex.setdefault((slot.aisle, slot.segment, slot.y), []).append(stop)
        ordered: List[RouteStop] = []
        for v in walk:
            if v[0] == "P":
                _, j, s, y = v
                ordered.extend(sorted(at_vertex.pop((aisle_of[j], s, y), []), key=lambda r: r.stand))
        assert not at_vertex, "walk missed some picks"
        return ordered

    # Step 4: splits the stops into runs within one aisle segment and reorders each.
    def _refine_runs(self, start: Cell, stops: List[RouteStop]) -> List[RouteStop]:
        key = lambda r: (self.layout.slots[r.pallet_id].aisle, self.layout.slots[r.pallet_id].segment)
        out: List[RouteStop] = []
        i = 0
        while i < len(stops):
            j = i
            while j < len(stops) and key(stops[j]) == key(stops[i]):
                j += 1
            run = stops[i:j]
            prev = out[-1].stand if out else start
            nxt = stops[j].stand if j < len(stops) else None
            out.extend(self._held_karp(prev, run, nxt))
            i = j
        return out

    # Exact best order of one run on true grid distances, with its neighbours fixed.
    def _held_karp(self, prev: Cell, run: List[RouteStop], nxt: Optional[Cell]) -> List[RouteStop]:
        n = len(run)
        if n <= 1 or n > HELD_KARP_LIMIT:
            return run
        cells = [r.stand for r in run]
        d = [[self.dist(a, b) for b in cells] for a in cells]
        first = [self.dist(prev, c) for c in cells]
        last = [self.dist(c, nxt) if nxt is not None else self.dist_to_fulfill(c) for c in cells]
        full = (1 << n) - 1
        INF = float("inf")
        cost = [[INF] * n for _ in range(1 << n)]
        parent = [[-1] * n for _ in range(1 << n)]
        for k in range(n):
            cost[1 << k][k] = first[k]
        for mask in range(1, full + 1):
            row = cost[mask]
            for k in range(n):
                ck = row[k]
                if ck == INF:
                    continue
                for m in range(n):
                    if mask & (1 << m):
                        continue
                    nm = mask | (1 << m)
                    c = ck + d[k][m]
                    if c < cost[nm][m]:
                        cost[nm][m] = c
                        parent[nm][m] = k
        end = min(range(n), key=lambda k: cost[full][k] + last[k])
        order = []
        mask, k = full, end
        while k != -1:
            order.append(k)
            mask, k = mask ^ (1 << k), parent[mask][k]
        order.reverse()
        return [run[k] for k in order]

    # True grid travel of a stop sequence, ending at the nearest fulfillment cell.
    def _travel(self, start: Cell, stops: List[RouteStop]) -> Tuple[int, Cell]:
        total, pos = 0, start
        for s in stops:
            total += self.dist(pos, s.stand)
            pos = s.stand
        hit = self.planner.nearest(pos, self.fulfill_cells)
        assert hit is not None
        return total + hit[1], hit[0]
