"""Dispatcher: hands tasks to robots and keeps the stock reservation ledger.

Policy, applied whenever a robot needs work:
  * Reorder points. The router needs a single pallet covering each SKU line, so what keeps
    routes short is having *every* pallet of a SKU usable, not just enough total stock. A
    pallet is low when its projected count (count minus reserved picks) is below its SKU's
    reorder point: `reorder` x the SKU's mean quantity per order line (raised to the largest
    line quantity of any order it currently blocks).
  * Draining. A low pallet that still has picks reserved on it takes no new reservations, so
    it empties and becomes free to fetch.
  * Launch. If some low pallet is free to fetch (no reservations, not already away) and
    fewer than `max_restockers` robots are restocking, the robot is sent on a mission.
  * Batching and chaining. The mission also takes every pallet that is *due* within the
    window: projected count below the reorder point plus its share of its SKU's demand over
    the next `window` pending orders (and at most `fill_cap` full). It is a chain of up to
    `max_rounds` rounds of up to three pallets, low pallets first, later rounds near the
    previous one; between refills the robot returns the previous round while docking the
    next. A larger window means more pallets per mission and fewer missions.
  * End game. With fewer than `endgame_orders` pending orders, only SKUs blocking a pending
    order are restocked.
  * Orders. Otherwise the robot gets an order: among the first `choice_window` servable
    pending orders (servable = each SKU line from a single pallet with unreserved stock), the
    one that fits the robot's position best (see _score); in the last `balance_fraction` of the
    run, the longest one. Unservable orders stay pending.
Unreserved stock = pallet count minus items promised to planned trips; pallets away on a
restock mission, or draining, count as zero.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

from .geometry import Cell
from .grid_router import GridRouter, InsufficientStock, Route
from .problem import Problem
from .restock import Op, RestockPlanner
from .state import WarehouseState


@dataclass(frozen=True)
class RestockPolicy:
    """Restock tuning knobs (all settable from the command line)."""
    window: int = 60  # a mission also takes pallets due within this many pending orders (batching)
    reorder: float = 2.0  # reorder point, in multiples of the SKU's mean quantity per order line
    max_rounds: int = 4  # most refills chained into one mission
    fill_cap: float = 0.6  # never refill a pallet more than this full
    max_restockers: int = 2  # most robots restocking at once
    endgame_orders: int = 50  # with fewer pending orders, restock only for blocked orders


@dataclass(frozen=True)
class OrderPolicy:
    """Order choice knobs (the first, third and last are settable from the command line)."""
    choice_window: int = 10  # choose among the first K servable pending orders (1: list order)
    profile_step: int = 6  # start columns on the fulfillment row sampled for the cost profiles
    congestion_weight: float = 0.1  # lambda: penalty per conflicting reservation near a pick cell
    congestion_radius: int = 2  # grid distance counted as "near" a pick cell
    congestion_slack: int = 4  # turns either side of the estimated arrival
    balance_fraction: float = 0.1  # with at most this fraction of orders left, take the longest first


@dataclass(frozen=True)
class OrderAssignment:
    order_index: int
    route: Route


@dataclass(frozen=True)
class MissionAssignment:
    ops: Tuple[Op, ...]


BLACKLIST_TURNS = 300  # turns a pallet stays out of missions after one failed to plan


@dataclass
class DispatchStats:
    cancelled: int = 0  # missions dropped because they could not be planned
    missions: int = 0
    rounds: int = 0
    pallets_restocked: int = 0
    items_restocked: int = 0  # capacity minus count when the mission is assigned, summed


class Dispatcher:
    # Called once by the scheduler after relocation, when the order phase starts.
    def __init__(self, problem: Problem, state: WarehouseState, router: GridRouter,
                 restock: RestockPlanner, policy: RestockPolicy = RestockPolicy(),
                 order_policy: OrderPolicy = OrderPolicy(), table=None) -> None:
        self.problem = problem
        self.blacklist: Dict[int, int] = {}  # pallet -> turn until which it is left out of missions
        self.turn = 0
        self.order_policy = order_policy
        self.table = table  # reservation table, for the congestion penalty
        self.state = state
        self.router = router
        self.restock = restock
        self.policy = policy
        self.pending: List[int] = list(range(len(problem.orders)))
        self.reserved: List[int] = [0] * len(problem.pallets)
        self.away: Set[int] = set()  # pallets currently on a restock mission
        self.missions: Dict[int, Tuple[Set[int], int]] = {}  # robot -> (pallets not yet back, zone)
        self.routes: Dict[int, Route] = {}
        self.stats = DispatchStats()
        self._demand = [Counter(order) for order in problem.orders]
        self.draining: Set[int] = set()  # low pallets taking no new reservations
        lines: Counter = Counter()
        units: Counter = Counter()
        for d in self._demand:
            for sku, qty in d.items():
                lines[sku] += 1
                units[sku] += qty
        self.mean_line_qty = {sku: units[sku] / lines[sku] for sku in lines}
        self._idle_key = None  # inputs of the last call to assign that found nothing (see _inputs)
        self.profiles: Dict[int, Dict[int, Tuple[int, Tuple[Tuple[Cell, int], ...]]]] = {}
        self.mean_cost: Dict[int, float] = {}
        if order_policy.choice_window > 1 or order_policy.balance_fraction > 0:
            self._build_profiles()

    # Start-up: each order's route cost (and pick cells with their distance along the route)
    # from every `profile_step`-th column of the fulfillment row, assuming full stock. Order
    # choice compares an order's cost from the robot's column with its average over columns.
    def _build_profiles(self) -> None:
        full = [p.capacity for p in self.state.pallets]
        row = self.problem.fulfill_row
        polish = self.router.polish_restarts
        self.router.polish_restarts = -1  # profiles only rank orders: no polishing
        self.profile_columns = [x for x in range(0, self.problem.width, self.order_policy.profile_step)
                                if self.router.planner.is_passable((x, row))]
        for idx, demand in enumerate(self._demand):
            table = {}
            for x in self.profile_columns:
                try:
                    route = self.router.route((x, row), demand, full)
                except InsufficientStock:
                    break  # unservable even at full stock: never a candidate, so no profile
                arrivals, cur, dist = [], (x, row), 0
                for stop in route.stops:
                    dist += self.router.dist(cur, stop.stand)
                    arrivals.append((stop.stand, dist))
                    dist += stop.qty
                    cur = stop.stand
                table[x] = (route.travel, tuple(arrivals))
            else:
                self.profiles[idx] = table
                self.mean_cost[idx] = sum(c for c, _ in table.values()) / len(table)
        self.router.polish_restarts = polish

    # Estimated duration of an order started from `pos`: profile travel plus one turn per item
    # plus the fulfill turn. Used by end-of-run balancing.
    def _duration(self, idx: int, pos: Cell) -> float:
        x = min(self.profile_columns, key=lambda c: abs(c - pos[0]))
        return self.profiles[idx][x][0] + sum(self._demand[idx].values()) + 1

    # Order choice score (lower is better): cost from the robot's column relative to the
    # order's average, plus the congestion penalty (other robots' reservations near the
    # order's pick cells around the estimated arrival times).
    def _score(self, idx: int, robot_id: int, pos: Cell, turn: int) -> float:
        x = min(self.profile_columns, key=lambda c: abs(c - pos[0]))
        cost, arrivals = self.profiles[idx][x]
        score = cost - self.mean_cost[idx] + abs(pos[1] - self.problem.fulfill_row)
        op = self.order_policy
        if op.congestion_weight > 0 and self.table is not None:
            occupied = self.table._occupied
            r, w = op.congestion_radius, op.congestion_slack
            hits = 0
            for (sx, sy), arrive in arrivals:
                t_mid = turn + arrive
                for dx in range(-r, r + 1):
                    for dy in range(-(r - abs(dx)), r - abs(dx) + 1):
                        for t in range(t_mid - w, t_mid + w + 1):
                            owner = occupied.get((sx + dx, sy + dy, t))
                            if owner is not None and owner != robot_id:
                                hits += 1
            score += op.congestion_weight * hits
        return score

    # Stock not yet promised to any planned trip (zero for pallets away on a mission or draining).
    def unreserved(self) -> List[int]:
        return [0 if (p.pallet_id in self.away or p.pallet_id in self.draining) else p.count - r
                for p, r in zip(self.state.pallets, self.reserved)]

    # Largest unreserved count per SKU: an order line is servable iff its quantity fits.
    def _best_per_sku(self, unreserved: List[int]) -> Dict[int, int]:
        return {sku: max(unreserved[p] for p in pids) for sku, pids in self.router.pallets_by_sku.items()}

    # Whether an order can be served from unreserved stock, one pallet per SKU line.
    def servable(self, order_index: int, best: Dict[int, int]) -> bool:
        return all(best.get(sku, 0) >= qty for sku, qty in self._demand[order_index].items())

    # Restock candidates, low pallets first; also updates the draining set. A pallet is a
    # candidate when it is due (see the module docstring), free to fetch, and its SKU is needed
    # within the window or blocks a pending order. In the end game (fewer than
    # `endgame_orders` pending), only SKUs blocking a pending order qualify. Returns
    # (candidates, whether any candidate is low).
    def _candidates(self, best: Dict[int, int], unservable: List[int]) -> Tuple[List[int], bool]:
        policy, pallets = self.policy, self.state.pallets
        endgame = len(self.pending) < policy.endgame_orders
        window_demand: Counter = Counter()
        if not endgame:
            for idx in self.pending[: policy.window]:
                window_demand.update(self._demand[idx])
        reorder = {sku: policy.reorder * q for sku, q in self.mean_line_qty.items()}
        for idx in unservable:
            for sku, qty in self._demand[idx].items():
                if best.get(sku, 0) < qty:
                    reorder[sku] = max(reorder.get(sku, 0), qty)
                    window_demand[sku] = max(window_demand[sku], qty)
        ranked: List[Tuple[bool, float, int]] = []
        for p in pallets:
            sku, pid = p.sku, p.pallet_id
            if self.blacklist.get(pid, -1) >= self.turn:
                continue
            if window_demand[sku] == 0 or pid in self.away:
                continue
            projected = p.count - self.reserved[pid]
            share = window_demand[sku] / len(self.router.pallets_by_sku[sku])
            low = projected < reorder.get(sku, 0)
            if not low and (projected >= reorder.get(sku, 0) + share or p.count > policy.fill_cap * p.capacity):
                continue
            if p.count >= p.capacity:
                continue
            if self.reserved[pid] > 0:
                if low:
                    self.draining.add(pid)
                continue
            ranked.append((not low, p.count / p.capacity, pid))
        ranked.sort()
        return [pid for _, _, pid in ranked], any(not lazy for lazy, _, _ in ranked)

    # Everything a call to assign that finds nothing depends on: the pending orders (orders only
    # ever leave the list), stock and reservations, pallets away or draining, pallets
    # blacklisted at this turn, the number of missions, and whether missions are allowed. Not
    # the robot or its position: those only matter once a mission launches or an order is
    # servable, and then assign never returns None. Called by assign.
    def _inputs(self, allow_missions: bool) -> tuple:
        return (len(self.pending), allow_missions, len(self.missions),
                tuple(p.count for p in self.state.pallets), tuple(self.reserved),
                frozenset(self.away), frozenset(self.draining),
                frozenset(pid for pid, until in self.blacklist.items() if until >= self.turn))

    # Called by the scheduler when robot `robot_id` at `robot_pos` needs work. Returns a
    # restock mission, an order, or None (the robot then stays where it is or parks).
    # Robots left idle by a stock shortage ask every turn; a call whose inputs (see _inputs)
    # equal those of a previous call that found nothing and changed nothing returns None at
    # once, instead of scanning every pending order again. The answer is the same either way.
    def assign(self, robot_id: int, robot_pos: Cell, turn: int = 0,
               allow_missions: bool = True) -> Optional[Union[OrderAssignment, MissionAssignment]]:
        self.turn = turn
        key = self._inputs(allow_missions)
        if key == self._idle_key:
            return None
        result = self._assign(robot_id, robot_pos, turn, allow_missions)
        # Cache only a call that left its inputs unchanged (a call can grow the draining set,
        # and the next call then sees different inputs).
        self._idle_key = key if result is None and self._inputs(allow_missions) == key else None
        return result

    # The assignment itself; called by assign.
    def _assign(self, robot_id: int, robot_pos: Cell, turn: int,
                allow_missions: bool) -> Optional[Union[OrderAssignment, MissionAssignment]]:
        unreserved = self.unreserved()
        best = self._best_per_sku(unreserved)
        flags = [(idx, self.servable(idx, best)) for idx in self.pending]
        unservable = [idx for idx, ok in flags if not ok]
        candidates, any_low = self._candidates(best, unservable)
        if allow_missions and candidates and any_low and len(self.missions) < self.policy.max_restockers:
            mission = self._mission(robot_id, robot_pos, candidates)
            if mission is not None:
                return mission
        if self.draining:  # draining may have changed what is servable
            unreserved = self.unreserved()
            best = self._best_per_sku(unreserved)
            flags = [(idx, self.servable(idx, best)) for idx in self.pending]

        servable = [idx for idx, ok in flags if ok]
        if self.profiles and len(servable) > 1:
            if len(self.pending) <= self.order_policy.balance_fraction * len(self._demand):
                # End of the run: longest remaining order first (estimated travel from here plus
                # its items), so only short orders are left at the very end.
                best_idx = max(servable, key=lambda i: (self._duration(i, robot_pos), -i))
            else:
                window = servable[: self.order_policy.choice_window]
                best_idx = min(window, key=lambda i: (self._score(i, robot_id, robot_pos, turn), i))
            servable.remove(best_idx)
            servable.insert(0, best_idx)
        for idx in servable:
            try:
                route = self.router.route(robot_pos, self._demand[idx], unreserved)
            except InsufficientStock:  # cannot happen after servable(), but stay safe
                continue
            for stop in route.stops:
                self.reserved[stop.pallet_id] += stop.qty
            self.pending.remove(idx)
            self.routes[idx] = route
            return OrderAssignment(idx, route)
        return None

    # Builds a chained restock mission from the ranked candidates, or None.
    def _mission(self, robot_id: int, robot_pos: Cell, candidates: List[int]) -> Optional[MissionAssignment]:
        pallets = self.state.pallets
        need = {p.sku: 1 << 30 for p in pallets}  # selection is per pallet; SKUs never run out of need
        gain = {pid: pallets[pid].capacity - pallets[pid].count for pid in candidates}
        busy = [zone for _, zone in self.missions.values()]
        rounds: List[list] = []
        chosen: Set[int] = set()
        near = robot_pos
        for r in range(self.policy.max_rounds):
            pool = [p for p in candidates if p not in chosen]
            batch = self.restock.select_batch(near, pool, need, gain, busy, local=r > 0)
            if not batch:
                break
            rounds.append(batch)
            chosen |= {m.pallet_id for m in batch}
            near = batch[-1].pose
        if not rounds:
            return None

        ops = self.restock.sequence(robot_pos, rounds)
        self.away |= chosen
        self.draining -= chosen
        self.missions[robot_id] = (set(chosen), self.restock.zone(rounds[0][0].pallet_id))
        self.stats.missions += 1
        self.stats.rounds += len(rounds)
        self.stats.pallets_restocked += len(chosen)
        self.stats.items_restocked += sum(gain[p] for p in chosen)
        return MissionAssignment(tuple(ops))

    # Called by the scheduler when a mission could not be planned (the static feasibility checks
    # are approximate): undoes its bookkeeping and leaves its pallets out of missions for a while.
    def cancel_mission(self, robot_id: int, ops, turn: int) -> None:
        pallets, _ = self.missions.pop(robot_id)
        self.away -= pallets
        for pid in pallets:
            self.blacklist[pid] = turn + BLACKLIST_TURNS
        self.stats.missions -= 1
        self.stats.rounds -= sum(1 for kind, _ in ops if kind == "refill")
        self.stats.pallets_restocked -= len(pallets)
        self.stats.cancelled += 1

    # Called by the scheduler after each applied pick, so reservations track real stock.
    def picked(self, pallet_id: int) -> None:
        self.reserved[pallet_id] -= 1
        assert self.reserved[pallet_id] >= 0

    # Called by the scheduler after each applied undock: the pallet is back, refilled.
    def returned(self, robot_id: int, pallet_id: int) -> None:
        self.away.discard(pallet_id)
        remaining, _ = self.missions[robot_id]
        remaining.discard(pallet_id)
        if not remaining:
            del self.missions[robot_id]

    # Whether any order is still waiting to be assigned.
    def has_pending(self) -> bool:
        return bool(self.pending)
