"""Scheduler: the main loop.

A run has two phases.
  1. Relocation (see relocation.py): one pallet of every SKU is moved into the forward pick area
     near the fulfillment row, and high-turnover reserves into rack slots nearer to it. Robots
     take moves until all are done; then every planning component is rebuilt from the new
     layout.
  2. Orders. Each turn:
     a. every idle robot asks the dispatcher for work: an order trip or a restock mission,
        planned in space-time against the tasks already reserved (spacetime.plan_trip /
        plan_mission); a robot with nothing to do on the fulfillment row parks elsewhere;
     b. each robot contributes its next step (an action, or a deliberate wait);
     c. the turn is checked, applied to the state, and recorded; picks release reservations and
        undocks return restocked pallets to service.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

from .actions import ActionKind
from .checker import check_turn
from .controller import RobotController, TaskLabel
from .dispatcher import DispatchStats, Dispatcher, MissionAssignment, OrderPolicy, RestockPolicy
from .grid_router import GridRouter
from .output import MoveLog
from .planner import StaticGridPlanner
from .problem import PalletSpec, Problem
from .relocation import RelocationPlanner
from .restock import RestockPlanner
from .spacetime import (PlanningError, PlanningStats, ReservationTable, SpaceTimePlanner, TripStop,
                        UnreachableGoal, plan_mission, plan_trip)
from .state import WarehouseState

TURN_CAP = 1_000_000  # safety guard only: a run stops here if a bug keeps it from finishing


@dataclass(frozen=True)
class RunResult:
    turns: int  # turns simulated (timesteps 0 .. turns-1)
    orders_fulfilled: int
    orders_total: int
    orders_pending: int  # not fulfilled and never assigned
    reason: str
    planning: PlanningStats = field(default_factory=PlanningStats)
    dispatch: DispatchStats = field(default_factory=DispatchStats)


class Scheduler:
    # Called once by main (or a test) to set up the whole run. `route_polish` is the number of
    # random restarts for route polishing, or -1 for no polishing; `seed` (evaluation only)
    # breaks ties in the relocation matching differently.
    def __init__(self, problem: Problem, *, policy: RestockPolicy = RestockPolicy(),
                 order_policy: OrderPolicy = OrderPolicy(), row0_picking: bool = True,
                 route_polish: int = 0, reserve_min_gain: int = 8, seed: Optional[int] = None,
                 progress_every: int = 0, max_turns: int = TURN_CAP) -> None:
        self.problem = problem
        self.max_turns = max_turns
        self.policy, self.order_policy = policy, order_policy
        self.row0_picking = row0_picking
        self.route_polish = route_polish
        self.reserve_min_gain = reserve_min_gain
        self.seed = seed
        self.state = WarehouseState(problem)
        self.controllers: Dict[int, RobotController] = {r: RobotController(r) for r in range(problem.num_robots)}
        self.log = MoveLog()
        self.progress_every = progress_every  # print a progress line every N turns (0: never)
        self._started = time.perf_counter()
        self.relocation_turns = 0
        self.relocation_moves = 0
        self.reserve_moves = 0

    # Sets up every planning component of the order phase from `problem`, whose pallet
    # positions are the relocated layout and whose robot starts are the robots' current cells:
    # obstacle map, router, restock planner, dispatcher (with its order-choice profiles),
    # reservation table and space-time planner. Robots hold their cells from turn t0.
    def _build(self, problem: Problem, t0: int) -> None:
        self.static = StaticGridPlanner(problem.width, problem.height, {p.pos for p in problem.pallets})
        positions = lambda pid: self.state.pallets[pid].pos
        self.router = GridRouter(problem, self.static, row0_picking=self.row0_picking, positions=positions,
                                 polish_restarts=self.route_polish)
        restock = RestockPlanner(problem, self.static, fulfill_row_ok=True, positions=positions)
        self.table = ReservationTable()
        self.dispatcher = Dispatcher(problem, self.state, self.router, restock, self.policy,
                                     self.order_policy, self.table)
        # Holds on the fulfillment row are soft and idle robots park off it, so no robot blocks
        # a row-0 cell indefinitely. (With hard holds, robots finishing orders side by side
        # could box a robot in above a pallet.)
        self.planner = SpaceTimePlanner(self.static, self.table, problem.fulfill_row, problem.replenish_row,
                                        self._rest_rows(problem), soft_fulfill=True)
        for rid, pos in enumerate(problem.robot_starts):
            self.table.hold(rid, pos, t0)

    # Rest rows: rows with no pallet in or beside them (`extra_rows` count as pallet rows), other
    # than the fulfillment and restock rows.
    @staticmethod
    def _rest_rows(problem: Problem, extra_rows=()) -> List[int]:
        rows = {p.pos[1] for p in problem.pallets} | set(extra_rows)
        return [y for y in range(problem.height)
                if y not in (problem.fulfill_row, problem.replenish_row) and not ({y - 1, y, y + 1} & rows)]

    # Relocation phase (see relocation.py): forward copies into the forward rows, then
    # high-turnover reserves into the best rack slots the forward moves emptied. Returns the
    # first turn after the phase.
    def _relocate(self) -> int:
        problem = self.problem
        static = StaticGridPlanner(problem.width, problem.height, {p.pos for p in problem.pallets})
        positions = lambda pid: self.state.pallets[pid].pos
        restock = RestockPlanner(problem, static, fulfill_row_ok=True, positions=positions)
        reloc = RelocationPlanner(problem, static, restock, seed=self.seed)
        table = ReservationTable()
        planner = SpaceTimePlanner(static, table, problem.fulfill_row, problem.replenish_row,
                                   self._rest_rows(problem, extra_rows=reloc.rows))
        for rid in range(problem.num_robots):
            table.hold(rid, self.state.robots[rid].pos, 0)
        forward_moves = reloc.assign()
        reserve_moves = reloc.reserve_moves(forward_moves, self.reserve_min_gain)
        moves = sorted(forward_moves, key=lambda m: (-m.estimate, m.pallet_id)) + reserve_moves
        self.relocation_moves = len(moves)
        self.reserve_moves = len(reserve_moves)
        return self._run_moves(moves, reloc, planner, table)

    # Runs the relocation moves from turn 0: each idle robot takes the feasible move with the
    # nearest pickup (longer moves break ties); a move into a rack slot waits until that slot's
    # pallet has left; robots with nothing left park on a rest row. Returns the turn at which
    # every move is done and every robot idle.
    def _run_moves(self, moves, reloc, planner, table) -> int:
        moves = list(moves)
        static, restock, positions = reloc.static, reloc.restock, reloc.restock.positions
        filled: set = set()  # targets placed or being placed
        parked = set()
        failures: Dict[int, int] = {}
        for turn in range(self.max_turns):
            for ctrl in self.controllers.values():
                if not ctrl.idle or ctrl.robot_id in parked:
                    continue
                pos = self.state.robots[ctrl.robot_id].pos
                loaded = False
                order = sorted(moves, key=lambda m: (min(static.distance(pos, o[1])
                                                         for o in restock.options_at(positions(m.pallet_id))),
                                                     -m.estimate))
                occupied = {pp.pos for pp in self.state.pallets}
                for move in order:
                    if move.target in occupied:
                        continue  # the target slot's own pallet has not left yet
                    ops = reloc.ops(move.pallet_id, move.target, frozenset(filled - {move.target}))
                    if ops is None:
                        continue
                    try:
                        trip = plan_mission(planner, ctrl.robot_id, pos, turn, ops, rest=False,
                                            enterable=frozenset({move.target}))
                    except PlanningError:
                        table.hold(ctrl.robot_id, pos, turn)  # stays put; try again next turn
                        failures[move.pallet_id] = failures.get(move.pallet_id, 0) + 1
                        if failures[move.pallet_id] > 20:
                            raise
                        continue
                    moves.remove(move)
                    filled.add(move.target)
                    ctrl.load(f"relocate pallet {move.pallet_id}", trip.steps)
                    loaded = True
                    break
                if not loaded and not moves:
                    trip = plan_mission(planner, ctrl.robot_id, pos, turn, [])
                    ctrl.load("park", trip.steps)
                    parked.add(ctrl.robot_id)
                elif not loaded:
                    table.hold(ctrl.robot_id, pos, turn)  # nothing feasible now: hold until next turn
            steps = [s for s in (c.pop_step() for c in self.controllers.values()) if s is not None]
            if not steps:
                if moves:
                    raise PlanningError(f"relocation stuck with {len(moves)} moves left")
                return turn
            actions = [s.action for s in steps if s.action is not None]
            check_turn(self.state, actions)
            self.state.apply(actions)
            self.log.record(turn, steps)
            if self.progress_every and (turn + 1) % self.progress_every == 0:
                print(f"turn {turn + 1:>7,}: relocating, {len(moves)} moves left", file=sys.stderr, flush=True)
        raise PlanningError("relocation did not finish within the turn cap")

    # Called every `progress_every` turns: one status line on stderr.
    def _report_progress(self, turns_done: int) -> None:
        total = len(self.problem.orders)
        done = self.state.fulfilled_count
        restocking = len(self.dispatcher.missions)
        print(f"turn {turns_done:>7,}: {done}/{total} orders fulfilled, "
              f"{restocking} robot(s) restocking, {self.dispatcher.stats.missions} missions so far, "
              f"{time.perf_counter() - self._started:.0f}s elapsed", file=sys.stderr, flush=True)

    # Builds the RunResult reported by main and the tests.
    def _result(self, turns: int, reason: str) -> RunResult:
        return RunResult(turns, self.state.fulfilled_count, len(self.problem.orders),
                         len(self.dispatcher.pending), reason, self.planner.stats, self.dispatcher.stats)

    # Called by main: relocation, then orders until every order is fulfilled or nothing more
    # can happen.
    def run(self) -> RunResult:
        start = self._relocate()
        self.relocation_turns = start
        relocated = replace(
            self.problem,
            pallets=tuple(PalletSpec(p.pallet_id, self.state.pallets[p.pallet_id].pos, p.sku)
                          for p in self.problem.pallets),
            robot_starts=tuple(self.state.robots[r].pos for r in range(self.problem.num_robots)))
        self._build(relocated, start)
        for turn in range(start, self.max_turns):
            if self.state.orders_remaining == 0:
                return self._result(turn, "all orders fulfilled")
            for ctrl in self.controllers.values():
                if not ctrl.idle:
                    continue
                pos = self.state.robots[ctrl.robot_id].pos
                task = self.dispatcher.assign(ctrl.robot_id, pos, turn)
                if isinstance(task, MissionAssignment):
                    try:
                        trip = plan_mission(self.planner, ctrl.robot_id, pos, turn, task.ops)
                    except UnreachableGoal:
                        # The mission's static checks were too optimistic: drop it, hold the
                        # robot's cell again, and give it an order instead.
                        self.dispatcher.cancel_mission(ctrl.robot_id, task.ops, turn)
                        self.table.hold(ctrl.robot_id, pos, turn)
                        task = self.dispatcher.assign(ctrl.robot_id, pos, turn, allow_missions=False)
                    else:
                        ctrl.load("restock", trip.steps)
                        continue
                if task is not None:
                    stops = [TripStop(s.stand, s.pallet_pos, s.qty) for s in task.route.stops]
                    trip = plan_trip(self.planner, ctrl.robot_id, pos, turn, stops)
                    ctrl.load(f"order {task.order_index}", trip.steps)
                elif pos[1] == self.problem.fulfill_row:
                    # Parking rule: nothing to do, so leave the fulfillment row (its hold is soft).
                    trip = plan_mission(self.planner, ctrl.robot_id, pos, turn, [])
                    ctrl.load("park", trip.steps)

            steps = [s for s in (c.pop_step() for c in self.controllers.values()) if s is not None]
            if not steps:
                # Every robot is idle and nothing could be assigned: the state can no longer change.
                return self._result(turn, "stuck: no servable orders and no restock possible")
            actions = [s.action for s in steps if s.action is not None]
            check_turn(self.state, actions)
            self.state.apply(actions)
            for st in steps:
                a = st.action
                if a is None:
                    continue
                if a.kind is ActionKind.PICK:
                    self.dispatcher.picked(self.state.pallet_at(a.target).pallet_id)
                elif a.kind is ActionKind.UNDOCK and st.label is TaskLabel.UNDOCK:
                    self.dispatcher.returned(a.robot_id, self.state.pallet_at(a.target).pallet_id)
            self.log.record(turn, steps)
            if turn % 1000 == 999:
                self.table.forget_before(turn)
            if self.progress_every and (turn + 1) % self.progress_every == 0:
                self._report_progress(turn + 1)

        if self.state.orders_remaining == 0:
            return self._result(self.max_turns, "all orders fulfilled")
        return self._result(self.max_turns, "turn cap reached")
