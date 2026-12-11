"""Space-time planning for several robots, with or without docked pallets.

Timeline convention: "robot r is at cell c at time t" means c is r's position at the start of
turn t (equivalently, after turn t-1). No two entities may end a turn on the same square, so
the reservation table records vertex reservations (cell, time); robots may swap and follow
into vacated cells. The one edge rule concerns docked pallets: a pallet may not move into a
cell another robot's pallet holds at the start of the turn, nor out of a cell another robot's
pallet enters (ReservationTable.pallet_handover; see checker.py).

A robot's footprint is its own cell plus the cells of its docked pallets, at fixed offsets
(a docked pallet never changes side). The search state is still (robot cell, time); a state
is valid when every footprint cell is on the grid, passable (not a static pallet slot, except
the home slots of the pallets this robot is carrying) and unreserved by other robots.

Each robot's whole task (an order trip or a restock mission) is planned when it is assigned,
against the reservations of robots planned earlier, and then reserved. When its task ends,
the robot holds its final cell until it plans its next one. A task is a sequence of legs, each
a space-time A* to the next goal, arriving at a time when the goal stays free for the turns
spent there (picking, docking, undocking), or forever for the final resting cell.

Waiting in place is an ordinary A* action; every turn spent waiting is labelled WAIT in the
task log, so the time lost to blocking shows up in the time breakdown.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .actions import Action, ActionKind
from .controller import Step, TaskLabel
from .geometry import DIRECTIONS, Cell
from .planner import StaticGridPlanner

Offset = Tuple[int, int]
SOFT_GRACE = 1  # turns a soft hold on the fulfillment row lasts after the task ends
MAX_BACKTRACK_DELAY = 64  # largest extra arrival delay tried when backtracking a segment


class PlanningError(RuntimeError):
    """No plan could be found even after the fallbacks (would indicate a deadlock)."""


class UnreachableGoal(PlanningError):
    """The goal cannot be reached on the static grid with this footprint (a geometry bug in
    the task, not congestion): waiting or backtracking cannot help."""


class ReservationTable:
    # One table per run, shared by all robots.
    def __init__(self) -> None:
        self._occupied: Dict[Tuple[int, int, int], int] = {}  # (x, y, t) -> robot
        self._pallet: Dict[Tuple[int, int, int], int] = {}  # (x, y, t) -> robot, cells of its pallets
        self._last: Dict[Cell, Dict[int, int]] = {}  # cell -> robot -> latest reserved time
        self._holds: Dict[Cell, Tuple[int, int, Optional[int]]] = {}  # cell -> (robot, from, until or None)
        self._blocked: Dict[Cell, int] = {}  # cell -> time from which a placed pallet occupies it forever
        self._held_by: Dict[int, Cell] = {}

    # Called by the A* search for every footprint cell of every candidate state: may `robot`
    # occupy `cell` at time t?
    def is_free(self, cell: Cell, t: int, robot: int) -> bool:
        owner = self._occupied.get((cell[0], cell[1], t))
        if owner is not None and owner != robot:
            return False
        since = self._blocked.get(cell)
        if since is not None and t >= since:
            return False
        hold = self._holds.get(cell)
        return hold is None or hold[0] == robot or hold[1] > t or (hold[2] is not None and t > hold[2])

    # Called when choosing where a task ends: may `robot` stay at `cell` from time t onward?
    def is_free_forever(self, cell: Cell, t: int, robot: int) -> bool:
        if cell in self._blocked:
            return False
        hold = self._holds.get(cell)
        if hold is not None and hold[0] != robot and (hold[2] is None or hold[2] >= t):
            return False
        return all(last < t for r, last in self._last.get(cell, {}).items() if r != robot)

    # Called once a task is planned: reserves the robot's footprint cells at times t0, t0+1, ...
    def reserve(self, robot: int, footprints: Sequence[Sequence[Cell]], t0: int) -> None:
        for i, cells in enumerate(footprints):
            for k, cell in enumerate(cells):
                self._occupied[(cell[0], cell[1], t0 + i)] = robot
                if k > 0:  # every footprint cell after the robot's own holds one of its pallets
                    self._pallet[(cell[0], cell[1], t0 + i)] = robot
                per_robot = self._last.setdefault(cell, {})
                per_robot[robot] = max(per_robot.get(robot, -1), t0 + i)

    # Called when a task places a pallet permanently (relocation): `cell` is occupied from
    # time t on, for every robot.
    def block(self, cell: Cell, t: int) -> None:
        self._blocked[cell] = t

    # Called at the end of a task (and at start-up): the robot occupies `cell` from time t
    # until it next plans. A soft hold (`until` given) blocks others only up to time `until`:
    # used where the robot is guaranteed to replan (and move or reserve) by then.
    def hold(self, robot: int, cell: Cell, t: int, until: Optional[int] = None) -> None:
        self.release_hold(robot)
        previous = self._holds.get(cell)
        if previous is not None:  # an expired soft hold of another robot on the same cell
            self._held_by.pop(previous[0], None)
        self._holds[cell] = (robot, t, until)
        self._held_by[robot] = cell

    # Called just before a robot plans its next task, freeing its resting cell for the search.
    def release_hold(self, robot: int) -> None:
        cell = self._held_by.pop(robot, None)
        if cell is not None and self._holds.get(cell, (None,))[0] == robot:
            del self._holds[cell]

    # Called periodically by the scheduler to drop reservations that are already in the past.
    def forget_before(self, t: int) -> None:
        stale = [k for k in self._occupied if k[2] < t]
        for k in stale:
            del self._occupied[k]
            self._pallet.pop(k, None)

    # Whether `robot` moving one of its pallets from `old` (time t) to `new` (time t+1) would
    # hand a cell over between two robots' pallets in one turn: its pallet entering a cell
    # another robot's pallet holds at t, or leaving a cell another robot's pallet enters at
    # t+1. The official simulator mishandles both (it updates a pallet grid robot by robot, so
    # a pallet entering a cell vacated later in the same turn is erased from the grid), unlike
    # robots following robots or pallets.
    def pallet_handover(self, old: Cell, new: Cell, t: int, robot: int) -> bool:
        a = self._pallet.get((new[0], new[1], t))
        if a is not None and a != robot:
            return True
        b = self._pallet.get((old[0], old[1], t + 1))
        return b is not None and b != robot


@dataclass
class PlanningStats:
    legs: int = 0
    search_failures: int = 0  # A* gave up (expansion or horizon limit)
    fallback_waits: int = 0  # turns waited in place before retrying a failed leg
    backtracks: int = 0  # times a segment was re-planned to arrive later
    expansions: int = 0


class SpaceTimePlanner:
    # One planner per run, over the static grid (pallets in their slots) and the shared
    # reservation table. `rest_rows` are the cross-aisle rows where robots may rest.
    def __init__(self, static: StaticGridPlanner, table: ReservationTable, fulfill_row: int,
                 replenish_row: int, rest_rows: Iterable[int],
                 *, max_expansions: int = 60_000, horizon: int = 400, soft_fulfill: bool = False) -> None:
        self.static = static
        self.table = table
        self.fulfill_row = fulfill_row
        self.replenish_row = replenish_row
        self.rest_rows = frozenset(rest_rows)
        # Soft fulfillment row: robots ending a task there hold their cell only SOFT_GRACE turns
        # (the scheduler replans or parks them at once), so cells on the row can be pick cells.
        self.soft_fulfill = soft_fulfill
        self.max_expansions = max_expansions
        self.horizon = horizon
        self.stats = PlanningStats()
        cells = [(x, y) for y in range(static.height) for x in range(static.width) if static.is_passable((x, y))]
        self._goal_kinds = {
            "fulfill": lambda c: c[1] == fulfill_row,
            "refill": lambda c: c[1] == replenish_row,
            "rest": lambda c: c[1] in self.rest_rows,
        }
        self._dist_to = {
            kind: self._multi_source_distances([c for c in cells if pred(c)])
            for kind, pred in self._goal_kinds.items()
        }
        self._cells = cells
        self._footprint_dist: Dict[tuple, Dict[Cell, int]] = {}

    # Heuristic for a robot carrying pallets: BFS distance to the goal over the static grid,
    # counting only cells where the whole footprint fits (on the grid, passable or one of the
    # carried pallets' home slots). Exact for static obstacles, so a carried pallet that rules
    # out a narrow gap does not send the space-time search flooding the area around it.
    # Cached per (goal, offsets, allowed). A start missing from the map cannot reach the goal.
    def _footprint_distances(self, goal, offsets: Tuple[Offset, ...], allowed: FrozenSet[Cell]) -> Dict[Cell, int]:
        key = (goal, offsets, allowed)
        hit = self._footprint_dist.get(key)
        if hit is not None:
            return hit
        static, width, height = self.static, self.static.width, self.static.height

        def fits(cell: Cell) -> bool:
            for dx, dy in ((0, 0),) + offsets:
                c = (cell[0] + dx, cell[1] + dy)
                if not (0 <= c[0] < width and 0 <= c[1] < height):
                    return False
                if c not in allowed and not static.is_passable(c):
                    return False
            return True

        if isinstance(goal, str):
            pred = self._goal_kinds[goal]
            sources = [c for c in self._cells if pred(c) and fits(c)]
        else:
            sources = [goal] if fits(goal) else []
        dist = {c: 0 for c in sources}
        queue = deque(sources)
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRECTIONS:
                n = (x + dx, y + dy)
                if n not in dist and fits(n):
                    dist[n] = dist[(x, y)] + 1
                    queue.append(n)
        if len(self._footprint_dist) > 4096:
            self._footprint_dist.clear()
        self._footprint_dist[key] = dist
        return dist

    # Called once per goal kind at construction: BFS distance from every cell to the nearest
    # goal cell, used as the A* heuristic for legs that end on a whole row or band.
    def _multi_source_distances(self, sources: Sequence[Cell]) -> Dict[Cell, int]:
        dist = {c: 0 for c in sources}
        queue = deque(sources)
        while queue:
            x, y = queue.popleft()
            for dx, dy in DIRECTIONS:
                n = (x + dx, y + dy)
                if n not in dist and self.static.is_passable(n):
                    dist[n] = dist[(x, y)] + 1
                    queue.append(n)
        return dist

    # Called by the task planners for each leg. Returns the robot's cells at t0, t0+1, ...,
    # ending at the goal (a cell, or a goal kind: "fulfill", "refill", "rest") where the robot
    # can then stay `dwell` more turns (forever if dwell is None). `offsets` are the docked
    # pallets' offsets; `allowed` are pallet slots the footprint may enter; the robot may not
    # arrive before time `not_before`. None on failure.
    def plan_leg(self, robot: int, start: Cell, t0: int, goal, dwell: Optional[int],
                 offsets: Sequence[Offset] = (), allowed: FrozenSet[Cell] = frozenset(),
                 not_before: int = 0, blocked: FrozenSet[Cell] = frozenset(),
                 parked: FrozenSet[Cell] = frozenset(),
                 forever: FrozenSet[Cell] = frozenset()) -> Optional[List[Cell]]:
        self.stats.legs += 1
        table, static = self.table, self.static
        width, height = static.width, static.height
        footprint = [(0, 0)] + list(offsets)
        if offsets:
            fp_dist = self._footprint_distances(goal, tuple(offsets), frozenset(allowed))
            if start not in fp_dist:
                raise UnreachableGoal(f"robot {robot}: {goal} unreachable from {start} with footprint {offsets}")
            heuristic = lambda c: fp_dist.get(c, 10 ** 6)
            is_goal = self._goal_kinds[goal] if isinstance(goal, str) else (lambda c: c == goal)
        elif isinstance(goal, str):
            dist_map, is_goal = self._dist_to[goal], self._goal_kinds[goal]
            heuristic = lambda c: dist_map.get(c, 0)
        else:
            heuristic = lambda c: static.distance(goal, c)
            is_goal = lambda c: c == goal

        # Whether the robot (with its footprint) may stand at `cell` at time t.
        def valid(cell: Cell, t: int) -> bool:
            x, y = cell
            for dx, dy in footprint:
                c = (x + dx, y + dy)
                if not (0 <= c[0] < width and 0 <= c[1] < height):
                    return False
                if c not in allowed and not static.is_passable(c):
                    return False
                if c in blocked or not table.is_free(c, t, robot):
                    return False
            for c in parked:  # pallets this task has set down must stay unclaimed meanwhile
                if not table.is_free(c, t, robot):
                    return False
            return True

        # Whether the robot can stay on the goal long enough after arriving at time t.
        def goal_ok(cell: Cell, t: int) -> bool:
            if any(not table.is_free_forever(c, t, robot) for c in forever):
                return False
            if dwell is None:
                return all(table.is_free_forever((cell[0] + dx, cell[1] + dy), t, robot) for dx, dy in footprint)
            return all(valid(cell, t + i) for i in range(1, dwell + 1))

        counter = 0
        heap = [(heuristic(start), 0, counter, start, t0)]
        parent: Dict[Tuple[Cell, int], Optional[Tuple[Cell, int]]] = {(start, t0): None}
        expansions = 0
        while heap:
            _, g, _, cell, t = heapq.heappop(heap)
            if t >= not_before and is_goal(cell) and goal_ok(cell, t):
                path = []
                node: Optional[Tuple[Cell, int]] = (cell, t)
                while node is not None:
                    path.append(node[0])
                    node = parent[node]
                path.reverse()
                self.stats.expansions += expansions
                return path
            expansions += 1
            if expansions > self.max_expansions:
                break
            nt = t + 1
            if nt - t0 > self.horizon:
                continue
            x, y = cell
            for nxt in ((x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nxt, nt) in parent or not valid(nxt, nt):
                    continue
                if offsets and nxt != cell and any(
                        table.pallet_handover((x + ox, y + oy), (nxt[0] + ox, nxt[1] + oy), t, robot)
                        for ox, oy in offsets):
                    continue
                parent[(nxt, nt)] = (cell, t)
                counter += 1
                heapq.heappush(heap, (g + 1 + heuristic(nxt), g + 1, counter, nxt, nt))
        self.stats.expansions += expansions
        self.stats.search_failures += 1
        return None

    # Called by the task planners when plan_leg fails: waits in place (always possible, since
    # the robot's own footprint is reserved for it) and retries, up to `max_waits` turns.
    def plan_leg_with_fallback(self, robot: int, start: Cell, t0: int, goal, dwell: Optional[int],
                               offsets: Sequence[Offset] = (), allowed: FrozenSet[Cell] = frozenset(),
                               max_waits: int = 300, not_before: int = 0,
                               blocked: FrozenSet[Cell] = frozenset(),
                               forever: FrozenSet[Cell] = frozenset()) -> List[Cell]:
        waited: List[Cell] = []
        for _ in range(max_waits + 1):
            leg = self.plan_leg(robot, start, t0 + len(waited), goal, dwell, offsets, allowed, not_before,
                                blocked, parked=blocked, forever=forever)
            if leg is not None:
                return waited + leg if waited else leg
            footprint = [(start[0] + dx, start[1] + dy) for dx, dy in [(0, 0)] + list(offsets)] + list(blocked)
            if not all(self.table.is_free(c, t0 + len(waited) + 1, robot) for c in footprint):
                break
            waited.append(start)
            self.stats.fallback_waits += 1
        raise PlanningError(f"robot {robot}: no path from {start} at t={t0} to {goal}")


@dataclass(frozen=True)
class TripStop:
    stand: Cell
    pallet_pos: Cell
    qty: int


@dataclass(frozen=True)
class MissionPallet:
    pallet_id: int
    slot: Cell  # the pallet's home cell
    offset: Offset  # pallet position minus robot position while docked
    pose: Cell  # robot cell when docking and undocking (slot - offset)


@dataclass
class Trip:
    steps: List[Step] = field(default_factory=list)  # one per turn, starting at t0
    end_cell: Optional[Cell] = None
    end_time: int = 0  # time from which the robot rests at end_cell


class _TaskBuilder:
    """Accumulates one task's steps and per-turn footprints, then reserves them."""

    # Called by plan_trip / plan_mission to start a task at `start`, time t0.
    def __init__(self, planner: SpaceTimePlanner, robot: int, start: Cell, t0: int) -> None:
        self.planner = planner
        self.robot = robot
        self.cur = start
        self.t = t0
        self.t0 = t0
        self.carried: Dict[int, MissionPallet] = {}
        self.empty: Set[Cell] = set()  # slot cells this task has vacated (its footprint may enter)
        self.parked: Dict[int, Cell] = {}  # pallets this task set down off-slot, to re-dock
        self.placed: Dict[Cell, int] = {}  # cells this task fills permanently -> from time
        self.steps: List[Step] = []
        self.footprints: List[List[Cell]] = [self._footprint(start)]
        planner.table.release_hold(robot)

    # Cells this task occupies when the robot stands at `cell`: the robot, its docked pallets,
    # and any pallet it has parked (reserved so no other robot runs into it).
    def _footprint(self, cell: Cell) -> List[Cell]:
        return ([cell] + [(cell[0] + m.offset[0], cell[1] + m.offset[1]) for m in self.carried.values()]
                + list(self.parked.values()))

    # Plans one leg to `goal` with the current footprint and appends it as move/wait steps.
    def leg(self, goal, dwell: Optional[int], label: TaskLabel, not_before: int = 0,
            forever: FrozenSet[Cell] = frozenset()) -> None:
        offsets = [m.offset for m in self.carried.values()]
        path = self.planner.plan_leg_with_fallback(self.robot, self.cur, self.t, goal, dwell, offsets,
                                                   frozenset(self.empty), not_before=not_before,
                                                   blocked=frozenset(self.parked.values()) | frozenset(self.placed),
                                                   forever=forever)
        for a, b in zip(path, path[1:]):
            if a == b:
                self.steps.append(Step(None, TaskLabel.WAIT, self.robot))
            else:
                self.steps.append(Step(Action(self.robot, ActionKind.MOVE, b), label, self.robot))
            self.footprints.append(self._footprint(b))
        self.cur, self.t = path[-1], self.t + len(path) - 1

    # Appends a turn in which the robot stays put and performs `action` (pick, dock, undock,
    # fulfill); `after` updates the carried pallets once the action has taken effect.
    def act(self, action: Action, label: TaskLabel, after=None) -> None:
        self.steps.append(Step(action, label, self.robot))
        if after is not None:
            after()
        self.footprints.append(self._footprint(self.cur))
        self.t += 1

    # Snapshot of the builder, for backtracking.
    def checkpoint(self) -> tuple:
        return (len(self.steps), len(self.footprints), self.cur, self.t, dict(self.carried),
                set(self.empty), dict(self.parked), dict(self.placed))

    def restore(self, ck: tuple) -> None:
        n_steps, n_fp, self.cur, self.t, carried, empty, parked, placed = ck
        del self.steps[n_steps:]
        del self.footprints[n_fp:]
        self.carried, self.empty, self.parked = dict(carried), set(empty), dict(parked)
        self.placed = dict(placed)

    # Plans `segments` in order; each is (goal, dwell, label, acts) with acts a list of
    # (action, label, after) performed on arrival. Legs are planned one after another, so a
    # leg can end somewhere the robot is then trapped (e.g. it docks a pallet facing a rack
    # just before another robot's reserved path crosses the only exit). When a leg fails,
    # the previous segment is re-planned to arrive later (1, 2, 4, ... turns after its last
    # arrival), up to MAX_BACKTRACK_DELAY.
    def run(self, segments: Sequence[tuple]) -> None:
        checkpoints: List[tuple] = []
        arrivals: List[int] = []
        not_before = [0] * len(segments)
        bump = [1] * len(segments)
        i = 0
        while i < len(segments):
            goal, dwell, label, acts = segments[i][:4]
            forever = segments[i][4] if len(segments[i]) > 4 else frozenset()
            ck = self.checkpoint()
            try:
                self.leg(goal, dwell, label, not_before[i], forever)
            except UnreachableGoal:
                raise
            except PlanningError:
                self.restore(ck)
                j = i - 1
                while j >= 0 and bump[j] > MAX_BACKTRACK_DELAY:
                    j -= 1
                if j < 0:
                    raise
                del checkpoints[j + 1:], arrivals[j + 1:]
                self.restore(checkpoints.pop())
                not_before[j] = arrivals.pop() + bump[j]
                bump[j] *= 2
                for k in range(j + 1, len(segments)):
                    not_before[k], bump[k] = 0, 1
                self.planner.stats.backtracks += 1
                i = j
                continue
            checkpoints.append(ck)
            arrivals.append(self.t)
            for action, act_label, after in acts:
                self.act(action, act_label, after)
            i += 1

    # Reserves everything and makes the robot hold its final cell; returns the Trip. With
    # `soft_end` the hold is soft (the caller guarantees the robot replans when the task ends).
    def finish(self, soft_end: bool = False) -> Trip:
        assert not self.carried, "task ends with pallets still docked"
        self.planner.table.reserve(self.robot, self.footprints, self.t0)
        for cell, since in self.placed.items():
            self.planner.table.block(cell, since)
        soft = soft_end or (self.planner.soft_fulfill and self.cur[1] == self.planner.fulfill_row)
        self.planner.table.hold(self.robot, self.cur, self.t, until=self.t + SOFT_GRACE if soft else None)
        return Trip(self.steps, self.cur, self.t)


# Called by the scheduler when a robot receives an order: plans and reserves the whole trip
# (all pick stops, then the fulfillment row) from `start` at time t0.
def plan_trip(planner: SpaceTimePlanner, robot: int, start: Cell, t0: int,
              stops: Sequence[TripStop]) -> Trip:
    b = _TaskBuilder(planner, robot, start, t0)
    segments = [(stop.stand, stop.qty, TaskLabel.TRAVEL_TO_PICK,
                 [(Action(robot, ActionKind.PICK, stop.pallet_pos), TaskLabel.PICK, None)] * stop.qty)
                for stop in stops]
    # The fulfillment cell must stay free for the fulfill turn and, with a soft fulfillment row,
    # the grace turns after it; otherwise forever (the robot holds it until it replans).
    dwell = 1 + SOFT_GRACE if planner.soft_fulfill else None
    segments.append(("fulfill", dwell, TaskLabel.TRAVEL_TO_FULFILL, []))
    b.run(segments)
    b.act(Action(robot, ActionKind.FULFILL, b.cur), TaskLabel.FULFILL)
    return b.finish()


# Called by the scheduler for a restock mission or a relocation move: carries out `ops` in
# order ("dock" a pallet from its pose, "refill" by driving to the restock row, where pallets
# refill at the end of the arrival turn, "undock" a pallet into its slot, "place" a pallet into
# a new cell that then stays filled, "move" to a cell, "park" a pallet off-slot so it can be
# re-docked from another side), then (with `rest`) moves to a resting cell so it never blocks a
# pick cell. `enterable` are emptied slots the task may fill.
def plan_mission(planner: SpaceTimePlanner, robot: int, start: Cell, t0: int,
                 ops: Sequence[Tuple[str, Optional[MissionPallet]]], rest: bool = True,
                 enterable: FrozenSet[Cell] = frozenset()) -> Trip:
    b = _TaskBuilder(planner, robot, start, t0)
    b.empty |= set(enterable)  # slots emptied earlier that this task may fill

    def docked(m: MissionPallet) -> None:
        b.carried[m.pallet_id] = m
        b.empty.add(m.slot)
        b.parked.pop(m.pallet_id, None)

    def undocked(m: MissionPallet) -> None:
        b.carried.pop(m.pallet_id)
        b.empty.discard(m.slot)

    def parked(m: MissionPallet) -> None:
        b.carried.pop(m.pallet_id)
        b.parked[m.pallet_id] = m.slot

    def placed(m: MissionPallet) -> None:
        b.carried.pop(m.pallet_id)
        b.placed[m.slot] = b.t  # occupied from the end of the undock turn on

    segments = []
    for kind, m in ops:
        if kind == "dock":
            segments.append((m.pose, 1, TaskLabel.TRAVEL_TO_PALLET,
                             [(Action(robot, ActionKind.DOCK, m.slot), TaskLabel.DOCK, lambda m=m: docked(m))]))
        elif kind == "undock":
            segments.append((m.pose, 1, TaskLabel.TRAVEL_TO_SLOT,
                             [(Action(robot, ActionKind.UNDOCK, m.slot), TaskLabel.UNDOCK, lambda m=m: undocked(m))]))
        elif kind == "place":  # relocation: undock into m.slot, which then stays filled for good
            segments.append((m.pose, 1, TaskLabel.TRAVEL_TO_SLOT,
                             [(Action(robot, ActionKind.UNDOCK, m.slot), TaskLabel.UNDOCK, lambda m=m: placed(m))],
                             frozenset({m.slot})))
        elif kind == "move":  # go to m.pose with the current footprint
            segments.append((m.pose, 0, TaskLabel.TRAVEL_TO_PALLET, []))
        elif kind == "park":  # set pallet m down where it is (m.slot), robot at m.pose
            segments.append((m.pose, 1, TaskLabel.REPOSITION,
                             [(Action(robot, ActionKind.UNDOCK, m.slot), TaskLabel.REPOSITION, lambda m=m: parked(m))]))
        elif kind == "refill":
            segments.append(("refill", 0, TaskLabel.TRAVEL_TO_REFILL, []))
        else:
            raise ValueError(f"unknown mission operation {kind!r}")
    if rest:
        segments.append(("rest", None, TaskLabel.TRAVEL_TO_REST, []))
    b.run(segments)
    return b.finish(soft_end=not rest)
