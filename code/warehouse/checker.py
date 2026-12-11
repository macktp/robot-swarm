"""Per-turn sanity checker: validates one turn's actions against the current state before
they are applied and written out.

The rule logic is deliberately written separately from WarehouseState.apply, so a bug in one
is likely to be caught by the other.

Movement rules (as the official simulator behaves): no two entities (robots or pallets, docked
or not) may end a turn on the same square. Robots may swap squares and follow into a vacated
square, but a docked pallet may not move into a square that another robot's docked pallet
leaves in the same turn (the official simulator updates its pallet grid robot by robot and
loses such a pallet). A moving robot carries its docked pallets with it. Picks, docks,
undocks, fulfills and adjacency are judged on start-of-turn positions.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Sequence, Tuple

from .actions import Action, ActionKind
from .geometry import Cell, in_bounds, is_adjacent
from .state import WarehouseState, order_key


class MoveListError(Exception):
    # Raised (never caught inside the solver) when a turn breaks a rule: a solver bug.
    def __init__(self, turn: int, robot_id: int, message: str) -> None:
        super().__init__(f"turn {turn}, robot {robot_id}: {message}")
        self.turn = turn
        self.robot_id = robot_id


# Called by the scheduler every turn, before WarehouseState.apply.
def check_turn(state: WarehouseState, actions: Sequence[Action]) -> None:
    turn = state.turn
    problem = state.problem
    seen_robots: set = set()
    picks_per_pallet: Counter = Counter()
    fulfill_keys: Counter = Counter()
    moves: Dict[int, Tuple[int, int]] = {}  # robot -> (dx, dy)
    docking: set = set()

    for a in actions:
        rid = a.robot_id

        # Raises a MoveListError for the current robot.
        def fail(message: str) -> None:
            raise MoveListError(turn, rid, message)

        if not 0 <= rid < len(state.robots):
            fail("unknown robot id")
        if rid in seen_robots:
            fail("more than one action this turn")
        seen_robots.add(rid)
        robot = state.robots[rid]

        if a.kind is ActionKind.FULFILL:
            if robot.pos[1] != problem.fulfill_row:
                fail(f"fulfill off the fulfillment row (robot at {robot.pos})")
            if not robot.storage:
                fail("fulfill with empty storage")
            key = order_key(robot.storage.elements())
            fulfill_keys[key] += 1
            if fulfill_keys[key] > state.open_orders.get(key, 0):
                fail("storage does not exactly match any unfulfilled order")
            continue

        if not in_bounds(a.target, problem.width, problem.height):
            fail(f"target {a.target} out of bounds")

        if a.kind is ActionKind.MOVE:
            if not is_adjacent(robot.pos, a.target):
                fail(f"move from {robot.pos} to non-adjacent {a.target}")
            moves[rid] = (a.target[0] - robot.pos[0], a.target[1] - robot.pos[1])
        elif a.kind is ActionKind.PICK:
            if not is_adjacent(robot.pos, a.target):
                fail(f"pick from non-adjacent cell {a.target} (robot at {robot.pos})")
            pallet = state.pallet_at(a.target)
            if pallet is None:
                fail(f"no pallet at {a.target}")
            picks_per_pallet[pallet.pallet_id] += 1
            if picks_per_pallet[pallet.pallet_id] > pallet.count:
                fail(f"pallet {pallet.pallet_id} at {a.target} has only {pallet.count} item(s)")
        elif a.kind is ActionKind.DOCK:
            if not is_adjacent(robot.pos, a.target):
                fail(f"dock with non-adjacent cell {a.target} (robot at {robot.pos})")
            pallet = state.pallet_at(a.target)
            if pallet is None:
                fail(f"no pallet at {a.target}")
            if pallet.docked_to is not None or pallet.pallet_id in docking:
                fail(f"pallet {pallet.pallet_id} is already docked")
            docking.add(pallet.pallet_id)
        elif a.kind is ActionKind.UNDOCK:
            pallet = state.pallet_at(a.target)
            if pallet is None or pallet.docked_to != rid:
                fail(f"no pallet docked to this robot at {a.target}")
        else:
            fail(f"unknown action '{a.kind.value}'")

    # End-of-turn positions of every entity: moving robots carry their docked pallets.
    final: Dict[Cell, tuple] = {}
    entities = [(("robot", r.robot_id), r.pos, moves.get(r.robot_id, (0, 0))) for r in state.robots]
    for p in state.pallets:
        shift = moves.get(p.docked_to, (0, 0)) if p.docked_to is not None else (0, 0)
        entities.append((("pallet", p.pallet_id), p.pos, shift))
    # A docked pallet may not move into a square that another robot's docked pallet leaves in
    # the same turn (this includes swaps). The official simulator updates its pallet grid
    # robot by robot, so such a pallet can vanish from the grid ("no pallet at undock target").
    moving = {pos: (ident, (pos[0] + dx, pos[1] + dy)) for ident, pos, (dx, dy) in entities
              if ident[0] == "pallet" and (dx, dy) != (0, 0)}
    for start, (ident, end) in moving.items():
        other = moving.get(end)
        if other is not None and state.pallets[other[0][1]].docked_to != state.pallets[ident[1]].docked_to:
            raise MoveListError(turn, state.pallets[ident[1]].docked_to,
                                f"pallet {ident[1]} moves into {end}, which pallet {other[0][1]} of another "
                                f"robot leaves this turn")
    for ident, (x, y), (dx, dy) in entities:
        cell = (x + dx, y + dy)
        if not in_bounds(cell, problem.width, problem.height):
            owner = ident[1] if ident[0] == "robot" else state.pallets[ident[1]].docked_to
            raise MoveListError(turn, owner, f"{ident[0]} {ident[1]} would leave the grid at {cell}")
        if cell in final:
            owner = ident[1] if ident[0] == "robot" else state.pallets[ident[1]].docked_to
            raise MoveListError(turn, owner if owner is not None else -1,
                                f"{ident[0]} {ident[1]} ends the turn on {cell} together with "
                                f"{final[cell][0]} {final[cell][1]}")
        final[cell] = ident
