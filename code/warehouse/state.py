"""WarehouseState: the single source of truth for everything physical.

Robot positions, pallet positions and counts, dock links, robot storage, open orders
and the current turn all live here. Controllers hold intent only.

`apply` trusts its input: validation is the checker's job (warehouse.checker).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .actions import Action, ActionKind
from .geometry import Cell
from .problem import Problem

OrderKey = Tuple[int, ...]


# Canonical multiset form of an order or of a robot's storage, for exact-match fulfills.
def order_key(skus: Iterable[int]) -> OrderKey:
    """Canonical multiset form of an order (or of a robot's storage)."""
    return tuple(sorted(skus))


@dataclass
class RobotState:
    robot_id: int
    pos: Cell
    storage: Counter = field(default_factory=Counter)
    docked: Set[int] = field(default_factory=set)  # pallet ids


@dataclass
class PalletState:
    pallet_id: int
    sku: int
    pos: Cell
    count: int
    capacity: int
    docked_to: Optional[int] = None  # robot id


class WarehouseState:
    # Builds the initial state from the problem; called once by the scheduler.
    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.turn = 0
        self.robots: List[RobotState] = [
            RobotState(i, pos) for i, pos in enumerate(problem.robot_starts)
        ]
        self.pallets: List[PalletState] = [
            PalletState(p.pallet_id, p.sku, p.pos, problem.capacities[p.sku], problem.capacities[p.sku])
            for p in problem.pallets
        ]
        # Occupancy index derived from robots and pallets; only `apply` mutates it.
        self._occupancy: Dict[Cell, Tuple[str, int]] = {}
        for r in self.robots:
            self._occupancy[r.pos] = ("robot", r.robot_id)
        for p in self.pallets:
            self._occupancy[p.pos] = ("pallet", p.pallet_id)
        self.open_orders: Counter = Counter(order_key(o) for o in problem.orders)
        self.fulfilled_count = 0

    # ---- queries -------------------------------------------------------

    # What occupies a cell, if anything.
    def occupant(self, cell: Cell) -> Optional[Tuple[str, int]]:
        return self._occupancy.get(cell)

    # Whether a cell is unoccupied.
    def is_free(self, cell: Cell) -> bool:
        return cell not in self._occupancy

    # The pallet on a cell, if any.
    def pallet_at(self, cell: Cell) -> Optional[PalletState]:
        occ = self._occupancy.get(cell)
        if occ is None or occ[0] != "pallet":
            return None
        return self.pallets[occ[1]]

    # Number of orders not yet fulfilled.
    @property
    def orders_remaining(self) -> int:
        return sum(self.open_orders.values())

    # ---- transition ----------------------------------------------------

    # Called by the scheduler each turn, after check_turn, to advance the state.
    def apply(self, actions: Sequence[Action]) -> None:
        """Advance one turn. Picks, fulfills, docks and undocks use start-of-turn positions;
        moves (robot plus docked pallets) happen next; refills happen at the end of the turn."""
        for a in actions:
            if a.kind is ActionKind.PICK:
                pallet = self.pallet_at(a.target)
                assert pallet is not None and pallet.count > 0
                pallet.count -= 1
                self.robots[a.robot_id].storage[pallet.sku] += 1

        for a in actions:
            robot = self.robots[a.robot_id]
            if a.kind is ActionKind.FULFILL:
                key = order_key(robot.storage.elements())
                self.open_orders[key] -= 1
                if self.open_orders[key] == 0:
                    del self.open_orders[key]
                robot.storage.clear()
                self.fulfilled_count += 1
            elif a.kind is ActionKind.DOCK:
                pallet = self.pallet_at(a.target)
                assert pallet is not None and pallet.docked_to is None
                pallet.docked_to = robot.robot_id
                robot.docked.add(pallet.pallet_id)
            elif a.kind is ActionKind.UNDOCK:
                pallet = self.pallet_at(a.target)
                assert pallet is not None and pallet.docked_to == robot.robot_id
                pallet.docked_to = None
                robot.docked.discard(pallet.pallet_id)

        movers = [a for a in actions if a.kind is ActionKind.MOVE]
        shifts = []
        for a in movers:
            robot = self.robots[a.robot_id]
            dx, dy = a.target[0] - robot.pos[0], a.target[1] - robot.pos[1]
            shifts.append((robot, dx, dy))
            del self._occupancy[robot.pos]
            for pid in robot.docked:
                del self._occupancy[self.pallets[pid].pos]
        for robot, dx, dy in shifts:
            robot.pos = (robot.pos[0] + dx, robot.pos[1] + dy)
            self._occupancy[robot.pos] = ("robot", robot.robot_id)
            for pid in robot.docked:
                pallet = self.pallets[pid]
                pallet.pos = (pallet.pos[0] + dx, pallet.pos[1] + dy)
                self._occupancy[pallet.pos] = ("pallet", pid)

        for robot in self.robots:
            if robot.pos[1] == self.problem.replenish_row:
                for pid in robot.docked:
                    self.pallets[pid].count = self.pallets[pid].capacity

        self.turn += 1
