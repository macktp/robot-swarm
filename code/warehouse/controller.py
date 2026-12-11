"""Robot controller: a robot's intent (current task and remaining steps).

Physical state lives in WarehouseState; the controller only holds the plan. Each step is one
turn: an action (or None for a deliberate wait) plus a task label for the time breakdown.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Iterable, Optional

from .actions import Action


class TaskLabel(str, Enum):
    TRAVEL_TO_PICK = "travel_to_pick"
    PICK = "pick"
    TRAVEL_TO_FULFILL = "travel_to_fulfill"
    FULFILL = "fulfill"
    WAIT = "wait"  # waiting in place to let another robot pass (blocking cost)
    TRAVEL_TO_PALLET = "travel_to_pallet"  # restock mission: to the next pallet to dock
    DOCK = "dock"
    TRAVEL_TO_REFILL = "travel_to_refill"  # restock mission: carrying pallets to the restock row
    TRAVEL_TO_SLOT = "travel_to_slot"  # restock mission: returning a pallet to its slot
    UNDOCK = "undock"
    REPOSITION = "reposition"  # relocation pivot: setting a pallet down off its slot to re-dock it on another side
    TRAVEL_TO_REST = "travel_to_rest"  # restock mission: to a resting cell in a cross aisle


@dataclass(frozen=True)
class Step:
    action: Optional[Action]  # None: the robot deliberately stays put this turn
    label: TaskLabel
    robot_id: int


class RobotController:
    # Called by the scheduler once per active robot at start-up.
    def __init__(self, robot_id: int) -> None:
        self.robot_id = robot_id
        self.current_task: Optional[str] = None  # e.g. "order 17" or "restock"
        self._steps: Deque[Step] = deque()

    # Checked by the scheduler each turn to decide whether the robot needs a new order.
    @property
    def idle(self) -> bool:
        return not self._steps

    # Called when the robot receives a task (order trip or restock mission) and it has been planned.
    def load(self, task: str, steps: Iterable[Step]) -> None:
        assert self.idle, "loading a new plan over an unfinished one"
        self.current_task = task
        self._steps = deque(steps)

    # Called by the scheduler once per turn to get this robot's step (None when idle).
    def pop_step(self) -> Optional[Step]:
        if not self._steps:
            return None
        step = self._steps.popleft()
        if not self._steps:
            self.current_task = None
        return step
