"""Robot actions as they appear in the submission file."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .geometry import Cell


class ActionKind(str, Enum):
    MOVE = "move"
    PICK = "pick"
    DOCK = "dock"
    UNDOCK = "undock"
    FULFILL = "fulfill"


@dataclass(frozen=True)
class Action:
    robot_id: int
    kind: ActionKind
    target: Cell  # destination cell for MOVE, pallet cell for PICK/DOCK/UNDOCK, ignored for FULFILL

    # Called by MoveLog when writing the submission file.
    def to_line(self, turn: int) -> str:
        x, y = self.target
        return f"{turn} {self.robot_id} {self.kind.value} {x} {y}"
