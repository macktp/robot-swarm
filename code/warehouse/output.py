"""Movelist writer and task log.

The movelist is the submission file: `<timestep> <robot_id> <action> <x> <y>`.
The task log is a sidecar file, `<timestep> <robot_id> <task_label>`, with one line for every
step a robot takes, including deliberate waits (which have no movelist line). tools/replay.py
joins it with the replay to break robot time down by task.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple, Union

from .controller import Step


class MoveLog:
    # Called once by the scheduler at start-up.
    def __init__(self) -> None:
        self._entries: List[Tuple[int, Step]] = []

    # Called by the scheduler after each applied turn.
    def record(self, turn: int, steps: Iterable[Step]) -> None:
        for step in steps:
            self._entries.append((turn, step))

    # Number of actions (movelist lines) recorded; waits are not counted.
    def __len__(self) -> int:
        return sum(1 for _, s in self._entries if s.action is not None)

    # Entries in submission order: by timestep, then robot id.
    def _sorted(self) -> List[Tuple[int, Step]]:
        return sorted(self._entries, key=lambda e: (e[0], e[1].robot_id))

    # The submission lines; also used directly by the tests.
    def movelist_lines(self) -> List[str]:
        return [s.action.to_line(turn) for turn, s in self._sorted() if s.action is not None]

    # Called by main to write the submission file.
    def write_movelist(self, path: Union[str, Path]) -> None:
        lines = self.movelist_lines()
        Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))

    # Called by main to write the task-label sidecar file.
    def write_task_log(self, path: Union[str, Path]) -> None:
        lines = [f"{turn} {s.robot_id} {s.label.value}" for turn, s in self._sorted()]
        Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))
