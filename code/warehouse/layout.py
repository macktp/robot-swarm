"""Aisle layout inferred from pallet positions, for aisle-based routing.

Model (the "centerline model"):
  * Racks are maximal runs of pallet columns (each must be 2 wide); blocks are maximal runs
    of pallet rows. Every pallet lies in some rack x block.
  * Cross-aisle lines sit on the free row directly above and below each block. Between two
    blocks with a band of free rows in between there are two lines (one per block edge),
    joined by a pallet-free "connector" segment in every aisle.
  * Aisles are the vertical corridors between racks (plus the outer ones). Each pallet faces
    exactly one aisle: the one on its free side. The robot picks it from the "lane" cell
    next to that side. In the routing DP every aisle is collapsed to its centerline; the
    lateral cost of switching lanes is ignored there and recovered afterwards.

For BIG_ORDER.txt: racks at x = 10-11, 17-18, ..., 45-46; blocks at y = 7-16 and 23-32;
lines at y = 6, 17, 22, 33; seven aisles with centerlines x = 9, 14, 21, 28, 35, 42, 47.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import Cell
from .planner import StaticGridPlanner
from .problem import Problem


class LayoutError(ValueError):
    """The pallet arrangement is not a rack/block layout this model can handle."""


@dataclass(frozen=True)
class Aisle:
    index: int
    center_x: int
    lanes: Tuple[int, ...]  # x of the pick lanes (1 for outer aisles, 2 for inner ones)


@dataclass(frozen=True)
class PalletSlot:
    pallet_id: int
    aisle: int
    segment: int  # index into AisleLayout.segments
    y: int
    stand: Cell  # lane cell from which the pallet is picked


# Groups pallet coordinates into racks (x) or blocks (y).
def _runs(values: Sequence[int]) -> List[Tuple[int, int]]:
    """Maximal runs of consecutive integers, as inclusive (first, last) pairs."""
    runs: List[Tuple[int, int]] = []
    for v in sorted(set(values)):
        if runs and v == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], v)
        else:
            runs.append((v, v))
    return runs


@dataclass(frozen=True)
class AisleLayout:
    width: int
    height: int
    lines: Tuple[int, ...]  # y of each cross-aisle line, top to bottom
    segments: Tuple[Tuple[int, int, Optional[int]], ...]  # (y_top_line, y_bottom_line, block or None)
    blocks: Tuple[Tuple[int, int], ...]  # pallet rows (inclusive) of each block
    aisles: Tuple[Aisle, ...]
    slots: Dict[int, PalletSlot]

    # Called once at start-up to infer the layout from the initial pallet positions.
    @classmethod
    def from_problem(cls, problem: Problem, planner: StaticGridPlanner) -> "AisleLayout":
        if not problem.pallets:
            raise LayoutError("no pallets")
        racks = _runs([p.pos[0] for p in problem.pallets])
        blocks = _runs([p.pos[1] for p in problem.pallets])
        for xl, xr in racks:
            if xr - xl != 1:
                raise LayoutError(f"rack at x={xl}..{xr} is not 2 wide")

        lines: List[int] = []
        for top, bot in blocks:
            if top - 1 < 0 or bot + 1 >= problem.height:
                raise LayoutError("a block touches the top or bottom edge; no cross aisle there")
            for y in (top - 1, bot + 1):
                if y not in lines:
                    lines.append(y)
        lines.sort()
        segments = []
        for upper, lower in zip(lines, lines[1:]):
            block = next((b for b, (top, bot) in enumerate(blocks) if (top - 1, bot + 1) == (upper, lower)), None)
            segments.append((upper, lower, block))

        aisles: List[Aisle] = []
        if racks[0][0] > 0:
            x = racks[0][0] - 1
            aisles.append(Aisle(len(aisles), x, (x,)))
        for (_, left_xr), (right_xl, _) in zip(racks, racks[1:]):
            x_l, x_r = left_xr + 1, right_xl - 1
            if x_r < x_l:
                raise LayoutError(f"no aisle between racks ending at x={left_xr} and starting at x={right_xl}")
            lanes = (x_l,) if x_l == x_r else (x_l, x_r)
            aisles.append(Aisle(len(aisles), (x_l + x_r) // 2, lanes))
        if racks[-1][1] < problem.width - 1:
            x = racks[-1][1] + 1
            aisles.append(Aisle(len(aisles), x, (x,)))

        # Finds the aisle that owns a given pick lane.
        def aisle_with_lane(x: int) -> Aisle:
            for a in aisles:
                if x in a.lanes:
                    return a
            raise LayoutError(f"no aisle lane at x={x}")

        block_segment = {seg[2]: s for s, seg in enumerate(segments) if seg[2] is not None}
        slots: Dict[int, PalletSlot] = {}
        for p in problem.pallets:
            x, y = p.pos
            xl, xr = next(r for r in racks if r[0] <= x <= r[1])
            lane = xl - 1 if x == xl else xr + 1
            if not 0 <= lane < problem.width:
                raise LayoutError(f"pallet {p.pallet_id} at {p.pos} faces the edge of the grid")
            stand = (lane, y)
            if not planner.is_passable(stand):
                raise LayoutError(f"pick cell {stand} for pallet {p.pallet_id} is blocked")
            block = next(b for b, (top, bot) in enumerate(blocks) if top <= y <= bot)
            slots[p.pallet_id] = PalletSlot(p.pallet_id, aisle_with_lane(lane).index, block_segment[block], y, stand)

        return cls(problem.width, problem.height, tuple(lines), tuple(segments),
                   tuple(blocks), tuple(aisles), slots)

    # Called by the router to attach a robot's start cell to a cross-aisle line.
    def line_for(self, cell: Cell) -> Optional[Tuple[int, int]]:
        """(line index, vertical distance to it) for a cell in a cross-aisle band, or None if
        the cell lies within a block's rows (i.e. in an aisle)."""
        y = cell[1]
        if any(top <= y <= bot for top, bot in self.blocks):
            return None
        best = min(range(len(self.lines)), key=lambda i: (abs(self.lines[i] - y), i))
        return best, abs(self.lines[best] - y)
