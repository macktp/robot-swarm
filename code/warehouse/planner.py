"""Path planner.

v0: breadth-first search on a static grid. The blocked set is fixed at construction
(pallets plus idle robots), which is valid while only one robot moves and no pallet
moves. BFS results are cached per source cell; a run only ever stands on a few hundred
distinct cells, so the cache stays small.

Later versions replace this with space-time A* over a reservation table.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from .geometry import DIRECTIONS, Cell

UNREACHABLE = -1


class StaticGridPlanner:
    # One planner per run, over the static obstacles (pallets).
    def __init__(self, width: int, height: int, blocked: Iterable[Cell]) -> None:
        self.width = width
        self.height = height
        self.blocked: FrozenSet[Cell] = frozenset(blocked)
        self._cache: Dict[Cell, Tuple[List[int], List[int]]] = {}

    # Flat index of a cell in the BFS arrays.
    def _index(self, cell: Cell) -> int:
        return cell[1] * self.width + cell[0]

    # Inverse of _index.
    def _cell(self, index: int) -> Cell:
        return (index % self.width, index // self.width)

    # Whether a cell is on the grid and not a static obstacle.
    def is_passable(self, cell: Cell) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height and cell not in self.blocked

    # BFS from a source cell, cached; the basis of every distance and path query.
    def _search(self, src: Cell) -> Tuple[List[int], List[int]]:
        cached = self._cache.get(src)
        if cached is not None:
            return cached
        if not self.is_passable(src):
            raise ValueError(f"search source {src} is blocked or out of bounds")
        size = self.width * self.height
        dist = [UNREACHABLE] * size
        parent = [UNREACHABLE] * size
        start = self._index(src)
        dist[start] = 0
        queue = deque([src])
        while queue:
            cx, cy = queue.popleft()
            d = dist[cy * self.width + cx] + 1
            for dx, dy in DIRECTIONS:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                ni = ny * self.width + nx
                if dist[ni] != UNREACHABLE or (nx, ny) in self.blocked:
                    continue
                dist[ni] = d
                parent[ni] = cy * self.width + cx
                queue.append((nx, ny))
        self._cache[src] = (dist, parent)
        return dist, parent

    # Grid distance between two cells; the router's and A*'s distance oracle.
    def distance(self, src: Cell, dst: Cell) -> int:
        """Shortest move count from src to dst, or UNREACHABLE."""
        dist, _ = self._search(src)
        return dist[self._index(dst)]

    # A shortest path between two cells (used by tools and tests).
    def path(self, src: Cell, dst: Cell) -> List[Cell]:
        """Cells visited after src, ending at dst (empty if src == dst)."""
        dist, parent = self._search(src)
        di = self._index(dst)
        if dist[di] == UNREACHABLE:
            raise ValueError(f"{dst} is unreachable from {src}")
        cells: List[Cell] = []
        i = di
        while dist[i] != 0:
            cells.append(self._cell(i))
            i = parent[i]
        cells.reverse()
        return cells

    # The closest of several goal cells, e.g. the nearest fulfillment cell.
    def nearest(self, src: Cell, goals: Iterable[Cell]) -> Optional[Tuple[Cell, int]]:
        """Closest reachable goal cell and its distance; ties go to the first goal given."""
        dist, _ = self._search(src)
        best: Optional[Tuple[Cell, int]] = None
        for g in goals:
            d = dist[self._index(g)]
            if d != UNREACHABLE and (best is None or d < best[1]):
                best = (g, d)
        return best
