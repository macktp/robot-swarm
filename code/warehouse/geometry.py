"""Grid geometry helpers shared by all components."""

from __future__ import annotations

from typing import Iterator, Tuple

Cell = Tuple[int, int]

# Order matters only for deterministic tie-breaking in searches.
DIRECTIONS: Tuple[Cell, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


# Whether a cell lies on the grid.
def in_bounds(cell: Cell, width: int, height: int) -> bool:
    x, y = cell
    return 0 <= x < width and 0 <= y < height


# The in-bounds orthogonal neighbours of a cell; used by searches and layout inference.
def neighbors4(cell: Cell, width: int, height: int) -> Iterator[Cell]:
    """Yield the in-bounds orthogonal neighbours of `cell`."""
    x, y = cell
    for dx, dy in DIRECTIONS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield (nx, ny)


# L1 distance between two cells.
def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# Whether two cells are orthogonal neighbours (pick, dock and move adjacency).
def is_adjacent(a: Cell, b: Cell) -> bool:
    return manhattan(a, b) == 1
