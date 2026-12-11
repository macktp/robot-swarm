"""Problem instance: the fixed input read from a worklist file such as BIG_ORDER.txt.

Format (see warehouse-setup.md):
    <num_robots>
    <x> <y>                 one line per robot
    <num_skus>
    <capacity>              one line per SKU
    <num_pallets>
    <x> <y> <sku>           one line per pallet
    <num_orders>
    <sku> <sku> ...         one line per order
Text after '#' on a line is ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Union

from .geometry import Cell, in_bounds

GRID_WIDTH = 60
GRID_HEIGHT = 40


class ProblemFormatError(ValueError):
    """The worklist file is malformed or inconsistent."""


@dataclass(frozen=True)
class PalletSpec:
    pallet_id: int
    pos: Cell
    sku: int


@dataclass(frozen=True)
class Problem:
    width: int
    height: int
    robot_starts: tuple[Cell, ...]
    capacities: tuple[int, ...]
    pallets: tuple[PalletSpec, ...]
    orders: tuple[tuple[int, ...], ...]

    # Number of robots in the instance.
    @property
    def num_robots(self) -> int:
        return len(self.robot_starts)

    # Number of SKU types.
    @property
    def num_skus(self) -> int:
        return len(self.capacities)

    # Row on which orders are fulfilled.
    @property
    def fulfill_row(self) -> int:
        return 0

    # Row on which docked pallets are refilled.
    @property
    def replenish_row(self) -> int:
        return self.height - 1

    # Total items over all orders (basis of the lower bound).
    @property
    def total_items(self) -> int:
        return sum(len(order) for order in self.orders)


# Yields the integer lines of a worklist file, comments stripped.
def _numeric_lines(text: str) -> Iterator[tuple[int, List[int]]]:
    """Yield (line_number, integers) for each non-blank line, comments stripped."""
    for lineno, raw in enumerate(text.splitlines(), start=1):
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        try:
            yield lineno, [int(tok) for tok in body.split()]
        except ValueError as exc:
            raise ProblemFormatError(f"line {lineno}: non-integer token in {raw!r}") from exc


class _LineReader:
    # Wraps the worklist text for sequential reading.
    def __init__(self, text: str) -> None:
        self._lines = _numeric_lines(text)

    # Reads the next line, checking its field count.
    def next(self, what: str, length: Optional[int] = None) -> List[int]:
        try:
            lineno, values = next(self._lines)
        except StopIteration:
            raise ProblemFormatError(f"unexpected end of file while reading {what}") from None
        if length is not None and len(values) != length:
            raise ProblemFormatError(
                f"line {lineno}: expected {length} integer(s) for {what}, got {len(values)}"
            )
        self.last_lineno = lineno
        return values

    # Checks that nothing follows the last order.
    def assert_exhausted(self) -> None:
        for lineno, _ in self._lines:
            raise ProblemFormatError(f"line {lineno}: unexpected trailing data")


# Parses worklist text into a Problem; called by load_problem and the tests.
def parse_problem(text: str, width: int = GRID_WIDTH, height: int = GRID_HEIGHT) -> Problem:
    reader = _LineReader(text)

    (num_robots,) = reader.next("robot count", 1)
    robot_starts = tuple(
        tuple(reader.next(f"robot {i} position", 2)) for i in range(num_robots)
    )

    (num_skus,) = reader.next("SKU count", 1)
    capacities = tuple(reader.next(f"capacity of SKU {s}", 1)[0] for s in range(num_skus))
    for sku, cap in enumerate(capacities):
        if cap <= 0:
            raise ProblemFormatError(f"SKU {sku} has non-positive capacity {cap}")

    (num_pallets,) = reader.next("pallet count", 1)
    pallets = []
    for pid in range(num_pallets):
        x, y, sku = reader.next(f"pallet {pid}", 3)
        if not 0 <= sku < num_skus:
            raise ProblemFormatError(f"pallet {pid} has unknown SKU {sku}")
        pallets.append(PalletSpec(pid, (x, y), sku))

    (num_orders,) = reader.next("order count", 1)
    orders = []
    for oid in range(num_orders):
        skus = tuple(reader.next(f"order {oid}"))
        for sku in skus:
            if not 0 <= sku < num_skus:
                raise ProblemFormatError(f"order {oid} references unknown SKU {sku}")
        orders.append(skus)
    reader.assert_exhausted()

    occupied: dict[Cell, str] = {}
    entities = [(f"robot {i}", pos) for i, pos in enumerate(robot_starts)]
    entities += [(f"pallet {p.pallet_id}", p.pos) for p in pallets]
    for name, pos in entities:
        if not in_bounds(pos, width, height):
            raise ProblemFormatError(f"{name} at {pos} is out of bounds")
        if pos in occupied:
            raise ProblemFormatError(f"{name} and {occupied[pos]} both occupy {pos}")
        occupied[pos] = name

    return Problem(
        width=width,
        height=height,
        robot_starts=robot_starts,  # type: ignore[arg-type]
        capacities=capacities,
        pallets=tuple(pallets),
        orders=tuple(orders),
    )


# Called by main and the tools to read a worklist file.
def load_problem(path: Union[str, Path], width: int = GRID_WIDTH, height: int = GRID_HEIGHT) -> Problem:
    return parse_problem(Path(path).read_text(), width, height)
