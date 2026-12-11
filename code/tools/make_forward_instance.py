"""Writes a hypothetical instance with a forward pick area, for testing that layout.

One pallet of every SKU (its pallet nearest the fulfillment row) is moved, for free, into
horizontal rows near the top; the other pallets stay in the racks as reserves. Everything else
(robots, capacities, orders) is unchanged. The result is NOT the real Big Order: a movelist
for it measures what the layout would be worth once the pallets were moved there.

Layout (defaults): pallet rows at y=1 and y=4, double lanes at y=2-3 and y=5-6 (a pallet docked
from the lane below can be pulled straight down), and 1-wide gap columns at x % 10 == 0 for
vertical passage, plus 3-wide passages at both ends of the lower row. SKUs are placed by order frequency, most frequent nearest the centre column.

Usage: python3 tools/make_forward_instance.py data/BIG_ORDER.txt data/BIG_ORDER_forward.txt
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from warehouse.problem import load_problem  # noqa: E402


# Forward cells, best first: column distance from the centre, then row. Rows below the first
# keep the three columns at each edge free, so a robot carrying pallets on both its W and E
# sides (3 cells wide) can get past them to the restock row.
def forward_cells(width: int, rows, gap_every: int):
    cells = [(x, y) for y in rows for x in range(width) if x % gap_every
             and (y == rows[0] or 3 <= x <= width - 4)]
    centre = (width - 1) / 2
    return sorted(cells, key=lambda c: (abs(c[0] - centre), c[1], c[0]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--rows", default="1,4", help="pallet rows of the forward area (default 1,4)")
    ap.add_argument("--gap-every", type=int, default=10, help="gap column at every x divisible by this (default 10)")
    args = ap.parse_args()

    p = load_problem(args.instance)
    rows = [int(r) for r in args.rows.split(",")]
    lines = Counter()
    for order in p.orders:
        lines.update(set(order))
    skus = sorted(range(len(p.capacities)), key=lambda s: (-lines[s], s))
    cells = forward_cells(p.width, rows, args.gap_every)
    if len(cells) < len(skus):
        sys.exit(f"forward area has {len(cells)} cells for {len(skus)} SKUs")
    occupied = {q.pos for q in p.pallets} | set(p.robot_starts)
    clash = occupied & set(cells[:len(skus)])
    if clash:
        sys.exit(f"forward cells already occupied: {sorted(clash)[:5]}")

    pos = {q.pallet_id: q.pos for q in p.pallets}
    for sku, cell in zip(skus, cells):
        mover = min((q for q in p.pallets if q.sku == sku), key=lambda q: (q.pos[1], q.pallet_id))
        pos[mover.pallet_id] = cell

    out = [str(len(p.robot_starts))] + [f"{x} {y}" for x, y in p.robot_starts]
    out += [str(len(p.capacities))] + [str(c) for c in p.capacities]
    out += [str(len(p.pallets))] + [f"{pos[q.pallet_id][0]} {pos[q.pallet_id][1]} {q.sku}" for q in p.pallets]
    out += [str(len(p.orders))] + [" ".join(map(str, o)) for o in p.orders]
    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"wrote {args.out}: {len(skus)} pallets moved to rows {rows}")


if __name__ == "__main__":
    main()
