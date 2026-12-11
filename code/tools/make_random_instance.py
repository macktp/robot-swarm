#!/usr/bin/env python3
"""Random warehouse instance generator: prints a worklist in the BIG_ORDER format to stdout.

The layout is the Big Order's: the same 240 pallet cells and, for up to 5 robots, the first
--robots of its 5 robot starting cells. More robots start on fixed cells in the two cross
aisles (ROBOT_STARTS_EXTRA), at most 20 robots in all. Everything else is random:
  1. 100 SKU types (0..99).
  2. 240 pallets: 5 SKUs have 1 pallet, 50 have 2, 45 have 3. Which SKUs get how many pallets,
     and which cell each pallet occupies, are random.
  3. Each SKU's capacity is drawn uniformly from the integers 80..300; all its pallets share it.
  4. --orders orders (default 1000). Each order's length is drawn uniformly from the integers 30..100
     (independently), and each item in it independently, with replacement, from SKUs 0..99
     with P(SKU r) proportional to 1 / (r + 1)^0.8.

With the same --seed, the SKUs, pallets and capacities do not depend on --orders or --robots,
and the first N orders of a larger instance are exactly the orders of the instance with
--orders N.

Usage:  python3 make_random_instance.py [--seed S] [--orders N] [--robots K] > instance.txt
Standard library only.
"""

import argparse
import random

ROBOT_STARTS = [(25, 22), (34, 15), (21, 23), (35, 29), (8, 19)]

# Starting cells for robots 6..20: free aisle cells in the cross aisles between the rack blocks
# (rows 19-20, and rows 35-36 below the lower blocks), spread across the width so that no two
# robots start next to each other. None is a pallet cell, the fulfillment row, a forward-area
# row (1-6) used by the solver's relocation, or the restock row.
ROBOT_STARTS_EXTRA = [
    (14, 19), (28, 20), (42, 19), (52, 20), (4, 20),
    (21, 19), (35, 20), (49, 19), (14, 35), (28, 36),
    (42, 35), (52, 36), (4, 36), (21, 35), (35, 36),
]
MAX_ROBOTS = len(ROBOT_STARTS) + len(ROBOT_STARTS_EXTRA)

# The Big Order's pallet cells, in its file order.
PALLET_CELLS = [
    (10, 7), (11, 7), (10, 8), (11, 8), (10, 9), (11, 9), (10, 10), (11, 10),
    (10, 11), (11, 11), (10, 12), (11, 12), (10, 13), (11, 13), (10, 14), (11, 14),
    (10, 15), (11, 15), (10, 16), (11, 16), (17, 7), (18, 7), (17, 8), (18, 8),
    (17, 9), (18, 9), (17, 10), (18, 10), (17, 11), (18, 11), (17, 12), (18, 12),
    (17, 13), (18, 13), (17, 14), (18, 14), (17, 15), (18, 15), (17, 16), (18, 16),
    (24, 7), (25, 7), (24, 8), (25, 8), (24, 9), (25, 9), (24, 10), (25, 10),
    (24, 11), (25, 11), (24, 12), (25, 12), (24, 13), (25, 13), (24, 14), (25, 14),
    (24, 15), (25, 15), (24, 16), (25, 16), (31, 7), (32, 7), (31, 8), (32, 8),
    (31, 9), (32, 9), (31, 10), (32, 10), (31, 11), (32, 11), (31, 12), (32, 12),
    (31, 13), (32, 13), (31, 14), (32, 14), (31, 15), (32, 15), (31, 16), (32, 16),
    (38, 7), (39, 7), (38, 8), (39, 8), (38, 9), (39, 9), (38, 10), (39, 10),
    (38, 11), (39, 11), (38, 12), (39, 12), (38, 13), (39, 13), (38, 14), (39, 14),
    (38, 15), (39, 15), (38, 16), (39, 16), (45, 7), (46, 7), (45, 8), (46, 8),
    (45, 9), (46, 9), (45, 10), (46, 10), (45, 11), (46, 11), (45, 12), (46, 12),
    (45, 13), (46, 13), (45, 14), (46, 14), (45, 15), (46, 15), (45, 16), (46, 16),
    (10, 23), (11, 23), (10, 24), (11, 24), (10, 25), (11, 25), (10, 26), (11, 26),
    (10, 27), (11, 27), (10, 28), (11, 28), (10, 29), (11, 29), (10, 30), (11, 30),
    (10, 31), (11, 31), (10, 32), (11, 32), (17, 23), (18, 23), (17, 24), (18, 24),
    (17, 25), (18, 25), (17, 26), (18, 26), (17, 27), (18, 27), (17, 28), (18, 28),
    (17, 29), (18, 29), (17, 30), (18, 30), (17, 31), (18, 31), (17, 32), (18, 32),
    (24, 23), (25, 23), (24, 24), (25, 24), (24, 25), (25, 25), (24, 26), (25, 26),
    (24, 27), (25, 27), (24, 28), (25, 28), (24, 29), (25, 29), (24, 30), (25, 30),
    (24, 31), (25, 31), (24, 32), (25, 32), (31, 23), (32, 23), (31, 24), (32, 24),
    (31, 25), (32, 25), (31, 26), (32, 26), (31, 27), (32, 27), (31, 28), (32, 28),
    (31, 29), (32, 29), (31, 30), (32, 30), (31, 31), (32, 31), (31, 32), (32, 32),
    (38, 23), (39, 23), (38, 24), (39, 24), (38, 25), (39, 25), (38, 26), (39, 26),
    (38, 27), (39, 27), (38, 28), (39, 28), (38, 29), (39, 29), (38, 30), (39, 30),
    (38, 31), (39, 31), (38, 32), (39, 32), (45, 23), (46, 23), (45, 24), (46, 24),
    (45, 25), (46, 25), (45, 26), (46, 26), (45, 27), (46, 27), (45, 28), (46, 28),
    (45, 29), (46, 29), (45, 30), (46, 30), (45, 31), (46, 31), (45, 32), (46, 32),
]

NUM_SKUS = 100
PALLETS_PER_SKU_COUNTS = {1: 5, 2: 50, 3: 45}  # pallets per SKU -> number of such SKUs
CAPACITY_RANGE = (80, 300)
ORDER_LENGTH_RANGE = (30, 100)
ZIPF_EXPONENT = 0.8


# Builds one random instance with `num_orders` orders and `num_robots` robots; returns its
# lines (without trailing newlines). Robot starts use no randomness, so they do not shift the
# random stream.
def generate(rng: random.Random, num_orders: int = 1000, num_robots: int = 5) -> list:
    assert sum(k * n for k, n in PALLETS_PER_SKU_COUNTS.items()) == len(PALLET_CELLS)
    assert sum(PALLETS_PER_SKU_COUNTS.values()) == NUM_SKUS

    # Which SKUs get 1, 2 or 3 pallets: a random permutation of SKUs cut into groups.
    skus = list(range(NUM_SKUS))
    rng.shuffle(skus)
    multiset = []
    i = 0
    for k, n in sorted(PALLETS_PER_SKU_COUNTS.items()):
        for sku in skus[i:i + n]:
            multiset.extend([sku] * k)
        i += n
    rng.shuffle(multiset)  # random cell for every pallet

    capacities = [rng.randint(*CAPACITY_RANGE) for _ in range(NUM_SKUS)]
    weights = [1.0 / (r + 1) ** ZIPF_EXPONENT for r in range(NUM_SKUS)]
    orders = []
    for _ in range(num_orders):
        length = rng.randint(*ORDER_LENGTH_RANGE)
        orders.append(rng.choices(range(NUM_SKUS), weights=weights, k=length))

    starts = (ROBOT_STARTS + ROBOT_STARTS_EXTRA)[:num_robots]
    lines = [str(len(starts))] + [f"{x} {y}" for x, y in starts]
    lines += [str(NUM_SKUS)] + [str(c) for c in capacities]
    lines += [str(len(PALLET_CELLS))] + [f"{x} {y} {sku}" for (x, y), sku in zip(PALLET_CELLS, multiset)]
    lines += [str(num_orders)] + [" ".join(map(str, order)) for order in orders]
    return lines


# Entry point: parses the options and prints one instance.
def main() -> None:
    parser = argparse.ArgumentParser(description="Print a random Big-Order-style instance to stdout.")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: unseeded)")
    parser.add_argument("--orders", type=int, default=1000, help="number of orders (default 1000)")
    parser.add_argument("--robots", type=int, default=5,
                        help=f"number of robots, 1..{MAX_ROBOTS} (default 5)")
    args = parser.parse_args()
    if args.orders < 1:
        parser.error("--orders must be at least 1")
    if not 1 <= args.robots <= MAX_ROBOTS:
        parser.error(f"--robots must be between 1 and {MAX_ROBOTS}")
    print("\n".join(generate(random.Random(args.seed), args.orders, args.robots)))


if __name__ == "__main__":
    main()
