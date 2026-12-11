"""Exact sweep DP for picker routing in a multi-block parallel-aisle warehouse.

This generalizes Ratliff-Rosenthal (one block) and Roodbergen-de Koster (two blocks) to any
number of cross-aisle lines, with an open walk: it starts at a given vertex S and ends at
any vertex T on line 0 (the cross aisle next to the fulfillment row).

Graph (centerline model). Columns are aisle centerlines at increasing x, plus at most one
pseudo-column carrying only S. Each line l is a horizontal path through the columns. In each
real column, segment s joins line s to line s+1 vertically and contains the column's pick
points in that segment (distinct y values, strictly between the two lines).

Formulation. A walk from S to T covering every pick point corresponds to a connected edge
multiset containing S and all picks in which S and T have odd degree and every other vertex
even degree (all even if S = T); its cost is the total edge length. Some optimal multiset uses
every edge at most twice. Sweeping columns left to right, the state is
    (multiplicity of each horizontal edge to the next column, in {0,1,2};
     which of those edges belong to the same component;
     whether S has been placed; whether T has been placed; whether the walk is complete).
Within a segment, parity at the pick points forces every piece to have the same parity, so
the only useful patterns are: none (no picks), one pass, two passes, entry from the top and
return, entry from the bottom and return, or a split at the largest gap between picks.

Pruning: a horizontal edge pair (multiplicity 2) leaving a vertex that has no other edges is
never needed (removing it keeps parity and connectivity and lowers cost), so it is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

NONE, PASS1, PASS2, TOP, BOTTOM, SPLIT = range(6)
OPTION_NAMES = ("none", "pass1", "pass2", "top", "bottom", "split")


class InfeasibleRoute(Exception):
    pass


@dataclass(frozen=True)
class SegmentOption:
    kind: int
    cost: int
    deg_top: int
    deg_bot: int
    connects: bool
    split_after: int = -1  # SPLIT: gap between picks[split_after] and picks[split_after + 1]


# The useful traversal patterns of one aisle segment and their costs; called per segment when a column's combos are built.
def segment_options(y_top: int, y_bot: int, picks: Tuple[int, ...]) -> Tuple[SegmentOption, ...]:
    span = y_bot - y_top
    if not picks:
        return (
            SegmentOption(NONE, 0, 0, 0, False),
            SegmentOption(PASS1, span, 1, 1, True),
            SegmentOption(PASS2, 2 * span, 2, 2, True),
        )
    options = [
        SegmentOption(PASS1, span, 1, 1, True),
        SegmentOption(PASS2, 2 * span, 2, 2, True),
        SegmentOption(TOP, 2 * (picks[-1] - y_top), 2, 0, False),
        SegmentOption(BOTTOM, 2 * (y_bot - picks[0]), 0, 2, False),
    ]
    if len(picks) >= 2:
        gap, i = max((picks[k + 1] - picks[k], k) for k in range(len(picks) - 1))
        options.append(SegmentOption(SPLIT, 2 * (span - gap), 2, 2, False, i))
    return tuple(options)


@dataclass(frozen=True)
class SweepColumn:
    x: int
    picks: Tuple[Tuple[int, ...], ...]  # per segment: sorted distinct pick y's; empty tuple for a pseudo-column

    # False for the start pseudo-column, which has no segments.
    @property
    def real(self) -> bool:
        return bool(self.picks)

    # Whether any segment of this column has picks (a finished walk may not pass such a column).
    @property
    def has_picks(self) -> bool:
        return any(self.picks)


@dataclass
class SweepSolution:
    cost: int
    walk: List[tuple]  # vertex sequence of an optimal walk, from S to T
    end_column: int


# A combo is one choice of option per segment of a column, summarized for the sweep.
Combo = Tuple[int, Tuple[int, ...], Tuple[int, ...], Tuple[SegmentOption, ...]]

State = Tuple[Tuple[int, ...], Tuple[int, ...], bool, bool, bool]


# All per-segment option choices for one column, merged by degree/connectivity effect; computed once per column shape.
def _column_combos(lines: Sequence[int], column: SweepColumn) -> List[Combo]:
    n_lines = len(lines)
    if not column.real:
        return [(0, (0,) * n_lines, (), ())]
    per_segment = [segment_options(lines[s], lines[s + 1], column.picks[s]) for s in range(n_lines - 1)]
    best: Dict[tuple, Combo] = {}
    for opts in product(*per_segment):
        degadd = [0] * n_lines
        connects = []
        for s, o in enumerate(opts):
            degadd[s] += o.deg_top
            degadd[s + 1] += o.deg_bot
            if o.connects:
                connects.append(s)
        key = (tuple(degadd), tuple(connects))
        cost = sum(o.cost for o in opts)
        if key not in best or cost < best[key][0]:
            best[key] = (cost, key[0], key[1], opts)
    # Combos with the same degree and connectivity effect differ only in cost: keep the cheapest.
    return list(best.values())


# All states reachable from `state` across one column, with their costs; the inner step of the DP, cached by SweepSolver.
def _transitions(combos: List[Combo], n_lines: int, width: int, last: bool, s_line: int,
                 has_picks: bool, state: State) -> List[Tuple[State, int, object]]:
    mults, labels, s_seen, t_placed, done = state
    best: Dict[State, Tuple[int, object]] = {}

    # Records a candidate new state, keeping only the cheapest way to reach it.
    def emit(new_state: State, cost: int, choice: object) -> None:
        cur = best.get(new_state)
        if cur is None or cost < cur[0]:
            best[new_state] = (cost, choice)

    zero = (0,) * n_lines
    unlabelled = (-1,) * n_lines
    if done:
        if not has_picks and s_line < 0:
            emit(state, 0, None)
        return [(st, c, ch) for st, (c, ch) in best.items()]

    for ccost, degadd, connects, opts in combos:
        deg = [mults[l] + degadd[l] for l in range(n_lines)]
        parent = list(range(n_lines))

        # Union-find lookup over this column's line vertices.
        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        seen_label: Dict[int, int] = {}
        for l in range(n_lines):
            lab = labels[l]
            if lab >= 0:
                if lab in seen_label:
                    parent[find(l)] = find(seen_label[lab])
                else:
                    seen_label[lab] = l
        for s in connects:
            parent[find(s)] = find(s + 1)

        for t_here in ((False, True) if not t_placed else (False,)):
            per_line = []
            for l in range(n_lines):
                is_s = l == s_line
                is_t = t_here and l == 0
                want = int(is_s) ^ int(is_t)
                if last:
                    choices = (0,)
                elif deg[l] == 0 and want == 0 and not (is_s or is_t):
                    choices = (0,)  # a lone edge pair out of an empty vertex is never useful
                else:
                    choices = (0, 1, 2)
                choices = tuple(v for v in choices if (deg[l] + v) % 2 == want)
                if (is_s or is_t) and deg[l] == 0:
                    choices = tuple(v for v in choices if v > 0)
                if not choices:
                    break
                per_line.append(choices)
            else:
                for hout in product(*per_line):
                    groups: Dict[int, bool] = {}
                    for l in range(n_lines):
                        if deg[l] + hout[l] > 0:
                            r = find(l)
                            groups[r] = groups.get(r, False) or hout[l] > 0
                    new_s = s_seen or s_line >= 0
                    new_t = t_placed or t_here
                    choice = (opts, hout, t_here)
                    if not groups:
                        emit((zero, unlabelled, s_seen, t_placed, False), 0, choice)
                        continue
                    if not all(groups.values()):
                        # some component ends here: only allowed if it is the whole walk
                        if len(groups) != 1 or not new_s or not new_t:
                            continue
                        emit((zero, unlabelled, True, True, True), ccost, choice)
                        continue
                    rootmap: Dict[int, int] = {}
                    new_labels = tuple(
                        rootmap.setdefault(find(l), len(rootmap)) if hout[l] > 0 else -1
                        for l in range(n_lines)
                    )
                    emit((tuple(hout), new_labels, new_s, new_t, False), ccost + width * sum(hout), choice)
    return [(st, c, ch) for st, (c, ch) in best.items()]


class SweepSolver:
    """Solves the sweep DP. Column transitions are cached, so repeated solves that change
    only a few columns (as in a local search over pallet assignments) are fast."""

    # One solver per layout (fixed cross-aisle lines); the router keeps it for the whole run.
    def __init__(self, lines: Sequence[int]) -> None:
        self.lines = tuple(lines)
        self._combo_cache: Dict[SweepColumn, List[Combo]] = {}
        self._trans_cache: Dict[tuple, List[Tuple[State, int, object]]] = {}

    # Called by the router at the start of each order, to bound memory.
    def clear_cache(self) -> None:
        self._trans_cache.clear()
        self._combo_cache.clear()

    # Cached access to _column_combos.
    def _combos(self, column: SweepColumn) -> List[Combo]:
        key = SweepColumn(0, column.picks)
        combos = self._combo_cache.get(key)
        if combos is None:
            combos = self._combo_cache[key] = _column_combos(self.lines, column)
        return combos

    # Precomputed per solve: lower-bound ingredients for branch and bound.
    def _suffix_bounds(self, columns: Sequence[SweepColumn]) -> List[int]:
        """For each column j: (lower bound on the vertical cost of later columns,
        horizontal distance from column j+1 to the rightmost later column with picks)."""
        n = len(columns)
        vertical = [0] * (n + 1)
        rightmost = [-1] * (n + 1)
        for j in range(n - 1, -1, -1):
            col = columns[j]
            v = 0
            if col.real:
                for s, ys in enumerate(col.picks):
                    if ys:
                        v += min(o.cost for o in segment_options(self.lines[s], self.lines[s + 1], ys))
            vertical[j] = vertical[j + 1] + v
            rightmost[j] = j if (col.has_picks and rightmost[j + 1] < 0) else rightmost[j + 1]
        bound = []
        for j in range(n):
            r = rightmost[j + 1]
            # Edges from column j to j+1 are paid in column j's transition, so the remaining
            # horizontal distance runs from column j+1 to the rightmost later pick column.
            horizontal = columns[r].x - columns[j + 1].x if r >= 0 else 0
            bound.append((vertical[j + 1], horizontal))
        return bound

    # Lower bound on the cost still to come for a state; used to prune against the upper bound.
    @staticmethod
    def _rest(state: State, bound: Tuple[int, int]) -> int:
        """Lower bound on the remaining cost of `state` after a column with suffix bound `bound`."""
        mults, _, s_seen, t_placed, done = state
        if done:
            return 0
        vertical, horizontal = bound
        if not any(mults):
            return vertical  # walk not started yet
        # With both ends of the walk already placed to the left, every cut to the right that
        # has picks beyond it is crossed an even, hence nonzero-even, number of times.
        return vertical + horizontal * (2 if (s_seen and t_placed) else 1)

    # Entry point used by the router: optimal walk for one pallet assignment.
    def solve(self, columns: Sequence[SweepColumn], start_col: int, start_line: int,
              upper_bound: Optional[int] = None) -> Optional[SweepSolution]:
        """Optimal walk. If upper_bound is given, returns None when no walk costs strictly less.

        Without an upper bound, a beam pass first finds a feasible walk whose cost (+1) then
        bounds the exact pass; the result is still exact."""
        if upper_bound is None:
            beam = self._run(columns, start_col, start_line, None, beam_width=24)
            if beam is not None:
                exact = self._run(columns, start_col, start_line, beam.cost + 1, None)
                return exact if exact is not None else beam
        return self._run(columns, start_col, start_line, upper_bound, None)

    # One DP pass (exact or beam), with optional upper-bound pruning.
    def _run(self, columns: Sequence[SweepColumn], start_col: int, start_line: int,
             upper_bound: Optional[int], beam_width: Optional[int]) -> Optional[SweepSolution]:
        n_lines = len(self.lines)
        bounds = self._suffix_bounds(columns)
        init: State = ((0,) * n_lines, (-1,) * n_lines, False, False, False)
        layer: Dict[State, Tuple[int, Optional[State], object]] = {init: (0, None, None)}
        history: List[Dict[State, Tuple[int, Optional[State], object]]] = []
        for j, column in enumerate(columns):
            last = j == len(columns) - 1
            width = 0 if last else columns[j + 1].x - column.x
            s_line = start_line if j == start_col else -1
            combos = self._combos(column)
            new_layer: Dict[State, Tuple[int, Optional[State], object]] = {}
            for state, (cost, _, _) in layer.items():
                key = (column.picks, width, last, s_line, state)
                trans = self._trans_cache.get(key)
                if trans is None:
                    trans = self._trans_cache[key] = _transitions(
                        combos, n_lines, width, last, s_line, column.has_picks, state)
                for new_state, add, choice in trans:
                    total = cost + add
                    if upper_bound is not None and total + self._rest(new_state, bounds[j]) >= upper_bound:
                        continue
                    best = new_layer.get(new_state)
                    if best is None or total < best[0]:
                        new_layer[new_state] = (total, state, choice)
            if beam_width is not None and len(new_layer) > beam_width:
                ranked = sorted(new_layer.items(), key=lambda kv: kv[1][0] + self._rest(kv[0], bounds[j]))
                new_layer = dict(ranked[:beam_width])
            history.append(new_layer)
            layer = new_layer

        finals = [(v[0], s) for s, v in layer.items() if s[4]]
        if not finals:
            if upper_bound is not None or beam_width is not None:
                return None
            raise InfeasibleRoute("no walk covers all picks from this start")
        cost, state = min(finals)

        choices: List[object] = [None] * len(columns)
        for j in range(len(columns) - 1, -1, -1):
            _, prev, choice = history[j][state]
            choices[j] = choice
            state = prev
        walk, end_column = self._euler_walk(columns, choices, start_col, start_line, cost)
        return SweepSolution(cost, walk, end_column)

    # Rebuilds the optimal edge multiset from the DP choices and walks it from S to T.
    def _euler_walk(self, columns: Sequence[SweepColumn], choices: List[object],
                    start_col: int, start_line: int, expected_cost: int) -> Tuple[List[tuple], int]:
        edges: List[Tuple[tuple, tuple]] = []
        total = 0

        # Adds a vertical chain of edges (with multiplicity) to the multiset.
        def add_chain(chain: List[Tuple[tuple, int]], mult: int) -> None:
            nonlocal total
            for (u, yu), (v, yv) in zip(chain, chain[1:]):
                for _ in range(mult):
                    edges.append((u, v))
                    total += abs(yv - yu)

        end_column = -1
        for j, choice in enumerate(choices):
            if choice is None:
                continue
            opts, hout, t_here = choice
            if t_here:
                end_column = j
            column = columns[j]
            for s, o in enumerate(opts):
                top = (("L", j, s), self.lines[s])
                bot = (("L", j, s + 1), self.lines[s + 1])
                pts = [(("P", j, s, y), y) for y in column.picks[s]]
                if o.kind in (PASS1, PASS2):
                    add_chain([top] + pts + [bot], 1 if o.kind == PASS1 else 2)
                elif o.kind == TOP:
                    add_chain([top] + pts, 2)
                elif o.kind == BOTTOM:
                    add_chain(pts + [bot], 2)
                elif o.kind == SPLIT:
                    add_chain([top] + pts[: o.split_after + 1], 2)
                    add_chain(pts[o.split_after + 1:] + [bot], 2)
            if j + 1 < len(columns):
                w = columns[j + 1].x - columns[j].x
                for l, m in enumerate(hout):
                    for _ in range(m):
                        edges.append((("L", j, l), ("L", j + 1, l)))
                        total += w
        assert total == expected_cost, (total, expected_cost)

        adjacency: Dict[tuple, List[Tuple[tuple, int]]] = {}
        for i, (u, v) in enumerate(edges):
            adjacency.setdefault(u, []).append((v, i))
            adjacency.setdefault(v, []).append((u, i))
        start = ("L", start_col, start_line)
        if start not in adjacency:
            return [start], end_column
        used = [False] * len(edges)
        pointer = {v: 0 for v in adjacency}
        stack = [start]
        walk: List[tuple] = []
        while stack:
            v = stack[-1]
            nbrs = adjacency[v]
            while pointer[v] < len(nbrs) and used[nbrs[pointer[v]][1]]:
                pointer[v] += 1
            if pointer[v] == len(nbrs):
                walk.append(stack.pop())
            else:
                w, i = nbrs[pointer[v]]
                used[i] = True
                stack.append(w)
        walk.reverse()
        assert len(walk) == len(edges) + 1, "edge multiset is not connected"
        return walk, end_column
