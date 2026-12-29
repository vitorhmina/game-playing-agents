import random
from math import comb

from games.minesweeper.player import MinesweeperPlayer
from games.minesweeper.players.safe import local_probabilities
from games.minesweeper.state import MinesweeperState
from games.state import State

# components bigger than this are not enumerated, they fall back to the local estimate
MAX_COMPONENT = 24


def neighbours(row, col, rows, cols):
    for r in range(max(0, row - 1), min(rows, row + 2)):
        for c in range(max(0, col - 1), min(cols, col + 2)):
            if (r, c) != (row, col):
                yield r, c


def constraints_from(grid, rows, cols):
    """
    Each revealed number gives one constraint: the hidden cells around it hold exactly
    (number - mines already revealed around it) mines. Returns a list of (cells, count).
    """
    result = []
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] < 0:
                continue
            hidden, found = [], 0
            for nr, nc in neighbours(r, c, rows, cols):
                if grid[nr][nc] == MinesweeperState.EMPTY_CELL:
                    hidden.append((nr, nc))
                elif grid[nr][nc] == MinesweeperState.MINE_CELL:
                    found += 1
            if hidden:
                result.append((tuple(hidden), grid[r][c] - found))
    return result


def mine_probabilities(grid, rows, cols, mines_left):
    """
    Exact probability that each hidden cell is a mine, given every number on the board and
    the number of mines still hidden. Cells next to numbers (the frontier) are split into
    groups that share constraints; each group is solved by backtracking, and the groups are
    combined by weighting each total mine count by the ways to place the remaining mines
    in the cells nobody has information on.
    """
    hidden = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == MinesweeperState.EMPTY_CELL]
    constraints = constraints_from(grid, rows, cols)
    frontier = {cell for cells, _ in constraints for cell in cells}
    others = [cell for cell in hidden if cell not in frontier]

    components = split_components(constraints)
    solved = []
    for cells, cons in components:
        if len(cells) > MAX_COMPONENT:
            return None
        solved.append(solve_component(cells, cons))

    # ways[k] = number of frontier assignments with k mines, over all components together
    def combine(parts):
        ways = {0: 1}
        for counts, _ in parts:
            new = {}
            for k1, w1 in ways.items():
                for k2, w2 in counts.items():
                    new[k1 + k2] = new.get(k1 + k2, 0) + w1 * w2
            ways = new
        return ways

    def weight(k):
        # ways to put the mines that are not on the frontier into the other cells
        rest = mines_left - k
        return comb(len(others), rest) if 0 <= rest <= len(others) else 0

    all_ways = combine(solved)
    total = sum(w * weight(k) for k, w in all_ways.items())
    if total == 0:
        return None

    probs = {}
    for i, (cells, _) in enumerate(components):
        counts, per_cell = solved[i]
        rest_ways = combine(solved[:i] + solved[i + 1:])
        for cell in cells:
            p = 0
            for k_i, cell_counts in per_cell.items():
                n = cell_counts.get(cell, 0)
                if n:
                    p += n * sum(w * weight(k_i + k) for k, w in rest_ways.items())
            probs[cell] = p / total

    if others:
        expected = sum(w * weight(k) * (mines_left - k) for k, w in all_ways.items()) / total
        for cell in others:
            probs[cell] = expected / len(others)
    return probs


def split_components(constraints):
    # union of constraints that share at least one cell
    groups = []
    for cells, count in constraints:
        cell_set = set(cells)
        merged = [g for g in groups if g[0] & cell_set]
        for g in merged:
            groups.remove(g)
            cell_set |= g[0]
        cons = [(cells, count)] + [c for g in merged for c in g[1]]
        groups.append((cell_set, cons))
    return [(sorted(cells), cons) for cells, cons in groups]


def solve_component(cells, cons):
    """Backtracking over the cells of one group. Returns ({k: solutions}, {k: {cell: solutions with a mine there}})."""
    index = {cell: i for i, cell in enumerate(cells)}
    cons = [([index[c] for c in cs], n) for cs, n in cons]
    by_cell = [[] for _ in cells]
    for j, (cs, _) in enumerate(cons):
        for i in cs:
            by_cell[i].append(j)

    assigned = [None] * len(cells)
    placed = [0] * len(cons)      # mines placed so far in each constraint
    left = [len(cs) for cs, _ in cons]  # cells not yet assigned in each constraint
    counts, per_cell = {}, {}

    def backtrack(i, mines):
        if i == len(cells):
            counts[mines] = counts.get(mines, 0) + 1
            row = per_cell.setdefault(mines, {})
            for j, value in enumerate(assigned):
                if value:
                    row[cells[j]] = row.get(cells[j], 0) + 1
            return
        for value in (0, 1):
            ok = True
            for j in by_cell[i]:
                need = cons[j][1] - placed[j] - value
                if need < 0 or need > left[j] - 1:
                    ok = False
                    break
            if not ok:
                continue
            assigned[i] = value
            for j in by_cell[i]:
                placed[j] += value
                left[j] -= 1
            backtrack(i + 1, mines + value)
            for j in by_cell[i]:
                placed[j] -= value
                left[j] += 1
        assigned[i] = None

    backtrack(0, 0)
    return counts, per_cell


class ProbabilityMinesweeperPlayer(MinesweeperPlayer):
    """
    Always uncovers the hidden cell with the lowest chance of being a mine, using the exact
    probabilities from mine_probabilities. Cells known to be safe have probability 0, so they
    are taken first. Ties are broken at random.
    """

    def __init__(self, name):
        super().__init__(name)

    def get_action(self, state: MinesweeperState):
        rows, cols = state.get_num_rows(), state.get_num_cols()
        grid = state.get_grid()
        mines_left = state.get_num_mines() - state.get_mines_hit(0) - state.get_mines_hit(1)

        probs = mine_probabilities(grid, rows, cols, mines_left)
        if probs is None:
            probs = local_probabilities(grid, rows, cols, mines_left)
        actions = list(state.get_possible_actions())

        lowest = min(probs.values())
        best = [a for a in actions if probs[(a.get_row(), a.get_col())] <= lowest + 1e-12]
        return random.choice(best)

    def event_action(self, pos: int, action, new_state: State):
        pass

    def event_end_game(self, final_state: State):
        pass
