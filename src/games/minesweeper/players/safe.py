import random

from games.minesweeper.player import MinesweeperPlayer
from games.minesweeper.state import MinesweeperState
from games.state import State


def local_probabilities(grid, rows, cols, mines_left):
    """
    A quick estimate that looks at one number at a time. A number with all its mines already
    revealed makes its hidden neighbours safe; otherwise each hidden neighbour gets
    (mines still missing / hidden neighbours), keeping the highest value any number gives it.
    Cells next to no number get the average density of the board.
    """
    hidden = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == MinesweeperState.EMPTY_CELL]
    density = mines_left / len(hidden) if hidden else 0
    probs = {}
    safe = set()

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] < 0:
                continue
            around, found = [], 0
            for nr in range(max(0, r - 1), min(rows, r + 2)):
                for nc in range(max(0, c - 1), min(cols, c + 2)):
                    if grid[nr][nc] == MinesweeperState.EMPTY_CELL:
                        around.append((nr, nc))
                    elif grid[nr][nc] == MinesweeperState.MINE_CELL:
                        found += 1
            if not around:
                continue
            missing = grid[r][c] - found
            if missing == 0:
                safe.update(around)
            else:
                p = missing / len(around)
                for cell in around:
                    probs[cell] = max(probs.get(cell, 0), p)

    for cell in hidden:
        if cell in safe:
            probs[cell] = 0.0
        elif cell not in probs:
            probs[cell] = density
    return probs


class PlaySafeMinesweeperPlayer(MinesweeperPlayer):
    """Uncovers the cell with the lowest local estimate from local_probabilities."""

    def __init__(self, name):
        super().__init__(name)

    def get_action(self, state: MinesweeperState):
        rows, cols = state.get_num_rows(), state.get_num_cols()
        mines_left = state.get_num_mines() - state.get_mines_hit(0) - state.get_mines_hit(1)
        probs = local_probabilities(state.get_grid(), rows, cols, mines_left)

        actions = list(state.get_possible_actions())
        lowest = min(probs[(a.get_row(), a.get_col())] for a in actions)
        best = [a for a in actions if probs[(a.get_row(), a.get_col())] <= lowest + 1e-12]
        return random.choice(best)

    def event_action(self, pos: int, action, new_state: State):
        pass

    def event_end_game(self, final_state: State):
        pass
