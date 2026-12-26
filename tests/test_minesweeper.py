import pytest

from games.minesweeper.players.probability import mine_probabilities
from games.minesweeper.players.safe import local_probabilities

H = -1  # hidden
M = -2  # revealed mine


def test_number_with_its_mine_found_makes_neighbours_safe():
    grid = [
        [M, 1, H, H],
        [1, 1, H, H],
        [H, H, H, H],
        [H, H, H, H],
    ]
    probs = mine_probabilities(grid, 4, 4, mines_left=3)
    for cell in [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]:
        assert probs[cell] == 0


def board(rows, cols, mines, revealed):
    """Grid as the players see it, with the numbers worked out from real mine positions."""
    grid = [[H] * cols for _ in range(rows)]
    for r, c in revealed:
        if (r, c) in mines:
            grid[r][c] = M
        else:
            grid[r][c] = sum((nr, nc) in mines for nr in range(r - 1, r + 2) for nc in range(c - 1, c + 2))
    return grid


def test_one_two_one_pattern():
    # top row reads 1 1 2 1 1: the only solution has mines under the outer 1s of the 1-2-1
    grid = board(4, 5, {(1, 1), (1, 3), (3, 0)}, [(0, c) for c in range(5)])
    probs = mine_probabilities(grid, 4, 5, mines_left=3)
    assert probs[(1, 1)] == pytest.approx(1)
    assert probs[(1, 3)] == pytest.approx(1)
    for c in (0, 2, 4):
        assert probs[(1, c)] == pytest.approx(0)


def test_probabilities_add_up_to_the_mines_left():
    grid = board(5, 5, {(0, 0), (2, 3), (4, 4)}, [(1, 1), (2, 2), (3, 1)])
    for mines_left in (3, 5, 7):
        probs = mine_probabilities(grid, 5, 5, mines_left)
        assert sum(probs.values()) == pytest.approx(mines_left)


def test_global_count_matters():
    # a 1 in the corner area: if it is the only mine left, cells away from it are safe
    grid = board(5, 5, {(0, 0)}, [(1, 1)])
    probs = mine_probabilities(grid, 5, 5, mines_left=1)
    around = [(r, c) for r in range(3) for c in range(3) if (r, c) != (1, 1)]
    assert sum(probs[cell] for cell in around) == pytest.approx(1)
    assert probs[(4, 4)] == 0
    # with more mines left the far cells can hold some of them
    assert mine_probabilities(grid, 5, 5, mines_left=4)[(4, 4)] > 0


def test_local_estimate_spots_safe_cells():
    grid = [
        [M, 1, H],
        [1, 1, H],
        [H, H, H],
    ]
    probs = local_probabilities(grid, 3, 3, mines_left=2)
    assert probs[(0, 2)] == probs[(1, 2)] == probs[(2, 0)] == 0
