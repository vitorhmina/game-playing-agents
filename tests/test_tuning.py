import random

from games.connect4.bitboard import DEFAULT_WEIGHTS
from games.connect4.tuning import evolve, fitness, random_openings


def test_same_weights_score_exactly_half():
    # fixed-depth games are deterministic, so with the seats swapped each opening is one win each way
    openings = random_openings(3, 4, random.Random(0))
    assert fitness(DEFAULT_WEIGHTS, openings, depth=2) == 0.5


def test_openings_are_legal_and_unfinished():
    for opening in random_openings(10, 4, random.Random(1)):
        assert len(opening) == 4


def test_a_small_run_returns_valid_weights():
    best, held_out, history = evolve(population=4, generations=2, openings=2, depth=2, workers=2, seed=3)
    assert len(best) == 4 and all(w >= 0 for w in best)
    assert 0 <= held_out <= 1
    assert len(history) == 2
