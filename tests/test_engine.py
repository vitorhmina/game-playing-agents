import random
import time

import pytest

from games.connect4.action import Connect4Action
from games.connect4.player import Connect4Player
from games.connect4.simulator import Connect4Simulator
from games.hlpoker.players.random import RandomHLPokerPlayer
from games.hlpoker.simulator import HLPokerSimulator
from games.minesweeper.players.random import RandomMinesweeperPlayer
from games.minesweeper.simulator import MinesweeperSimulator
from main import run_tournament


class LeftmostPlayer(Connect4Player):
    """Always plays the leftmost free column, so it is fully deterministic."""

    def get_action(self, state):
        return state.get_possible_actions()[0]

    def event_action(self, pos, action, new_state):
        pass

    def event_end_game(self, final_state):
        pass


class IllegalPlayer(LeftmostPlayer):
    def get_action(self, state):
        return Connect4Action(99)


class SlowPlayer(LeftmostPlayer):
    def get_action(self, state):
        time.sleep(0.02)
        return super().get_action(state)


def test_identical_deterministic_players_do_not_hang():
    # the old runner replayed drawn matches until someone won, which never happens here
    standings = run_tournament(Connect4Simulator, [LeftmostPlayer("a"), LeftmostPlayer("b")],
                               num_iterations=5, seat_permutation=True, move_time=None)
    assert standings["a"]["games"] == 10
    assert standings["a"]["score"] == standings["b"]["score"] == 0


def test_illegal_moves_are_replaced():
    simulator = Connect4Simulator([IllegalPlayer("bad"), LeftmostPlayer("good")])
    simulator.run_simulation()
    assert simulator.get_move_stats()["bad"]["replaced"] > 0
    assert simulator.get_move_stats()["good"]["replaced"] == 0


def test_slow_moves_are_replaced_when_there_is_a_limit():
    simulator = Connect4Simulator([SlowPlayer("slow"), LeftmostPlayer("fast")])
    simulator.set_move_time_limit(0.005)
    simulator.run_simulation()
    stats = simulator.get_move_stats()["slow"]
    assert stats["replaced"] == stats["moves"]


def test_seat_permutation_alternates_first_player():
    a, b = LeftmostPlayer("a"), LeftmostPlayer("b")
    simulator = Connect4Simulator([a, b])
    simulator.run_simulation()
    first = simulator.get_results()[0]
    simulator.change_player_positions()
    simulator.run_simulation()
    second = simulator.get_results()[1]
    # the leftmost strategy always wins as the first player, so the winner swaps with the seats
    assert first["a"] == -second["a"] != 0


def test_minesweeper_ends_with_one_winner():
    random.seed(1)
    simulator = MinesweeperSimulator([RandomMinesweeperPlayer("x"), RandomMinesweeperPlayer("y")])
    for _ in range(20):
        simulator.run_simulation()
    for result in simulator.get_results():
        assert result["x"] == -result["y"] != 0


def test_poker_is_zero_sum():
    random.seed(2)
    simulator = HLPokerSimulator([RandomHLPokerPlayer("x"), RandomHLPokerPlayer("y")])
    for _ in range(200):
        simulator.run_simulation()
    for result in simulator.get_results():
        assert result["x"] + result["y"] == 0


def test_elo_ratings_follow_the_results():
    from main import elo_ratings
    games = [("a", "b", 1.0)] * 30 + [("a", "b", 0.0)] * 10 + [("b", "c", 0.5)] * 20
    ratings = elo_ratings(["a", "b", "c"], games)
    assert ratings["a"] > ratings["b"]
    # b and c only drew, so they end up level
    assert abs(ratings["b"] - ratings["c"]) < 60
    assert sum(ratings.values()) / 3 == pytest.approx(1500)


def test_parallel_and_serial_tournaments_match():
    from games.connect4.players.greedy import GreedyConnect4Player
    from games.connect4.players.random import RandomConnect4Player
    players = [RandomConnect4Player("r"), GreedyConnect4Player("g"), LeftmostPlayer("l")]
    serial = run_tournament(Connect4Simulator, players, 10, True, None, jobs=1, seed=5)
    parallel = run_tournament(Connect4Simulator, players, 10, True, None, jobs=2, seed=5)
    for name in serial:
        assert serial[name]["score"] == parallel[name]["score"]
