import random

import pytest

from games.hlpoker.cfr import Abstraction
from games.hlpoker.players.qlearning import QLearningHLPokerPlayer
from games.hlpoker.players.random import RandomHLPokerPlayer
from games.hlpoker.simulator import HLPokerSimulator


def test_update_goes_backwards_from_the_reward():
    player = QLearningHLPokerPlayer("q", learning=True, abstraction=None, alpha=0.5)
    player.trajectory = [("first", "c", ["c", "r"]), ("second", "r", ["c", "r"])]
    player.learn(2.0)
    # the last decision moves halfway to the reward, the first halfway to the best value after it
    assert player.q["second"]["r"] == pytest.approx(1.0)
    assert player.q["first"]["c"] == pytest.approx(0.5)
    assert player.trajectory == []


def test_learner_plays_legal_hands_and_fills_its_table():
    rng = random.Random(2)
    random.seed(2)
    abstraction = Abstraction.compute(samples=16, preflop_samples=100, deals=200, rng=rng)
    learner = QLearningHLPokerPlayer("q", learning=True, abstraction=abstraction)
    simulator = HLPokerSimulator([learner, RandomHLPokerPlayer("r")])
    for _ in range(100):
        simulator.run_simulation()
        simulator.change_player_positions()
    assert simulator.get_move_stats()["q"]["replaced"] == 0
    assert len(learner.q) > 10
