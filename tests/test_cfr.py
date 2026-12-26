import itertools
import random

import numpy as np
import pytest

from games.hlpoker.cfr import Abstraction, BettingTree, CFRTrainer, equity, preflop_class
from games.hlpoker.exploitability import BestResponse, summary


class KuhnTree:
    """
    Kuhn poker: three cards, one each, an ante of 1, one bet of 1 allowed. Its equilibrium is
    known exactly, the first player loses 1/18 per hand, so it is a good check of the trainer.
    """

    def __init__(self):
        self.player, self.round, self.history, self.actions, self.children, self.payoff = [], [], [], [], [], []
        self.add("")

    def add(self, history):
        node = len(self.player)
        for column in (self.player, self.round, self.history, self.actions, self.children, self.payoff):
            column.append(None)
        self.round[node] = 0
        self.history[node] = history
        terminal = {
            "cc": ("showdown", 1, 1, None), "rc": ("showdown", 2, 2, None), "crc": ("showdown", 2, 2, None),
            "rf": ("fold", 2, 1, 1), "crf": ("fold", 1, 2, 0),
        }
        if history in terminal:
            self.player[node] = -1
            self.payoff[node] = terminal[history]
            self.actions[node], self.children[node] = (), ()
            return node
        self.player[node] = len(history) % 2
        moves = "fc" if history.endswith("r") else "cr"
        self.actions[node] = tuple(range(len(moves)))
        self.children[node] = tuple(self.add(history + m) for m in moves)
        return node


def kuhn_dealer(rng):
    def deal():
        cards = rng.sample(range(3), 2)
        return [[cards[0]], [cards[1]]], 0 if cards[0] > cards[1] else 1
    return deal


def value_of(tree, strategy, node, cards):
    # expected value for player 0 when both play the given strategy
    acting = tree.player[node]
    if acting < 0:
        kind, s0, s1, folder = tree.payoff[node]
        winner = (1 - folder) if kind == "fold" else (0 if cards[0] > cards[1] else 1)
        return s1 if winner == 0 else -s0
    probs = strategy[f"{cards[acting]}|{tree.history[node]}"]
    return sum(p * value_of(tree, strategy, child, cards) for p, child in zip(probs, tree.children[node], strict=True))


def test_cfr_solves_kuhn_poker():
    rng = random.Random(0)
    tree = KuhnTree()
    trainer = CFRTrainer(tree, kuhn_dealer(rng), rng)
    trainer.train(40_000)
    strategy = trainer.average_strategy()

    deals = list(itertools.permutations(range(3), 2))
    game_value = sum(value_of(tree, strategy, 0, d) for d in deals) / len(deals)
    assert game_value == pytest.approx(-1 / 18, abs=0.01)

    # with the best card, the second player always calls a bet; with the worst it always folds
    assert strategy["2|r"][1] == pytest.approx(1, abs=0.02)
    assert strategy["0|r"][0] == pytest.approx(1, abs=0.02)


def kuhn_exploitability(strategy):
    # all six deals, twice: once to learn from and once to score
    deals = list(itertools.permutations(range(3), 2)) * 2
    buckets = np.array(deals).reshape(-1, 2, 1)
    winner = np.array([0 if a > b else 1 for a, b in deals])
    learn = np.arange(len(deals)) < 6
    response = BestResponse(KuhnTree(), strategy, buckets, winner, learn, num_buckets=3)
    learned, held_out, _ = summary(response.values(0), response.values(1), learn)
    assert learned == pytest.approx(held_out)
    return held_out


def test_best_response_on_kuhn_poker():
    tree = KuhnTree()
    spots = [(b, tree.history[n]) for n in range(len(tree.player)) if tree.player[n] >= 0 for b in range(3)]
    # known value for playing at random: 11/12 over the two seats together
    assert kuhn_exploitability({f"{b}|{h}": [0.5, 0.5] for b, h in spots}) == pytest.approx(11 / 24)

    # an exact equilibrium: the first player never bets, and calls with the middle card a third of the time
    call = {0: 0, 1: 1 / 3, 2: 1}
    equilibrium = {}
    for b in range(3):
        equilibrium[f"{b}|"] = [1, 0]
        equilibrium[f"{b}|cr"] = [1 - call[b], call[b]]
        equilibrium[f"{b}|r"] = [1 - call[b], call[b]]
        equilibrium[f"{b}|c"] = [[2 / 3, 1 / 3], [1, 0], [0, 1]][b]
    assert kuhn_exploitability(equilibrium) == pytest.approx(0, abs=1e-6)


def test_betting_tree_matches_the_engine_rules():
    tree = BettingTree()
    for node in range(tree.size()):
        if tree.player[node] < 0:
            kind, s0, s1, folder = tree.payoff[node]
            if kind == "showdown":
                assert s0 == s1
            else:
                # the folder never has more in the pot; preflop the big blind may fold even
                # after a limp, because the engine counts the blind as a raise
                assert (s0 <= s1) if folder == 0 else (s1 <= s0)
    # at most 4 raises per round, so no history has 5 raises in a row
    assert not any("rrrrr" in h for h in tree.history)


def test_abstraction_orders_hands():
    rng = random.Random(1)
    assert equity((48, 49), (), 3000, rng) > 0.8          # pocket aces
    assert equity((20, 1), (), 3000, rng) < 0.4           # seven-two offsuit
    abstraction = Abstraction.compute(samples=32, preflop_samples=300, deals=500, rng=rng)
    assert abstraction.bucket((48, 49), ()) == 9
    assert abstraction.bucket((20, 1), ()) <= 1
    assert preflop_class((48, 44)) == "12-11-s"


def test_trained_player_plays_legal_hands():
    from games.hlpoker.players.cfr import CFRHLPokerPlayer
    from games.hlpoker.players.random import RandomHLPokerPlayer
    from games.hlpoker.simulator import HLPokerSimulator
    random.seed(6)
    simulator = HLPokerSimulator([CFRHLPokerPlayer("cfr"), RandomHLPokerPlayer("r")])
    for _ in range(100):
        simulator.run_simulation()
        simulator.change_player_positions()
    assert simulator.get_move_stats()["cfr"]["replaced"] == 0
    # even over 100 hands the trained strategy should be well ahead of random play
    assert sum(r["cfr"] for r in simulator.get_results()) > 0
