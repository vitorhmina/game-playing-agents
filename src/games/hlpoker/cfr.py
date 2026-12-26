"""
Counterfactual Regret Minimization for the engine's heads-up Limit Hold'em.

The full game is far too big to solve, so the agent plays an abstracted version: instead of
its exact cards it only knows which equity bucket its hand is in for the current round (0 is
the weakest tenth of hands, 9 the strongest). An information set is then the bucket plus the
betting so far, and CFR learns one mixed strategy (probabilities of fold, call and raise) for
each of them.

Training uses external sampling Monte Carlo CFR: every iteration deals random cards, then
walks the betting tree for one player, trying all of that player's actions and sampling the
opponent's from their current strategy. Regrets use regret matching+ (negative regrets are
reset to zero), which converges much faster than plain regret matching. The strategy that
approaches equilibrium is the average one, not the current one, so that is what gets saved.

Run `python -m games.hlpoker.cfr` from src/ to train and write the strategy file.
"""
import argparse
import gzip
import json
import random
import time
from pathlib import Path

from phevaluator.evaluator import evaluate_cards

from games.hlpoker.action import HLPokerAction
from games.hlpoker.state import HLPokerState

STRATEGY_FILE = Path(__file__).parent / "data" / "cfr_strategy.json.gz"
NUM_BUCKETS = 10
ACTIONS = (HLPokerAction.FOLD, HLPokerAction.CALL, HLPokerAction.RAISE)
ACTION_CHARS = {HLPokerAction.FOLD: "f", HLPokerAction.CALL: "c", HLPokerAction.RAISE: "r"}
SUIT_IDS = {"c": 0, "d": 1, "h": 2, "s": 3}


def card_id(card):
    # phevaluator numbers cards as rank * 4 + suit, which is about 4x faster than strings
    return (card.rank.value - 2) * 4 + SUIT_IDS[str(card.suit)]


def history_key(sequence):
    return "".join(ACTION_CHARS[a] for a in sequence)



class BettingTree:
    """
    Every betting sequence of the game, built by playing the actions through HLPokerState, so
    the trainer follows exactly the rules the tournament uses. Nodes are stored in flat lists
    indexed by id, which is much faster to walk than cloning states during training.
    """

    def __init__(self, root_state=None):
        self.player = []     # acting player, or -1 for terminal nodes
        self.round = []
        self.history = []
        self.actions = []    # indexes into ACTIONS
        self.children = []
        self.payoff = []     # terminal only: (kind, spent by p0, spent by p1, folder)
        self.__build(root_state or HLPokerState(2))

    def __build(self, state):
        node = len(self.player)
        self.history.append(history_key(state.get_sequence()))
        self.round.append(state.get_current_round().value)
        self.player.append(-1)
        self.actions.append(())
        self.children.append(())
        self.payoff.append(None)

        if state.is_finished():
            spent = (state.get_spent(0), state.get_spent(1))
            if state.is_showdown():
                self.payoff[node] = ("showdown", *spent, None)
            else:
                # the folder is the one who acted last, and the state does not swap after a fold
                self.payoff[node] = ("fold", *spent, state.get_acting_player())
            return node

        self.player[node] = state.get_acting_player()
        actions, children = [], []
        for i, action in enumerate(ACTIONS):
            if state.validate_action(action):
                child = state.clone()
                child.play(action)
                actions.append(i)
                children.append(self.__build(child))
        self.actions[node] = tuple(actions)
        self.children[node] = tuple(children)
        return node

    def size(self):
        return len(self.player)



def equity(hole, board, samples, rng=random):
    """Chance of beating one random hand, by sampling the opponent's cards and the rest of the board."""
    used = set(hole) | set(board)
    deck = [c for c in range(52) if c not in used]
    missing = 5 - len(board)
    score = 0.0
    for _ in range(samples):
        drawn = rng.sample(deck, 2 + missing)
        full = list(board) + drawn[2:]
        me = evaluate_cards(*hole, *full)
        them = evaluate_cards(drawn[0], drawn[1], *full)
        # lower rank is the better hand
        if me < them:
            score += 1
        elif me == them:
            score += 0.5
    return score / samples


def preflop_class(hole):
    # the 169 kinds of starting hand: the two ranks plus whether they are suited
    r1, r2 = sorted((hole[0] // 4, hole[1] // 4), reverse=True)
    suited = r1 != r2 and hole[0] % 4 == hole[1] % 4
    return f"{r1}-{r2}-{'s' if suited else 'o'}"


class Abstraction:
    """
    Maps a hand to its bucket for the current round. Preflop equities come from a table of
    the 169 starting hands; after the flop they are estimated by sampling. The bucket edges
    are quantiles of the equity of random deals, so every bucket is about equally likely.
    """

    def __init__(self, preflop, edges, samples):
        self.preflop = preflop
        self.edges = edges
        self.samples = samples

    @staticmethod
    def compute(samples=64, preflop_samples=3000, deals=6000, rng=random):
        preflop = {}
        for r1 in range(13):
            for r2 in range(r1 + 1):
                for suited in ((False, True) if r1 != r2 else (False,)):
                    hole = (r1 * 4, r2 * 4 + (0 if suited else 1))
                    preflop[preflop_class(hole)] = equity(hole, (), preflop_samples, rng)

        edges = []
        for street, board_size in enumerate((0, 3, 4, 5)):
            values = []
            for _ in range(deals):
                cards = rng.sample(range(52), 2 + board_size)
                if street == 0:
                    values.append(preflop[preflop_class(cards[:2])])
                else:
                    values.append(equity(cards[:2], cards[2:], samples, rng))
            values.sort()
            edges.append([values[len(values) * i // NUM_BUCKETS] for i in range(1, NUM_BUCKETS)])
        return Abstraction(preflop, edges, samples)

    def bucket(self, hole, board, rng=random):
        street = {0: 0, 3: 1, 4: 2, 5: 3}[len(board)]
        if street == 0:
            value = self.preflop[preflop_class(hole)]
        else:
            value = equity(hole, board, self.samples, rng)
        return sum(value >= edge for edge in self.edges[street])

    def to_json(self):
        return {"preflop": self.preflop, "edges": self.edges, "samples": self.samples}

    @staticmethod
    def from_json(data):
        return Abstraction(data["preflop"], data["edges"], data["samples"])



class CFRTrainer:
    """
    External sampling MCCFR over any game given as a BettingTree-like object plus a dealer.
    deal() must return (buckets, winner): buckets[player][round] is the player's bucket and
    winner is 0, 1 or None for a tie at showdown. Keeping it this general lets the same code
    be checked on Kuhn poker, where the exact answer is known.
    """

    def __init__(self, tree, deal, rng=random):
        self.tree = tree
        self.deal = deal
        self.rng = rng
        self.regrets = {}
        self.strategy_sum = {}
        self.iterations = 0

    def key(self, node, bucket):
        return f"{bucket}|{self.tree.history[node]}"

    def current_strategy(self, key, n):
        regrets = self.regrets.get(key)
        if regrets is None:
            return [1.0 / n] * n
        total = sum(regrets)
        if total <= 0:
            return [1.0 / n] * n
        return [r / total for r in regrets]

    def train(self, iterations, report_every=0):
        start = time.perf_counter()
        for i in range(iterations):
            buckets, winner = self.deal()
            for player in (0, 1):
                self.walk(0, player, buckets, winner)
            self.iterations += 1
            if report_every and (i + 1) % report_every == 0:
                rate = (i + 1) / (time.perf_counter() - start)
                print(f"{i + 1} iterations, {len(self.regrets)} information sets, {rate:.0f} it/s", flush=True)

    def walk(self, node, player, buckets, winner):
        """Returns the value of `node` for `player` under the current strategies."""
        tree = self.tree
        acting = tree.player[node]
        if acting < 0:
            return self.terminal_value(node, player, winner)

        children = tree.children[node]
        n = len(children)
        key = self.key(node, buckets[acting][tree.round[node]])
        strategy = self.current_strategy(key, n)

        if acting != player:
            # opponent node: add to their average strategy and follow one sampled action
            sums = self.strategy_sum.setdefault(key, [0.0] * n)
            for a in range(n):
                sums[a] += strategy[a]
            choice = self.rng.choices(range(n), weights=strategy)[0]
            return self.walk(children[choice], player, buckets, winner)

        values = [self.walk(child, player, buckets, winner) for child in children]
        node_value = sum(p * v for p, v in zip(strategy, values))
        regrets = self.regrets.setdefault(key, [0.0] * n)
        for a in range(n):
            # regret matching+: never let a regret go below zero
            regrets[a] = max(0.0, regrets[a] + values[a] - node_value)
        return node_value

    def terminal_value(self, node, player, winner):
        kind, spent0, spent1, folder = self.tree.payoff[node]
        spent = (spent0, spent1)
        if kind == "fold":
            winner = 1 - folder
        if winner is None:
            return 0.0
        # the winner takes what the loser put in, as in HLPokerState.get_result
        return spent[1 - player] if winner == player else -spent[player]

    def average_strategy(self):
        result = {}
        for key, sums in self.strategy_sum.items():
            total = sum(sums)
            if total > 0:
                result[key] = [round(s / total, 4) for s in sums]
        return result


def holdem_dealer(abstraction, rng=random):
    def deal():
        cards = rng.sample(range(52), 9)
        holes = (cards[0:2], cards[2:4])
        board = cards[4:9]
        buckets = [[abstraction.bucket(hole, board[:size], rng) for size in (0, 3, 4, 5)] for hole in holes]
        rank0 = evaluate_cards(*holes[0], *board)
        rank1 = evaluate_cards(*holes[1], *board)
        winner = 0 if rank0 < rank1 else 1 if rank1 < rank0 else None
        return buckets, winner
    return deal


def save_strategy(abstraction, tree, trainer, path=STRATEGY_FILE):
    # the strategy is stored per information set; the legal actions at each one come from the
    # tree, so the file keeps them too and the player can match probabilities to actions
    actions = {tree.history[n]: tree.actions[n] for n in range(tree.size()) if tree.player[n] >= 0}
    data = {
        "iterations": trainer.iterations,
        "abstraction": abstraction.to_json(),
        "actions": actions,
        "strategy": trainer.average_strategy(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description="Train the CFR poker strategy.")
    parser.add_argument("--iterations", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=STRATEGY_FILE)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tree = BettingTree()
    print(f"betting tree: {tree.size()} nodes")
    print("computing the card abstraction...", flush=True)
    abstraction = Abstraction.compute(rng=rng)

    trainer = CFRTrainer(tree, holdem_dealer(abstraction, rng), rng)
    # save every chunk so a long run can be stopped and still leave a usable strategy
    chunk = max(1, min(args.iterations, 20_000))
    while trainer.iterations < args.iterations:
        trainer.train(min(chunk, args.iterations - trainer.iterations), report_every=5_000)
        save_strategy(abstraction, tree, trainer, args.out)
        print(f"saved after {trainer.iterations} iterations", flush=True)


if __name__ == "__main__":
    main()
