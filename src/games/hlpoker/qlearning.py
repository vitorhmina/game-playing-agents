"""
Trains QLearningHLPokerPlayer by playing real hands through the engine against a pool of the
other poker players, switching opponent every few hundred hands. Exploration starts high and
goes down during training. Run `python -m games.hlpoker.qlearning` from src/.
"""
import argparse
import gzip
import json
import random
import time

from games.hlpoker.cfr import Abstraction
from games.hlpoker.players.always_call import AlwaysCallHLPokerPlayer
from games.hlpoker.players.always_raise import AlwaysRaiseHLPokerPlayer
from games.hlpoker.players.equity import EquityHLPokerPlayer
from games.hlpoker.players.hand_strength import HandStrengthHLPokerPlayer
from games.hlpoker.players.qlearning import TABLE_FILE, QLearningHLPokerPlayer
from games.hlpoker.players.random import RandomHLPokerPlayer
from games.hlpoker.simulator import HLPokerSimulator

# the slow Equity player is picked less often so training doesn't take all day
OPPONENTS = [
    (HandStrengthHLPokerPlayer, 3),
    (EquityHLPokerPlayer, 2),
    (AlwaysRaiseHLPokerPlayer, 1),
    (AlwaysCallHLPokerPlayer, 1),
    (RandomHLPokerPlayer, 1),
]


def train(hands, seed=1, block=500, report=None):
    rng = random.Random(seed)
    random.seed(seed)
    # computed the same way and with the same seed as the CFR buckets, so both see the same hands
    abstraction = Abstraction.compute(rng=random.Random(seed))
    learner = QLearningHLPokerPlayer("Q", learning=True, abstraction=abstraction)
    classes, weights = zip(*OPPONENTS, strict=True)

    played = 0
    while played < hands:
        # explore a lot at first and much less at the end
        learner.epsilon = 0.25 - 0.23 * played / hands
        opponent = rng.choices(classes, weights)[0]("opponent")
        simulator = HLPokerSimulator([learner, opponent])
        for _ in range(block // 2):
            simulator.run_simulation()
            simulator.change_player_positions()
            simulator.run_simulation()
            simulator.change_player_positions()
        played += block
        if report:
            gained = sum(r["Q"] for r in simulator.get_results()) / block
            report(played, opponent.__class__.__name__, gained)
    return abstraction, learner.q


def save(abstraction, q, path=TABLE_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    rounded = {key: {a: round(v, 4) for a, v in values.items()} for key, values in q.items()}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"abstraction": abstraction.to_json(), "q": rounded}, f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description="Train the Q-learning poker player.")
    parser.add_argument("--hands", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    start = time.perf_counter()

    def report(played, opponent, gained):
        if played % 10_000 == 0:
            print(f"{played} hands, {time.perf_counter() - start:.0f} s, last block vs {opponent}: {gained:+.2f}/hand",
                  flush=True)

    abstraction, q = train(args.hands, args.seed, report=report)
    save(abstraction, q)
    print(f"saved {len(q)} states to {TABLE_FILE}")


if __name__ == "__main__":
    main()
