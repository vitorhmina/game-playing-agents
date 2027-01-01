"""
Tunes the weights of the Connect 4 evaluation with a genetic algorithm.

A genome is the four weights of Bitboard.evaluate: the value of an open window with 1, 2 or
3 stones, and of a stone in the centre column. Its fitness is the score of a fixed-depth
minimax using those weights against the same search using the hand-picked weights, over a
set of random openings played from both seats. Fixed depth keeps the games deterministic, so
the openings are the only source of variety. They are drawn again every generation: with a
fixed set the first version learned to win those particular openings (0.65 on them, 0.5 on
new ones), so a genome now only stays on top by playing well in general.

Each generation keeps the best genomes, and fills the rest with children of parents picked
by tournament selection, mixing the parents' weights and adding a little noise. The best
genome found is then checked on openings it never trained on, to make sure it learned to play
better rather than to win those particular openings.

Run `python -m games.connect4.tuning` from src/; it writes data/tuned_weights.json.
"""
import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from games.connect4.action import Connect4Action
from games.connect4.bitboard import DEFAULT_WEIGHTS
from games.connect4.players.minimax import MinimaxConnect4Player
from games.connect4.result import Connect4Result
from games.connect4.state import Connect4State

WEIGHTS_FILE = Path(__file__).parent / "data" / "tuned_weights.json"


def random_openings(count, moves, rng):
    openings = []
    while len(openings) < count:
        state = Connect4State()
        cols = []
        for _ in range(moves):
            col = rng.choice(state.get_possible_actions()).get_col()
            state.play(Connect4Action(col))
            cols.append(col)
        if not state.is_finished():
            openings.append(cols)
    return openings


def play_game(weights_first, weights_second, opening, depth):
    """Returns the result for the player who moves first: 1, 0.5 or 0."""
    players = [MinimaxConnect4Player("a", time_budget=60, max_depth=depth, weights=weights_first),
               MinimaxConnect4Player("b", time_budget=60, max_depth=depth, weights=weights_second)]
    for pos, player in enumerate(players):
        player.set_current_pos(pos)
    state = Connect4State()
    for col in opening:
        state.play(Connect4Action(col))
    while not state.is_finished():
        state.play(players[state.get_acting_player()].get_action(state.clone()))
    result = state.get_result(0)
    return 1.0 if result == Connect4Result.WIN.value else 0.0 if result == Connect4Result.LOSE.value else 0.5


def fitness(genome, openings, depth, reference=DEFAULT_WEIGHTS):
    score = 0.0
    for opening in openings:
        score += play_game(genome, reference, opening, depth)
        score += 1 - play_game(reference, genome, opening, depth)
    return score / (2 * len(openings))


def evolve(population=24, generations=20, openings=30, depth=5, workers=10, seed=1, report=None):
    rng = random.Random(seed)

    def random_genome():
        return tuple(round(rng.uniform(0, 20), 2) for _ in range(4))

    def pick(ranked):
        # tournament selection: the best of three random genomes
        return max(rng.sample(ranked, 3))[1]

    def child(a, b):
        # each weight comes from a random mix of the parents, plus some noise
        weights = []
        for x, y in zip(a, b, strict=True):
            t = rng.random()
            weights.append(round(max(0.0, t * x + (1 - t) * y + rng.gauss(0, 1.0)), 2))
        return tuple(weights)

    genomes = [DEFAULT_WEIGHTS] + [random_genome() for _ in range(population - 1)]
    history = []
    with ProcessPoolExecutor(workers) as pool:
        for generation in range(generations):
            # every genome of a generation plays the same openings, so their scores compare fairly
            train_openings = random_openings(openings, 4, rng)
            scores = list(pool.map(fitness, genomes, [train_openings] * len(genomes), [depth] * len(genomes)))
            ranked = sorted(zip(scores, genomes, strict=True), reverse=True)
            history.append((generation, ranked[0][0], sum(scores) / len(scores), ranked[0][1]))
            if report:
                report(*history[-1])

            elite = [g for _, g in ranked[:2]]
            genomes = elite + [child(pick(ranked), pick(ranked)) for _ in range(population - len(elite))]

        best = ranked[0][1]
        test_openings = random_openings(60, 4, random.Random(seed + 1000))
        held_out = pool.submit(fitness, best, test_openings, depth).result()
    return best, held_out, history


def main():
    parser = argparse.ArgumentParser(description="Tune the Connect 4 evaluation weights with a genetic algorithm.")
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--openings", type=int, default=30)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    start = time.perf_counter()

    def report(generation, best, mean, genome):
        print(f"generation {generation}: best {best:.3f}, mean {mean:.3f}, weights {genome} "
              f"({time.perf_counter() - start:.0f} s)", flush=True)

    best, held_out, history = evolve(args.population, args.generations, args.openings, args.depth,
                                     args.workers, args.seed, report)
    print(f"best weights {best}, score {held_out:.3f} against the default weights on new openings")

    WEIGHTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS_FILE.write_text(json.dumps({
        "weights": best,
        "held_out_score": round(held_out, 3),
        "history": [{"generation": g, "best": round(b, 3), "mean": round(m, 3)} for g, b, m, _ in history],
    }, indent=2))


if __name__ == "__main__":
    main()
