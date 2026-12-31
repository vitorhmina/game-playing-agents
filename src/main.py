import argparse
import copy
import itertools
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

from constants import AVAILABLE_GAME_TYPES, AVAILABLE_PLAYER_TYPES


def play_match(simulator_type, player1, player2, num_iterations, seat_permutation, move_time, watch=None,
               progress=True):
    simulator = simulator_type([player1, player2])
    simulator.set_move_time_limit(move_time)
    simulator.set_watch(watch)

    desc = f"{player1.get_name()} vs {player2.get_name()}"
    # the progress bar would draw over the board when watching
    for _ in tqdm(range(num_iterations), desc=desc, leave=False, disable=watch is not None or not progress):
        simulator.run_simulation()
        if seat_permutation:
            # play the same matchup again with the seats swapped, so nobody keeps the first move
            simulator.change_player_positions()
            simulator.run_simulation()
            simulator.change_player_positions()

    return simulator


def play_pairing(simulator_type, player1, player2, num_iterations, seat_permutation, move_time, watch, seed,
                 progress=True):
    """One pairing on its own: fresh copies of the players and its own seed, so the results are
    the same whether pairings run one after another or in parallel."""
    if seed is not None:
        random.seed(seed)
    player1, player2 = copy.deepcopy(player1), copy.deepcopy(player2)
    simulator = play_match(simulator_type, player1, player2, num_iterations, seat_permutation, move_time,
                           watch, progress)
    return simulator.get_results(), simulator.get_move_stats()


def run_tournament(simulator_type, players, num_iterations, seat_permutation, move_time, watch=None,
                   jobs=1, seed=None):
    names = [p.get_name() for p in players]
    standings = {name: {'score': 0, 'wins': 0, 'draws': 0, 'losses': 0, 'games': 0,
                        'time': 0.0, 'moves': 0, 'replaced': 0} for name in names}
    # cross[a][b] is the average score of a per game against b
    cross = {name: {} for name in names}
    # (a, b, score of a) for every game, used for the Elo ratings
    games = []

    # every player meets every other player once; a draw is a valid outcome, so nothing is replayed
    pairings = list(itertools.combinations(players, 2))
    seeds = [None if seed is None else seed * 1000 + i for i in range(len(pairings))]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            futures = [pool.submit(play_pairing, simulator_type, p1, p2, num_iterations, seat_permutation,
                                   move_time, None, s, False) for (p1, p2), s in zip(pairings, seeds, strict=True)]
            outcomes = [f.result() for f in tqdm(futures, desc="pairings", leave=False)]
    else:
        outcomes = [play_pairing(simulator_type, p1, p2, num_iterations, seat_permutation, move_time, watch, s)
                    for (p1, p2), s in zip(pairings, seeds, strict=True)]

    for (player1, player2), (results, move_stats) in zip(pairings, outcomes, strict=True):
        a, b = player1.get_name(), player2.get_name()

        for name, other in ((a, b), (b, a)):
            row = standings[name]
            for result in results:
                score = result[name] - result[other]
                row['score'] += result[name]
                row['games'] += 1
                if score > 0:
                    row['wins'] += 1
                elif score < 0:
                    row['losses'] += 1
                else:
                    row['draws'] += 1
            cross[name][other] = sum(r[name] for r in results) / len(results)

            stats = move_stats[name]
            row['time'] += stats['time']
            row['moves'] += stats['moves']
            row['replaced'] += stats['replaced']

        for result in results:
            diff = result[a] - result[b]
            games.append((a, b, 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5))

        print(f"{a} vs {b}: {cross[a][b]:+.3f} / {cross[b][a]:+.3f} per game over {len(results)} games")

    for name, rating in elo_ratings(names, games).items():
        standings[name]['elo'] = rating

    print_cross_table(names, cross)
    print_leaderboard(standings)
    return standings


def elo_ratings(names, games, iterations=2000):
    """
    Elo ratings that best explain all the results at once (a Bradley-Terry fit), scaled so the
    average is 1500. Unlike updating a rating game by game, the order of the games doesn't
    matter. Every pair also gets one virtual draw, otherwise an agent that never lost would
    drift to an infinite rating.
    """
    wins = {n: 0.0 for n in names}
    played = {n: {m: 0.0 for m in names} for n in names}
    for a, b, score in games:
        wins[a] += score
        wins[b] += 1 - score
        played[a][b] += 1
        played[b][a] += 1
    for a, b in itertools.combinations(names, 2):
        wins[a] += 0.5
        wins[b] += 0.5
        played[a][b] += 1
        played[b][a] += 1

    strength = {n: 1.0 for n in names}
    for _ in range(iterations):
        # the standard minorization-maximization update for Bradley-Terry
        strength = {n: wins[n] / sum(played[n][m] / (strength[n] + strength[m]) for m in names if m != n)
                    for n in names}
    ratings = {n: 400 * math.log10(strength[n]) for n in names}
    shift = 1500 - sum(ratings.values()) / len(ratings)
    return {n: ratings[n] + shift for n in names}


def print_cross_table(names, cross):
    width = max(12, max(len(n) for n in names) + 2)
    print("\nAverage score per game (row player against column player)")
    print(" " * width + "".join(f"{n:>{width}}" for n in names))
    for name in names:
        cells = "".join(f"{cross[name][o]:>+{width}.3f}" if o in cross[name] else f"{'-':>{width}}" for o in names)
        print(f"{name:<{width}}" + cells)


def print_leaderboard(standings):
    print("\nLeaderboard")
    print(f"{'#':>2}  {'Player':<16}{'Elo':>6}{'Score':>10}{'W':>7}{'D':>7}{'L':>7}{'ms/move':>10}{'replaced':>10}")
    ranked = sorted(standings.items(), key=lambda item: item[1]['score'], reverse=True)
    for position, (name, row) in enumerate(ranked, start=1):
        ms = 1000 * row['time'] / row['moves'] if row['moves'] else 0
        print(f"{position:>2}  {name:<16}{row['elo']:>6.0f}{row['score']:>10.1f}"
              f"{row['wins']:>7}{row['draws']:>7}{row['losses']:>7}{ms:>10.2f}{row['replaced']:>10}")
    print()


def find_player_class(game, type_name):
    for cls in AVAILABLE_PLAYER_TYPES[game]:
        if cls.__name__ == type_name:
            return cls
    return None


def main():
    # the boards use symbols like ● that the default Windows console encoding can't print
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description='Run a round-robin tournament between game-playing agents.')
    parser.add_argument('--game', required=True, choices=AVAILABLE_GAME_TYPES.keys(),
                        help='Game to play.')
    parser.add_argument('--player', action='append', nargs=2, metavar=('NAME', 'TYPE'),
                        help='Add a player with a name and a player class. Give it at least twice.')
    parser.add_argument('--num-iterations', type=int, default=1000,
                        help='Games per matchup (doubled when seats are permuted). Defaults to 1000.')
    parser.add_argument('--seat-permutation', action=argparse.BooleanOptionalAction, default=True,
                        help='Replay every game with the seats swapped. On by default.')
    parser.add_argument('--seed', type=int,
                        help='Seed for the random number generator, to make boards and deals repeatable.')
    parser.add_argument('--move-time', type=float,
                        help='Seconds a player may take per move; slower moves are replaced by a random legal move.')
    parser.add_argument('--watch', type=float, nargs='?', const=0.3, metavar='SECONDS',
                        help='Show the board after every move, pausing this long (0.3 s if no value is given).')
    parser.add_argument('--jobs', type=int, default=1,
                        help='Pairings to play at the same time, each in its own process.')
    parser.add_argument('--list-players', action='store_true',
                        help='List the player classes available for the game and exit.')
    args = parser.parse_args()

    if args.list_players:
        for cls in AVAILABLE_PLAYER_TYPES[args.game]:
            print(cls.__name__)
        return

    if args.player is None or len(args.player) < 2:
        parser.error('At least two --player arguments are required.')

    jobs = args.jobs
    if jobs > 1 and (args.watch is not None or any('Human' in t for _, t in args.player)):
        # other processes can't draw the board or read the keyboard
        print("note: --jobs is ignored with --watch or human players")
        jobs = 1

    players = []
    used_names = set()
    for name, type_name in args.player:
        if name in used_names:
            parser.error(f"Duplicate player name '{name}' is not allowed.")
        used_names.add(name)

        player_class = find_player_class(args.game, type_name)
        if player_class is None:
            parser.error(f"Player type '{type_name}' is not available for game '{args.game}'. "
                         f"Use --list-players to see the options.")
        players.append(player_class(name))

    run_tournament(AVAILABLE_GAME_TYPES[args.game], players, args.num_iterations,
                   args.seat_permutation, args.move_time, args.watch, jobs, args.seed)


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        # a human player closed the input or pressed Ctrl+C
        print("\nStopped.")
