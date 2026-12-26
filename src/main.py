import argparse
import itertools
import random
import sys

from tqdm import tqdm

from constants import AVAILABLE_GAME_TYPES, AVAILABLE_PLAYER_TYPES


def play_match(simulator_type, player1, player2, num_iterations, seat_permutation, move_time, watch=None):
    simulator = simulator_type([player1, player2])
    simulator.set_move_time_limit(move_time)
    simulator.set_watch(watch)

    desc = f"{player1.get_name()} vs {player2.get_name()}"
    # the progress bar would draw over the board when watching
    for _ in tqdm(range(num_iterations), desc=desc, leave=False, disable=watch is not None):
        simulator.run_simulation()
        if seat_permutation:
            # play the same matchup again with the seats swapped, so nobody keeps the first move
            simulator.change_player_positions()
            simulator.run_simulation()
            simulator.change_player_positions()

    return simulator


def run_tournament(simulator_type, players, num_iterations, seat_permutation, move_time, watch=None):
    names = [p.get_name() for p in players]
    standings = {name: {'score': 0, 'wins': 0, 'draws': 0, 'losses': 0, 'games': 0,
                        'time': 0.0, 'moves': 0, 'replaced': 0} for name in names}
    # cross[a][b] is the average score of a per game against b
    cross = {name: {} for name in names}

    # every player meets every other player once; a draw is a valid outcome, so nothing is replayed
    for player1, player2 in itertools.combinations(players, 2):
        simulator = play_match(simulator_type, player1, player2, num_iterations, seat_permutation, move_time, watch)
        results = simulator.get_results()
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

            stats = simulator.get_move_stats()[name]
            row['time'] += stats['time']
            row['moves'] += stats['moves']
            row['replaced'] += stats['replaced']

        print(f"{a} vs {b}: {cross[a][b]:+.3f} / {cross[b][a]:+.3f} per game over {len(results)} games")

    print_cross_table(names, cross)
    print_leaderboard(standings)
    return standings


def print_cross_table(names, cross):
    width = max(12, max(len(n) for n in names) + 2)
    print("\nAverage score per game (row player against column player)")
    print(" " * width + "".join(f"{n:>{width}}" for n in names))
    for name in names:
        cells = "".join(f"{cross[name][o]:>+{width}.3f}" if o in cross[name] else f"{'-':>{width}}" for o in names)
        print(f"{name:<{width}}" + cells)


def print_leaderboard(standings):
    print("\nLeaderboard")
    print(f"{'#':>2}  {'Player':<16}{'Score':>10}{'W':>7}{'D':>7}{'L':>7}{'ms/move':>10}{'replaced':>10}")
    ranked = sorted(standings.items(), key=lambda item: item[1]['score'], reverse=True)
    for position, (name, row) in enumerate(ranked, start=1):
        ms = 1000 * row['time'] / row['moves'] if row['moves'] else 0
        print(f"{position:>2}  {name:<16}{row['score']:>10.1f}{row['wins']:>7}{row['draws']:>7}{row['losses']:>7}"
              f"{ms:>10.2f}{row['replaced']:>10}")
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
    parser.add_argument('--list-players', action='store_true',
                        help='List the player classes available for the game and exit.')
    args = parser.parse_args()

    if args.list_players:
        for cls in AVAILABLE_PLAYER_TYPES[args.game]:
            print(cls.__name__)
        return

    if args.player is None or len(args.player) < 2:
        parser.error('At least two --player arguments are required.')

    if args.seed is not None:
        random.seed(args.seed)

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
                   args.seat_permutation, args.move_time, args.watch)


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        # a human player closed the input or pressed Ctrl+C
        print("\nStopped.")
