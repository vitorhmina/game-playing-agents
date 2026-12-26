# Game-playing agents

Agents that play Connect 4, two-player Minesweeper and heads-up Limit Hold'em, and a small
Python engine that runs round-robin tournaments between them.

**[Play Connect 4 against Minimax in your browser](https://vitorhmina.github.io/game-playing-agents/)**

![Minimax playing MCTS at Connect 4, then a poker tournament](docs/demo.gif)

The engine started as the base code for the Artificial Intelligence course at IPVC, where I
wrote the first versions of the agents. I later rewrote them, added CFR and Q-learning poker
players, tried tuning the Connect 4 evaluation with a genetic algorithm, and fixed the engine
so tournaments always finish and can be repeated with a seed.

## Agents

| Game | Agent | How it plays |
| --- | --- | --- |
| Connect 4 | Minimax | Negamax with alpha-beta pruning on bitboards, a transposition table and iterative deepening, 0.5 s per move. |
| | MCTS | Monte Carlo Tree Search (UCT) with playouts that take wins and block losses. |
| | Heuristic | One move ahead: win, block, otherwise the best evaluation. |
| Minesweeper | Probability | Exact probability of a mine in every hidden cell, from all the numbers on the board and the mines left, solved by backtracking. |
| | PlaySafe | Looks at one number at a time. |
| Poker | CFR | A strategy learned offline with Monte Carlo Counterfactual Regret Minimization on an abstracted game (hands grouped into equity buckets). |
| | Equity | Monte Carlo equity against random hands compared with the pot odds, adjusted for how often the opponent raises. |
| | Strength | Rule-based, by hand category. |
| | Q-learning | Tabular Q-learning on a coarse state (round, equity bucket, raises so far, facing a bet), trained against the other agents. |

The other players (random, greedy, always call and so on) are the course's baselines.

In this Minesweeper two players take turns uncovering cells on a 7×7 board with 11 mines,
and whoever hits fewer mines wins. The poker is a simplified heads-up Limit Hold'em with
one-chip bets in every round and at most four raises per round.

CFR was trained for 1,000,000 iterations, about an hour and a half on one core; `--workers`
trains in parallel and is about three times faster with 11 workers. The trainer is checked on
Kuhn poker, a small game whose solution is known, and converges to its exact value of −1/18
per hand for the first player.

The Q-learning player was trained for 200,000 hands against a mix of the other poker agents,
weighted towards the stronger ones. Its table has only 200 states, which is enough to beat
the fixed baselines but not to keep up with the real players.

The genetic algorithm evolves the four Connect 4 evaluation weights: 24 weight sets for 20
generations, each scored on depth-5 games from 30 random openings against the default
weights, with new openings every generation so the population can't memorise them. On 60
openings it never saw, the best set scored 0.475 against the defaults, and in full 0.5 s games
it lost 8–51–41 to the default Minimax. Weights tuned at a shallow fixed depth don't carry
over to the deeper search, where the evaluation matters less, so Minimax keeps the hand-picked
weights.

## Results

All with `--seed 1` and every game played twice with the seats swapped. The Elo ratings are
fitted to all the games of each tournament.

**Connect 4**, 50 games per pairing, 0.5 s per move. Head to head as wins–draws–losses for
the row agent.

| Agent | Elo | vs Minimax | vs MCTS | vs Heuristic | vs Greedy | vs Random |
| --- | --- | --- | --- | --- | --- | --- |
| **Minimax** | 2096 | | 35–1–14 | 50–0–0 | 50–0–0 | 50–0–0 |
| **MCTS** | 1916 | 14–1–35 | | 41–2–7 | 50–0–0 | 50–0–0 |
| Heuristic | 1610 | 0–0–50 | 7–2–41 | | 50–0–0 | 50–0–0 |

**Minesweeper**, 2,000 games per pairing. Win rate of the row agent.

| Agent | Elo | vs Probability | vs PlaySafe | vs Random |
| --- | --- | --- | --- | --- |
| **Probability** | 2055 | | 77% | 100% |
| PlaySafe | 1845 | 23% | | 100% |

**Poker**, 2,000 hands per pairing. Average chips won per hand by the row agent.

| Agent | vs CFR | vs Equity | vs Strength | vs Raise | vs Call | vs Fold | vs Random | Total chips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **CFR** | | +0.06 | +0.21 | +0.18 | +0.25 | +0.58 | +0.79 | +4,166 |
| **Equity** | −0.06 | | +0.24 | +1.81 | +0.61 | +0.75 | +1.06 | +8,831 |
| Strength | −0.21 | −0.24 | | +0.38 | +0.34 | +0.75 | +0.63 | +3,292 |

CFR is the only agent that comes out ahead against every opponent. Equity wins more chips in
total because it adapts to the fixed strategies and exploits them, as it does against always
raising; an equilibrium strategy like CFR's is built not to be exploited, not to exploit.
Elo isn't shown for poker because it counts hands won, and always raising wins the most hands
while losing chips to every real player.

**How exploitable is CFR?** Beating the other agents doesn't show how close the strategy is to
an equilibrium, so `exploitability.py` computes a best response: the strategy that wins the
most against it, knowing it completely. In a perfect equilibrium it would win nothing on
average over both seats.

| Strategy | Chips per hand the best response wins |
| --- | --- |
| **CFR** | 0.08 to 0.13 |
| Always call | 0.69 to 0.70 |
| Random | 2.65 |

This is in the abstracted game, on 1,000,000 random deals. The best response picks its actions
on half of them, where it wins the higher number partly by luck, and is then scored on the
other half, which gives the lower one. An opponent that uses its exact cards instead of
equity buckets could win more. The calculation is checked on Kuhn poker, where it gives 0 for
an exact equilibrium.

In a separate run with the same settings, Q-learning won +1.11 chips per hand against Random,
+0.45 against Fold, +0.14 against Raise and +0.03 against Call, and lost 0.11 to Strength,
0.23 to Equity and 0.17 to CFR.

## Running it

```
pip install -r requirements.txt
cd src
python main.py --game connect4 --watch --num-iterations 1 --player Minimax MinimaxConnect4Player --player MCTS MCTSConnect4Player
```

Or with Docker: `docker compose run --rm agents --game hlpoker --player CFR CFRHLPokerPlayer --player Equity EquityHLPokerPlayer`.

| Flag | Meaning |
| --- | --- |
| `--game` | `connect4`, `minesweeper` or `hlpoker` |
| `--player NAME TYPE` | Adds a player; give it at least twice. `--list-players` shows the types. Use `HumanConnect4Player` to play yourself. |
| `--num-iterations` | Games per pairing, 1000 by default, each played twice with the seats swapped. |
| `--seed` | Makes boards and card deals repeatable. |
| `--move-time` | Seconds allowed per move; slower moves are replaced by a random legal one. |
| `--watch` | Shows the board after every move. |
| `--jobs` | Pairings to play at the same time, each in its own process. Results are the same as with one. |

The browser page in `web/` runs the same Python code with [Pyodide](https://pyodide.org). To
open it locally: `bash web/build.sh`, then `python -m http.server -d _site`.

To train again, from `src/`:

```
python -m games.hlpoker.cfr --iterations 1000000 --workers 11
python -m games.hlpoker.qlearning --hands 200000
python -m games.connect4.tuning --workers 10
```

To measure the CFR strategy again, which takes about 20 minutes:

```
python -m games.hlpoker.exploitability --workers 8
```

## Repo structure

```
src/
  main.py                tournament runner
  constants.py           registered games; players are found automatically
  games/
    game_simulator.py    game loop, seat swapping, move timing
    connect4/            game state, bitboard, weight tuning experiment, players/
    minesweeper/         game state and players/
    hlpoker/             game state, CFR and Q-learning trainers, exploitability, trained data in data/, players/
web/                     browser page to play against Minimax
tests/                   pytest suite
docs/demo.tape           script that records the demo clip
```

A new player is a class in a game's `players/` folder that extends the game's base player
and implements `get_action(state)`; it can then be used by its class name.

## Tests

`pip install -r requirements-dev.txt` and `pytest`. They cover the engine, check the search
players take wins and block losses, solve known Minesweeper patterns, compare poker equities
with known values and check CFR and the best response against Kuhn poker. They run on every push with GitHub Actions.
