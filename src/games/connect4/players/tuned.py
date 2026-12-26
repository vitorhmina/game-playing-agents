import json

from games.connect4.players.minimax import MinimaxConnect4Player
from games.connect4.tuning import WEIGHTS_FILE


class TunedMinimaxConnect4Player(MinimaxConnect4Player):
    """The same search as MinimaxConnect4Player, with the evaluation weights found by the genetic algorithm."""

    def __init__(self, name, time_budget=0.5):
        if not WEIGHTS_FILE.exists():
            raise FileNotFoundError(f"{WEIGHTS_FILE} is missing, run `python -m games.connect4.tuning`")
        weights = tuple(json.loads(WEIGHTS_FILE.read_text())["weights"])
        super().__init__(name, time_budget=time_budget, weights=weights)
