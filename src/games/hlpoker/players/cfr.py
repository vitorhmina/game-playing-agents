import gzip
import json
import random

from games.hlpoker.action import HLPokerAction
from games.hlpoker.cfr import ACTIONS, STRATEGY_FILE, Abstraction, card_id, history_key
from games.hlpoker.player import HLPokerPlayer
from games.hlpoker.round import Round
from games.hlpoker.state import HLPokerState
from games.state import State

_loaded = None


def load_strategy():
    # loaded once and shared, the file is a few MB once unpacked
    global _loaded
    if _loaded is None:
        if not STRATEGY_FILE.exists():
            raise FileNotFoundError(f"{STRATEGY_FILE} is missing, train it with `python -m games.hlpoker.cfr`")
        with gzip.open(STRATEGY_FILE, "rt", encoding="utf-8") as f:
            data = json.load(f)
        _loaded = (Abstraction.from_json(data["abstraction"]), data["actions"], data["strategy"])
    return _loaded


class CFRHLPokerPlayer(HLPokerPlayer):
    """
    Plays the strategy learned offline by CFR (see games/hlpoker/cfr.py). It finds the bucket
    of its hand for the current round, looks up the probabilities for that bucket and the
    betting so far, and samples an action from them. It does not adapt to the opponent: the
    point of an equilibrium strategy is that it can't be exploited, not that it exploits.
    """

    def __init__(self, name):
        super().__init__(name)

    def get_action_with_cards(self, state: HLPokerState, private_cards, board_cards):
        abstraction, actions, strategy = load_strategy()
        hole = [card_id(c) for c in private_cards]
        board = [card_id(c) for c in board_cards]

        history = history_key(state.get_sequence())
        bucket = abstraction.bucket(hole, board)
        probs = strategy.get(f"{bucket}|{history}")
        if probs is None:
            # a spot that training never reached, which is rare and almost always a deep raise war
            return HLPokerAction.CALL

        legal = [ACTIONS[i] for i in actions[history]]
        return random.choices(legal, weights=probs)[0]

    def event_my_action(self, action, new_state):
        pass

    def event_opponent_action(self, action, new_state):
        pass

    def event_new_game(self):
        pass

    def event_end_game(self, final_state: State):
        pass

    def event_new_round(self, round: Round):
        pass
