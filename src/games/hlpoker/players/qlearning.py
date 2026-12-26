import gzip
import json
import random
from pathlib import Path

from games.hlpoker.action import HLPokerAction
from games.hlpoker.cfr import Abstraction, card_id
from games.hlpoker.player import HLPokerPlayer
from games.hlpoker.round import Round
from games.hlpoker.state import HLPokerState
from games.state import State

TABLE_FILE = Path(__file__).parent.parent / "data" / "qlearning_table.json.gz"
ACTION_CHARS = {HLPokerAction.FOLD: "f", HLPokerAction.CALL: "c", HLPokerAction.RAISE: "r"}

_loaded = None


def load_table():
    global _loaded
    if _loaded is None:
        if not TABLE_FILE.exists():
            raise FileNotFoundError(f"{TABLE_FILE} is missing, train it with `python -m games.hlpoker.qlearning`")
        with gzip.open(TABLE_FILE, "rt", encoding="utf-8") as f:
            data = json.load(f)
        _loaded = (Abstraction.from_json(data["abstraction"]), data["q"])
    return _loaded


class QLearningHLPokerPlayer(HLPokerPlayer):
    """
    Tabular Q-learning. The state is deliberately coarse, the round, the equity bucket of the
    hand, how many raises were made this round and whether it is facing a bet, so that every
    state is seen thousands of times during training. That is the opposite trade-off to CFR,
    which keeps the whole betting history.

    Q-learning learns a best response to the opponents it trained against, not an equilibrium:
    it can exploit their habits, but nothing stops a different opponent from exploiting it.

    With learning on it plays epsilon-greedy and updates its table at the end of every hand,
    going backwards over its own decisions: the last one is moved towards the chips won, every
    earlier one towards the best value of the decision that followed it.
    """

    def __init__(self, name, learning=False, abstraction=None, q=None, epsilon=0.1, alpha=0.02):
        super().__init__(name)
        if learning:
            self.abstraction, self.q = abstraction, q if q is not None else {}
        else:
            self.abstraction, self.q = load_table()
        self.learning = learning
        self.epsilon = epsilon
        self.alpha = alpha
        self.trajectory = []

    @staticmethod
    def state_key(state: HLPokerState, pos, bucket):
        facing_bet = state.get_spent(1 - pos) > state.get_spent(pos)
        return f"{state.get_current_round().value}|{bucket}|{state.get_raise_count()}|{int(facing_bet)}"

    def get_action_with_cards(self, state: HLPokerState, private_cards, board_cards):
        hole = [card_id(c) for c in private_cards]
        board = [card_id(c) for c in board_cards]
        key = self.state_key(state, self.get_current_pos(), self.abstraction.bucket(hole, board))
        legal = state.get_possible_actions()
        values = self.q.get(key, {})

        if self.learning and random.random() < self.epsilon:
            action = random.choice(legal)
        else:
            best = max(values.get(ACTION_CHARS[a], 0.0) for a in legal)
            action = random.choice([a for a in legal if values.get(ACTION_CHARS[a], 0.0) == best])

        if self.learning:
            self.trajectory.append((key, ACTION_CHARS[action], [ACTION_CHARS[a] for a in legal]))
        return action

    def event_result(self, pos: int, result):
        super().event_result(pos, result)
        if self.learning and pos == self.get_current_pos():
            self.learn(result)

    def learn(self, reward):
        target = reward
        for key, action, legal in reversed(self.trajectory):
            values = self.q.setdefault(key, {})
            old = values.get(action, 0.0)
            values[action] = old + self.alpha * (target - old)
            # no discount: the hand is short and only the final chips matter
            target = max(values.get(a, 0.0) for a in legal)
        self.trajectory = []

    def event_my_action(self, action, new_state):
        pass

    def event_opponent_action(self, action, new_state):
        pass

    def event_new_game(self):
        self.trajectory = []

    def event_end_game(self, final_state: State):
        pass

    def event_new_round(self, round: Round):
        pass
