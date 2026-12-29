import random

from phevaluator.evaluator import evaluate_cards

from games.hlpoker.action import HLPokerAction
from games.hlpoker.card import Card, Rank, Suit
from games.hlpoker.player import HLPokerPlayer
from games.hlpoker.round import Round
from games.hlpoker.state import HLPokerState
from games.state import State

DECK = [Card(rank, suit) for suit in Suit for rank in Rank]


def estimate_equity(private_cards, board_cards, samples=400):
    """
    Monte Carlo estimate of the chance to win at showdown against one random hand: deal the
    opponent two unseen cards, complete the board, compare, repeat. Ties count as half.
    """
    seen = {str(c) for c in private_cards + board_cards}
    unseen = [str(c) for c in DECK if str(c) not in seen]
    mine = [str(c) for c in private_cards]
    board = [str(c) for c in board_cards]
    missing = 5 - len(board)

    score = 0.0
    for _ in range(samples):
        drawn = random.sample(unseen, 2 + missing)
        full_board = board + drawn[2:]
        # phevaluator ranks hands from 1 (best) to 7462 (worst)
        me = evaluate_cards(*(mine + full_board))
        them = evaluate_cards(*(drawn[:2] + full_board))
        if me < them:
            score += 1
        elif me == them:
            score += 0.5
    return score / samples


class EquityHLPokerPlayer(HLPokerPlayer):
    """
    Decides from its estimated equity and the pot odds. It raises with a strong hand, calls
    when the equity is worth the price of the call, and folds otherwise.

    It also keeps track of how often the opponent raises. Against someone who raises with
    almost anything, a raise says little about their hand, so it calls them down lighter.
    Against a tight opponent a raise means strength, so it needs more equity to continue.
    """

    RAISE_EQUITY = 0.55

    def __init__(self, name, samples=400):
        super().__init__(name)
        self.samples = samples
        # opponent actions over all games, starting from a neutral guess
        self.opponent_raises = 1
        self.opponent_actions = 3
        self.opponent_raised_this_round = False

    def opponent_aggression(self):
        return self.opponent_raises / self.opponent_actions

    def get_action_with_cards(self, state: HLPokerState, private_cards, board_cards):
        equity = estimate_equity(private_cards, board_cards, self.samples)

        me = self.get_current_pos()
        to_call = state.get_spent(1 - me) - state.get_spent(me)
        pot = state.get_pot()

        if self.opponent_raised_this_round:
            # scale from about -0.1 (tight opponent) to +0.1 (raises all the time)
            equity += 0.25 * (self.opponent_aggression() - 0.4)

        if equity >= self.RAISE_EQUITY and state.validate_action(HLPokerAction.RAISE):
            return HLPokerAction.RAISE
        if to_call <= 0:
            return HLPokerAction.CALL  # checking is free
        # pot odds: calling is worth it when equity beats the share of the final pot we put in
        if equity >= to_call / (pot + to_call):
            return HLPokerAction.CALL
        if state.validate_action(HLPokerAction.FOLD):
            return HLPokerAction.FOLD
        return HLPokerAction.CALL

    def event_my_action(self, action, new_state):
        pass

    def event_opponent_action(self, action, new_state):
        self.opponent_actions += 1
        if action == HLPokerAction.RAISE:
            self.opponent_raises += 1
            self.opponent_raised_this_round = True

    def event_new_round(self, round: Round):
        self.opponent_raised_this_round = False

    def event_new_game(self):
        self.opponent_raised_this_round = False

    def event_end_game(self, final_state: State):
        pass
