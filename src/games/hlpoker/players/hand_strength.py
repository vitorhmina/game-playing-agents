from games.hlpoker.action import HLPokerAction
from games.hlpoker.player import HLPokerPlayer
from games.hlpoker.round import Round
from games.hlpoker.state import HLPokerState
from games.state import State

# phevaluator ranks go from 1 (royal flush) to 7462 (worst high card)
TWO_PAIR_OR_BETTER = 3325
ONE_PAIR = 6185


class HandStrengthHLPokerPlayer(HLPokerPlayer):
    """
    A rule-based baseline that only looks at its own hand. Before the flop it raises pairs and
    two high cards and calls the rest. After the flop it raises two pair or better, calls with
    a pair and gives up on high card when it has to pay to continue.
    """

    def __init__(self, name):
        super().__init__(name)

    def get_action_with_cards(self, state: HLPokerState, private_cards, board_cards):
        can_raise = state.validate_action(HLPokerAction.RAISE)

        if not board_cards:
            high, low = sorted(card.rank.value for card in private_cards)[::-1]
            if (high == low or low >= 10) and can_raise:
                return HLPokerAction.RAISE
            return HLPokerAction.CALL

        rank = HLPokerState.evaluate_hand(private_cards + board_cards)
        if rank <= TWO_PAIR_OR_BETTER and can_raise:
            return HLPokerAction.RAISE
        if rank <= ONE_PAIR:
            return HLPokerAction.CALL

        me = self.get_current_pos()
        facing_bet = state.get_spent(1 - me) > state.get_spent(me)
        if facing_bet and state.validate_action(HLPokerAction.FOLD):
            return HLPokerAction.FOLD
        return HLPokerAction.CALL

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
