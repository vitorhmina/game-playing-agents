import random

import pytest

from games.hlpoker.action import HLPokerAction
from games.hlpoker.card import Card, Rank, Suit
from games.hlpoker.players.equity import EquityHLPokerPlayer, estimate_equity
from games.hlpoker.players.hand_strength import HandStrengthHLPokerPlayer
from games.hlpoker.state import HLPokerState


def cards(*names):
    ranks = {str(r): r for r in Rank}
    suits = {str(s): s for s in Suit}
    return [Card(ranks[n[0]], suits[n[1]]) for n in names]


def test_equity_of_known_hands():
    random.seed(4)
    # pocket aces win about 85% against a random hand, seven-two offsuit about 35%
    assert estimate_equity(cards("Ah", "As"), [], samples=4000) == pytest.approx(0.85, abs=0.03)
    assert estimate_equity(cards("7h", "2c"), [], samples=4000) == pytest.approx(0.35, abs=0.03)


def test_equity_is_one_with_the_nuts_on_the_river():
    hand = cards("Ah", "Kh")
    board = cards("Qh", "Jh", "Th", "2c", "3d")
    assert estimate_equity(hand, board, samples=200) == 1


def test_equity_player_raises_aces_and_folds_junk_to_a_raise():
    state = HLPokerState(2)
    player = EquityHLPokerPlayer("e")
    player.set_current_pos(0)
    random.seed(5)
    assert player.get_action_with_cards(state, cards("Ah", "As"), []) == HLPokerAction.RAISE

    # river, opponent raised, we hold nothing on a board that gives us no pair
    state = HLPokerState(2)
    state.play(HLPokerAction.CALL)
    state.play(HLPokerAction.CALL)   # flop
    state.play(HLPokerAction.CALL)
    state.play(HLPokerAction.CALL)   # turn
    state.play(HLPokerAction.CALL)
    state.play(HLPokerAction.CALL)   # river
    state.play(HLPokerAction.CALL)
    state.play(HLPokerAction.RAISE)  # player 1 raises, back to player 0
    player.opponent_raised_this_round = True
    board = cards("Ks", "Qd", "9c", "5h", "3s")
    assert player.get_action_with_cards(state, cards("7h", "2c"), board) == HLPokerAction.FOLD


def test_hand_strength_player_uses_the_rank_the_right_way_round():
    state = HLPokerState(2)
    player = HandStrengthHLPokerPlayer("h")
    player.set_current_pos(0)
    # a full house must raise, a hand with only a high card must not
    full_house = player.get_action_with_cards(state, cards("Ah", "Ad"), cards("Ac", "Kd", "Ks"))
    high_card = player.get_action_with_cards(state, cards("7h", "2c"), cards("Ks", "Qd", "9c"))
    assert full_house == HLPokerAction.RAISE
    assert high_card != HLPokerAction.RAISE
