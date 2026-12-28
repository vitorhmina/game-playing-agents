import random

import pytest

from games.connect4.action import Connect4Action
from games.connect4.bitboard import Bitboard
from games.connect4.players.heuristic import HeuristicConnect4Player
from games.connect4.players.mcts import MCTSConnect4Player
from games.connect4.players.minimax import MinimaxConnect4Player
from games.connect4.state import Connect4State


def play(cols):
    state = Connect4State()
    for col in cols:
        state.play(Connect4Action(col))
    return state


def test_bitboard_agrees_with_the_engine_on_wins():
    board = Bitboard()
    random.seed(3)
    for _ in range(300):
        state = Connect4State()
        position, mask = board.from_state(state)
        while not state.is_finished():
            col = random.choice(state.get_possible_actions()).get_col()
            state.play(Connect4Action(col))
            position, mask = board.play(position, mask, col)
            assert (position, mask) == board.from_state(state)
            # the player who just moved has the stones that are not `position`
            assert board.is_win(position ^ mask) == (state.is_finished() and state.get_result(0) != 0)


SEARCH_PLAYERS = [
    lambda: HeuristicConnect4Player("h"),
    lambda: MinimaxConnect4Player("m", time_budget=0.2),
    lambda: MCTSConnect4Player("t", time_budget=0.2),
]


@pytest.mark.parametrize("make", SEARCH_PLAYERS)
def test_takes_a_winning_move(make):
    # player 0 has three in column 3, player 1 has stones in columns 0 and 1
    state = play([3, 0, 3, 1, 3, 0])
    player = make()
    player.set_current_pos(0)
    assert player.get_action(state).get_col() == 3


@pytest.mark.parametrize("make", SEARCH_PLAYERS)
def test_blocks_the_opponents_win(make):
    # player 0 threatens 0-1-2 along the bottom, player 1 must take column 3
    state = play([0, 6, 1, 6, 2])
    player = make()
    player.set_current_pos(1)
    assert player.get_action(state).get_col() == 3


def test_minimax_sees_a_forced_win_two_moves_ahead():
    # player 0 to move with stones on 2 and 3 at the bottom and both ends open:
    # playing 1 or 4 makes two threats at once, which can't both be blocked
    state = play([2, 2, 3, 3])
    player = MinimaxConnect4Player("m", time_budget=1.0)
    player.set_current_pos(0)
    assert player.get_action(state).get_col() in (1, 4)
