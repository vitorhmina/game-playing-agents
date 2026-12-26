import json
import random

from game import Game


def test_a_whole_game_on_the_browser_page():
    random.seed(2)
    game = Game(human=0, seconds=0.02)
    state = json.loads(game.snapshot())
    assert state["yourTurn"] and state["last"] is None
    while not state["finished"]:
        assert state["yourTurn"]
        col = random.choice([c for c in range(7) if state["grid"][0][c] < 0])
        state = json.loads(game.play(col))
        assert state["last"][1] == col
        if not state["finished"]:
            state = json.loads(game.reply())
    # random play loses to Minimax, and the page can show the winning line
    assert state["result"] == -1
    assert len(state["line"]) == 4
    assert all(state["grid"][r][c] == 1 for r, c in state["line"])


def test_minimax_can_start_and_bad_moves_are_ignored():
    game = Game(human=1, seconds=0.02)
    before = json.loads(game.play(3))
    assert not before["yourTurn"] and before["last"] is None
    state = json.loads(game.reply())
    assert state["yourTurn"] and state["last"][0] == 5
    # a column that isn't on the board
    assert json.loads(game.play(9))["grid"] == state["grid"]
