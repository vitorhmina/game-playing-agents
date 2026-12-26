from games.connect4.action import Connect4Action
from games.connect4.bitboard import Bitboard
from games.connect4.player import Connect4Player
from games.connect4.state import Connect4State
from games.state import State


class HeuristicConnect4Player(Connect4Player):
    """
    Looks one move ahead only: win if it can, block the opponent's winning column, avoid
    moves that let the opponent win on top of them, and otherwise take the move with the
    best board evaluation. A cheap baseline to measure the search players against.
    """

    def __init__(self, name):
        super().__init__(name)
        self.board = None

    def get_action(self, state: Connect4State):
        if self.board is None or self.board.rows != state.get_num_rows():
            self.board = Bitboard(state.get_num_rows(), state.get_num_cols())
        board = self.board
        position, mask = board.from_state(state)
        moves = board.moves(mask)
        opponent = position ^ mask

        for col in moves:
            if board.wins_with(position, mask, col):
                return Connect4Action(col)
        for col in moves:
            if board.wins_with(opponent, mask, col):
                return Connect4Action(col)

        best_col, best_score = moves[0], None
        for col in moves:
            p, m = board.play(position, mask, col)
            # p is now the opponent's side; if they can win straight away this move is a blunder
            if any(board.wins_with(p, m, c) for c in board.moves(m)):
                score = -10_000
            else:
                score = -board.evaluate(p, m)
            if best_score is None or score > best_score:
                best_col, best_score = col, score
        return Connect4Action(best_col)

    def event_action(self, pos: int, action, new_state: State):
        pass

    def event_end_game(self, final_state: State):
        pass
