import time

from games.connect4.action import Connect4Action
from games.connect4.bitboard import DEFAULT_WEIGHTS, Bitboard
from games.connect4.player import Connect4Player
from games.connect4.state import Connect4State
from games.state import State

WIN_SCORE = 1_000_000


class SearchTimeout(Exception):
    pass


class MinimaxConnect4Player(Connect4Player):
    """
    Negamax with alpha-beta pruning on bitboards. It deepens one ply at a time until the time
    budget runs out and plays the best move of the last depth it finished. A transposition
    table keeps the best move found for each position, which is tried first on the next pass
    and makes the pruning much more effective.
    """

    def __init__(self, name, time_budget=0.5, max_depth=42, weights=DEFAULT_WEIGHTS):
        super().__init__(name)
        self.time_budget = time_budget
        self.max_depth = max_depth
        self.weights = weights
        self.board = None
        self.table = {}
        self.deadline = 0
        self.nodes = 0

    def get_action(self, state: Connect4State):
        if self.board is None or self.board.rows != state.get_num_rows():
            self.board = Bitboard(state.get_num_rows(), state.get_num_cols())
        board = self.board
        position, mask = board.from_state(state)
        moves = board.moves(mask)

        # an immediate win needs no search
        for col in moves:
            if board.wins_with(position, mask, col):
                return Connect4Action(col)

        self.deadline = time.perf_counter() + self.time_budget
        self.table.clear()
        best = moves[0]
        empty = board.rows * board.cols - mask.bit_count()
        for depth in range(1, min(self.max_depth, empty) + 1):
            try:
                score, col = self.root(position, mask, depth)
            except SearchTimeout:
                break
            best = col
            # a forced result was found, searching deeper won't change the move
            if abs(score) >= WIN_SCORE - 42:
                break
        return Connect4Action(best)

    def root(self, position, mask, depth):
        board = self.board
        alpha, beta = -WIN_SCORE - 1, WIN_SCORE + 1
        best_col, best_score = None, -WIN_SCORE - 1
        for col in self.ordered_moves(position, mask):
            p, m = board.play(position, mask, col)
            score = -self.negamax(p, m, depth - 1, -beta, -alpha, 1)
            if score > best_score:
                best_score, best_col = score, col
            alpha = max(alpha, score)
        self.table[(position, mask)] = (depth, best_score, 0, best_col)
        return best_score, best_col

    def negamax(self, position, mask, depth, alpha, beta, ply):
        self.nodes += 1
        if self.nodes & 1023 == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout()

        board = self.board
        # the opponent just moved, so check whether that move won
        if board.is_win(position ^ mask):
            # winning sooner (or losing later) is better, hence the ply
            return -(WIN_SCORE - ply)
        if board.is_full(mask):
            return 0
        if depth == 0:
            return board.evaluate(position, mask, self.weights)

        key = (position, mask)
        entry = self.table.get(key)
        if entry is not None and entry[0] >= depth:
            _, value, flag, _ = entry
            if flag == 0:
                return value
            if flag < 0 and value <= alpha:
                return value
            if flag > 0 and value >= beta:
                return value

        original_alpha = alpha
        best_score, best_col = -WIN_SCORE - 1, None
        for col in self.ordered_moves(position, mask):
            p, m = board.play(position, mask, col)
            score = -self.negamax(p, m, depth - 1, -beta, -alpha, ply + 1)
            if score > best_score:
                best_score, best_col = score, col
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        # flag: -1 upper bound, 0 exact, 1 lower bound
        if best_score <= original_alpha:
            flag = -1
        elif best_score >= beta:
            flag = 1
        else:
            flag = 0
        self.table[key] = (depth, best_score, flag, best_col)
        return best_score

    def ordered_moves(self, position, mask):
        moves = self.board.moves(mask)
        entry = self.table.get((position, mask))
        if entry is not None and entry[3] in moves:
            moves.remove(entry[3])
            moves.insert(0, entry[3])
        return moves

    def event_action(self, pos: int, action, new_state: State):
        pass

    def event_end_game(self, final_state: State):
        pass
