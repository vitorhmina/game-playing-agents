import math
import random
import time

from games.connect4.action import Connect4Action
from games.connect4.bitboard import Bitboard
from games.connect4.player import Connect4Player
from games.connect4.state import Connect4State
from games.state import State


class Node:
    __slots__ = ("position", "mask", "parent", "move", "children", "untried", "visits", "wins", "terminal")

    def __init__(self, board, position, mask, parent=None, move=None):
        self.position = position
        self.mask = mask
        self.parent = parent
        self.move = move
        self.children = []
        self.visits = 0
        # wins are counted for the player who made `move`, i.e. the parent's player to move
        self.wins = 0.0
        if board.is_win(position ^ mask):
            self.terminal = 1.0
        elif board.is_full(mask):
            self.terminal = 0.5
        else:
            self.terminal = None
        self.untried = [] if self.terminal is not None else board.moves(mask)


class MCTSConnect4Player(Connect4Player):
    """
    Monte Carlo Tree Search (UCT). It grows a search tree for as long as the time budget allows:
    pick the most promising path with UCB1, add one new position, finish the game with random
    moves and back the result up the path. The move it plays is the most visited one.
    Playouts take winning moves and block the opponent's immediate wins, which makes them far
    less noisy than fully random games for very little extra work.
    """

    def __init__(self, name, time_budget=0.5, exploration=1.4):
        super().__init__(name)
        self.time_budget = time_budget
        self.exploration = exploration
        self.board = None

    def get_action(self, state: Connect4State):
        if self.board is None or self.board.rows != state.get_num_rows():
            self.board = Bitboard(state.get_num_rows(), state.get_num_cols())
        board = self.board
        position, mask = board.from_state(state)

        for col in board.moves(mask):
            if board.wins_with(position, mask, col):
                return Connect4Action(col)

        root = Node(board, position, mask)
        deadline = time.perf_counter() + self.time_budget
        while time.perf_counter() < deadline:
            for _ in range(50):
                self.iterate(root)

        best = max(root.children, key=lambda n: n.visits)
        return Connect4Action(best.move)

    def iterate(self, root):
        board = self.board
        node = root

        # selection
        while not node.untried and node.children:
            node = self.select_child(node)

        # expansion
        if node.untried:
            col = node.untried.pop()
            p, m = board.play(node.position, node.mask, col)
            child = Node(board, p, m, node, col)
            node.children.append(child)
            node = child

        # simulation: result from the point of view of the player who moved into `node`
        if node.terminal is not None:
            result = node.terminal
        else:
            result = 1.0 - self.playout(node.position, node.mask)

        # backpropagation, flipping the result at every level
        while node is not None:
            node.visits += 1
            node.wins += result
            result = 1.0 - result
            node = node.parent

    def select_child(self, node):
        log_n = math.log(node.visits)
        c = self.exploration
        return max(node.children, key=lambda ch: ch.wins / ch.visits + c * math.sqrt(log_n / ch.visits))

    def playout(self, position, mask):
        """Plays the game out and returns 1 if the player to move wins, 0 if they lose, 0.5 for a draw."""
        board = self.board
        me = True
        while True:
            moves = board.moves(mask)
            if not moves:
                return 0.5
            col = None
            for c in moves:
                if board.wins_with(position, mask, c):
                    return 1.0 if me else 0.0
            # block a column where the opponent would win next turn
            opponent = position ^ mask
            for c in moves:
                if board.wins_with(opponent, mask, c):
                    col = c
                    break
            if col is None:
                col = random.choice(moves)
            position, mask = board.play(position, mask, col)
            me = not me

    def event_action(self, pos: int, action, new_state: State):
        pass

    def event_end_game(self, final_state: State):
        pass
