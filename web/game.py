"""One game of Connect 4 against Minimax, for the browser page. worker.js runs it with Pyodide."""
import json

from games.connect4.action import Connect4Action
from games.connect4.players.minimax import MinimaxConnect4Player
from games.connect4.state import Connect4State


class Game:

    def __init__(self, human, seconds):
        """human is 0 if the visitor plays first, 1 if Minimax does."""
        self.state = Connect4State()
        self.human = human
        self.ai = MinimaxConnect4Player("Minimax", time_budget=seconds)
        self.last = None
        self.searched = 0

    def play(self, col):
        if self.state.is_finished() or self.state.get_acting_player() != self.human:
            return self.snapshot()
        if self.state.play(Connect4Action(col)):
            self.last = col
        return self.snapshot()

    def reply(self):
        if not self.state.is_finished() and self.state.get_acting_player() != self.human:
            before = self.ai.nodes
            action = self.ai.get_action(self.state)
            self.searched = self.ai.nodes - before
            self.state.play(action)
            self.last = action.get_col()
        return self.snapshot()

    def snapshot(self):
        grid = self.state.get_grid()
        finished = self.state.is_finished()
        last = None
        if self.last is not None:
            last = [next(r for r, row in enumerate(grid) if row[self.last] >= 0), self.last]
        return json.dumps({
            "grid": grid,
            "last": last,
            "line": winning_line(grid),
            "finished": finished,
            # 1 if the visitor won, -1 if they lost, 0 for a draw
            "result": self.state.get_result(self.human) if finished else None,
            "yourTurn": not finished and self.state.get_acting_player() == self.human,
            "searched": self.searched,
        })


def winning_line(grid):
    rows, cols = len(grid), len(grid[0])
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if grid[r][c] >= 0 and all(
                    y < rows and 0 <= x < cols and grid[y][x] == grid[r][c] for y, x in cells
                ):
                    return cells
    return []
