"""
Bitboard version of a Connect 4 position, used by the search players.

Each column takes rows + 1 bits (the extra bit stays empty so shifts don't wrap into the
next column). Bit (col * (rows + 1) + height) is set when that cell holds a stone, height 0
being the bottom. `position` has the stones of the player to move, `mask` has all stones.
Cloning the engine state for every node of a search is far too slow, this is just two ints.
"""
from games.connect4.state import Connect4State

# value of an open window by how many of its 4 cells are taken (4 is a win, handled by the search)
WINDOW_WEIGHTS = (0, 1, 4, 16, 0)


class Bitboard:

    def __init__(self, rows=6, cols=7):
        self.rows = rows
        self.cols = cols
        self.h1 = rows + 1
        self.bottom = [1 << (c * self.h1) for c in range(cols)]
        self.top = [1 << (c * self.h1 + rows - 1) for c in range(cols)]
        self.column = [((1 << rows) - 1) << (c * self.h1) for c in range(cols)]
        # columns from the centre out, which is usually the best order to try moves in
        self.order = sorted(range(cols), key=lambda c: abs(c - (cols - 1) / 2))
        self.windows = self.__all_windows()

    def from_state(self, state: Connect4State):
        grid = state.get_grid()
        me = state.get_acting_player()
        position = mask = 0
        for r in range(self.rows):
            for c in range(self.cols):
                if grid[r][c] != Connect4State.EMPTY_CELL:
                    bit = 1 << (c * self.h1 + self.rows - 1 - r)
                    mask |= bit
                    if grid[r][c] == me:
                        position |= bit
        return position, mask

    def can_play(self, mask, col):
        return mask & self.top[col] == 0

    def play(self, position, mask, col):
        # returns the position from the opponent's point of view, since they move next
        new_mask = mask | (mask + self.bottom[col])
        return position ^ mask, new_mask

    def moves(self, mask):
        return [c for c in self.order if self.can_play(mask, c)]

    def is_win(self, stones):
        h1 = self.h1
        for shift in (1, h1, h1 - 1, h1 + 1):  # vertical, horizontal, both diagonals
            pairs = stones & (stones >> shift)
            if pairs & (pairs >> (2 * shift)):
                return True
        return False

    def wins_with(self, position, mask, col):
        # does playing col win right away for the player to move
        stone = (mask + self.bottom[col]) & self.column[col]
        return self.is_win(position | stone)

    def is_full(self, mask):
        return all(mask & t for t in self.top)

    def evaluate(self, position, mask):
        """Score for the player to move: open windows of 4 with 2 or 3 of their stones, minus the opponent's."""
        opponent = position ^ mask
        score = 0
        for w in self.windows:
            mine = w & position
            theirs = w & opponent
            # a window with stones of both players can never become a line, so it scores nothing
            if mine and not theirs:
                score += WINDOW_WEIGHTS[mine.bit_count()]
            elif theirs and not mine:
                score -= WINDOW_WEIGHTS[theirs.bit_count()]
        # stones in the centre column take part in more lines
        centre = self.column[self.cols // 2]
        score += 2 * ((position & centre).bit_count() - (opponent & centre).bit_count())
        return score

    def __all_windows(self):
        windows = []
        for c in range(self.cols):
            for h in range(self.rows):
                for dc, dh in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    cells = [(c + i * dc, h + i * dh) for i in range(4)]
                    if all(0 <= x < self.cols and 0 <= y < self.rows for x, y in cells):
                        bits = 0
                        for x, y in cells:
                            bits |= 1 << (x * self.h1 + y)
                        windows.append(bits)
        return windows
