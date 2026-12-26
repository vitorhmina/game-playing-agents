const board = document.querySelector("#board");
const statusText = document.querySelector("#status");
const searched = document.querySelector("#searched");
const newButton = document.querySelector("#new");
const first = document.querySelector("#first");
const seconds = document.querySelector("#seconds");

const worker = new Worker("worker.js", { type: "module" });
// goes up with every new game, so a reply to the previous game is ignored
let id = 0;
let human = 0;

const columns = Array.from({ length: 7 }, (_, col) => {
  const column = document.createElement("button");
  column.className = "column";
  column.disabled = true;
  for (let row = 0; row < 6; row++) {
    const cell = document.createElement("span");
    cell.className = "cell";
    cell.style.setProperty("--row", row + 1);
    column.append(cell);
  }
  column.addEventListener("click", () => {
    columns.forEach((c) => (c.disabled = true));
    statusText.textContent = "Minimax is thinking…";
    worker.postMessage({ type: "play", id, col });
  });
  board.append(column);
  return column;
});

function newGame() {
  id++;
  human = Number(first.value);
  columns.forEach((c) => (c.disabled = true));
  worker.postMessage({ type: "new", id, human, seconds: Number(seconds.value) });
}

function draw({ grid, last, line, finished, result, yourTurn, searched: count }) {
  columns.forEach((column, col) => {
    const names = [];
    [...column.children].forEach((cell, row) => {
      const player = grid[row][col];
      const isLast = last?.[0] === row && last[1] === col;
      const inLine = line.some(([r, c]) => r === row && c === col);
      cell.className = "cell";
      if (player >= 0) {
        cell.classList.add(player === human ? "you" : "ai");
        names.unshift(player === human ? "you" : "Minimax");
      }
      cell.classList.toggle("last", isLast);
      cell.classList.toggle("win", inLine);
    });
    column.disabled = !yourTurn || grid[0][col] >= 0;
    const stones = names.length ? names.join(", ") : "empty";
    column.setAttribute("aria-label", `Column ${col + 1}, from the bottom: ${stones}`);
  });

  if (finished) {
    statusText.textContent = result > 0 ? "You won!" : result < 0 ? "Minimax won." : "It's a draw.";
  } else {
    statusText.textContent = yourTurn ? "Your turn, you play red." : "Minimax is thinking…";
  }
  searched.textContent = count
    ? `Minimax looked at ${count.toLocaleString("en")} positions for its last move.`
    : "\u00a0";
}

worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    newButton.disabled = false;
    newGame();
  } else if (data.type === "error") {
    statusText.textContent = "Python couldn't be loaded. Check your connection and reload the page.";
  } else if (data.id === id) {
    draw(data.state);
  }
};
worker.onerror = () => {
  statusText.textContent = "Something went wrong. Reload the page to try again.";
};

document.querySelector("#options").addEventListener("submit", (event) => {
  event.preventDefault();
  newGame();
});
