// Runs the project's Python code with Pyodide, away from the page so it stays responsive
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const files = [
  "games/state.py",
  "games/player.py",
  "games/connect4/action.py",
  "games/connect4/bitboard.py",
  "games/connect4/player.py",
  "games/connect4/result.py",
  "games/connect4/state.py",
  "games/connect4/players/minimax.py",
  "game.py",
];

async function start() {
  const [python, sources] = await Promise.all([
    loadPyodide(),
    Promise.all(
      files.map(async (file) => {
        const response = await fetch(file);
        if (!response.ok) throw new Error(`${file}: ${response.status}`);
        return response.text();
      }),
    ),
  ]);
  python.FS.mkdirTree("/app/games/connect4/players");
  files.forEach((file, i) => python.FS.writeFile(`/app/${file}`, sources[i]));
  // termcolor only colours the board in the terminal, so a stand-in is enough here
  python.runPython(`
import sys, types
sys.path.insert(0, "/app")
sys.modules["termcolor"] = types.SimpleNamespace(colored=lambda text, *args: text)
from game import Game
`);
  return python.globals.get("Game");
}

const ready = start();
let game;

ready.then(
  () => postMessage({ type: "ready" }),
  (error) => postMessage({ type: "error", message: String(error) }),
);

onmessage = async ({ data }) => {
  const Game = await ready;
  if (data.type === "new") {
    game?.destroy();
    game = Game(data.human, data.seconds);
  }
  const send = (json) => {
    const state = JSON.parse(json);
    postMessage({ type: "state", id: data.id, state });
    return state;
  };
  const state = send(data.type === "play" ? game.play(data.col) : game.snapshot());
  if (!state.finished && !state.yourTurn) send(game.reply());
};
