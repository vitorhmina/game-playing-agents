#!/usr/bin/env bash
# Puts the page and the Python code it runs together in _site/
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir -p _site/games/connect4/players
cp web/{index.html,style.css,app.js,worker.js,game.py} _site/
cp src/games/{state,player}.py _site/games/
cp src/games/connect4/{action,bitboard,player,result,state}.py _site/games/connect4/
cp src/games/connect4/players/minimax.py _site/games/connect4/players/
