# Terminal recording for the README, made with VHS (https://github.com/charmbracelet/vhs).
# From the repo root: docker run --rm -v "$PWD:/vhs" <vhs image with python and requirements.txt> docs/demo.tape
Output docs/demo.gif
Output docs/demo.mp4

Set Shell bash
Set FontSize 15
Set Width 1100
Set Height 680
Set Padding 16
Set TypingSpeed 25ms
Set Theme "Catppuccin Mocha"

Hide
Type "cd src && export PS1='$ ' && clear"
Enter
Show

Type "python main.py --game connect4 --watch 0.1 --num-iterations 1 --no-seat-permutation \"
Enter
Type "    --player Minimax MinimaxConnect4Player --player MCTS MCTSConnect4Player"
Enter
Wait+Screen@3m /Leaderboard/
Sleep 4s

Type "clear"
Enter
Type "python main.py --game hlpoker --num-iterations 300 --seed 1 --jobs 6 --player CFR CFRHLPokerPlayer \"
Enter
Type "    --player Equity EquityHLPokerPlayer --player Strength HandStrengthHLPokerPlayer --player Random RandomHLPokerPlayer"
Enter
# the tournament takes a while, so the waiting is left out of the recording
Hide
Wait+Screen@10m /Leaderboard/
Show
Sleep 6s
