# Chess Position Inspector

Inspect a standard chess position from the terminal, export an ML-ready board tensor, or use the Python API to select a move from model scores. The built-in samples and scoring demo run without a model or an engine.

## Quickstart

Extract the ZIP and open its project folder in VS Code or a terminal. Use Python 3.10 or newer.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m chess_position_inspector --demo
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m chess_position_inspector --demo
```

With the virtual environment activated, run the shorter command:

```text
chess-position --sample castling
chess-position --sample en-passant --json
chess-position --sample checkmate
chess-position --fen "7k/P7/8/8/8/8/8/7K w - - 0 1" --save-tensor position.npy
chess-position --sample promotion --scores scores.npy
```

The demo gives the highest score to the illegal move `a7a8`, which omits the required promotion piece. The inspector selects `a7a8n`, the highest-scoring legal move. The report includes each legal move in UCI notation, SAN notation, and its model index. Add `--json` for a machine-readable report. Run `--help` for all options.

## Python API

```python
import chess
import numpy as np

from chess_position_inspector import (
    MOVE_COUNT,
    board_to_tensor,
    choose_legal_move,
    legal_move_mask,
    move_to_index,
)

board = chess.Board()
tensor = board_to_tensor(board)
mask = legal_move_mask(board)

scores = np.zeros(MOVE_COUNT, dtype=np.float32)
scores[move_to_index(chess.Move.from_uci("e2e4"))] = 1
move = choose_legal_move(board, scores)
assert tensor.shape == (8, 8, 18)
assert mask.sum() == 20
assert move == chess.Move.from_uci("e2e4")

np.save("scores.npy", scores)
```

## Encoding version 1

| Signal | Representation |
|---|---|
| Shape and orientation | `(8, 8, 18)` in row, column, channel order. Row 0 is rank 8 and column 0 is file a, for both sides. |
| Channels 0–11 | White then black piece planes in pawn, knight, bishop, rook, queen, king order. |
| Channel 12 | All ones for White to move, all zeros for Black. |
| Channels 13–16 | Broadcast castling rights in white kingside, white queenside, black kingside, black queenside order. |
| Channel 17 | A one at the FEN en passant target when present, even when there is no legal en passant capture. |
| Move index | `(from_square * 64 + to_square) * 5 + promotion_slot`. Squares use python-chess numbering from a1 = 0 through h8 = 63. Promotion slots are none, knight, bishop, rook, queen. |

All tensor values are binary and stored as `uint8`. The score vector has 20,480 slots, including reserved combinations that the legal mask keeps off. For move selection, pass a one-dimensional array of real scores with finite values at legal move indices. Ties select the lowest index. The same encoding can generate dataset labels and interpret model outputs.

The move mask describes the board's legal moves. The selector returns 'None' after game over, including automatic draws where the rules still permit individual moves. Opening a position from FEN supplies its move counters and current state. Repetition detection requires passing a 'chess.Board' with its move history through the Python API. Claimable draws are left to the caller.

## Run the checks

With the project installed, run `python -m unittest discover -s tests -v` using the same Python environment.
