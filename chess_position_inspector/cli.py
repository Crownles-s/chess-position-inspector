"""Command-line interface for inspecting a standard-chess position."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import numpy as np

from . import (
    ENCODING_VERSION,
    MOVE_COUNT,
    TENSOR_CHANNELS,
    TENSOR_SHAPE,
    board_to_tensor,
    choose_legal_move,
    move_to_index,
    parse_fen,
)

SAMPLES = {
    "start": chess.STARTING_FEN,
    "promotion": "7k/P7/8/8/8/8/8/7K w - - 0 1",
    "castling": "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "en-passant": "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
    "checkmate": "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
    "stalemate": "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a standard chess position.")
    positions = parser.add_mutually_exclusive_group()
    positions.add_argument("--fen", help="six-field FEN, enclosed in quotes")
    positions.add_argument("--sample", choices=SAMPLES, help="use a built-in position")
    scores = parser.add_mutually_exclusive_group()
    scores.add_argument("--scores", type=Path, help=f"NumPy .npy vector of {MOVE_COUNT} scores")
    scores.add_argument("--demo", action="store_true", help="score an illegal move highest in the promotion sample")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    parser.add_argument("--save-tensor", type=Path, help="write the board tensor to a .npy file")
    args = parser.parse_args(argv)

    if args.demo and (args.fen is not None or args.sample is not None):
        parser.error("--demo uses the built-in promotion position")

    try:
        sample = "promotion" if args.demo else (args.sample or "start")
        board = parse_fen(args.fen if args.fen is not None else SAMPLES[sample])
        outcome = board.outcome()
        report = {
            "fen": board.fen(en_passant="fen"),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "in_check": board.is_check(),
            "status": outcome.termination.name.lower() if outcome else "ongoing",
            "result": outcome.result() if outcome else None,
            "legal_moves": [
                {"uci": move.uci(), "san": board.san(move), "index": move_to_index(move)}
                for move in sorted(board.legal_moves, key=chess.Move.uci)
            ],
            "encoding": {
                "version": ENCODING_VERSION,
                "tensor_shape": TENSOR_SHAPE,
                "tensor_dtype": "uint8",
                "channels": TENSOR_CHANNELS,
                "move_count": MOVE_COUNT,
            },
        }
        if args.demo:
            illegal = chess.Move.from_uci("a7a8")
            promotion = chess.Move.from_uci("a7a8n")
            values = np.zeros(MOVE_COUNT)
            values[move_to_index(illegal)] = 100
            values[move_to_index(promotion)] = 10
            report["highest_raw_move"] = illegal.uci()
        elif args.scores is not None:
            with args.scores.open("rb") as file:
                if file.read(6) != b"\x93NUMPY":
                    raise ValueError("scores must be stored in a NumPy .npy file")
                file.seek(0)
                values = np.load(file, allow_pickle=False)

        if args.demo or args.scores is not None:
            selected = choose_legal_move(board, values)
            report["selected_move"] = selected.uci() if selected else None

        if args.save_tensor is not None:
            if args.save_tensor.suffix.lower() != ".npy":
                raise ValueError("--save-tensor requires a .npy filename")
            if args.scores is not None and args.save_tensor.resolve() == args.scores.resolve():
                raise ValueError("use a different file for scores and tensor output")
            with args.save_tensor.open("wb") as file:
                np.save(file, board_to_tensor(board), allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        parser.error(str(error))

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(board)
    print(f"FEN: {report['fen']}")
    print(f"Turn: {report['turn']} | Check: {report['in_check']} | Status: {report['status']}")
    if report["result"]:
        print(f"Result: {report['result']}")
    print(f"Legal moves ({len(report['legal_moves'])}):")
    for move in report["legal_moves"]:
        print(f"  {move['uci']:5}  {move['san']:7}  index {move['index']}")
    print(f"Tensor: {TENSOR_SHAPE} uint8 | Encoding version: {ENCODING_VERSION} | Score slots: {MOVE_COUNT}")
    if args.demo:
        print(f"Highest raw score: {report['highest_raw_move']} (illegal)")
    if "selected_move" in report:
        print(f"Selected move: {report['selected_move'] or 'none (game over)'}")
    if args.save_tensor is not None:
        print(f"Saved tensor to {args.save_tensor}")
    return 0
