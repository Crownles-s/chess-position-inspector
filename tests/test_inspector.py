import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import chess
import numpy as np

from chess_position_inspector import (
    MOVE_COUNT,
    board_to_tensor,
    choose_legal_move,
    legal_move_mask,
    move_to_index,
    parse_fen,
)
from chess_position_inspector.cli import SAMPLES


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "chess_position_inspector", *arguments],
        capture_output=True, text=True,
    )


class InspectorTests(unittest.TestCase):
    def test_tensor_orientation_and_metadata(self):
        tensor = board_to_tensor(parse_fen(SAMPLES["start"]))
        self.assertEqual(tensor.shape, (8, 8, 18))
        self.assertEqual(tensor.dtype, np.uint8)
        self.assertEqual(tensor[0, 0, 9], 1)  # Black rook on a8
        self.assertEqual(tensor[7, 7, 3], 1)  # White rook on h1
        np.testing.assert_array_equal(tensor[:, :, :12].sum(axis=(0, 1)),
                                      [8, 2, 2, 2, 1, 1] * 2)
        self.assertTrue(tensor[:, :, 12:17].all())
        board = chess.Board()
        board.push_uci("e2e4")
        tensor = board_to_tensor(board)
        self.assertFalse(tensor[:, :, 12].any())
        self.assertEqual(tensor[:, :, 17].sum(), 1)
        self.assertEqual(tensor[5, 4, 17], 1)  # e3

    def test_special_moves_and_stable_indices(self):
        expected = {
            "promotion": ("a7a8n", "a7a8b", "a7a8r", "a7a8q"),
            "castling": ("e1c1", "e1g1"),
            "en-passant": ("e5d6",),
        }
        self.assertEqual(MOVE_COUNT, 20480)
        self.assertEqual(move_to_index(chess.Move.from_uci("e2e4")), 3980)
        for name, moves in expected.items():
            with self.subTest(name=name):
                board = parse_fen(SAMPLES[name])
                indices = [move_to_index(chess.Move.from_uci(move)) for move in moves]
                self.assertEqual(len(set(indices)), len(moves))
                self.assertTrue(legal_move_mask(board)[indices].all())

    def test_selects_legal_move_and_breaks_ties_by_index(self):
        board = parse_fen(SAMPLES["promotion"])
        illegal = chess.Move.from_uci("a7a8")
        preferred = chess.Move.from_uci("a7a8n")
        scores = np.zeros(MOVE_COUNT)
        scores[move_to_index(illegal)] = 100
        scores[move_to_index(preferred)] = 10
        self.assertEqual(choose_legal_move(board, scores), preferred)
        scores[:] = 0
        self.assertEqual(choose_legal_move(board, scores), min(board.legal_moves, key=move_to_index))

    def test_game_over(self):
        scores = np.zeros(MOVE_COUNT)
        for name in ("checkmate", "stalemate"):
            board = parse_fen(SAMPLES[name])
            self.assertFalse(legal_move_mask(board).any())
            self.assertIsNone(choose_legal_move(board, scores))
        bare_kings = parse_fen("7k/8/8/8/8/8/8/7K w - - 0 1")
        self.assertTrue(legal_move_mask(bare_kings).any())
        self.assertIsNone(choose_legal_move(bare_kings, scores))

    def test_validates_fen_and_score_shape(self):
        with self.assertRaises(ValueError):
            parse_fen("8/8/8/8/8/8/8/8 w - - 0 1")
        board = chess.Board()
        with self.assertRaises(ValueError):
            choose_legal_move(board, np.zeros((1, MOVE_COUNT)))
        with self.assertRaises(ValueError):
            choose_legal_move(board, np.full(MOVE_COUNT, np.nan))

    def test_cli_demo_score_file_and_tensor_output(self):
        with tempfile.TemporaryDirectory() as directory:
            tensor_path = Path(directory) / "tensor.npy"
            scores_path = Path(directory) / "scores.npy"
            demo = run_cli("--demo", "--json", "--save-tensor", str(tensor_path))
            self.assertEqual(demo.returncode, 0, demo.stderr)
            report = json.loads(demo.stdout)
            self.assertEqual(report["highest_raw_move"], "a7a8")
            self.assertEqual(report["selected_move"], "a7a8n")
            np.testing.assert_array_equal(np.load(tensor_path), board_to_tensor(parse_fen(SAMPLES["promotion"])))

            scores = np.zeros(MOVE_COUNT)
            scores[move_to_index(chess.Move.from_uci("e2e4"))] = 1
            np.save(scores_path, scores)
            result = run_cli("--scores", str(scores_path), "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["selected_move"], "e2e4")

    def test_cli_rejects_invalid_fen(self):
        result = run_cli("--fen", "bad")
        self.assertEqual(result.returncode, 2)
        self.assertIn("FEN must contain six fields", result.stderr)
