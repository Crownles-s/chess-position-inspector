"""Board encoding and move masking for standard chess."""

from __future__ import annotations

import chess
import numpy as np
from numpy.typing import ArrayLike, NDArray

ENCODING_VERSION = 1
TENSOR_CHANNELS = (
    "white_pawn", "white_knight", "white_bishop", "white_rook", "white_queen", "white_king",
    "black_pawn", "black_knight", "black_bishop", "black_rook", "black_queen", "black_king",
    "white_to_move",
    "white_kingside", "white_queenside", "black_kingside", "black_queenside",
    "en_passant_target",
)
TENSOR_SHAPE = (8, 8, len(TENSOR_CHANNELS))
PROMOTIONS = (None, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
MOVE_COUNT = 64 * 64 * len(PROMOTIONS)


def parse_fen(fen: str) -> chess.Board:
    """Read a six-field standard-chess FEN and check basic position validity."""
    if len(fen.split()) != 6:
        raise ValueError("FEN must contain six fields")
    board = chess.Board(fen)
    status = board.status()
    if status != chess.STATUS_VALID:
        raise ValueError(f"invalid board position ({status.name})")
    return board


def board_to_tensor(board: chess.Board) -> NDArray[np.uint8]:
    """Return an 8×8×18 tensor with a8 at [0, 0] and h1 at [7, 7]."""
    tensor = np.zeros(TENSOR_SHAPE, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        column = chess.square_file(square)
        channel = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        tensor[row, column, channel] = 1

    tensor[:, :, 12] = board.turn == chess.WHITE
    tensor[:, :, 13:17] = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    if board.ep_square is not None:
        row = 7 - chess.square_rank(board.ep_square)
        column = chess.square_file(board.ep_square)
        tensor[row, column, 17] = 1
    return tensor


def move_to_index(move: chess.Move) -> int:
    """Map a standard-chess move to a stable model output index."""
    if (
        not 0 <= move.from_square < 64
        or not 0 <= move.to_square < 64
        or move.from_square == move.to_square
        or move.drop is not None
        or move.promotion not in PROMOTIONS
    ):
        raise ValueError("expected a standard-chess move with different source and target squares")
    promotion_slot = PROMOTIONS.index(move.promotion)
    return (move.from_square * 64 + move.to_square) * len(PROMOTIONS) + promotion_slot


def legal_move_mask(board: chess.Board) -> NDArray[np.bool_]:
    """Mark the indices in the board's legal-move generator."""
    mask = np.zeros(MOVE_COUNT, dtype=np.bool_)
    for move in board.legal_moves:
        mask[move_to_index(move)] = True
    return mask


def choose_legal_move(board: chess.Board, scores: ArrayLike) -> chess.Move | None:
    """Return the best-scoring legal move, or None if the game has ended.

    Ties go to the smallest move index. Scores at selectable indices must
    be finite real numbers. Claimable draws are left to the caller.
    """
    values = np.asarray(scores)
    if values.shape != (MOVE_COUNT,):
        raise ValueError(f"expected a one-dimensional score array of length {MOVE_COUNT}")
    if values.dtype.kind not in "iuf":
        raise ValueError("expected real numeric scores")
    if board.is_game_over():
        return None

    indexed_moves = sorted((move_to_index(move), move) for move in board.legal_moves)
    indices, moves = zip(*indexed_moves)
    legal_scores = values[list(indices)]
    if not np.isfinite(legal_scores).all():
        raise ValueError("scores for legal moves must be finite")
    return moves[int(np.argmax(legal_scores))]
