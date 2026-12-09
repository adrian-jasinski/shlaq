"""Board <-> tokens and move <-> index. The only place that knows the encoding.

Everything is seen from the side to move: when Black moves the ranks are flipped (square ^ 56)
and "own" pieces are Black's. Squares are rank * 8 + file with a1 = 0, as in python-chess.
"""

import math

import chess
import numpy as np

N_MOVES = 4096  # from * 64 + to
PIECES = "PNBRQK"
# The Lichess dump writes castling as king-takes-rook; a few lines use the two-square form.
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
OWN_KING = 6


def fen_key(fen: str) -> str:
    """Placement, side, castling, en passant: identifies a position without move counters."""
    return " ".join(fen.split()[:4])


def encode_fen(fen: str) -> tuple[np.ndarray, int, int, bool]:
    """Returns (64 piece codes, castling bits, en-passant file, flipped).

    Piece codes: 0 empty, 1-6 own PNBRQK, 7-12 opponent's. Castling bits: own K, own Q, opp K, opp Q.
    En passant: 0 for none, else file a-h as 1-8.
    """
    placement, side, castling, ep = fen.split()[:4]
    flip = side == "b"
    board = np.zeros(64, np.uint8)
    rank, file = 7, 0
    for ch in placement:
        if ch == "/":
            rank, file = rank - 1, 0
        elif ch.isdigit():
            file += int(ch)
        else:
            sq = rank * 8 + file
            mine = ch.isupper() != flip
            board[sq ^ 56 if flip else sq] = PIECES.index(ch.upper()) + (1 if mine else 7)
            file += 1
    own_k, own_q, opp_k, opp_q = "kqKQ" if flip else "KQkq"
    castle = (
        (own_k in castling) | (own_q in castling) << 1 | (opp_k in castling) << 2 | (opp_q in castling) << 3
    )
    return board, castle, 0 if ep == "-" else ord(ep[0]) - 96, flip


def move_index(uci: str, flip: bool) -> int:
    """Index of a UCI move. The promotion letter is dropped: all promotions share the queen's slot."""
    f = (ord(uci[1]) - 49) * 8 + ord(uci[0]) - 97
    t = (ord(uci[3]) - 49) * 8 + ord(uci[2]) - 97
    return ((f ^ 56) * 64 + (t ^ 56)) if flip else f * 64 + t


def legal_moves(board: chess.Board) -> tuple[list[chess.Move], list[int]]:
    """Legal moves the model can choose, with their indices.

    shortcut: under-promotions are not offered (4 of 23,251 benchmark moves), add extra logits if that matters.
    """
    flip = board.turn == chess.BLACK
    moves = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
    x = 56 if flip else 0
    return moves, [(m.from_square ^ x) * 64 + (m.to_square ^ x) for m in moves]


def encode_boards(boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model inputs for a batch of positions: boards [B, 64], castling [B], en passant [B], all int64."""
    enc = [encode_fen(b.fen()) for b in boards]
    return (
        np.stack([e[0] for e in enc]).astype(np.int64),
        np.array([e[1] for e in enc], np.int64),
        np.array([e[2] for e in enc], np.int64),
    )


def win_prob(cp: float) -> float:
    """Lichess's centipawns -> win probability."""
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))
