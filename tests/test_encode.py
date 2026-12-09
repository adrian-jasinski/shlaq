import chess
import numpy as np

from shlaq.encode import encode_boards, encode_fen, legal_moves, move_index, win_prob


def test_start_position():
    board, castle, ep, flip = encode_fen(chess.STARTING_FEN)
    assert not flip and castle == 15 and ep == 0
    assert list(board[:8]) == [4, 2, 3, 5, 6, 3, 2, 4]  # own R N B Q K B N R on rank 1
    assert list(board[8:16]) == [1] * 8 and list(board[48:56]) == [7] * 8
    assert board[60] == 12  # opponent's king on e8


def test_black_to_move_is_mirrored():
    b = chess.Board()
    b.push_san("e4")
    b.push_san("c5")
    b.push_san("Nf3")  # Black to move
    board, castle, ep, flip = encode_fen(b.fen())
    assert flip and castle == 15
    assert board[4] == 6 and board[60] == 12  # Black's own king now sits on "e1"
    assert board[34 ^ 56] == 1  # Black's c5 pawn is an own pawn
    # A mirrored position must encode exactly like its colour-swapped twin.
    twin = encode_fen(b.mirror().fen())
    assert (board == twin[0]).all() and (castle, ep) == twin[1:3]


def test_en_passant_and_castling_bits():
    _, castle, ep, _ = encode_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQK2R b Kq e3")
    assert ep == 5  # e-file
    assert castle == 0b0110  # Black to move: own queenside, opponent's kingside


def test_move_index_matches_legal_moves():
    for fen in [chess.STARTING_FEN, "r3k2r/pPp2ppp/8/8/8/8/PPP2PpP/R3K2R b KQkq - 0 1"]:
        b = chess.Board(fen)
        moves, idx = legal_moves(b)
        assert len(set(idx)) == len(idx)  # one slot per offered move
        assert all(m.promotion in (None, chess.QUEEN) for m in moves)
        assert idx == [move_index(m.uci(), b.turn == chess.BLACK) for m in moves]
    assert move_index("e2e4", False) == 12 * 64 + 28 and move_index("e7e5", True) == 12 * 64 + 28


def test_encode_boards_shapes():
    boards, castle, ep = encode_boards([chess.Board(), chess.Board()])
    assert boards.shape == (2, 64) and boards.dtype == np.int64 and castle.shape == ep.shape == (2,)


def test_win_prob():
    assert win_prob(0) == 0.5 and 0.59 < win_prob(100) < 0.6
