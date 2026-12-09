import json

import chess
import pytest

from shlaq.data import REC, parse, puzzle_keys
from shlaq.encode import move_index

NONE = frozenset()


def line(fen, *evals):
    return json.dumps({"fen": fen, "evals": [{"depth": d, "pvs": pvs} for d, pvs in evals]})


def test_record_is_88_bytes():
    assert REC.itemsize == 88


def test_castling_is_converted_only_for_the_king():
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -"
    idx = parse(line(fen, (20, [{"cp": 30, "line": "e1h1 e8h8"}])), "wide", NONE)[3]
    assert idx == [move_index("e1g1", False)]
    rook = "4k3/8/8/8/8/8/6K1/4R3 w - -"  # e1h1 here is a rook move, not castling
    assert parse(line(rook, (20, [{"cp": 30, "line": "e1h1"}])), "wide", NONE)[3] == [
        move_index("e1h1", False)
    ]
    black = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq -"
    assert parse(line(black, (20, [{"cp": -30, "line": "e8a8"}])), "wide", NONE)[3] == [
        move_index("e8c8", True)
    ]


def test_pawn_rule_uses_only_the_deepest_evaluation():
    fen = chess.STARTING_FEN
    deep = (40, [{"cp": 30, "line": "e2e4"}])
    wide = (25, [{"cp": 35, "line": "d2d4"}, {"cp": 30, "line": "e2e4"}, {"cp": 10, "line": "g1f3"}])
    _board, _castle, _ep, idx, p, _value, _key = parse(line(fen, deep, wide), "pawn", NONE)
    assert idx == [move_index("e2e4", False)] and p == [1.0]


def test_wide_rule_adds_alternatives_without_outranking_the_deep_best():
    fen = chess.STARTING_FEN
    deep = (40, [{"cp": 30, "line": "e2e4"}])
    wide = (25, [{"cp": 35, "line": "d2d4"}, {"cp": 30, "line": "e2e4"}, {"cp": 10, "line": "g1f3"}])
    _, _, _, idx, p, value, _ = parse(line(fen, deep, wide), "wide", NONE)
    assert idx[0] == move_index("e2e4", False) and len(idx) == 3  # deep best move stays in slot 0
    assert p[0] == max(p) and p[0] == pytest.approx(p[1])  # d2d4 is capped at the deep best, not above it
    assert p[2] < p[0] and sum(p) == pytest.approx(1.0)
    assert 0.52 < value < 0.53  # value comes from the deepest evaluation (30 cp)


def test_side_to_move_perspective_for_black():
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
    pvs = [{"cp": 20, "line": "e7e5"}, {"cp": 60, "line": "a7a6"}]  # cp is from White's side
    _, _, _, idx, p, value, _ = parse(line(fen, (30, pvs)), "wide", NONE)
    assert idx[0] == move_index("e7e5", True) and p[0] > p[1] and value < 0.5


def test_shorter_mate_weighs_more():
    fen = "6k1/5ppp/8/8/8/8/8/R3R1K1 w - -"
    pvs = [{"mate": 1, "line": "e1e8"}, {"mate": 3, "line": "a1a7"}]
    _, _, _, _, wide_p, value, _ = parse(line(fen, (30, pvs)), "wide", NONE)
    _, _, _, _, pawn_p, _, _ = parse(line(fen, (30, pvs)), "pawn", NONE)
    assert value == 1.0 and wide_p[0] > 0.85 and pawn_p == [0.5, 0.5]


def test_promotions_share_one_slot():
    fen = "8/P7/8/8/8/8/8/k6K w - -"
    pvs = [{"cp": 900, "line": "a7a8q"}, {"cp": 500, "line": "a7a8r"}]
    idx = parse(line(fen, (30, pvs)), "wide", NONE)[3]
    assert idx == [move_index("a7a8", False)]


def test_puzzle_positions_are_excluded(tmp_path):
    csv = tmp_path / "p.csv"
    csv.write_text("PuzzleId,Rating,FEN,Moves\nx,1000,6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1,h7h6 a1a8\n")
    keys = puzzle_keys(str(csv))
    assert len(keys) == 3  # start, after the opponent's move, after the solution
    after = "6k1/5pp1/7p/8/8/8/5PPP/R5K1 w - -"
    assert after in keys
    assert parse(line(after, (30, [{"mate": 1, "line": "a1a8"}])), "wide", keys) is None


def test_bad_lines_are_skipped():
    assert parse("not json", "wide", NONE) is None
    assert parse(json.dumps({"fen": chess.STARTING_FEN, "evals": []}), "wide", NONE) is None
