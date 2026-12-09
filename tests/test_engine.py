import chess
import numpy as np

from shlaq.encode import N_MOVES, move_index
from shlaq.engine import Engine, puzzle_accuracy


def uniform(boards, castle, ep):
    return np.zeros((len(boards), N_MOVES), np.float32), np.zeros(len(boards), np.float32)


def preferring(*ucis_white_view, value=0.0):
    """A fake model that likes the given moves (indices as White sees them), most-liked first."""

    def forward(boards, castle, ep):
        logits = np.zeros((len(boards), N_MOVES), np.float32)
        for rank, uci in enumerate(ucis_white_view):
            logits[:, move_index(uci, False)] = 10 - rank
        return logits, np.full(len(boards), value, np.float32)

    return forward


def test_evaluate_gives_probabilities_over_legal_moves():
    moves, p, value = Engine(uniform).evaluate([chess.Board()])[0]
    assert len(moves) == 20 and abs(p.sum() - 1) < 1e-9 and value == 0.5


def test_best_move_is_always_legal_and_respects_the_model():
    assert Engine(preferring("e2e4")).best_moves([chess.Board()])[0].uci() == "e2e4"
    assert (
        Engine(preferring("e2e5")).best_moves([chess.Board()])[0] in chess.Board().legal_moves
    )  # illegal favourite is masked


def test_black_moves_are_read_from_the_mirrored_board():
    b = chess.Board()
    b.push_san("e4")
    assert Engine(preferring("e2e4")).best_moves([b])[0].uci() == "e7e5"


def test_analyse_returns_lines_with_positions():
    out = Engine(preferring("e2e4", "d2d4")).analyse(chess.Board(), lines=2, plies=4)
    assert [m["san"] for m in out["moves"]] == ["e4", "d4"]
    first = out["moves"][0]
    assert first["line"][:2] == ["e4", "e5"] and len(first["line"]) == len(first["fens"]) == 4
    assert chess.Board(first["fens"][-1]).ply() == 4


def test_analyse_on_a_finished_game():
    mated = chess.Board("7k/5QQ1/8/8/8/8/8/7K b - - 0 1")
    assert Engine(uniform).analyse(mated) == {"value": 0.5, "moves": []}


def test_repetition_filter_only_when_winning():
    b = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    for uci in ["b1b2", "h8g8", "b2b1", "g8h8"]:  # the start position has now occurred twice
        b.push_uci(uci)
    repeat = "b1b2"  # would bring the position after the first move back
    assert Engine(preferring(repeat, value=5.0)).best_moves([b], avoid_repetition=True)[0].uci() != repeat
    assert Engine(preferring(repeat, value=5.0)).best_moves([b])[0].uci() == repeat
    assert Engine(preferring(repeat, value=0.0)).best_moves([b], avoid_repetition=True)[0].uci() == repeat


def test_puzzle_scoring(tmp_path):
    def score(row, *prefs):
        csv = tmp_path / "p.csv"
        csv.write_text("PuzzleId,Rating,FEN,Moves\n" + row + "\n")
        return puzzle_accuracy(Engine(preferring(*prefs)), str(csv))

    # Opponent plays a7a6, then b1b8 is mate. d1d8 is a different mate; b1b7 is neither.
    one = "a,900,6k1/p4ppp/8/8/8/8/5PPP/1R1R2K1 b - - 0 1,a7a6 b1b8"
    assert score(one, "b1b8") == (1.0, {"800-1199": (1.0, 1)})
    assert score(one, "d1d8")[0] == 1.0  # an alternative checkmate counts
    assert score(one, "b1b7")[0] == 0.0  # any other deviation fails
    # Two model moves: both must match the line exactly.
    two = "b,1300,6k1/p4ppp/8/8/8/8/5PPP/1R4K1 b - - 0 1,a7a6 b1b2 a6a5 b2b8"
    assert score(two, "b1b2", "b2b8") == (1.0, {"1200-1599": (1.0, 1)})
    assert score(two, "b1b2", "b2b7")[0] == 0.0
