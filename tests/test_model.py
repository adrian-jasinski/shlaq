import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from shlaq.encode import N_MOVES, encode_boards
from shlaq.model import MAX_PARAMS, Config, Model, build, n_params

TINY = {"dim": 32, "layers": 2, "heads": 2}


def test_default_model_is_under_the_cap():
    assert n_params(Model()) < MAX_PARAMS == 2_500_000


def test_pawn_shape_has_pawns_parameter_count():
    assert n_params(Model(Config(dim=96, layers=8, heads=4, mlp_mult=2.0))) == 942_057  # pawn reports 942K


def test_build_refuses_a_model_over_the_cap():
    with pytest.raises(AssertionError):
        build({"dim": 256, "layers": 10, "heads": 8})


def test_forward_shapes_with_and_without_bias_and_loops():
    args = [torch.from_numpy(x) for x in encode_boards([chess.Board(), chess.Board()])]
    for extra in ({}, {"gab": False}, {"loops": 2}):
        policy, value = build(TINY | extra)(*args)
        assert policy.shape == (2, N_MOVES) and value.shape == (2,)
    assert (
        n_params(build(TINY | {"loops": 2})) - n_params(build(TINY)) == 4 * 32
    )  # only the norms are per loop


def test_export_matches_pytorch(tmp_path):
    from shlaq.engine import Engine
    from shlaq.export import export

    model = build(TINY)
    for p in model.parameters():  # zero-initialised projections would make every output trivially equal
        torch.nn.init.normal_(p, std=0.2)
    torch.save({"cfg": TINY, "weights": model.state_dict()}, tmp_path / "m.pt")
    export(str(tmp_path / "m.pt"), str(tmp_path / "m.onnx"))  # asserts parity itself
    engine = Engine.load(str(tmp_path / "m.onnx"))
    moves, p, value = engine.evaluate([chess.Board()])[0]
    assert len(moves) == 20 and np.isfinite(p).all() and 0 < value < 1
