"""Checkpoint -> ONNX, then a check that ONNX Runtime agrees with PyTorch.

python -m shlaq.export checkpoints/run_a.pt weights/shlaq.onnx
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from shlaq.model import build, n_params


def export(checkpoint: str, out: str) -> None:
    ck = torch.load(checkpoint, map_location="cpu")
    model = build(ck["cfg"]).eval()
    model.load_state_dict(ck["weights"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    boards = rng.integers(0, 13, (64, 64))
    castle, ep = rng.integers(0, 16, 64), rng.integers(0, 9, 64)
    args = tuple(torch.from_numpy(x) for x in (boards, castle, ep))
    batch = torch.export.Dim("batch")
    torch.onnx.export(
        model,
        args,
        out,
        input_names=["boards", "castle", "ep"],
        output_names=["policy", "value"],
        dynamic_shapes={"boards": {0: batch}, "castle": {0: batch}, "ep": {0: batch}},
        dynamo=True,
        external_data=False,
    )
    # Parity at a batch size other than the traced one, so a baked-in batch dimension would show.
    session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    feed = {"boards": boards[:7], "castle": castle[:7], "ep": ep[:7]}
    policy, value = session.run(None, feed)
    with torch.no_grad():
        want_p, want_v = model(*(torch.from_numpy(x) for x in feed.values()))
    diff = max(np.abs(policy - want_p.numpy()).max(), np.abs(value - want_v.numpy()).max())
    assert diff < 1e-3 and (policy.argmax(1) == want_p.argmax(1).numpy()).all(), (
        f"ONNX differs from PyTorch by {diff}"
    )
    print(
        f"{out}: {n_params(model):,} parameters, {Path(out).stat().st_size / 2**20:.1f} MB, max difference {diff:.2e}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    a = ap.parse_args()
    export(a.checkpoint, a.out)
