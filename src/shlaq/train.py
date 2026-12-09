"""Training loop.

    python -m shlaq.train --data data --name run_a --epochs 12 --hours 96

Writes checkpoints/<name>.pt (resumable with --resume) and checkpoints/<name>.jsonl, one JSON line per
evaluation with pawn's keys so the curves can be overlaid.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel

from shlaq.data import PAD, REC
from shlaq.encode import N_MOVES
from shlaq.engine import Engine, puzzle_accuracy
from shlaq.model import build, n_params, torch_forward


def to_device(recs: np.ndarray, device) -> tuple:
    def t(a, dtype):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, dtype, non_blocking=True)

    return (
        t(recs["board"], torch.long),
        t(recs["castle"], torch.long),
        t(recs["ep"], torch.long),
        t(recs["pol_idx"].astype(np.int64), torch.long),
        t(recs["pol_p"], torch.float32),
        t(recs["value"], torch.float32),
    )


def losses(model, batch, amp: bool):
    """Returns (policy cross-entropy, value BCE, top-1 match with the best move, no legal-move mask)."""
    boards, castle, ep, idx, p, value = batch
    with torch.autocast(boards.device.type, torch.bfloat16, enabled=amp):
        x = model.body(boards, castle, ep)
    logits, v = model.heads(x.float())
    logp = F.log_softmax(logits, -1).gather(1, idx.clamp(max=N_MOVES - 1))
    pol = -(logp * p * (idx != PAD)).sum(1).mean()
    val = F.binary_cross_entropy_with_logits(v, value)
    return pol, val, (logits.argmax(-1) == idx[:, 0]).float().mean()


@torch.no_grad()
def evaluate(model, val: np.ndarray, device, amp: bool) -> tuple[float, float, float]:
    tot = np.zeros(3)
    for i in range(0, len(val), 4096):
        chunk = val[i : i + 4096]
        tot += np.array([x.item() for x in losses(model, to_device(chunk, device), amp)]) * len(chunk)
    return tuple(tot / len(val))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--name", default="shlaq")
    ap.add_argument(
        "--positions", type=int, default=0, help="use only the first N training positions (0 = all)"
    )
    ap.add_argument("--epochs", type=float, default=1.0, help="passes over the positions used")
    ap.add_argument("--hours", type=float, default=0, help="stop and checkpoint after this long (0 = no cap)")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument(
        "--decay-frac", type=float, default=0.25, help="linear decay over this final share of steps"
    )
    ap.add_argument(
        "--ema", type=float, default=0.999, help="weight-averaging decay; 0 evaluates and ships raw weights"
    )
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--val-max", type=int, default=120_000)
    ap.add_argument("--dim", type=int, default=160)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--heads", type=int, default=5)
    ap.add_argument("--mlp-mult", type=float, default=4 / 3)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    train = np.memmap(Path(a.data) / "train.bin", REC, "r")
    if a.positions:
        train = train[: a.positions]
    val = np.fromfile(Path(a.data) / "val.bin", REC)[: a.val_max]
    steps = int(len(train) * a.epochs / a.batch)

    cfg = {
        "dim": a.dim,
        "layers": a.layers,
        "loops": a.loops,
        "heads": a.heads,
        "mlp_mult": a.mlp_mult,
        "gab": not a.no_gab,
    }
    model = build(cfg).to(device)
    print(
        f"{n_params(model):,} parameters, {len(train):,} positions, {steps:,} steps on {device}", flush=True
    )

    # Muon takes the 2-D block matrices, AdamW everything else (pawn's split).
    matrices = [
        p
        for n, p in model.named_parameters()
        if n.startswith("blocks.") and n.split(".")[2] in ("qkv", "proj", "up", "down")
    ]
    ids = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in ids]
    if a.optimizer == "muon":
        opts = [
            torch.optim.Muon(matrices, lr=a.muon_lr, weight_decay=0.0),
            torch.optim.AdamW(rest, lr=a.adam_lr),
        ]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=a.adam_lr)]

    def lr_scale(step: int) -> float:
        decay_start = steps * (1 - a.decay_frac)
        return min(1.0, (step + 1) / a.warmup) * min(1.0, (steps - step) / max(1.0, steps - decay_start))

    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_scale) for o in opts]
    # Average of the weights; the decay ramps up so short runs are not dominated by early weights.
    ema = (
        AveragedModel(model, avg_fn=lambda avg, new, n: avg + (new - avg) * max(1 - a.ema, 1 / (n + 1)))
        if a.ema
        else None
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, log_path = out / f"{a.name}.pt", out / f"{a.name}.jsonl"
    step = 0
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        for o, s, so, ss in zip(opts, scheds, ck["opts"], ck["scheds"]):
            o.load_state_dict(so)
            s.load_state_dict(ss)
        if ema:
            ema.load_state_dict(ck["ema"])
        step = ck["step"]
        rng = np.random.default_rng(a.seed + step)
        print(f"resumed at step {step:,}", flush=True)

    def save() -> None:
        ck = {"model": model.state_dict(), "cfg": cfg, "step": step, "args": vars(a)}
        ck["opts"], ck["scheds"] = [o.state_dict() for o in opts], [s.state_dict() for s in scheds]
        if ema:
            ck["ema"] = ema.state_dict()
            ck["weights"] = ema.module.state_dict()
        else:
            ck["weights"] = model.state_dict()
        torch.save(ck, ckpt_path.with_suffix(".tmp"))
        ckpt_path.with_suffix(".tmp").replace(ckpt_path)  # never leave a half-written checkpoint

    recent: list[torch.Tensor] = []  # last 200 steps, kept on the GPU so logging never stalls training
    start = last_save = last_print = time.time()
    seen_at_print = step
    final = step >= steps
    while not final:
        idx = np.sort(rng.integers(0, len(train), a.batch))
        pol, val_loss, acc = losses(model, to_device(train[idx], device), amp)
        (pol + a.value_weight * val_loss).backward()
        for o, s in zip(opts, scheds):
            o.step()
            s.step()
            o.zero_grad(set_to_none=True)
        if ema:
            ema.update_parameters(model)
        step += 1
        recent = [*recent[-199:], torch.stack([pol, val_loss, acc]).detach()]

        now = time.time()
        final = step >= steps or bool(a.hours and now - start > a.hours * 3600)
        if now - last_print > 30:
            rate = (step - seen_at_print) * a.batch / (now - last_print)
            mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
            print(
                f"step {step:,}/{steps:,}  {rate:,.0f} pos/s  peak {mem:.1f} GB  eta {(steps - step) * a.batch / rate / 3600:.1f} h",
                flush=True,
            )
            last_print, seen_at_print = now, step
        if step % a.eval_every == 0 or final:
            shipped = ema.module if ema else model
            shipped.eval()
            vp, vv, va = evaluate(shipped, val, device, amp)
            row = {"step": step, "seen": step * a.batch, "val_pol": vp, "val_value": vv, "val_acc": va}
            row["train"] = torch.stack(recent).float().mean(0).tolist()
            if Path(a.puzzles).exists() and (step % a.puzzles_every == 0 or final):
                acc_p, bands = puzzle_accuracy(
                    Engine(torch_forward(shipped, device, amp)), a.puzzles, None if final else 1000
                )
                row["puzzles"], row["puzzle_bands"] = acc_p, bands
            shipped.train()
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "puzzle_bands"}), flush=True)
        if final or now - last_save > 1800:
            save()
            last_save = now


if __name__ == "__main__":
    main()
