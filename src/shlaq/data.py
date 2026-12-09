"""Lichess evaluation dump -> fixed-width training records.

    zstd -dc lichess_db_eval.jsonl.zst | python -m shlaq.data --out data --puzzles data/puzzles.csv

Writes train.bin, val.bin (1 position in 1000 by hash) and val_first.bin (the first positions of the
dump, pawn's hold-out). Each file is a raw array of REC; training reads random rows through a memmap.
"""

import argparse
import csv
import json
import math
import sys
import zlib
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

from shlaq.encode import CASTLE_KING_TAKES_ROOK, OWN_KING, encode_fen, fen_key, move_index, win_prob

K = 5  # moves kept per position
TAU = 0.02  # temperature on the win-probability scale (pawn's setting)
PAD = 65535
REC = np.dtype(
    [
        ("board", "u1", 64),
        ("castle", "u1"),
        ("ep", "u1"),
        ("pol_idx", "<u2", K),
        ("pol_p", "<f2", K),
        ("value", "<f2"),
    ]
)
assert REC.itemsize == 88

_exclude: frozenset[str] = frozenset()
_labels = "wide"


def puzzle_keys(path: str) -> frozenset[str]:
    """Every position along every benchmark puzzle's solution line."""
    keys = set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return frozenset(keys)


def _score(pv: dict, flip: bool) -> tuple[float, float]:
    """(win probability for the side to move, mate-length bonus in logit units)."""
    if "mate" not in pv:
        wp = win_prob(pv["cp"])
        return (1.0 - wp if flip else wp), 0.0
    n = -pv["mate"] if flip else pv["mate"]
    if n > 0:
        return 1.0, -(n - 1.0)  # each extra move to mate costs a factor of e
    return 0.0, 0.2 * min(-n, 10)  # when being mated, mildly prefer the longer defence


def _moves(ev: dict, board: np.ndarray, flip: bool) -> dict[int, tuple[float, float]]:
    """First move of each line -> its score, best line first. Promotion variants share an index."""
    out: dict[int, tuple[float, float]] = {}
    for pv in ev["pvs"]:
        line = pv.get("line", "").split()
        if not line or ("cp" not in pv and "mate" not in pv):
            continue
        mv = line[0]
        if mv in CASTLE_KING_TAKES_ROOK and board[move_index(mv, flip) // 64] == OWN_KING:
            mv = CASTLE_KING_TAKES_ROOK[mv]
        out.setdefault(move_index(mv, flip), _score(pv, flip))
    return out


def parse(line: str, labels: str, exclude: frozenset[str]) -> tuple | None:
    """One dump line -> (board, castle, ep, indices, probabilities, value, fen key), or None to skip.

    labels="pawn": moves of the deepest evaluation only, all mates alike (pawn's rule).
    labels="wide": the deepest evaluation's moves first, then alternatives from the evaluation with the
    most lines, scored relative to the deepest best move; shorter mates weigh more.
    """
    try:
        d = json.loads(line)
    except ValueError:
        return None
    key = fen_key(d["fen"])
    if not d.get("evals") or key in exclude:
        return None
    board, castle, ep, flip = encode_fen(d["fen"])
    deep = max(d["evals"], key=lambda e: (e["depth"], len(e["pvs"])))
    cand = _moves(deep, board, flip)
    if not cand:
        return None
    best_idx, (best, _) = next(iter(cand.items()))
    if labels == "wide":
        wide = max(d["evals"], key=lambda e: (min(len(e["pvs"]), K), e["depth"]))
        if wide is not deep:
            alt = _moves(wide, board, flip)
            if alt:
                # Anchor the shallower evaluation on the deeper one's best move, and never let an
                # alternative outrank it.
                anchor = alt[best_idx][0] if best_idx in alt else max(s for s, _ in alt.values())
                for idx, (s, bonus) in alt.items():
                    cand.setdefault(idx, (min(best, best + s - anchor), bonus))
    else:
        cand = {i: (s, 0.0) for i, (s, _) in cand.items()}
    items = list(cand.items())[:K]
    logits = [s / TAU + bonus for _, (s, bonus) in items]
    top = max(logits)
    w = [math.exp(x - top) for x in logits]
    total = sum(w)
    return board, castle, ep, [i for i, _ in items], [x / total for x in w], best, key


def _parse_chunk(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Parses a chunk into records plus a mask of which go to the hashed hold-out."""
    rows = [r for r in (parse(ln, _labels, _exclude) for ln in lines) if r]
    recs = np.zeros(len(rows), REC)
    recs["pol_idx"] = PAD
    held = np.zeros(len(rows), bool)
    for j, (board, castle, ep, idx, p, value, key) in enumerate(rows):
        recs[j]["board"], recs[j]["castle"], recs[j]["ep"], recs[j]["value"] = board, castle, ep, value
        recs[j]["pol_idx"][: len(idx)] = idx
        recs[j]["pol_p"][: len(p)] = p
        held[j] = zlib.crc32(key.encode()) % 1000 == 0
    return recs, held


def _init(labels: str, exclude: frozenset[str]) -> None:
    global _labels, _exclude
    _labels, _exclude = labels, exclude


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--puzzles", required=True, help="benchmark puzzles.csv; its positions are excluded")
    ap.add_argument("--labels", choices=["wide", "pawn"], default="wide")
    ap.add_argument("--val-first", type=int, default=120_000, help="first positions held out, as pawn does")
    ap.add_argument("--max", type=int, default=0, help="stop after this many positions (0 = all)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exclude = puzzle_keys(a.puzzles)
    print(f"excluding {len(exclude):,} puzzle positions", flush=True)
    chunks = iter(lambda: list(islice(sys.stdin, 20_000)), [])
    n = n_first = n_val = 0
    with (
        Pool(a.workers, _init, (a.labels, exclude)) as pool,
        open(out / "train.bin", "wb") as f_train,
        open(out / "val.bin", "wb") as f_val,
        open(out / "val_first.bin", "wb") as f_first,
    ):
        for recs, held in pool.imap(_parse_chunk, chunks):
            if n_first < a.val_first:
                take = min(len(recs), a.val_first - n_first)
                recs[:take].tofile(f_first)
                n_first += take
                recs, held = recs[take:], held[take:]
            recs[held].tofile(f_val)
            recs[~held].tofile(f_train)
            n_val += int(held.sum())
            n += len(recs) - int(held.sum())
            print(f"\rtrain {n:,}  val {n_val:,}  val_first {n_first:,}", end="", flush=True)
            if a.max and n >= a.max:
                break
    print()


if __name__ == "__main__":
    main()
