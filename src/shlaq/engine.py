"""Move selection on top of a forward function. Shared by training evaluation, benchmarks and the server."""

import csv
import os
from collections.abc import Callable, Sequence

import chess
import numpy as np

from shlaq.encode import encode_boards, legal_moves

# (boards [B, 64], castle [B], ep [B]) -> (move logits [B, 4096], value logits [B])
Forward = Callable[[np.ndarray, np.ndarray, np.ndarray], Sequence]


class Engine:
    def __init__(self, forward: Forward, batch: int = 1024):
        self.forward, self.batch = forward, batch

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "Engine":
        """Loads a model. device: "cpu" or "cuda" (default: $SHLAQ_DEVICE).

        .onnx runs in ONNX Runtime: on CPU, or on CUDA if the onnxruntime-gpu package is installed.
        .pt (a training checkpoint) runs in PyTorch, on the GPU when there is one.
        """
        device = device or os.environ.get("SHLAQ_DEVICE")
        if path.endswith(".pt"):
            import torch

            from shlaq.model import build, torch_forward

            ck = torch.load(path, map_location="cpu")
            dev = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
            model = build(ck["cfg"]).to(dev).eval()
            model.load_state_dict(ck["weights"])
            return cls(torch_forward(model, dev, amp=False))
        import onnxruntime as ort

        providers = (["CUDAExecutionProvider"] if device == "cuda" else []) + ["CPUExecutionProvider"]
        session = ort.InferenceSession(path, providers=providers)
        return cls(lambda b, c, e: session.run(None, {"boards": b, "castle": c, "ep": e}))

    def evaluate(self, boards: list[chess.Board]) -> list[tuple[list[chess.Move], np.ndarray, float]]:
        """Per position: legal moves, their probabilities, and the side to move's win probability."""
        out = []
        for i in range(0, len(boards), self.batch):
            chunk = boards[i : i + self.batch]
            logits, value = self.forward(*encode_boards(chunk))
            for b, lg, v in zip(chunk, logits, value):
                moves, idx = legal_moves(b)
                s = lg[idx].astype(np.float64)
                p = np.exp(s - s.max()) if moves else s
                out.append((moves, p / p.sum() if moves else p, float(1 / (1 + np.exp(-v)))))
        return out

    def best_moves(self, boards, temperature=0.0, rng=None, avoid_repetition=False) -> list[chess.Move]:
        """One move per position (each must have a legal move). temperature 0 is argmax.

        avoid_repetition: when the model thinks it is winning, skip moves that repeat a position.
        The model sees no history; the board's move stack does.
        """
        picks = []
        rng = rng or np.random.default_rng()
        for b, (moves, p, v) in zip(boards, self.evaluate(boards)):
            if avoid_repetition and v > 0.6:
                keep = [i for i, m in enumerate(moves) if not _repeats(b, m)]
                if keep:
                    moves, p = [moves[i] for i in keep], p[keep] / p[keep].sum()
            if temperature > 0:
                w = p ** (1 / temperature)
                picks.append(moves[rng.choice(len(moves), p=w / w.sum())])
            else:
                picks.append(moves[int(p.argmax())])
        return picks

    def analyse(self, board: chess.Board, lines: int = 3, plies: int = 10) -> dict:
        """Top moves with probability, each followed by the model playing both sides greedily."""
        moves, p, value = self.evaluate([board])[0]
        if not moves:
            return {"value": value, "moves": []}
        if value > 0.6:  # same repetition filter as best_moves, so the top move is the one played
            keep = [i for i, m in enumerate(moves) if not _repeats(board, m)]
            if keep:
                moves, p = [moves[i] for i in keep], p[keep]
        top = np.argsort(-p)[:lines]
        sans: list[list[str]] = [[] for _ in top]
        fens: list[list[str]] = [[] for _ in top]
        boards = [board.copy() for _ in top]
        nxt = [moves[i] for i in top]
        live = list(range(len(top)))
        for ply in range(plies):
            for j, m in zip(live, nxt):
                sans[j].append(boards[j].san(m))
                boards[j].push(m)
                fens[j].append(boards[j].fen())
            live = [j for j in live if not boards[j].is_game_over(claim_draw=True)]
            if not live or ply == plies - 1:
                break
            nxt = self.best_moves([boards[j] for j in live])
        out = [
            {"uci": moves[i].uci(), "san": sans[j][0], "prob": float(p[i]), "line": sans[j], "fens": fens[j]}
            for j, i in enumerate(top)
        ]
        return {"value": value, "moves": out}


def _repeats(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    rep = board.is_repetition(2)
    board.pop()
    return rep


def puzzle_accuracy(
    engine: Engine, path: str, limit: int | None = None
) -> tuple[float, dict[str, tuple[float, int]]]:
    """DeepMind's protocol, as pawn scores it. Returns (accuracy, {"lo-hi": (accuracy, count)}).

    The first move of the line is the opponent's. The model must then play every second move exactly;
    at the first mismatch the puzzle counts as solved only if the model's move is checkmate.
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))[:limit]
    boards, lines, ply = [], [], [1] * len(rows)
    for r in rows:
        b, mv = chess.Board(r["FEN"]), r["Moves"].split()
        b.push_uci(mv[0])
        boards.append(b)
        lines.append(mv)
    solved = [False] * len(rows)
    active = list(range(len(rows)))
    while active:
        picks = engine.best_moves([boards[i] for i in active])
        still = []
        for i, m in zip(active, picks):
            b, line = boards[i], lines[i]
            b.push(m)
            if m.uci() != line[ply[i]]:
                solved[i] = b.is_checkmate()
            elif ply[i] + 2 >= len(line):
                solved[i] = True
            else:
                b.push_uci(line[ply[i] + 1])
                ply[i] += 2
                still.append(i)
        active = still
    bands: dict[str, list[int]] = {}
    for r, ok in zip(rows, solved):
        lo = int(r["Rating"]) // 400 * 400
        s = bands.setdefault(f"{lo}-{lo + 399}", [0, 0])
        s[0] += ok
        s[1] += 1
    return sum(solved) / len(rows), {
        k: (s[0] / s[1], s[1]) for k, s in sorted(bands.items(), key=lambda kv: int(kv[0].split("-")[0]))
    }
