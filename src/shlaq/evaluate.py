"""Benchmarks on an exported ONNX model. Protocol: BENCHMARK.md (pawn's, so numbers are comparable).

python -m shlaq.evaluate puzzles weights/shlaq.onnx
python -m shlaq.evaluate holdout weights/shlaq.onnx --data data/val.bin
python -m shlaq.evaluate matches weights/shlaq.onnx --levels 1600 1900 2200 2500 --games 200 --avoid-repetition
python -m shlaq.evaluate speed   weights/shlaq.onnx
"""

import argparse
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np

from shlaq.data import REC
from shlaq.engine import Engine, puzzle_accuracy


def perf(level: int, score: float) -> float:
    """Performance rating at one level."""
    return level + 400 * math.log10(max(score, 1e-3) / max(1 - score, 1e-3))


def mle_elo(results: list[tuple[int, float, int]]) -> tuple[int, int, int]:
    """(Elo, low, high) from [(opponent rating, score, games)].

    Elo maximises the binomial likelihood, each rating taken at face value (pawn's method).
    low and high are where the log-likelihood falls 1.92 below its peak, a 95% interval.
    """

    def loglik(r: int) -> float:
        tot = 0.0
        for opp, s, n in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            tot += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
        return tot

    ll = {r: loglik(r) for r in range(600, 3400)}
    best = max(ll, key=ll.__getitem__)
    inside = [r for r, v in ll.items() if v >= ll[best] - 1.92]
    return best, min(inside), max(inside)


def play_level(
    engine: Engine, level: int, games: int, a, seed: int
) -> tuple[Counter, Counter, list[tuple[chess.Board, bool]]]:
    """Plays one Stockfish level in lockstep.

    Returns (W/D/L counts for the model, draw reasons, drawn games as (final board, model was White)).
    """
    rng = np.random.default_rng(seed)
    boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    sfs = [chess.engine.SimpleEngine.popen_uci(a.stockfish) for _ in range(games)]
    try:
        for sf in sfs:
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
        with ThreadPoolExecutor(a.threads) as pool:
            while True:
                live = [
                    i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and b.ply() < 400
                ]
                if not live:
                    break
                ours = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
                theirs = [i for i in live if i not in set(ours)]
                # The model samples its first plies for opening variety, then plays its top move.
                for early in (True, False):
                    group = [i for i in ours if (boards[i].ply() < a.open_plies) == early]
                    if group:
                        picks = engine.best_moves(
                            [boards[i] for i in group], a.temp if early else 0.0, rng, a.avoid_repetition
                        )
                        for i, m in zip(group, picks):
                            boards[i].push(m)
                replies = pool.map(
                    lambda i: sfs[i].play(boards[i], chess.engine.Limit(time=a.movetime)).move, theirs
                )
                for i, m in zip(theirs, list(replies)):
                    boards[i].push(m)
    finally:
        for sf in sfs:
            sf.quit()
    wdl, reasons, drawn = Counter(), Counter(), []
    for b, white in zip(boards, model_white):
        outcome = b.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            wdl["D"] += 1
            reasons[outcome.termination.name.lower() if outcome else "move_cap"] += 1
            drawn.append((b, white))
        else:
            wdl["W" if outcome.winner == white else "L"] += 1
    return wdl, reasons, drawn


def audit_draws(drawn: list, stockfish: str) -> Counter:
    """Was the model winning, level or losing when the game was drawn? Full-strength Stockfish, depth 16."""
    out = Counter()
    with chess.engine.SimpleEngine.popen_uci(stockfish) as sf:
        for board, model_white in drawn:
            cp = (
                sf.analyse(board, chess.engine.Limit(depth=16))["score"]
                .pov(model_white)
                .score(mate_score=10000)
            )
            out["winning" if cp > 150 else "losing" if cp < -150 else "equal"] += 1
    return out


def matches(a) -> None:
    engine = Engine.load(a.model)
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as sf:
        print(
            f"opponent: {sf.id['name']}, {a.movetime * 1000:.0f} ms per move, repetition filter {'on' if a.avoid_repetition else 'off'}\n"
        )
    print(
        "| Level | W | D | L | Score | Performance | Draw reasons |"
        + (" Draws: winning / equal / losing |" if a.audit else "")
    )
    print("|---|---|---|---|---|---|---|" + ("---|" if a.audit else ""))
    results = []
    for k, level in enumerate(a.levels):
        wdl, reasons, drawn = play_level(engine, level, a.games, a, seed=k)
        score = (wdl["W"] + 0.5 * wdl["D"]) / a.games
        results.append((level, score, a.games))
        row = f"| {level} | {wdl['W']} | {wdl['D']} | {wdl['L']} | {score:.3f} | {perf(level, score):.0f} | {dict(reasons)} |"
        if a.audit:
            c = audit_draws(drawn, a.stockfish)
            row += f" {c['winning']} / {c['equal']} / {c['losing']} |"
        print(row, flush=True)
    elo, lo, hi = mle_elo(results)
    print(
        f"\nEstimated Elo on Stockfish's UCI_Elo scale: {elo} (95% interval {lo} to {hi}). Not a human rating."
    )
    shared = [r for r in results if r[0] in (1600, 1900, 2200)]
    if len(shared) == 3 and len(results) > 3:
        elo, lo, hi = mle_elo(shared)
        print(f"From pawn's three levels only: {elo} ({lo} to {hi}). pawn: 2109.")


def puzzles(a) -> None:
    acc, bands = puzzle_accuracy(Engine.load(a.model), a.puzzles)
    print(f"puzzles: {acc:.1%}\n\n| Rating | Puzzles | Solved |\n|---|---|---|")
    for band, (s, n) in bands.items():
        print(f"| {band} | {n} | {s:.1%} |")


def holdout(a) -> None:
    """Top-1 match with the best stored move over all 4096 logits, no legal-move mask (pawn's rule)."""
    engine, val = Engine.load(a.model), np.fromfile(a.data, REC)
    hits = 0
    for i in range(0, len(val), 4096):
        c = val[i : i + 4096]
        logits, _ = engine.forward(
            c["board"].astype(np.int64), c["castle"].astype(np.int64), c["ep"].astype(np.int64)
        )
        hits += int((logits.argmax(1) == c["pol_idx"][:, 0]).sum())
    print(f"best-move match: {hits / len(val):.1%} of {len(val):,} positions")


def speed(a) -> None:
    engine = Engine.load(a.model)
    board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8")
    for _ in range(20):
        engine.best_moves([board])
    times = []
    for _ in range(500):
        t = time.perf_counter()
        engine.best_moves([board])
        times.append((time.perf_counter() - t) * 1000)
    print(f"one move: median {np.median(times):.1f} ms, 95th percentile {np.percentile(times, 95):.1f} ms")
    t = time.perf_counter()
    for _ in range(20):
        engine.analyse(board, lines=3, plies=10)
    print(f"analysis request (3 lines, 10 plies): {(time.perf_counter() - t) / 20 * 1000:.1f} ms")
    batch = [board] * 1024
    t = time.perf_counter()
    for _ in range(5):
        engine.evaluate(batch)
    print(
        f"batch of 1024: {5 * 1024 / (time.perf_counter() - t):,.0f} positions per second (includes move generation)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("puzzles", "holdout", "matches", "speed"):
        sub.add_parser(name).add_argument("model")
    p = sub.choices
    p["puzzles"].add_argument("--puzzles", default="data/puzzles.csv")
    p["holdout"].add_argument("--data", default="data/val.bin")
    m = p["matches"]
    m.add_argument("--levels", type=int, nargs="+", default=[1600, 1900, 2200, 2500])
    m.add_argument("--games", type=int, default=200)
    m.add_argument("--movetime", type=float, default=0.05)
    m.add_argument("--open-plies", type=int, default=8)
    m.add_argument("--temp", type=float, default=0.5)
    m.add_argument("--avoid-repetition", action="store_true")
    m.add_argument("--audit", action="store_true", help="judge drawn games' final positions at depth 16")
    m.add_argument("--stockfish", default="stockfish")
    m.add_argument("--threads", type=int, default=16, help="Stockfish games thinking at once")
    a = ap.parse_args()
    {"puzzles": puzzles, "holdout": holdout, "matches": matches, "speed": speed}[a.cmd](a)


if __name__ == "__main__":
    main()
