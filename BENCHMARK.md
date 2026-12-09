# shlaq — benchmark plan

Status: every benchmark below is implemented in `shlaq.evaluate` and has been run end to end on a small laptop-trained model; the real numbers come after the monster run. This follows the protocol of [pawn](https://github.com/d3xvn/pawn), read from its `play.py`, `pawn/engine.py`, `train.py` and `results/`, so that our numbers sit next to theirs. Where we differ, it says so.

All headline numbers are measured on the exported ONNX file through `engine.py`, the same code the web app runs.

## 1. Bars to beat

| Metric | pawn (0.94M) | Our bar | Stretch |
|---|---|---|---|
| DeepMind 10k puzzles | 74.6% | above 75.5% (clear of the ±0.9-point sampling noise) | 80% |
| Best-move match on held-out positions | 53.9% | above 53.9% | — |
| Elo against limited-strength Stockfish | ~2109 (600 games) | our 95% interval lies above 2109 | — |
| CPU time per move | not published | at most 20 ms on the laptop | — |

Only the puzzle figure is strictly like-for-like. The other two depend on the data dump and the CPU; see the notes in each section.

## 2. Puzzles

Same set and rule as pawn and DeepMind.

- **Set:** `https://storage.googleapis.com/searchless_chess/data/puzzles.csv`, 10,000 puzzles; columns used are `FEN`, `Moves`, `Rating`.
- **Play:** the first move of `Moves` is the opponent's and is pushed first. The model then plays every second move; the opponent's replies come from the line.
- **Move choice:** argmax over legal moves, no repetition filter, under-promotions not offered.
- **Scoring:** the model's move must equal the line's move exactly. At the first mismatch the puzzle counts as solved only if the model's move is checkmate; otherwise it fails. A line completed without mismatch is solved.
- **Report:** overall accuracy, and accuracy with count per 400-point rating band.

pawn's bands, for the side-by-side table:

| Rating | 400–799 | 800–1199 | 1200–1599 | 1600–1999 | 2000–2399 | 2400–2799 |
|---|---|---|---|---|---|---|
| Puzzles | 850 | 2886 | 2485 | 1923 | 1372 | 479 |
| pawn | 98.1% | 94.1% | 84.5% | 64.6% | 37.0% | 12.7% |

Every puzzle position is removed from the training data during prep. The model is never fine-tuned on puzzles.

## 3. Best-move match on held-out positions

- **Rule (pawn's):** argmax over all 4096 move logits, no legal-move mask, compared with the first move of the top stored Stockfish line.
- **Two held-out sets, both excluded from training:**
  - 1 position in 1000 by hash of the FEN, about 419K positions. This is the representative one and the number we track.
  - The first 120K positions of the dump, which is what pawn holds out. Reported only for the comparison with pawn's 53.9%.

The Lichess dump is republished monthly, so the "first 120K" may not be the exact positions pawn used. Treat that comparison as approximate.

## 4. Games against Stockfish

pawn's `play.py` settings, reproduced with `chess.engine` from python-chess.

| Setting | Value |
|---|---|
| Opponent | Stockfish 19, pinned from the official release in the Docker image (Debian's package is older and `UCI_Elo` shifts between versions); the run records the engine's `id name` |
| Stockfish options | `UCI_LimitStrength` true, `UCI_Elo` = level, `Threads` 1, `Hash` 16 |
| Stockfish time | 50 ms per move |
| Levels | 1600, 1900, 2200 as in pawn, plus 2500 |
| Games | 200 per level, colours alternate by game |
| Openings | no book; the model samples its first 8 plies at temperature 0.5, then plays argmax |
| Repetition filter | on: a move that repeats a position is skipped when the value head is above 0.6 |
| Game end | draws by threefold and fifty-move claims; a game reaching 400 plies is a draw |
| Seed | one fixed seed per level |

Scoring, as in pawn:

- Per level: score = (wins + ½ draws) / games, and performance = level + 400 · log10(score / (1 − score)).
- Overall Elo: the rating that maximises the binomial likelihood of all results, taking each `UCI_Elo` at face value.
- **Two figures:** Elo from the three levels pawn used (for the comparison) and Elo from all four.
- **Added by us:** a 95% interval, the ratings where the log-likelihood falls 1.92 below its peak. pawn reports none.

pawn's results for the table: 1600 → +154 =28 −18, 1900 → +111 =57 −32, 2200 → +75 =71 −54, Elo 2109.

Limits of this number:

- It is not a human rating. It is anchored only to Stockfish's own `UCI_Elo` scale.
- Stockfish's 50 ms buys different strength on a Threadripper than on pawn's M4 Pro, and 16 games run at once. The comparison with pawn is indicative.
- It is inflated by repetition draws, which the next section measures.

## 5. Draw audit

pawn found that most of its draws were repetitions in positions it was losing. We measure the same thing.

- Play 100 games at 2200 and 100 at 2500, each with the filter on and with it off (four runs).
- Judge the final position of every drawn game with full-strength Stockfish at depth 16.
- Count draws where the model was winning (above +150 cp), roughly equal, or losing (below −150 cp).

pawn's 60M model for reference (winning / equal / losing): 2200 no filter 4 / 11 / 26, with filter 0 / 6 / 16; 2500 no filter 3 / 11 / 37, with filter 1 / 7 / 31.

## 6. Training curve

`train.py` writes one JSON line per evaluation with pawn's keys, so our curve can be drawn over pawn's published `results/train_180m.jsonl`.

- **Keys:** `step`, `seen`, `val_pol`, `val_value`, `val_acc`, `train` (policy loss, value loss, accuracy over the last 200 steps), and on puzzle lines `puzzles` and `puzzle_bands`.
- **Cadence:** held-out metrics every 2000 steps; the first 1000 puzzles every 10,000 steps; all 10,000 at the end.
- **Compare on `seen`, not `step`:** our batch is 2048, pawn's is 1024.

The useful picture is puzzle accuracy against positions seen, ours and pawn's on one chart.

## 7. Ablations

One row per run: parameters, puzzle accuracy, best-move match. Each run is one pass over the same subset, logged to `results/ablations/<name>.jsonl`.

**Pipeline check, on 2M positions.** Train pawn's own shape (width 96, 8 layers, attention bias, 942,057 parameters) in our pipeline. pawn got 52.3% puzzles and 45.2% best-move. Landing within a few points says our data prep, encoding and scoring agree with theirs; a large gap means a bug to find before spending GPU days.

Done on the laptop on 2026-12-08, on the first 2M positions of the dump, 20 minutes per run:

| Labels | Seed 0 | Seed 1 | Mean |
|---|---|---|---|
| Our rule (widest evaluation, mate length) | 52.7% | 51.8% | 52.3% |
| pawn's rule (deepest evaluation only) | 51.3% | 50.6% | 51.0% |

- The pipeline reproduces pawn: 52.7% against pawn's 52.3%, and 45.1% best-move match on the first 20,000 dump positions against pawn's 45.2%.
- The exported ONNX file scores the same as the PyTorch checkpoint (52.8%).
- Our label rule is ahead by 1.4 and 1.2 points in the two seeds. Two seeds differ by about a point, so this is encouraging but not settled; the 20M ablation decides.

Repeat this check once on monster before the ablations.

**Our ablations, on 20M positions.**

| Run | Question |
|---|---|
| 160 × 10 (default), seed 1 | baseline |
| 160 × 10 (default), seed 2 | how much two identical runs differ; a lever counts only if it beats this gap |
| 144 × 12 | deeper and narrower |
| 192 × 8, feed-forward ratio 1.5 | wider and shallower |
| 224 wide, 5 blocks looped twice | does weight sharing buy width under the cap (language-model evidence only) |
| default without attention bias | does the bias pay for itself here (pawn: 39.9% → 50.6%) |
| default with pawn's label rule | is our label rule (widest evaluation, mate length) better than deepest-only |
| default with AdamW only | does Muon help here |
| default with Lc0 teacher targets mixed in | the teacher trial of PLAN.md §8, on the same 20M positions |

## 8. Speed

pawn publishes no inference timing; we need one because the model must run on the laptop.

- **CPU:** median and 95th-percentile milliseconds for one position through ONNX Runtime, over 1000 held-out positions, on the laptop.
- **Continuation:** time for a full analysis request (3 lines, 10 plies).
- **GPU:** positions per second at batch 1024 on a monster card and on the laptop's RTX 5070.
- **Parity:** the ONNX model picks the same move as the PyTorch checkpoint on the held-out set.

## 9. Optional: head-to-head with pawn

The most direct answer to "is it stronger than pawn" is a match. pawn's weights are published (2 MB) and run on MLX, which has Linux wheels on PyPI (`mlx[cpu]`, `mlx[cuda]`); nobody has reported running pawn on them. Play 400 games shlaq against pawn with the same opening sampling and report the score with its interval. Skip if pawn does not run there.

## 10. When each benchmark runs

| When | What | Where |
|---|---|---|
| During training | §6 curve | training container, GPU |
| Day 2 | §7 pipeline check | monster |
| Days 3–5 | §7 ablations | monster, both idle cards |
| After the main run | §2, §3, §4, §5 on the ONNX file | monster (matches need about 16 CPU threads, a few minutes per level) |
| After export | §8 | laptop, plus one GPU figure on monster |

## 11. Commands and outputs (planned)

```
uv run python -m shlaq.evaluate puzzles weights/shlaq.onnx
uv run python -m shlaq.evaluate holdout weights/shlaq.onnx
uv run python -m shlaq.evaluate matches weights/shlaq.onnx --levels 1600 1900 2200 2500 --games 200 --avoid-repetition
uv run python -m shlaq.evaluate speed   weights/shlaq.onnx
```

Results are committed under `results/`, as pawn does:

- `results/train_<name>.jsonl` and `results/ablations/*.jsonl` — the logs
- `results/matches.md` — match tables, draw audit, Stockfish version
- `README.md` — the headline table and the comparison below

## 12. Comparison table for the README

pawn's table with our row added. Only the DeepMind puzzle column is like-for-like.

| Model | Params | Result as reported |
|---|---|---|
| shlaq | ≤ 2.5M | to be measured |
| pawn | 0.94M | 74.6% DeepMind puzzles; ~2109 vs limited Stockfish |
| DeepMind searchless | 9M | 85.5% puzzles per pawn's README (the paper's table says 88.9%, Chessformer re-measured 86.2%); 2054 Lichess blitz, mostly against bots |
| Chessformer GAB-2.5M | 2.5M | 61.5% on a different puzzle set |
| searchless-chess ViT-Small | 2.64M | ~1817, estimated from different puzzles |
| searchless-chess ViT-Medium | 9.5M | ~1960, estimated from different puzzles |
| chess-lm XS | 5.2M | ~1182 vs limited Stockfish, different settings |
