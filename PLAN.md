# shlaq — plan

Status: implemented and tested on the laptop (2026-12-08). The next step is training on monster; no trained weights exist yet. How to run everything is in [README.md](README.md).

Goal: our own chess model under 2.5M parameters that picks a move in one forward pass (no search), stronger than the comparable public models, trained in at most two weeks on the monster machine, and served behind a web page where a person can practise against it.

## 1. Which approach, and why

Seven approaches were compared. Numbers are what each project reports about itself, measured under different protocols, so treat them as rough.

| Approach | Example | Params | Reported strength | Verdict |
|---|---|---|---|---|
| Encoder over 64 squares, attention bias, from-to policy head + value head | pawn, Chessformer | 0.94M | 74.6% on DeepMind's 10k puzzles | **Chosen.** Best result per parameter, one forward pass per move |
| Value-only ViT, scores every legal move's resulting position | searchless-chess | 2.64M | ~1817 Elo (puzzle estimate) | Rejected: ~30 forward passes per move, weaker per parameter |
| FEN tokens, action-value | DeepMind 2402.04494 | 9M smallest | 85.5–88.9% puzzles (sources disagree) | Rejected: over the cap, needs the 1.1 TB dataset, one pass per legal move |
| Move-list GPT | chess-lm XS, rukh-tiny | 5.2M | ~1182 and 778 Elo | Rejected: weakest per parameter, can emit illegal moves |
| NNUE eval + alpha-beta search | Stockfish | not stated | ~3500 Elo | Rejected: it is a search engine; building it means rebuilding Stockfish |
| Existing small nets | Lc0 tiny nets, Maia | 1–37 MB files | policy-only Elo not published | Rejected as the model (not ours, GPL). Lc0 kept as an optional teacher, see §8 |
| Self-play reinforcement learning | arXiv 2609.37447 | 6.3M | needs search | Rejected: 8 GPUs for 2.5 days and still needs search |

What the evidence says about spending 2.5M parameters:

- A learned attention bias over square pairs is worth about a 50% larger model at almost no speed cost (Lc0, Chessformer).
- Deeper and narrower beats wider and shallower at equal size (pawn: 96 wide × 8 layers beat 128 × 5).
- A bigger feed-forward block buys very little; spend on width and depth instead (Lc0).
- More data helps slowly: pawn gained 2.7 points going from 60M to 180M positions.

## 2. Model

Encoder-only transformer, input always seen from the side to move (board mirrored when Black moves).

| Part | Choice |
|---|---|
| Input | 64 tokens, one per square, 13 piece codes; castling-rights and en-passant embeddings added to every token |
| Body (default) | 10 layers, width 160, 5 heads, pre-norm, SwiGLU feed-forward with hidden size 4/3 of the width (the same parameters as a plain block of ratio 2) |
| Position information | Geometric Attention Bias: 16 learned 64×64 templates shared by all layers, mixed per layer |
| Policy head | bilinear from-square × to-square, 4096 logits; illegal moves masked at inference |
| Value head | one logit, win probability for the side to move |
| Size | 2,290,441 parameters; a test asserts the count stays under 2.5M. In pawn's shape the same code has 942,057, matching pawn's reported 942K |

Known limits, accepted for v1:

- Promotions always go to a queen; the three under-promotions share the queen's slot. A human can still under-promote.
- The model sees no game history. The engine wrapper, which does have the move list, refuses a repeating move when the value head says it is winning.

Body candidates for the ablation: 160×10 (default), 144×12 (2,260,345), 192×8 with a smaller feed-forward block (2,296,073), and 224 wide with 5 blocks looped twice (2,211,481).

## 3. Data

Lichess evaluation database: 418.7M positions with Stockfish evaluations and up to 5 principal lines each, CC0, 22.55 GB compressed.

- **Policy target:** soft distribution over the first moves of the stored lines, weighted by win probability (temperature 0.02, pawn's setting).
- **Value target:** win probability of the best line of the deepest evaluation, from centipawns with Lichess's formula.
- **Which evaluation:** best move and value from the deepest one; the alternative moves from the stored evaluation with the most lines. pawn uses only the deepest, which leaves 57.8% of positions with a one-hot target; this rule cuts that to 27.3% (measured on the first 400,000 positions). Ablated against pawn's rule before the main run.
- **Mate length:** a shorter mate gets more weight than a longer one. pawn treats all mates alike; 2.8% of positions have mating lines of different length, and 15.7% of the benchmark puzzles need a mate of two or more moves.
- **Castling:** the dump writes it as king-takes-rook (`e1h1`, 99.8% of the sample) and occasionally as `e1g1`; prep converts both to `e1g1`.
- **Puzzle exclusion:** every position along every benchmark puzzle's solution line, keyed on the first four FEN fields, as pawn does.
- **Hold-out:** 1 position in 1000 by hash of the FEN, plus the first 120K positions of the dump (pawn's hold-out, kept for comparison). Every puzzle-benchmark position is removed from training.
- **Storage:** one file of fixed-width 88-byte records, about 37 GB, read through a memory map. Training draws random rows from it, so no shuffling step is needed. The dump is decompressed as a stream through `zstd -dc`; the raw JSON never lands on disk.
- **Disk need on monster:** about 65 GB of the 496 GB free.

Rejected: ChessBench action-values (1.1 TB does not fit), Lc0 self-play records (8 KB per position, ODbL).

## 4. Training

| Setting | Choice |
|---|---|
| Framework | PyTorch, bf16 autocast in the transformer blocks, fp32 embeddings and heads (pawn found bf16 heads break training) |
| Loss | cross-entropy on the soft policy + 0.5 × binary cross-entropy on value |
| Optimiser | pawn's pairing: `torch.optim.Muon` (in PyTorch since 2.9, 2-D weights only) for the block matrices, AdamW for embeddings, norms and heads. AdamW-only is the A/B. pawn's result was reached with Muon, so the pipeline check needs it to be comparable |
| Weight averaging | `torch.optim.swa_utils.AveragedModel` (EMA); the averaged weights are what ships |
| Batch | 2048 |
| Schedule | pawn's: 500 warm-up steps, constant, then linear decay over the final 25% |
| Checkpoints | every 30 minutes, resumable (tested: an interrupted run continues from its last step) |
| Metrics | one JSON line per log step to a file; no experiment-tracking service |

Skipped because no source reports a gain: flip augmentation, history planes, moves-left head.

## 5. Hardware and resource estimates

Monster, read on 2026-12-08:

| GPU | Card | VRAM | State |
|---|---|---|---|
| 0 | RTX PRO 4000 Blackwell | 24 GB | idle (holds a small llama-server) |
| 1 | RTX PRO 4500 Blackwell | 32 GB | busy, 89% utilisation, someone else's job |
| 2 | RTX PRO 4500 Blackwell | 32 GB | idle |

Also: Threadripper PRO 7975WX (64 threads), 755 GB RAM with 513 GB in use, Arch Linux, Docker 29 with the NVIDIA runtime. No uv, pixi, tmux or stockfish on the host.

Training VRAM for the default model, peak allocated, measured on the laptop's RTX 5070 on 2026-12-08. Memory grows in proportion to the batch, so the two larger rows are scaled from the measured ones.

| Batch | bf16 autocast | fp32 |
|---|---|---|
| 512 | 2.5 GB (measured) | 3.6 GB (measured) |
| 1024 | 4.9 GB (measured) | ~7 GB |
| 2048 | ~10 GB | ~14 GB |
| 4096 | ~20 GB | ~29 GB |

- Batch 2048 fits on any of the three cards with more than half the memory spare.
- The laptop's 8 GB card runs batch 1024 and below.
- Main run on one card, ablations on the others. No multi-GPU training.

Speed, measured on the laptop's RTX 5070 with bf16:

| Model | Batch | Positions per second |
|---|---|---|
| pawn's shape, 0.94M | 1024 | 7,600 |
| default, 2.29M | 512 | 3,250 |
| default, 2.29M | 1024 | 3,750 |

- Compiling the model with `torch.compile` gave no gain, so the flag was dropped. Full precision is about 20% slower.
- An RTX PRO 4500 should be two to three times faster than the laptop card. That is a guess, not a measurement: roughly 7,500–11,000 positions per second, or 10–15 hours per pass over the full data. The pipeline check on monster prints the real figure.

Inference, measured on the laptop CPU with pawn's shape (the default model has 2.4 times the parameters, so expect proportionally more):

- One move through ONNX Runtime: 2.3 ms median, 2.9 ms at the 95th percentile. A full analysis request with three lines of ten plies: about 110 ms.
- The ONNX file for the default model is about 10 MB.
- ONNX Runtime on CPU does not get faster per position with larger batches (about 500 positions per second), which only matters for benchmarks; those can use the PyTorch GPU path instead.

## 6. Schedule (14 days)

Three cards let the safe run and the ambitious run go side by side instead of one after the other.

| Days | Work | Done when |
|---|---|---|
| 1–2 | Scaffold, `encode.py` with tests, Docker image, data prep | Shards on monster; 2M-position pipeline check reaches roughly pawn's ablation level (~52% puzzles for 942K); real VRAM and speed measured |
| 3–5 | Ablations on 20M positions across two cards (list in BENCHMARK.md §7). Third card: teacher trial of §8 on the same 20M | One configuration picked; teacher adopted or dropped |
| 6–9 | **Run A**, Stockfish labels only, hard cap 4 days (6–9 passes at the speed estimated in §5). In parallel on a second card: full teacher relabel, if the trial passed | Puzzle accuracy flat between checkpoints, or the cap |
| 9–12 | **Run B**, teacher and Stockfish labels mixed, hard cap 4 days | Same |
| 12–14 | Benchmarks, ONNX export, parity test; ship the better of A and B | Numbers in the README |

Run A alone is expected to clear pawn's bars: it has 2.3 times the parameters, 2.3 times the data, several passes instead of one, and better-built labels, and pawn's own curve was still rising when it stopped. Run B is the upside. The cards are free for 20 days, so 6 days of slack remain.

The web app is built in parallel from day 1 against an untrained checkpoint: the play page first, then the opening trainer (§9), which needs no trained model to build or test.

## 7. Evaluation

The full protocol is in [BENCHMARK.md](BENCHMARK.md). It copies pawn's so the numbers sit side by side.

- **Puzzles:** DeepMind's 10,000-puzzle set, full solution line required. Bar to beat: pawn's 74.6%.
- **Best-move match** with Stockfish on the hold-out. Bar: pawn's 53.9%.
- **Games:** a ladder against Stockfish 19 with `UCI_LimitStrength` and `UCI_Elo`, driven by `chess.engine` from python-chess. This Elo is inflated by repetition draws and is not a human rating.
- **Speed:** milliseconds per move on the laptop CPU. pawn publishes none.

My expectation is 77–82% on the puzzles. That is a guess from pawn's scaling, not a promise. Puzzles and game strength can diverge, so both are reported, and the model is never fine-tuned on puzzles.

## 8. Levers beyond pawn's recipe

Reviewed on 2026-12-08 against the sources and against measurements of the dump and the puzzle set. No public model at or under 2.5M parameters reports more than pawn's 74.6% on this puzzle set, and none of pawn's open pull requests or forks has a stronger recipe.

| Lever | Evidence | Cost | Decision |
|---|---|---|---|
| Better labels from the same dump (§3): alternative moves from the widest evaluation, shorter mates preferred | Measured: one-hot targets fall from 57.8% to 27.3% of positions; 35% of benchmark puzzles end in mate | none | In, ablated against pawn's rule |
| More parameters, more data, several passes | pawn: 60M → 180M positions gave +2.7 points and the loss was still falling | GPU time we have | In |
| Attention bias, from-to policy head, depth over width | pawn: +10.7 points for the bias; Lc0: +1.83% policy accuracy for relative position information | none | In |
| Muon + AdamW | pawn's result uses it; otherwise only language-model evidence | none | In, AdamW-only as A/B |
| **Lc0 BT4 as teacher** | One small experiment: Stockfish labels → Lc0 labels raised top-1 from 0.392 to 0.527 and Elo from 1292 to 1595 on 702K positions. BT4 without search scores 93.5% on this puzzle set | about 1–2 GPU-days to relabel, plus a day of tooling | Trial on 20M first; full relabel only if it wins |
| Looping wider blocks (weight sharing) | Language models only: ALBERT matched a 108M model with 18M; sharing feed-forward weights is where the loss comes from. No chess result | 2× compute per move | One ablation row |
| Value-head re-rank of the top moves | none measured | one extra pass per move | Not in the headline (it is a one-ply search); may be reported as a separate row |

**The teacher step in detail.** BT4 is Leela Chess Zero's 191M-parameter network.

- **What it adds:** a probability for every legal move and a win/draw/loss estimate, for every position. The Stockfish labels give at most five moves and often one.
- **Storage:** the top 8 moves with probabilities, about 35 bytes more per position (51 GB in total).
- **Loss:** run B mixes both targets.
- **No leak:** BT4 was trained on self-play, so the benchmark puzzles are not in its training data. DeepMind's own checkpoints were rejected as teacher partly because 1.33% of the puzzle boards are in their training set.
- **Speed:** one report gives 14,311 positions per second on an RTX 5090, which extrapolates to about a day for 418.7M positions on our cards. Not measured here.
- **Tooling:** the Lc0 engine or its Python bindings run in a separate labelling image. Nothing from Lc0 is imported by `shlaq` or shipped.
- **Licence, unresolved:** the Lc0 engine is GPLv3 and its network weights carry no stated licence. Running it to produce labels does not put GPL code in this repo, but the labels' status is a grey area; see §11.
- **Disclosure:** the README states that run B's labels come from Stockfish and from Lc0.

Looked at and left out, for lack of any reported gain or because of risk:

- **Mixing Lichess puzzles into training.** Puzzle-only fine-tuning cost a strong net 258 Elo in one paper; mixing was never tested; and it trains on the benchmark's own source.
- **Masking illegal moves during training.** No ablation anywhere.
- **Binned value loss.** The value head does not pick moves.
- **DeepMind's action-value data.** 1.1 TB does not fit.
- **Self-play reinforcement learning from scratch.** Out of reach in two weeks. As a short fine-tune it is candidate 6 below.

### Candidate ideas, proposed 2026-12-09, none tested yet

Each is first tried on the laptop pipeline check (pawn's shape, 2M positions, two seeds, about 40 minutes per idea; baseline mean 52.3%, seeds differ by about a point). An idea goes into the monster ablations only if it beats the baseline by more than 1.5 points on both seeds. The laptop check is data-starved, so a gain there can shrink on the full data.

| # | Idea | Evidence | Cost |
|---|---|---|---|
| 1 | **Attack graph inside the model.** The forward pass computes, from the 64 tokens and fixed lookup tables, which piece attacks which square (sliders stop at blockers) and which attacks pass through exactly one blocker (pins, discovered attacks). These 64×64 maps are added to the attention logits with one learned weight per layer, head and map, and the own-attack map biases the from-to policy logits. | Stockfish 18 added threat inputs to its network. One hobby value model: correlation with Stockfish 0.927 → 0.960 from attack, pin and check planes (three seeds, 10M positions). No transformer policy model with this was found | About 300 parameters, no data change, a fixed 1 MB table in the ONNX file |
| 2 | **Learn the line, not only the first move.** Two small extra heads predict the opponent's reply and our follow-up from the best line already in the dump. Training only; dropped at export. | DiffuSearch: a plain transformer that also predicts future moves, 22.1% → 26.6% move accuracy on 10k games. Lc0 BT4 trains with such heads but reports no isolated gain | 4 bytes more per record, about 20K parameters in training |
| 3 | **Loops with a loss after every loop.** The existing `loops` option, plus the puzzle-solver trick of supervising each pass. | Tiny Recursive Model: 87% on Sudoku-Extreme with 7M parameters; a follow-up attributes most of the gain to the per-pass loss. No chess result | 2× compute per move |
| 4 | **Train on what the model gets wrong.** After the first pass, sample positions in proportion to their last loss, skipping shallow evaluations. | Mixed in vision; hurts when hard examples are mislabelled | One byte per position |
| 5 | **A teacher of our own**, 20–30M parameters, trained on the same dump, then distilled. The licence-clean replacement for BT4. | Lc0, 2018: a distilled 128×10 net beat the same net trained without a teacher, about halfway to the teacher | 4–5 GPU-days on a second card, half a day to relabel |
| 6 | **Self-play fine-tune at the end.** Policy-gradient on game results, held near the trained policy by a KL term. | One paper, 191M parameters, one seed: puzzles 93.9% → 94.9%, Elo unchanged within noise, 2M positions of self-play | Under one GPU-day; new code |

Idea 1 gives the model rule knowledge that pawn's benchmark otherwise leaves it to learn (best-move match is scored with no legality mask). The README states it wherever that number is quoted.

## 9. Application

One engine for everything: `engine.py` runs the exported ONNX model with ONNX Runtime on CPU, which is what the web app uses and needs no PyTorch. The same engine also loads a PyTorch checkpoint and runs it on the GPU, which is how benchmarks run fast on monster. ONNX Runtime's own GPU provider crashes on the WSL laptop, so it is untested.

**Server:** FastAPI, stateless, one endpoint plus static files.

```
POST /api/position
  { "moves": ["e2e4", ...], "start_fen": null, "analyse": true, "lines": 3, "plies": 10 }
→ { "fen", "turn", "legal": [...], "status",
    "analysis": { "value": 0.56,
                  "moves": [ { "uci", "san", "prob", "line": ["Nf3", "Nc6", ...] } ] } }
```

The browser holds the move list and python-chess on the server is the only rules implementation. Every feature is an operation on that list:

| Feature | How |
|---|---|
| Play White or Black | a `human` colour flag; the board flips; when it is the model's turn the page asks for analysis and plays the top move |
| Take back | pop one move (two if the model already replied) and ask again |
| Propose the best move | ask for analysis, draw an arrow, play nothing |
| Show the continuation | `line` is the model playing both sides greedily for `plies` half-moves (6–10 = 3–5 moves each); shown as a list the user can step through |
| Move for the other side | switch auto-reply off; the user moves whichever side is to move; "swap sides" flips the `human` flag |

### Opening trainer

The user picks an opening and a side, for example "Sicilian Defense as Black" or "against the Sicilian Defense as White", sees the named variations as options at every step, and plays on against the model when the book ends.

**Opening data:** the Lichess `chess-openings` list (CC0), five TSV files with `eco`, `name` and `pgn` columns, copied into the repo. Names follow `Family: Variation, Subvariation`, so "Sicilian Defense: Najdorf Variation, English Attack" belongs to the family "Sicilian Defense". No opening knowledge is written by hand.

**Server side, `openings.py`:** at start-up python-chess replays every line once and builds two lookups keyed by position:

- position → opening name. The current game is named by walking its moves backwards until a named position is found, which is the method the dataset recommends and it copes with transpositions.
- position → book moves, each with the names of the lines it leads to.

**API:** one new route and two new fields on the existing one. The values below are illustrative.

```
GET /api/openings?q=sicil
→ [ { "family": "Sicilian Defense", "eco": "B20", "moves": ["e2e4", "c7c5"], "variations": 312 } ]

POST /api/position   (response gains)
  "opening": { "eco": "B90", "name": "Sicilian Defense: Najdorf Variation" },
  "book": [ { "uci": "c1e3", "san": "Be3", "name": "…Najdorf Variation, English Attack", "prob": 0.31, "value": 0.54 } ]
```

`prob` and `value` are the model's own policy probability and evaluation for each book move, from the analysis pass the page already asks for. The user sees which variations exist and what the model thinks of each.

**Flow on the page:**

| Step | What happens |
|---|---|
| Choose | a search box over all opening families, with a short hand-picked list of popular ones on top (Sicilian, French, Caro-Kann, Italian, Ruy Lopez, Queen's Gambit, King's Indian, London, English…) |
| Side | "play it" sets the user to the side whose move defines the opening; "play against it" sets the other side |
| Start | the opening's moves are loaded into the move list, so the board opens on its first position |
| User's turn, in book | a panel lists the book moves as named options with the model's probability and evaluation; the user clicks one or plays any move on the board |
| Model's turn, in book | the model picks among book moves in proportion to its policy, so repeated sessions visit different variations. A switch lets the user choose the opponent's variation instead |
| Leaving the book | the panel says which opening the game left and at which move; play continues against the model as a normal game |
| After the book | everything else still works: hint, continuation, take back, moving for the other side |

**Continuing from a given point** needs nothing new on the board, because the page already owns the move list:

- Clicking a move in the move list truncates the game there and play resumes from that position.
- A paste box accepts a PGN or a FEN. The server parses it with python-chess and returns the normalised move list (`pgn` and `start_fen` as alternative inputs to `/api/position`).

Known limits, accepted for v1:

- Popularity is the hand-picked list, not game counts. Upgrade to counts from the Lichess opening explorer if users want a ranking.
- The book says which lines have names, not which are sound. The model's evaluation beside each move is the only quality signal, and it comes from a small net without search.
- Progress is not saved; there is no spaced repetition or per-user history.

Check: a test that 1.e4 c5 2.Nf3 d6 3.d4 cxd4 4.Nxd4 Nf6 5.Nc3 a6 is named "Sicilian Defense: Najdorf Variation", and that the book moves after 1.e4 c5 include Nf3, Nc3 and c3.

**Page:** one `index.html`, no build step, no framework. Board from cm-chessboard (MIT, ES module from a pinned CDN URL, has arrows, markers and a promotion dialog). Chessground was rejected because GPL-3 would force this MIT repo to change licence. No chess.js: legal moves arrive from the server.

Rejected for v1: running the model in the browser with onnxruntime-web. It would need the encoding and the rules written a second time in JavaScript.

## 10. Repository and tooling

```
pyproject.toml  uv.lock  Dockerfile  README.md  AGENTS.md  CLAUDE.md  PLAN.md  BENCHMARK.md
results/        training logs, ablation logs, matches.md (committed, as pawn does)
src/shlaq/
  encode.py     board ↔ tokens, move ↔ index, mirroring; shared by everything
  model.py      the transformer (PyTorch)
  data.py       Lichess dump → shards; dataset
  train.py      training loop, checkpoints, EMA
  export.py     checkpoint → ONNX, with a parity check
  engine.py     ONNX Runtime inference: top moves, value, continuation, repetition filter
  evaluate.py   puzzles, hold-out match, Stockfish ladder
  openings.py   opening names and book moves from the vendored Lichess list
  openings/     a.tsv … e.tsv (CC0, copied from lichess-org/chess-openings)
  server.py     FastAPI app
  web/index.html
tests/
```

- **uv, not pixi.** Every dependency is a PyPI wheel and the PyTorch wheels bundle CUDA, so there is nothing for conda to add.
- **Runtime dependencies:** numpy, chess, onnxruntime, fastapi, uvicorn.
- **`train` group:** torch, onnx, onnxscript. PyTorch is pinned to its CUDA 13.0 build through a uv index: the newer CUDA 13.2 build crashes under WSL on the laptop, and the Blackwell cards need 12.8 or newer.
- **`dev` group:** pytest, ruff.
- **Entry points:** `python -m shlaq.<module>` with argparse. No config framework.
- **Python:** 3.13.

**Docker on monster** (needed: the host has no uv or tmux and others already work in containers there):

- Base image `ghcr.io/astral-sh/uv` on Debian, plus `zstd` from apt and Stockfish 19 pinned from the official release (the benchmark needs pawn's version), then `uv sync --frozen --group train`.
- You clone the repo and build the image on monster by hand; nothing here deploys code.
- Run detached with `--gpus '"device=2"'`, `--user $(id -u):$(id -g)`, `--cpus 16 --memory 64g`, and data mounted from `~/shlaq-data`.
- Follow with `docker logs -f`. A detached container replaces tmux.
- The same image serves the web app on CPU.

## 11. Decisions

Settled on 2026-12-08:

- The monster cards are ours for 20 days. The schedule stays at 14; the other 6 are slack.
- You transfer the code by hand: clone on monster and build the Docker image there.

Still open:

- Is the Lc0 teacher step (§8) in scope? My recommendation is yes for the 20M trial, because it is the only lever with a reported gain beyond pawn's recipe and the trial costs about an hour of GPU. The full relabel and run B follow only if the trial wins and you accept the unresolved licence status of Lc0's network weights.

## Sources

- pawn — https://github.com/d3xvn/pawn
- DeepMind, Grandmaster-Level Chess Without Search — https://arxiv.org/abs/2402.04494
- searchless-chess — https://github.com/mateuszgrzyb-pl/searchless-chess
- chess-lm — https://huggingface.co/sinha/chess-lm
- Chessformer — https://arxiv.org/abs/2605.19091
- Lc0 transformer progress — https://lczero.org/blog/2024/02/transformer-progress/
- Lc0 CF-6M — https://arxiv.org/abs/2409.12272
- Lichess databases — https://database.lichess.org/
- cm-chessboard — https://github.com/shaack/cm-chessboard
- Lichess chess-openings — https://github.com/lichess-org/chess-openings
