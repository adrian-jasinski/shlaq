# shlaq

A chess model under 2.5M parameters that picks its move in one forward pass, with no search, plus a web page for practising against it.

- **Model:** a transformer over the 64 squares, 2,290,441 parameters by default.
- **Trainer page:** play either colour, take back, ask for the best move, see the continuation, move for both sides, and train named openings from the Lichess openings list.
- **Status:** the code is complete and tested on a laptop. The full training run on the GPU server has not been done yet, so there are no trained weights or final results.

Design and schedule are in [PLAN.md](PLAN.md); how strength is measured is in [BENCHMARK.md](BENCHMARK.md).

## Run it on your machine

Needs [uv](https://docs.astral.sh/uv/). The web app does not need PyTorch.

```bash
uv sync                                    # runtime only
SHLAQ_MODEL=weights/shlaq.onnx uv run uvicorn shlaq.server:app
# open http://localhost:8000
```

For development and training:

```bash
uv sync --group train --group dev
uv run pytest
uv run ruff check && uv run ruff format
```

The page loads its board component from the jsDelivr CDN, so the browser needs internet access.

## Train it

Training runs inside the Docker image on the GPU server. Data and checkpoints live in `~/shlaq-data` on the server, outside the repo.

### 1. Build the image

```bash
git clone <this repo> shlaq && cd shlaq
docker build -t shlaq .
mkdir -p ~/shlaq-data/data
```

Every training command goes through [run.sh](run.sh), which starts the image with `~/shlaq-data` as the working directory. It is a script, so it works the same from bash and fish. Run it from the repo folder.

```bash
./run.sh <command>                              # CPU only
GPU=2 ./run.sh <command>                        # on card 2; pick an idle one with nvidia-smi first
GPU=2 DETACH=shlaq-run-a ./run.sh <command>     # in the background, as container shlaq-run-a
```

Two things to know:

- **Commands run inside the image.** The `shlaq` package and Stockfish exist only there, so `python -m shlaq.…` typed directly on the server fails with "No module named 'shlaq'".
- **Paths are relative to `~/shlaq-data`.** `data/train.bin` in a command below is `~/shlaq-data/data/train.bin` on the server, not a folder in the repo.

### 2. Download and prepare the data

Two public downloads, run directly on the server: the benchmark puzzles (4.7 MB) and the Lichess evaluation dump (22.55 GB, resumable).

```bash
curl -fL -o ~/shlaq-data/data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
curl -fL -C - -o ~/shlaq-data/data/lichess_db_eval.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
```

If curl stops with "self-signed certificate in certificate chain", the server's network inspects TLS. Do not switch verification off; download the file on a machine outside that network and copy it over:

```bash
rsync -avhP lichess_db_eval.jsonl.zst <server>:shlaq-data/data/
```

Then build the training records, inside the image:

```bash
./run.sh sh -c 'zstd -dc data/lichess_db_eval.jsonl.zst | python -m shlaq.data --out data --puzzles data/puzzles.csv'
```

This writes `data/train.bin` (about 37 GB), `data/val.bin` and `data/val_first.bin` under `~/shlaq-data`. Training reads random rows of `train.bin`, so read it into the page cache once before a long run: `./run.sh sh -c 'cat data/train.bin > /dev/null'`.

### 3. Pipeline check

pawn's own 942K shape on 2M positions. pawn reports 52.3% on the puzzles for this setup; this code reached 52.7% on a laptop. A result far from that means something is broken.

```bash
GPU=2 ./run.sh python -m shlaq.train --name check --positions 2000000 --batch 1024 \
    --dim 96 --layers 8 --heads 4 --mlp-mult 2 --ema 0
```

The log prints positions per second and peak GPU memory; note both.

### 4. Ablations

One pass over the first 20M positions each. The list and the questions they answer are in [BENCHMARK.md](BENCHMARK.md) §7.

```bash
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_base_s0
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_base_s1 --seed 1
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_144x12 --dim 144 --layers 12 --heads 6
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_192x8 --dim 192 --layers 8 --heads 6 --mlp-mult 1.0
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_loops --dim 224 --layers 5 --loops 2 --heads 7
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_nogab --no-gab
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_adamw --optimizer adamw
```

The label-rule ablation needs a second copy of the data built with pawn's rule:

```bash
./run.sh sh -c 'zstd -dc data/lichess_db_eval.jsonl.zst | python -m shlaq.data --out data_pawn --puzzles data/puzzles.csv --labels pawn --max 20000000'
GPU=2 ./run.sh python -m shlaq.train --positions 20000000 --name abl_pawn_labels --data data_pawn
```

### 5. Main run

Run it detached; it checkpoints every 30 minutes and `--resume` continues after an interruption.

```bash
GPU=2 DETACH=shlaq-run-a ./run.sh python -m shlaq.train --name run_a --epochs 8 --hours 96 --resume
docker logs -f shlaq-run-a
```

Choose `--epochs` so the `eta` the log prints after the first minute is under four days. `--hours` is only a safety stop: if it triggers, the learning rate has not finished decaying and the result will be worse than a run sized to fit.

### 6. Export and benchmark

```bash
./run.sh python -m shlaq.export checkpoints/run_a.pt weights/shlaq.onnx
./run.sh python -m shlaq.evaluate puzzles weights/shlaq.onnx     # CPU; with GPU=2 and checkpoints/run_a.pt it runs on the card
./run.sh python -m shlaq.evaluate holdout weights/shlaq.onnx --data data/val.bin
./run.sh python -m shlaq.evaluate holdout weights/shlaq.onnx --data data/val_first.bin
./run.sh python -m shlaq.evaluate matches weights/shlaq.onnx --avoid-repetition --audit
./run.sh python -m shlaq.evaluate speed weights/shlaq.onnx
```

Copy `weights/shlaq.onnx` (about 10 MB) to the machine that serves the web app. Commit the logs from `checkpoints/*.jsonl` and the match tables under `results/`.

## CPU and GPU

- `weights/shlaq.onnx` runs in ONNX Runtime on CPU. This is what the web app uses; one move takes a few milliseconds.
- Every `evaluate` command and the server also accept a `.pt` checkpoint, which runs in PyTorch on the GPU when there is one. Set `SHLAQ_DEVICE=cpu` to force the CPU.

## Layout

```
src/shlaq/
  encode.py     board ↔ tokens, move ↔ index; the only place that knows the encoding
  model.py      the transformer (PyTorch)
  data.py       Lichess dump → training records
  train.py      training loop, checkpoints, weight averaging
  export.py     checkpoint → ONNX, with a parity check
  engine.py     move choice, analysis lines, puzzle scoring
  evaluate.py   benchmarks: puzzles, hold-out, Stockfish matches, speed
  openings.py   opening names and book moves
  server.py     FastAPI app
  web/          the page
  openings/     Lichess chess-openings list (CC0)
```

## Credits

- Architecture and benchmark protocol follow [pawn](https://github.com/d3xvn/pawn) (MIT).
- Training data: [Lichess evaluation database](https://database.lichess.org/#evals) (CC0).
- Puzzle benchmark: DeepMind's [searchless_chess](https://github.com/google-deepmind/searchless_chess) puzzle set.
- Opening names: [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) (CC0).
- Board: [cm-chessboard](https://github.com/shaack/cm-chessboard) (MIT).

MIT licence.
