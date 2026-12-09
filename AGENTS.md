# shlaq

A chess model under 2.5M parameters that plays without search, plus a web page for practising against it.

**Status: code complete and tested on the laptop; the training run on monster has not happened yet.** [PLAN.md](PLAN.md) is the source of truth for architecture, data and schedule, [BENCHMARK.md](BENCHMARK.md) for how strength is measured, and [README.md](README.md) for the commands. Read them before changing anything, and update them when a decision changes.

## Hard constraints

- The model stays under 2.5M parameters. A test asserts it.
- Total training fits in two weeks on the monster machine.
- The shipped model is an ONNX file that runs on CPU through ONNX Runtime; the web app must not need PyTorch. GPU inference goes through the PyTorch checkpoint (`Engine.load` accepts `.onnx` and `.pt`).
- The repo is MIT. Do not add GPL or AGPL code or dependencies (this is why the board is cm-chessboard, not chessground). The Lc0 engine is GPLv3: if it is used to label data, it runs in a separate labelling image and is never imported by `shlaq`.

## How to work here

- Smallest change that fully solves the task. Prefer, in order: what is already in this repo, the standard library, an installed dependency, new code.
- No new dependency for a few lines of code. No config framework, experiment tracker, JavaScript build step or front-end framework.
- `src/shlaq/encode.py` is the only place that knows how a board becomes tokens and a move becomes an index. Training, evaluation and the server all import it.
- python-chess on the server is the only rules implementation. Do not add a second one in JavaScript.
- New non-trivial logic ships with one small test.
- A shortcut with a known limit gets a comment: `shortcut: <the limit>, <when to upgrade>`.

## Tooling

- uv for everything Python: `uv sync --group train --group dev`, `uv run pytest`, `uv run ruff check`, `uv run ruff format`.
- Python 3.13. Dependency groups: default (runtime), `train` (PyTorch), `dev`.
- Entry points are `uv run python -m shlaq.<module>` with argparse; the web app is `uv run uvicorn shlaq.server:app`.
- PyTorch is pinned to the CUDA 13.0 build. On this WSL laptop the CUDA 13.2 builds of PyTorch and of ONNX Runtime's GPU provider segfault; do not unpin without testing `torch.cuda.is_available()`.
- Local data for smoke tests goes in `data/` (ignored by git). `checkpoints/` and `weights/` are ignored too.
- Never `pkill -f` a pattern that also appears in your own command line; it kills the shell.

## The monster machine

- Reach it with the `monster` alias from `~/.bashrc`.
- The user clones the repo and builds the Docker image there by hand. Do not copy code to it or build on it yourself.
- It is shared. Run `nvidia-smi` first and use only an idle GPU. Never stop or change another person's container or process.
- Commands on monster go through `run.sh` (image, mounts, caps; `GPU=N` picks the card, `DETACH=name` runs in the background). Do not put shell functions in the docs; they are lost in a new shell and differ between bash and fish.
- The host has no uv or tmux. Everything runs in a detached Docker container with `--gpus '"device=N"'`, `--user $(id -u):$(id -g)`, and CPU and memory caps.
- Data and checkpoints live under `~/shlaq-data` on monster, never in the repo.
- monster's firewall replaces the TLS certificate of `database.lichess.org` (Google storage is untouched), so curl fails there. Download the dump on the laptop and copy it with the `topush` helper from `~/.bashrc`; do not use `curl -k`.
- Do not start a run longer than a smoke test without the user's go-ahead.

## Do not

- Fine-tune on the puzzle benchmark or let its positions into training data.
- Quote the Stockfish-ladder Elo as a human rating.
- Change a benchmark rule in BENCHMARK.md to make a number look better; the protocol is pawn's so results stay comparable.
- Commit weights, shards or checkpoints. Result logs under `results/` are committed.
