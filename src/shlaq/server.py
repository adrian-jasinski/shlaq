"""Web app: one stateless position endpoint, an opening search, and the static page.

    SHLAQ_MODEL=weights/shlaq.onnx uvicorn shlaq.server:app

The browser owns the move list; this server replays it with python-chess, the only rules implementation.
"""

import io
import os
from functools import cache
from pathlib import Path

import chess
import chess.pgn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shlaq.engine import Engine
from shlaq.openings import book

app = FastAPI(title="shlaq")


class PositionRequest(BaseModel):
    moves: list[str] = Field(default=[], max_length=1000)
    start_fen: str | None = Field(default=None, max_length=100)
    pgn: str | None = Field(default=None, max_length=50_000)  # alternative to moves; returned normalised
    analyse: bool = False
    lines: int = Field(default=3, ge=1, le=5)
    plies: int = Field(default=10, ge=1, le=12)


@cache
def engine() -> Engine:
    path = os.environ.get("SHLAQ_MODEL", "weights/shlaq.onnx")
    if not Path(path).exists():
        raise HTTPException(503, f"no model at {path}; set SHLAQ_MODEL to an exported .onnx file")
    return Engine.load(path)


def _status(board: chess.Board) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    return "draw" if board.is_game_over(claim_draw=True) else "ongoing"


@app.post("/api/position")
def position(req: PositionRequest) -> dict:
    try:
        board = chess.Board(req.start_fen) if req.start_fen else chess.Board()
        moves = req.moves
        if req.pgn:
            game = chess.pgn.read_game(io.StringIO(req.pgn))
            if game is None or game.errors:
                raise ValueError("could not read the PGN")
            board, moves = game.board(), [m.uci() for m in game.mainline_moves()]
            if not moves and "FEN" not in game.headers:  # python-chess reads any text as an empty game
                raise ValueError("no moves found in the PGN")
        start_fen = board.fen() if (req.start_fen or req.pgn) and board.fen() != chess.STARTING_FEN else None
        san = []
        for uci in moves:
            move = board.parse_uci(uci)  # raises on anything illegal
            san.append(board.san(move))
            board.push(move)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None

    status = _status(board)
    out = {
        "fen": board.fen(),
        "turn": "white" if board.turn else "black",
        "start_fen": start_fen,
        "moves": [m.uci() for m in board.move_stack],
        "san": san,
        "legal": [m.uci() for m in board.legal_moves] if status == "ongoing" else [],
        "status": status,
        "check": board.is_check(),
        "opening": book().classify(board),
        "book": book().book_moves(board) if status == "ongoing" else [],
        "analysis": None,
    }
    if req.analyse and status == "ongoing":
        eng = engine()
        out["analysis"] = eng.analyse(board, req.lines, req.plies)
        if out["book"]:  # what the model itself thinks of each book move
            moves_, probs, _ = eng.evaluate([board])[0]
            prob = {m.uci(): float(p) for m, p in zip(moves_, probs)}
            after = []
            for entry in out["book"]:
                b = board.copy()
                b.push_uci(entry["uci"])
                after.append(b)
            for entry, (_, _, v) in zip(out["book"], eng.evaluate(after)):
                entry["prob"], entry["value"] = prob.get(entry["uci"], 0.0), 1.0 - v
    return out


@app.get("/api/openings")
def openings(q: str = "") -> list[dict]:
    return book().search(q[:100])


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True), name="web")
