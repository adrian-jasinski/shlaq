"""Opening names and book moves from the Lichess chess-openings list (CC0), vendored in openings/."""

import csv
from functools import cache
from pathlib import Path

import chess

# shortcut: popularity is this hand-picked list, upgrade to game counts from the Lichess explorer if a ranking is wanted
POPULAR = [
    "Sicilian Defense", "French Defense", "Caro-Kann Defense", "Italian Game", "Ruy Lopez", "Queen's Gambit",
    "Queen's Gambit Declined", "King's Indian Defense", "London System", "English Opening", "Scandinavian Defense",
    "Slav Defense", "Nimzo-Indian Defense", "Pirc Defense", "Scotch Game", "Vienna Game", "King's Gambit",
    "Dutch Defense", "Grünfeld Defense", "Alekhine Defense",
]  # fmt: skip


class Book:
    def __init__(self) -> None:
        self.names: dict[str, tuple[str, str]] = {}  # position -> (eco, name)
        self.moves: dict[str, dict[str, str]] = {}  # position -> {uci: name of the shortest line through it}
        families: dict[str, dict] = {}
        variations: dict[str, dict] = {}
        rows = []
        for path in sorted((Path(__file__).parent / "openings").glob("*.tsv")):
            with open(path, newline="") as f:
                rows += list(csv.DictReader(f, delimiter="\t"))
        lines = [(r, [t for t in r["pgn"].split() if not t[0].isdigit()]) for r in rows]
        for r, sans in sorted(lines, key=lambda x: len(x[1])):  # shortest first: the most general name wins
            board, ucis = chess.Board(), []
            for san in sans:
                move = board.parse_san(san)
                self.moves.setdefault(board.epd(), {}).setdefault(move.uci(), r["name"])
                ucis.append(move.uci())
                board.push(move)
            self.names.setdefault(board.epd(), (r["eco"], r["name"]))
            # The side whose move completes the shortest line is the side that "plays" the opening.
            side = "white" if len(ucis) % 2 else "black"
            entry = {"family": r["name"], "eco": r["eco"], "moves": ucis, "side": side, "variations": 1}
            variations.setdefault(r["name"], entry)
            family = r["name"].split(":")[0]
            families.setdefault(family, entry | {"family": family, "variations": 0})["variations"] += 1
        self.families = sorted(families.values(), key=lambda f: f["family"])
        self.variations = [v for name, v in sorted(variations.items()) if name not in families]

    def classify(self, board: chess.Board) -> dict | None:
        """Names the game by walking its moves back to the last named position (copes with transpositions)."""
        b = board.copy()
        while True:
            if hit := self.names.get(b.epd()):
                return {"eco": hit[0], "name": hit[1]}
            if not b.move_stack:
                return None
            b.pop()

    def book_moves(self, board: chess.Board) -> list[dict]:
        return [
            {"uci": uci, "san": board.san(chess.Move.from_uci(uci)), "name": name}
            for uci, name in self.moves.get(board.epd(), {}).items()
        ]

    def search(self, q: str = "", limit: int = 50) -> list[dict]:
        if not q.strip():
            by_name = {f["family"]: f for f in self.families}
            return [by_name[n] for n in POPULAR if n in by_name]
        hits = [f for f in self.families + self.variations if q.strip().lower() in f["family"].lower()]
        return hits[:limit]  # families first, then single variations such as "Najdorf"


@cache
def book() -> Book:
    return Book()
