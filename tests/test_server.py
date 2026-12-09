import chess
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shlaq import server
from shlaq.encode import N_MOVES
from shlaq.engine import Engine


@pytest.fixture
def client(monkeypatch):
    fake = Engine(lambda b, c, e: (np.zeros((len(b), N_MOVES), np.float32), np.zeros(len(b), np.float32)))
    monkeypatch.setattr(server, "engine", lambda: fake)
    return TestClient(server.app)


def test_start_position(client):
    r = client.post("/api/position", json={}).json()
    assert (
        r["fen"] == chess.STARTING_FEN
        and len(r["legal"]) == 20
        and r["status"] == "ongoing"
        and r["analysis"] is None
    )


def test_moves_opening_book_and_analysis(client):
    r = client.post(
        "/api/position", json={"moves": ["e2e4", "c7c5"], "analyse": True, "lines": 2, "plies": 4}
    ).json()
    assert r["san"] == ["e4", "c5"] and r["turn"] == "white" and r["opening"]["name"] == "Sicilian Defense"
    assert len(r["analysis"]["moves"]) == 2 and len(r["analysis"]["moves"][0]["line"]) == 4
    nf3 = next(m for m in r["book"] if m["san"] == "Nf3")
    assert 0 < nf3["prob"] < 1 and nf3["value"] == 0.5


def test_illegal_input_is_rejected(client):
    assert client.post("/api/position", json={"moves": ["e2e5"]}).status_code == 400
    assert client.post("/api/position", json={"moves": ["zzzz"]}).status_code == 400
    assert client.post("/api/position", json={"start_fen": "not a fen"}).status_code == 400
    assert client.post("/api/position", json={"lines": 99}).status_code == 422
    assert client.post("/api/position", json={"pgn": "garbage"}).status_code == 400
    assert client.post("/api/position", json={"pgn": "1. e4 Ke7"}).status_code == 400


def test_pgn_and_fen_import(client):
    r = client.post("/api/position", json={"pgn": "1. e4 e5 2. Nf3 Nc6 3. Bb5"}).json()
    assert r["moves"] == ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"] and r["start_fen"] is None
    assert r["opening"]["name"] == "Ruy Lopez"
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    r = client.post("/api/position", json={"start_fen": fen, "moves": ["a1a8"]}).json()
    assert r["start_fen"] == fen and r["status"] == "checkmate" and r["legal"] == []


def test_promotion_choices_are_offered(client):
    r = client.post("/api/position", json={"start_fen": "8/P6k/8/8/8/8/8/K7 w - - 0 1"}).json()
    assert {"a7a8q", "a7a8n"} <= set(r["legal"])


def test_openings_search_and_page(client):
    assert client.get("/api/openings", params={"q": "caro"}).json()[0]["family"] == "Caro-Kann Defense"
    assert "shlaq" in client.get("/").text


def test_missing_model_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SHLAQ_MODEL", str(tmp_path / "none.onnx"))
    server.engine.cache_clear()
    r = TestClient(server.app).post("/api/position", json={"analyse": True})
    assert r.status_code == 503 and "SHLAQ_MODEL" in r.json()["detail"]
