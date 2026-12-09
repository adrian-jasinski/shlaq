import chess

from shlaq.openings import POPULAR, book


def played(*sans):
    b = chess.Board()
    for s in sans:
        b.push_san(s)
    return b


def test_najdorf_is_named():
    b = played("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6")
    assert book().classify(b) == {"eco": "B90", "name": "Sicilian Defense: Najdorf Variation"}


def test_name_survives_leaving_the_book():
    b = played("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "h4", "h5", "Rh3", "Rh6")
    assert book().classify(b)["name"].startswith("Sicilian Defense")
    assert book().classify(chess.Board()) is None


def test_book_moves_after_the_sicilian():
    sans = {m["san"] for m in book().book_moves(played("e4", "c5"))}
    assert {"Nf3", "Nc3", "c3"} <= sans


def test_search_and_popular_list():
    sicilian = book().search("sicilian def")[0]  # the family comes before its variations
    najdorf = book().search("najdorf")[0]
    assert najdorf["family"] == "Sicilian Defense: Najdorf Variation" and najdorf["side"] == "black"
    assert najdorf["moves"][-1] == "a7a6" and najdorf["variations"] == 1
    assert (
        sicilian["moves"] == ["e2e4", "c7c5"] and sicilian["side"] == "black" and sicilian["variations"] > 100
    )
    assert [f["family"] for f in book().search("")] == POPULAR  # every hand-picked name exists in the data
    london = next(f for f in book().search("london"))
    assert london["side"] == "white"
