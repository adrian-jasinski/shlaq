from shlaq.evaluate import mle_elo, perf


def test_matches_pawns_published_numbers():
    # pawn's results/matches.md: 200 games per level, Elo 2109.
    results = [
        (1600, (154 + 28 / 2) / 200, 200),
        (1900, (111 + 57 / 2) / 200, 200),
        (2200, (75 + 71 / 2) / 200, 200),
    ]
    assert [round(perf(lv, s)) for lv, s, _ in results] == [1888, 2045, 2237]
    elo, lo, hi = mle_elo(results)
    assert elo == 2109 and lo < elo < hi and 30 < hi - lo < 120
