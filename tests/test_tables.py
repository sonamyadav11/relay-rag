import make_tables


def test_nearest_rank_percentiles():
    v = list(range(1, 101))                                # 1..100
    assert make_tables.pct(v, 50) == 50 and make_tables.pct(v, 95) == 95 and make_tables.pct(v, 99) == 99
    assert make_tables.pct([7], 99) == 7
    assert make_tables.pct([], 50) is None
    assert make_tables.pct([10, 20, 30, 40], 50) == 20     # ceil(0.5*4)=2nd smallest, not an interpolation
