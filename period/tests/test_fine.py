"""The fine period search: it finds a known period from a rough seed, and does not take a multiple."""
import numpy as np

from period.fine import choose, fine_search, relation, star_seeds


def star(period, n=400, span=1500.0, seed=0, shape="saw"):
    rng = np.random.default_rng(seed)
    bands = {}
    for name, amp in (("g_ZTF", 0.5), ("r_ZTF", 0.35)):
        t = np.sort(rng.uniform(58000, 58000 + span, n))
        ph = (t / period) % 1.0
        y = amp * (np.sin(2 * np.pi * ph) + (0.4 * np.sin(4 * np.pi * ph + 0.5) + 0.2 * np.sin(6 * np.pi * ph + 1.0) if shape == "saw" else 0))
        err = np.full(n, 0.02)
        bands[name] = (t, 15 + y + rng.normal(0, 0.02, n), err)
    return bands


def run(bands, seeds, margin=0.02):
    found = [dict(fine_search(bands, p, 1500.0, 0.01, 20.0, 4, 8001), seed=p) for p in seeds]
    return choose(found, margin), found


def test_finds_the_period_from_a_seed_that_is_half_a_percent_off():
    p = 5.4321
    best, _ = run(star(p), [p * 1.005])
    assert abs(best["period"] / p - 1) < 2e-5
    assert best["score"] > 0.98
    assert best["period_err"] < 1e-3 * p


def test_takes_the_true_period_not_its_double_or_half():
    p = 3.2
    for shape in ("saw", "sine"):
        best, found = run(star(p, shape=shape), [p * 2.004, p * 0.998, p / 2 * 1.003])
        assert relation(best["period"], p, 0.001) == "same", (shape, best, found)


def test_a_wrong_catalogue_period_loses_to_a_right_seed():
    p = 7.7
    best, found = run(star(p), [4.1, p * 1.002])
    assert relation(best["period"], p, 0.001) == "same"
    assert found[0]["score"] < 0.3


def test_seeds_drop_near_copies_and_keep_the_catalogue_first():
    s = star_seeds(2.0, {"pdm": [2.001, 4.0, 9.0], "model:x:avg": [1.0, 2.0, 3.0, 5.0, 6.0, 7.0]}, top=2, top_model=3)
    assert [round(p, 3) for p, _ in s] == [2.0, 1.0, 4.0, 3.0]
    assert s[0][1] == "catalogue"
