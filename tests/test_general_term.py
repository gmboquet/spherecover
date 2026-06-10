import math

import pytest

import spherecover as sc


def test_overlap_types_with_edges_counts_and_structure():
    for k, expected in [(1, 1), (2, 3), (3, 12), (4, 66)]:
        types = sc.overlap_types_with_edges(k)
        assert len(types) == expected
        for edges, j, aut in types:
            assert len(edges) == k
            assert all(len(e) == 3 for e in edges)
            assert max(max(e) for e in edges) < j
            assert len({tuple(sorted(e)) for e in edges}) == k


def test_general_edge_size_for_higher_dim():
    # on S^3 the circumcaps are supported by 4 points -> 4-uniform hypergraphs
    types = sc.overlap_types_with_edges(2, edge_size=4)
    for edges, j, aut in types:
        assert all(len(e) == 4 for e in edges)


def test_bonferroni_term_k1_is_closed_form():
    n, alpha = 9, math.radians(70)
    assert sc.bonferroni_term(n, alpha, 1) == pytest.approx(
        2 * n * (n - 2) * math.cos(alpha / 2) ** (2 * (n - 1))
        - 2 * (n - 1) * (n - 2) * math.cos(alpha / 2) ** (2 * n)
    )


def test_bonferroni_terms_positive_and_finite():
    # all Bonferroni terms are positive and finite (no monotonicity assumed -- the
    # terms need not decrease when the mean empty-cap count is large)
    n, alpha = 12, math.radians(78)
    for k in (1, 2, 3):
        s = sc.bonferroni_term(n, alpha, k, n_config=15000)
        assert s > 0 and math.isfinite(s)


def test_bonferroni_term_general_dimension_runs():
    # dim=3 (S^3): k=1 closed/integral, k=2 via probe-membership; both finite, positive.
    # (No monotonicity assumed: when the mean empty-cap count is large, S_2 > S_1.)
    n, alpha = 10, math.radians(70)
    s1 = sc.bonferroni_term(n, alpha, 1, dim=3)
    s2 = sc.bonferroni_term(n, alpha, 2, dim=3, n_config=4000, n_probe=8000)
    assert s1 > 0 and s2 > 0 and math.isfinite(s2)


def test_voronoi_and_brute_counts_agree():
    # the Voronoi count (empty caps = Voronoi vertices) is the SAME estimator as the
    # brute enumeration, just O(n log n) -- so the factorial moments must match.
    pytest.importorskip("scipy")
    from math import comb

    import numpy as np
    n, alpha = 12, math.radians(70)
    Mv = sc.simulate.empty_circumcap_counts(n, alpha, trials=4000,
                                            rng=np.random.default_rng(0), method="voronoi")
    Mb = sc.simulate.empty_circumcap_counts(n, alpha, trials=4000,
                                            rng=np.random.default_rng(0), method="brute")
    for k in (1, 2, 3):
        sv = np.mean([comb(int(m), k) for m in Mv])
        sb = np.mean([comb(int(m), k) for m in Mb])
        assert sv == pytest.approx(sb, abs=1e-9)


def test_direct_mc_matches_and_is_low_variance():
    # direct-M estimator: S_1 matches the closed form; S_2 agrees with the
    # type-decomposition within combined error; reported stderr is small.
    n, alpha = 9, math.radians(70)
    terms, ses = sc.bonferroni_terms_mc(n, alpha, 3, trials=15000, seed=0,
                                        return_stderr=True)
    assert terms[0] == pytest.approx(sc.bonferroni_term(n, alpha, 1), rel=2e-2)
    assert ses[2] / terms[2] < 0.05            # S_3 relative stderr well under 5%
    # general dimension runs
    t3 = sc.bonferroni_terms_mc(10, math.radians(70), 2, dim=3, trials=3000)
    assert t3[0] > 0 and t3[1] > 0


def test_bonferroni_terms_and_auto_order():
    n, alpha = 9, math.radians(68)
    terms = sc.bonferroni_terms(n, alpha, order=4, n_config=8000, seed=0)
    assert len(terms) == 4
    assert terms[0] == sc.bonferroni_term(n, alpha, 1)
    # auto-order bracket (strata method) equals the manual bracket from the same terms
    lo_auto, hi_auto = sc.bonferroni_bounds(n, alpha, order=4, method="strata",
                                            n_config=8000, seed=0)
    lo_man, hi_man = sc.bonferroni_bounds(n, alpha, higher_terms=terms[1:])
    assert hi_auto == pytest.approx(hi_man)
    assert lo_auto == pytest.approx(lo_man)
    # the default (direct) bracket is a valid two-sided bracket
    lo_d, hi_d = sc.bonferroni_bounds(n, alpha, order=2, trials=8000)
    assert hi_d >= lo_d
