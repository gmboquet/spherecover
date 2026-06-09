r"""Combinatorics of the inclusion--exclusion: overlap types of defining tuples.

The :math:`k`-th term :math:`S_k` of the empty-circumcap expansion groups collections
of :math:`k` distinct defining :math:`d`-tuples by isomorphism type -- a :math:`k`-edge
:math:`d`-uniform hypergraph with no isolated vertex. A type :math:`\tau` on
:math:`j_\tau` vertices occurs with multiplicity :math:`(N)_{j_\tau}/|\mathrm{Aut}(\tau)|`,
and these multiplicities sum to :math:`\binom{\binom Nd}{k}` -- a check that the
enumeration is complete. For triples (:math:`d=3`) the number of types is
:math:`1,3,12,66` for :math:`k=1,2,3,4`.
"""

from __future__ import annotations

import itertools
import math

__all__ = [
    "overlap_types",
    "overlap_types_with_edges",
    "count_overlap_types",
    "multiplicity",
]


def _canonical_types(k: int, edge_size: int):
    """Enumerate isomorphism types as ``(subsets, [(count_vector, aut), ...])``.

    ``subsets`` lists the nonempty subsets of ``range(k)`` in a fixed order; each
    ``count_vector`` gives the number of vertices with each incidence pattern, and
    ``aut`` is the automorphism-group order.
    """

    if k < 1:
        raise ValueError("need k >= 1")
    if edge_size < 1:
        raise ValueError("need edge_size >= 1")
    subsets = [S for r in range(1, k + 1) for S in itertools.combinations(range(k), r)]
    perms = list(itertools.permutations(range(k)))

    def edges_distinct(n):
        for i, j in itertools.combinations(range(k), 2):
            if sum(c for S, c in zip(subsets, n) if (i in S) != (j in S)) == 0:
                return False
        return True

    sols = []

    def rec(idx, n, cap):
        if idx == len(subsets):
            if all(c == 0 for c in cap) and edges_distinct(n):
                sols.append(tuple(n))
            return
        S = subsets[idx]
        for c in range(min(cap[i] for i in S) + 1):
            for i in S:
                cap[i] -= c
            rec(idx + 1, n + [c], cap)
            for i in S:
                cap[i] += c

    rec(0, [], [edge_size] * k)

    def permute(n, p):
        d = dict(zip(subsets, n))
        return tuple(d[tuple(sorted(p[x] for x in S))] for S in subsets)

    reps = {}
    for n in sols:
        reps.setdefault(min(permute(n, p) for p in perms), n)

    types = []
    for n in reps.values():
        V = sum(1 for p in perms if permute(n, p) == n)
        aut = V
        for c in n:
            aut *= math.factorial(c)
        types.append((n, aut))
    return subsets, types


def _build_edges(subsets, counts, k):
    """Build the ``k`` explicit edges on vertices ``0..j-1`` from a count vector."""
    edges = [[] for _ in range(k)]
    v = 0
    for S, c in zip(subsets, counts):
        for _ in range(c):
            for i in S:
                edges[i].append(v)
            v += 1
    return [tuple(e) for e in edges], v


def overlap_types(k: int, edge_size: int = 3):
    r"""Isomorphism types of ``k`` distinct ``edge_size``-tuples (a :math:`k`-edge
    ``edge_size``-uniform hypergraph with no isolated vertex), up to vertex- and
    edge-relabelling.

    Returns a sorted list of ``(j, aut)``: ``j`` is the number of vertices and ``aut``
    the order of the automorphism group. The type occurs in ``N`` points with
    multiplicity :math:`(N)_j/\mathrm{aut}`. For ``edge_size=3`` the list length is
    ``1, 3, 12, 66`` for ``k = 1, 2, 3, 4``.
    """

    _, types = _canonical_types(k, edge_size)
    return sorted((sum(n), aut) for n, aut in types)


def overlap_types_with_edges(k: int, edge_size: int = 3):
    r"""Like :func:`overlap_types`, but also returns the explicit edge structure of
    each type.

    Returns a list of ``(edges, j, aut)`` where ``edges`` is a list of ``k`` tuples
    (the defining vertex sets, each of size ``edge_size``) on vertices ``0..j-1``.
    Used by the general :math:`k`-th Bonferroni term integrator.
    """

    subsets, types = _canonical_types(k, edge_size)
    out = []
    for counts, aut in types:
        edges, j = _build_edges(subsets, counts, k)
        out.append((edges, j, aut))
    return out


def count_overlap_types(k: int, edge_size: int = 3) -> int:
    """Number of isomorphism types at order ``k`` (length of :func:`overlap_types`)."""

    return len(overlap_types(k, edge_size))


def multiplicity(n: int, j: int, aut: int) -> int:
    r"""Multiplicity :math:`(N)_j/\mathrm{aut}` of an overlap type with ``j`` vertices
    and automorphism order ``aut`` among ``n`` labelled points."""

    falling = 1
    for t in range(j):
        falling *= (n - t)
    return falling // aut
