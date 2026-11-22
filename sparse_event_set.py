"""Exact capped-state generator for fixed event payout vectors.

For a small regional pool with a finite payout-state lattice, each event-vector
type is a Poisson jump. This sparse continuous-time Markov generator provides
an independent exact calculation for the event-specific illustration and a
low-memory fallback when factor elimination has a wide event-count graph.
"""
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply

from hetero_benchmark import tail_measures


def exact_event_vectors(vecs, rates, caps, term=3.0, units=None):
    caps = np.asarray(caps, dtype=int)
    units = np.ones_like(caps) if units is None else np.asarray(units, dtype=int)
    vecs = np.asarray(vecs, dtype=int)
    rates = np.asarray(rates, dtype=float)
    n = len(caps)
    shape = tuple((caps + 1).tolist())
    nstate = int(np.prod(shape))
    states = np.indices(shape, dtype=np.int16).reshape(n, -1).T
    flat = np.arange(nstate, dtype=np.int64)
    strides = np.asarray([int(np.prod(shape[i + 1:])) for i in range(n)], dtype=np.int64)
    rows = np.empty((len(rates), nstate), dtype=np.int64)
    data = np.broadcast_to(rates[:, None], (len(rates), nstate)).copy()
    for e, v in enumerate(vecs):
        next_states = np.minimum(states + v[None, :], caps[None, :])
        rows[e] = next_states @ strides
    row = np.concatenate((rows.ravel(), flat))
    col = np.tile(flat, len(rates) + 1)
    dat = np.concatenate((data.ravel(), np.full(nstate, -rates.sum())))
    Q = coo_matrix((dat, (row, col)), shape=(nstate, nstate)).tocsc()
    p0 = np.zeros(nstate); p0[0] = 1.0
    start = time.perf_counter()
    joint = expm_multiply(term * Q, p0)
    elapsed = time.perf_counter() - start
    loss = states @ units
    max_loss = int(caps @ units)
    p = np.bincount(loss, weights=joint, minlength=max_loss + 1)
    W = np.vstack([np.bincount(loss, weights=joint * states[:, i] * units[i],
                               minlength=max_loss + 1) for i in range(n)])
    var, tv, alloc = tail_measures(p, W)
    p2 = float(joint[(states == caps[None, :]).sum(axis=1) >= 2].sum())
    return dict(p=p, W=W, var=var, tv=tv, alloc=alloc, p2=p2,
                mass=float(joint.sum()), elapsed=elapsed, states=nstate,
                nonzeros=Q.nnz)
