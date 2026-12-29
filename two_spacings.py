"""One-ebit one-sided error for two species of qubit pairs, against |log 2| sqrt(2/(pi C)).

Ranks are counted in units of 4^n and eigenvalues rescaled by 4^n, so n up to several thousand stays in floats.
"""
import math

import numpy as np


def species(gap, n):
    p = 1.0 / (1.0 + math.exp(-gap))
    k = np.arange(n + 1)
    energy = -(n - k) * math.log(p) - k * math.log(1 - p)
    lg = math.lgamma
    logc = np.array([lg(n + 1) - lg(i + 1) - lg(n - i + 1) for i in range(n + 1)]) - n * math.log(2)
    prob = np.exp(logc + n * math.log(2) - energy)
    keep = prob > 1e-18
    return energy[keep], logc[keep]


def ratio(gaps, n, m=2):
    (e1, c1), (e2, c2) = species(gaps[0], n), species(gaps[1], n)
    energy = (e1[:, None] + e2[None, :]).ravel()
    logc = (c1[:, None] + c2[None, :]).ravel()
    order = np.argsort(energy, kind="stable")
    energy, logc = energy[order], logc[order]
    count = np.exp(logc)                       # multiplicity / 4^n
    value = np.exp(2 * n * math.log(2) - energy)  # eigenvalue * 4^n
    end = np.cumsum(count)
    ends = np.union1d(end, end * m)
    width = np.diff(np.concatenate([[0.0], ends]))
    ia = np.searchsorted(end, ends, side="left")
    ib = np.searchsorted(end * m, ends, side="left")
    a = np.where(ia < len(value), value[np.minimum(ia, len(value) - 1)], 0.0)
    b = value[np.minimum(ib, len(value) - 1)] / m
    err = float(np.sum(np.abs(a - b) * width))
    cap = sum(n * g ** 2 * math.exp(-g) / (1 + math.exp(-g)) ** 2 for g in gaps)
    return err / (math.log(m) * math.sqrt(2 / (math.pi * cap))), float(np.sum(a * width))


if __name__ == "__main__":
    golden = (1 + math.sqrt(5)) / 2
    for name, gaps in (("golden", (1.0, golden)), ("sqrt2", (1.0, math.sqrt(2))), ("near 3/2", (1.0, 1.5 + math.pi / 1000))):
        print(name)
        for n in (60, 100, 160, 260, 420, 680, 1100):
            r, mass = ratio(gaps, n)
            print("  n=%5d  ratio %.4f  mass %.6f" % (n, r, mass), flush=True)
