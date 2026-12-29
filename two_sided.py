"""Exact finite-size two-sided (pure state) and one-sided embezzlement errors for products of qubit pairs.

Both sorted spectra are walked together with their multiplicities, so no large vector is built.
"""
import math

import numpy as np


def levels(gaps, n):
    """Distinct eigenvalues (as minus logs) and multiplicities of n copies of each two-level system."""
    e = np.zeros(1)
    mult = np.ones(1)
    for gap in gaps:
        p = 1.0 / (1.0 + math.exp(-gap))
        k = np.arange(n + 1)
        ee = -(n - k) * math.log(p) - k * math.log(1 - p)
        mm = np.array([math.comb(n, int(i)) for i in k], dtype=float)
        e = (e[:, None] + ee[None, :]).ravel()
        mult = (mult[:, None] * mm[None, :]).ravel()
    order = np.argsort(e, kind="stable")
    return e[order], mult[order]


def errors(gaps, n, m):
    """One-sided L1 error and two-sided trace distance for borrowing log m nats."""
    e, mult = levels(gaps, n)
    val_a = np.exp(-e)
    end_a = np.cumsum(mult)
    val_b = np.exp(-e) / m
    end_b = np.cumsum(mult * m)
    ends = np.union1d(end_a, end_b)
    width = np.diff(np.concatenate([[0.0], ends]))
    ia = np.searchsorted(end_a, ends, side="left")
    ib = np.searchsorted(end_b, ends, side="left")
    a = np.where(ia < len(val_a), val_a[np.minimum(ia, len(val_a) - 1)], 0.0)
    b = val_b[np.minimum(ib, len(val_b) - 1)]
    one = float(np.sum(np.abs(a - b) * width))
    hell = float(np.sum((np.sqrt(a) - np.sqrt(b)) ** 2 * width))
    f = 1.0 - hell / 2.0
    two = 2.0 * math.sqrt(max(0.0, 1.0 - f * f))
    return one, two


def capacity(gaps, n):
    return sum(n * gap ** 2 * math.exp(-gap) / (1 + math.exp(-gap)) ** 2 for gap in gaps)


if __name__ == "__main__":
    print("three incommensurate gaps, one ebit")
    gaps = (1.0, math.sqrt(2), math.sqrt(5) / 1.3)
    for n in (15, 30, 60, 100):
        one, two = errors(gaps, n, 2)
        c = capacity(gaps, n)
        print("n=%3d C=%7.2f  one/(log2 sqrt(2/(pi C)))=%.4f  two/(log2/sqrt C)=%.4f"
              % (n, c, one / (math.log(2) * math.sqrt(2 / (math.pi * c))), two / (math.log(2) / math.sqrt(c))))
    print("one gap L: limit F = cosh((L-2t)/4)/cosh(L/4), t = log m mod L")
    for gap in (1.0, 2.0, 4.0):
        for m in (2, 3, 5):
            t = math.log(m) % gap
            f = math.cosh((gap - 2 * t) / 4) / math.cosh(gap / 4)
            want = 2 * math.sqrt(1 - f * f)
            got = [errors((gap,), n, m)[1] for n in (250, 1000)]
            print("L=%.0f m=%d  n=250 %.4f  n=1000 %.4f  formula %.4f  worst 2tanh(L/4)=%.4f"
                  % (gap, m, got[0], got[1], want, 2 * math.tanh(gap / 4)))
