"""Exact finite-size embezzlement error for thermal (TFD) states of commuting models.

A thermal state of n independent two-level excitations has eigenvalues w_k (k = number of
excitations) with multiplicity C(n,k).  The best local-unitary error for turning
rho (x) phi into rho (x) psi is the L1 distance between the two spectra sorted in decreasing
order.  Both spectra are step functions, so the distance is exact: walk the two lists of
(value, multiplicity) together.
"""
import math
from itertools import accumulate


def levels(n, lam1, lam2=None, n2=0, parity=False):
    """(log weight, multiplicity) for n excitations of ratio lam1 (and n2 of ratio lam2).
    parity=True keeps only even numbers of each species (closed surface: anyons in pairs)."""
    def species(N, lam):
        out = []
        c = 1
        for k in range(N + 1):
            if not parity or k % 2 == 0:
                out.append((k * math.log(lam), c))
            c = c * (N - k) // (k + 1)
        return out
    a = species(n, lam1)
    if n2:
        b = species(n2, lam2)
        a = [(x + y, p * q) for x, p in a for y, q in b]
    a.sort(key=lambda t: -t[0])
    # normalise
    top = max(x + math.log(c) for x, c in a)
    Z = top + math.log(sum(math.exp(x + math.log(c) - top) for x, c in a))
    return [(x - Z, c) for x, c in a]


def tensor(spec, target):
    """spectrum of rho (x) diag(target)."""
    out = []
    for p in target:
        if p > 0:
            out.extend((x + math.log(p), c) for x, c in spec)
    out.sort(key=lambda t: -t[0])
    return out


def l1_sorted(a, b):
    """L1 distance between two decreasing spectra given as (log value, multiplicity)."""
    i = j = 0
    ra = a[0][1]
    rb = b[0][1]
    total = 0.0
    while i < len(a) or j < len(b):
        va = a[i][0] if i < len(a) else -math.inf
        vb = b[j][0] if j < len(b) else -math.inf
        if i < len(a) and j < len(b):
            step = ra if ra < rb else rb
        elif i < len(a):
            step = ra
        else:
            step = rb
        hi, lo = (va, vb) if va >= vb else (vb, va)
        if hi > lo:
            d = 1.0 if lo == -math.inf else -math.expm1(lo - hi)
            if d > 0:
                e = math.log(step) + hi + math.log(d)
                if e > -60:
                    total += math.exp(e)
        if i < len(a):
            ra -= step
            if ra == 0:
                i += 1
                ra = a[i][1] if i < len(a) else 0
        if j < len(b):
            rb -= step
            if rb == 0:
                j += 1
                rb = b[j][1] if j < len(b) else 0
    return total


def error(spec, m):
    """best error for  pure  ->  maximally entangled of rank m."""
    return l1_sorted(tensor(spec, [1.0]), tensor(spec, [1.0 / m] * m))


def predicted(lam, m):
    """flow-of-weights value for a type III_lam factor and the periodic state."""
    L = -math.log(lam)
    t = math.log(m) % L
    return 2 * (1 + lam - lam * math.exp(t) - math.exp(-t)) / (1 - lam)


if __name__ == "__main__":
    lam = 0.3
    for n in (20, 80, 320, 1280):
        s = levels(n, lam)
        print(n, *[f"m={m}: {error(s, m):.4f}/{predicted(lam, m):.4f}" for m in (2, 3, 5)])
    print("closed surface (pairs only), expect ratio lam**2")
    for n in (20, 80, 320, 1280):
        s = levels(n, lam, parity=True)
        print(n, *[f"m={m}: {error(s, m):.4f}/{predicted(lam**2, m):.4f}" for m in (2, 3, 5)])
    print("kappa_max predicted", 2 * (1 - math.sqrt(lam)) / (1 + math.sqrt(lam)))
