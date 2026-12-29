"""One-ebit ratios at large n (log-space multiplicities), for the numbers quoted at n = 1800."""
import math
import numpy as np

def errors_log(gaps, n, m, width_sd=14):
    e = np.zeros(1); lm = np.zeros(1); S = 0.0; V = 0.0
    for gap in gaps:
        p = 1.0 / (1.0 + math.exp(-gap))
        k = np.arange(n + 1)
        ee = -(n - k) * math.log(p) - k * math.log(1 - p)
        ll = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
        e = (e[:, None] + ee[None, :]).ravel(); lm = (lm[:, None] + ll[None, :]).ravel()
        S += -n * (p * math.log(p) + (1 - p) * math.log(1 - p)); V += n * p * (1 - p) * gap ** 2
    keep = np.abs(e - S) < width_sd * math.sqrt(V)
    e, lm = e[keep], lm[keep]
    o = np.argsort(e, kind="stable"); e, lm = e[o], lm[o]
    mult = np.exp(lm - S)
    val_a = np.exp(S - e); end_a = np.cumsum(mult)
    val_b = val_a / m; end_b = np.cumsum(mult * m)
    ends = np.union1d(end_a, end_b)
    w = np.diff(np.concatenate([[0.0], ends]))
    ia = np.searchsorted(end_a, ends); ib = np.searchsorted(end_b, ends)
    a = np.where(ia < len(val_a), val_a[np.minimum(ia, len(val_a) - 1)], 0.0)
    b = val_b[np.minimum(ib, len(val_b) - 1)]
    one = float(np.sum(np.abs(a - b) * w))
    f = 1.0 - float(np.sum((np.sqrt(a) - np.sqrt(b)) ** 2 * w)) / 2.0
    return one, 2.0 * math.sqrt(max(0.0, 1.0 - f * f)), float(np.sum(a * w))

a2 = math.log(2)
for name, a1 in (("golden", a2 * (1 + math.sqrt(5)) / 2), ("sqrt2", a2 * math.sqrt(2))):
    for n in (400, 1800):
        one, two, mass = errors_log((a1, a2), n, 2)
        C = sum(n * g * g * math.exp(-g) / (1 + math.exp(-g)) ** 2 for g in (a1, a2))
        print(name, n, "one %.4f two %.4f mass %.8f" % (one / (a2 * math.sqrt(2 / (math.pi * C))), two / (a2 / math.sqrt(C)), mass))
    if name == "golden":
        from two_sided import errors
        o, t = errors((a1, a2), 400, 2)
        C = sum(400 * g * g * math.exp(-g) / (1 + math.exp(-g)) ** 2 for g in (a1, a2))
        print("check against two_sided.py at 400: one %.4f two %.4f" % (o / (a2 * math.sqrt(2 / (math.pi * C))), t / (a2 / math.sqrt(C))))
