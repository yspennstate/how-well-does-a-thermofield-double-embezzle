"""Predicted ratio for two spacings from the resonances of the characteristic function (no fitted parameter)."""
import math

import numpy as np

from two_spacings import ratio


def predicted(gaps, n, m=2, points=2 ** 18, cut=90):
    a1, a2 = gaps
    q = [1 - 1.0 / (1.0 + math.exp(-a)) for a in gaps]
    pq = [x * (1 - x) for x in q]
    v = pq[0] * a1 ** 2 + pq[1] * a2 ** 2
    c = sum(-n * math.log(1 - x) for x in q)
    mu = c + n * (q[0] * a1 + q[1] * a2)
    tau = pq[0] * pq[1] * a2 ** 2 / v
    k = np.arange(1, int(cut * math.sqrt(n)) + 1)
    theta = 2 * math.pi * (k * a1 / a2 - np.round(k * a1 / a2))
    damp = np.exp(-0.5 * n * theta ** 2 * tau)
    keep = damp > 1e-12
    k, theta, damp = k[keep], theta[keep], damp[keep]
    xi_star = 2 * math.pi * k / a2
    t0 = -pq[0] * a1 * theta / v
    xi = xi_star + t0
    coef = damp / (1 - 1j * xi)
    shift = math.log(m)
    # the normal average by the midpoint rule on [-9, 9]
    z = -9 + 18 * (np.arange(points) + 0.5) / points
    weight = np.exp(-z * z / 2)
    weight /= weight.sum()
    s = mu + z * math.sqrt(n * v)
    diff = np.zeros(points)
    for i in range(0, points, 2000):
        part = s[i:i + 2000, None]
        total = 0.0
        for sign, x in ((1.0, part), (-1.0, part - shift)):
            phase = xi_star * (c - x) + n * q[0] * theta + t0 * (mu - x)
            total = total + sign * 2 * np.real(np.exp(1j * phase) @ coef)
        diff[i:i + 2000] = total
    d = -z * shift / math.sqrt(n * v) + diff
    return float(weight @ np.abs(d) / (weight @ np.abs(z * shift / math.sqrt(n * v)))), len(k)


if __name__ == "__main__":
    golden = (1 + math.sqrt(5)) / 2
    for name, gaps in (("golden", (1.0, golden)), ("sqrt2", (1.0, math.sqrt(2))), ("near 3/2", (1.0, 1.5 + math.pi / 1000))):
        print(name)
        for n in (100, 260, 680, 1100):
            exact, _ = ratio(gaps, n)
            pred, terms = predicted(gaps, n)
            print("  n=%5d  exact %.4f  predicted %.4f  (%d resonances)" % (n, exact, pred, terms), flush=True)
