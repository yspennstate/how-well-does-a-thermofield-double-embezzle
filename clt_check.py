"""Check  error(1 -> m)  ~  log(m) * sqrt(2/(pi*C))  for spectra that are not evenly spaced.

C = variance of the surprisal -log(eigenvalue) = heat capacity of the thermal state.
rank r = number of rationally independent level spacings.
"""
import math
from embez import levels, error


def product(specs):
    out = [(0.0, 1)]
    for s in specs:
        out = [(x + y, p * q) for x, p in out for y, q in s]
    out.sort(key=lambda t: -t[0])
    return out


def var_surprisal(n, lam):
    p = lam / (1 + lam)
    return n * p * (1 - p) * math.log(lam) ** 2


if __name__ == "__main__":
    base = 0.5
    alphas = [1.0, (1 + 5 ** 0.5) / 2, math.sqrt(7), math.pi / 1.3]
    for rank, sizes in ((2, (50, 100, 200, 400)), (3, (20, 40, 80, 130))):
        print("rank", rank)
        for n in sizes:
            lams = [base ** a for a in alphas[:rank]]
            spec = product([levels(n, lam) for lam in lams])
            C = sum(var_surprisal(n, lam) for lam in lams)
            row = []
            for m in (2, 3):
                pred = math.log(m) * math.sqrt(2 / (math.pi * C))
                row.append(f"m={m} ratio={error(spec, m) / pred:.4f}")
            print(f"  n={n} C={C:.1f} " + "  ".join(row), flush=True)
