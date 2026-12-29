"""All figures of the paper. Run:  python figures.py [name ...]   (no names = all)

Exact computations of the error  min_U || rho x mu - U (rho x nu) U* ||_1  from spectra given as
lists of (log eigenvalue, multiplicity).
"""
import math
import random
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from embez import levels, tensor, l1_sorted, error, predicted

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.figsize": (6.4, 3.6), "figure.dpi": 100, "savefig.bbox": "tight"})
C1, C2, C3, C4 = "#2563a8", "#c2571a", "#2f7d4f", "#7b4ea3"
LAM = 0.3
ALPHAS = [1.0, (1 + 5 ** 0.5) / 2, math.sqrt(7)]


def save(name):
    plt.savefig(OUT / f"{name}.pdf")
    plt.close("all")
    print("wrote", name, flush=True)


def product(specs):
    out = [(0.0, 1)]
    for s in specs:
        out = [(x + y, p * q) for x, p in out for y, q in s]
    out.sort(key=lambda t: -t[0])
    return out


def var_site(lam):
    p = lam / (1 + lam)
    return p * (1 - p) * math.log(lam) ** 2


def three(n, base=0.5):
    lams = [base ** a for a in ALPHAS]
    return product([levels(n, x) for x in lams]), n * sum(var_site(x) for x in lams)


def density(spec, grid):
    """density of surprisal + Exp(1) on the grid."""
    e = np.array([-x for x, _ in spec])
    w = np.array([math.exp(x + math.log(c)) for x, c in spec])
    keep = w > 1e-18
    e, w = e[keep], w[keep]
    order = np.argsort(e)
    e, w = e[order], w[order]
    out = np.zeros_like(grid)
    acc, last, j = 0.0, grid[0], 0
    while j < len(e) and e[j] <= grid[0]:
        acc += w[j] * math.exp(-(grid[0] - e[j]))
        j += 1
    for i, s in enumerate(grid):
        acc *= math.exp(-(s - last))
        while j < len(e) and e[j] <= s:
            acc += w[j] * math.exp(-(s - e[j]))
            j += 1
        out[i] = acc
        last = s
    return out


def moments(spec):
    m = sum(-x * math.exp(x + math.log(c)) for x, c in spec)
    v = sum((x + m) ** 2 * math.exp(x + math.log(c)) for x, c in spec)
    return m, v


# ---------------------------------------------------------------- drawings
def box(ax, x, y, w, h, text, fc="#eef3fa"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="#345"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center")


def schematic():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.2, 5)
    for x, who in ((0.3, "Alice"), (6.9, "Bob")):
        ax.text(x + 1.4, 4.7, who, ha="center", fontsize=12)
        box(ax, x, 2.8, 2.8, 1.1, "one side of the\nthermofield double")
        box(ax, x, 1.0, 2.8, 0.9, "qubit in |0>", fc="#fbefe6")
        box(ax, x + 0.5, 0.0, 1.8, 0.6, "local unitary", fc="#eee")
    ax.plot([3.15, 6.85], [3.35, 3.35], color=C1, lw=2)
    ax.text(5, 3.55, "shared entanglement", ha="center", color=C1)
    ax.plot([3.15, 6.85], [1.45, 1.45], color=C2, lw=2, ls="--")
    ax.text(5, 1.62, "new entangled\npair (wanted)", ha="center", va="bottom", color=C2)
    save("schematic")


def staircase():
    spec = levels(3, LAM)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    def flat(s):
        return np.concatenate([[math.exp(x)] * c for x, c in s])
    a = flat(tensor(spec, [1.0])); b = flat(tensor(spec, [0.5, 0.5]))
    a = np.concatenate([a, np.zeros(len(b) - len(a))])
    k = np.arange(len(b))
    axs[0].step(k, a, where="post", color=C1, label="with |0><0|")
    axs[0].step(k, b, where="post", color=C2, label="with I/2")
    axs[0].fill_between(k, a, b, step="post", color="#999", alpha=0.3)
    axs[0].set_xlabel("index"); axs[0].set_ylabel("eigenvalue"); axs[0].legend(frameon=False)
    grid = np.linspace(0, 7, 900)
    g = density(spec, grid); h = density([(x - math.log(2), 2 * c) for x, c in spec], grid)
    axs[1].plot(grid, g, color=C1); axs[1].plot(grid, h, color=C2)
    axs[1].fill_between(grid, g, h, color="#999", alpha=0.3)
    axs[1].set_xlabel("s")
    save("staircase")


def circuit():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    n = 3
    states = [format(i, "03b") + "0" for i in range(8)] + [format(i, "03b") + "1" for i in range(8)]
    w = lambda s: s[:3].count("1") + (10 if s[3] == "1" else 0)
    src = sorted([s for s in states if s[3] == "0"], key=w) + [s for s in states if s[3] == "1"]
    dst = sorted(states, key=lambda s: (s[:3].count("1"), s[3]))
    order = sorted(states)
    # the k-th largest eigenvalue of the source is sent to the k-th largest of the target
    for s, t in zip(src, dst):
        ax.plot([0, 1], [-order.index(s), -order.index(t)], color=C1 if s[3] == "0" else "#bbb", lw=1)
    for k, s in enumerate(order):
        ax.text(-0.03, -k, s[:3] + " " + s[3], ha="right", va="center", family="monospace", fontsize=7)
        ax.text(1.03, -k, s[:3] + " " + s[3], ha="left", va="center", family="monospace", fontsize=7)
    ax.axis("off"); ax.set_xlim(-0.25, 1.25)
    ax.set_title("the permutation of the basis states (three pairs, extra qubit) on each side", fontsize=10)
    save("circuit")


def parity():
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ax, title, marks in ((axs[0], "one pair created", [(1, 2), (2, 2)]),
                             (axs[1], "moved apart: energy unchanged", [(0, 3), (3, 1)])):
        for i in range(6):
            ax.plot([0, 5], [i, i], color="#888", lw=0.8); ax.plot([i, i], [0, 5], color="#888", lw=0.8)
        for (i, j) in marks:
            ax.add_patch(Rectangle((i + 0.05, j + 0.05), 0.9, 0.9, color=C2, alpha=0.7))
        (a, b), (c, d) = marks
        ax.plot([a + .5, c + .5, c + .5], [b + .5, b + .5, d + .5], color=C1, lw=2, ls="--")
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10)
    save("parity")


def grading():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axis("off"); ax.set_xlim(-0.2, 10.2); ax.set_ylim(0, 6)
    box(ax, 0.2, 4.4, 4.2, 1.0, "flux at a plaquette:\nconjugacy class C")
    box(ax, 5.6, 4.4, 4.2, 1.0, "charge at a vertex:\nirreducible representation r", fc="#fbefe6")
    box(ax, 0.0, 2.2, 4.6, 1.0, "its image in G/[G,G]")
    box(ax, 5.3, 2.2, 4.7, 1.0, "its character on Z(G)", fc="#fbefe6")
    box(ax, 0.9, 0.2, 8.2, 1.0, "a local operator preserves\nthe product of both over a disc", fc="#eee")
    for x in (2.3, 7.7):
        ax.annotate("", (x, 3.3), (x, 4.3), arrowprops=dict(arrowstyle="->"))
        ax.annotate("", (x, 1.3), (x, 2.1), arrowprops=dict(arrowstyle="->"))
    save("grading")


# ---------------------------------------------------------------- computations
def sawtooth():
    spec = levels(60, LAM)
    m, v = moments(spec)
    grid = np.linspace(m - 9, m + 11, 3000)
    plt.plot(grid, density(spec, grid), color=C1)
    L = -math.log(LAM)
    env = L * 0 + np.exp(-(grid - m - 1) ** 2 / (2 * (v + 1))) / math.sqrt(2 * math.pi * (v + 1))
    plt.plot(grid, env, color="#777", ls="--", label="normal envelope")
    plt.xlabel("s"); plt.ylabel("$g_n(s)$"); plt.legend(frameon=False)
    save("sawtooth")


NS = [2, 4, 6, 10, 16, 25, 40, 63, 100, 160, 250, 400, 630, 1000]


def plateau():
    data = {m: [] for m in (2, 3, 5)}
    for n in NS:
        s = levels(n, LAM)
        for m in data:
            data[m].append(error(s, m))
    for (m, d), col in zip(data.items(), (C1, C2, C3)):
        plt.semilogx(NS, d, "o-", color=col, label=f"m={m}")
        plt.axhline(predicted(LAM, m), color=col, ls="--", lw=1)
    plt.xlabel("number of pairs n"); plt.ylabel("error"); plt.legend(frameon=False)
    save("plateau")


def Fcurve():
    L = -math.log(LAM)
    t = np.linspace(0, L, 400)
    plt.plot(t, 2 * (1 + math.exp(-L) - np.exp(t - L) - np.exp(-t)) / (1 - math.exp(-L)), color="#444",
             label="$F_L(t)$")
    s = levels(600, LAM)
    ms = range(2, 41)
    plt.plot([math.log(m) % L for m in ms], [error(s, m) for m in ms], "o", color=C1, label="m=2..40, n=600")
    plt.xlabel("t = log m mod L"); plt.ylabel("error"); plt.legend(frameon=False)
    save("Fcurve")


def tanh():
    Ls = np.linspace(0.02, 8, 300)
    plt.plot(Ls, 2 * np.tanh(Ls / 4), color="#444", label="$2\\tanh(L/4)$")
    pts = []
    for lam in (0.3, 0.15, 0.05, 0.01, 0.002, 0.0005):
        p = lam / (1 + lam)
        n = int(max(400, 30 / (p * (1 - p) * math.log(lam) ** 2)))  # capacity at least 30
        s = levels(n, lam)
        pts.append((-math.log(lam), max(error(s, m) for m in range(2, 40))))
    plt.plot(*zip(*pts), "o", color=C1, label="largest error over m<40, computed")
    plt.axhline(2, color="#aaa", lw=1)
    plt.xlabel("$L=\\beta\\Delta$"); plt.ylabel("worst error"); plt.legend(frameon=False)
    save("tanh")


def badset():
    base = 0.5
    xi = np.linspace(0, 400, 120000)
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.0), sharex=True)
    for ax, k, title in ((axs[0], 3, "three spacings"), (axs[1], 2, "two spacings")):
        a = [-math.log(base ** al) for al in ALPHAS[:k]]
        mod = np.ones_like(xi)
        for aj in a:
            p = math.exp(-aj) / (1 + math.exp(-aj))
            mod *= np.abs(1 - p + p * np.exp(1j * xi * aj))
        ax.semilogy(xi[1:], np.maximum(mod[1:] ** 40, 1e-30), color=C1, lw=0.6)
        ax.set_ylim(1e-12, 2); ax.set_title(title, fontsize=10)
    axs[1].set_xlabel("$\\xi$")
    save("badset")


def smoothg():
    spec, C = three(30)
    m, v = moments(spec)
    grid = np.linspace(m - 12, m + 14, 3000)
    plt.plot(grid, density(spec, grid), color=C1)
    plt.plot(grid, np.exp(-(grid - m - 1) ** 2 / (2 * (v + 1))) / math.sqrt(2 * math.pi * (v + 1)),
             color="#777", ls="--", label="normal density")
    plt.xlabel("s"); plt.ylabel("$g_n(s)$"); plt.legend(frameon=False)
    save("smoothg")


def ratio():
    base = 0.5
    for k, sizes, col, lab in ((3, [5, 8, 12, 18, 27, 40, 60], C1, "three spacings"),
                               (2, [5, 10, 20, 40, 80, 160, 320, 500], C2, "two spacings")):
        lams = [base ** a for a in ALPHAS[:k]]
        xs, ys = [], []
        for n in sizes:
            spec = product([levels(n, x) for x in lams])
            C = n * sum(var_site(x) for x in lams)
            ys.append(error(spec, 3) / (math.log(3) * math.sqrt(2 / (math.pi * C))))
            xs.append(C)
            del spec
        plt.semilogx(xs, ys, "o-", color=col, label=lab)
    plt.axhline(1, color="#444", lw=1)
    plt.xlabel("capacity C"); plt.ylabel("error / formula  (m=3)"); plt.legend(frameon=False)
    save("ratio")


def loglog():
    xs, ys = [], []
    for n in (3, 5, 8, 12, 18, 27, 40, 60, 85):
        spec, C = three(n)
        xs.append(C); ys.append(error(spec, 2))
        del spec
    plt.loglog(xs, ys, "o-", color=C1, label="three spacings")
    plt.loglog(xs, [math.log(2) * math.sqrt(2 / (math.pi * c)) for c in xs], color="#444", ls="--",
               label="$\\log 2\\,\\sqrt{2/\\pi C}$")
    xs2, ys2 = [], []
    for n in (10, 30, 100, 300, 1000):
        xs2.append(n * var_site(0.5)); ys2.append(error(levels(n, 0.5), 3))
    plt.loglog(xs2, ys2, "s-", color=C2, label="one spacing, m=3")
    plt.xlabel("capacity C"); plt.ylabel("error"); plt.legend(frameon=False)
    save("loglog")


def blackhole():
    C = np.logspace(1, 6, 200)
    plt.loglog(C, np.log(2) * np.sqrt(2 / (np.pi * C)), color=C1)
    plt.xlabel("capacity C (order of the entropy of the black hole)"); plt.ylabel("predicted error for one ebit")
    save("blackhole")


def typemap():
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cmap = plt.get_cmap("viridis")
    done = set()
    for q in range(1, 8):
        for p in range(1, 8):
            f = Fraction(p, q)
            if f in done:
                continue
            done.add(f)
            p0, q0 = f.numerator, f.denominator
            jp = np.linspace(0.01, min(2.0, 2.0 * q0 / p0), 160)
            jv = jp * p0 / q0
            lam = np.exp(-2 * jp / q0)
            ax.scatter(jp, jv, c=cmap(lam), s=max(0.6, 8 / (p0 + q0)))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    plt.colorbar(sm, ax=ax, label="$\\lambda$ at $\\beta=1$")
    ax.set_xlabel("$J_p$"); ax.set_ylabel("$J_v$"); ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    save("typemap")


def lambdabeta():
    x = np.linspace(0, 3, 300)
    plt.plot(x, np.exp(-x), color=C1, label="$G\\neq Z/2$")
    plt.plot(x, np.exp(-2 * x), color=C2, label="toric code")
    plt.xlabel("$\\beta J$"); plt.ylabel("$\\lambda$"); plt.legend(frameon=False)
    save("lambdabeta")


def toric():
    for par, col, lab, lam in ((False, C1, "all excitation numbers", LAM), (True, C2, "even numbers only", LAM ** 2)):
        d = [error(levels(n, LAM, parity=par), 3) for n in NS]
        plt.semilogx(NS, d, "o-", color=col, label=lab)
        plt.axhline(predicted(lam, 3), color=col, ls="--", lw=1)
    plt.xlabel("number of plaquettes n"); plt.ylabel("error, m=3"); plt.legend(frameon=False)
    save("toric")


def spectra():
    def flat(spec):
        pos, val, k = [], [], 0.0
        for x, c in spec:
            pos += [k + 1, k + c]; val += [math.exp(x)] * 2; k += c
        return pos, val
    plt.loglog(*flat(levels(24, 0.5)), color=C2, label="one spacing, 24 pairs")
    s, _ = three(8)
    plt.loglog(*flat(s), color=C1, label="three spacings, 8+8+8 pairs")
    plt.xlabel("index"); plt.ylabel("eigenvalue"); plt.legend(frameon=False)
    save("spectra")


def shifts():
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.4))
    for ax, spec, title in ((axs[0], levels(80, LAM), "one spacing"), (axs[1], three(30)[0], "three spacings")):
        m, _ = moments(spec)
        grid = np.linspace(m - 7, m + 9, 2500)
        g = density(spec, grid)
        h = density([(x - math.log(2), 2 * c) for x, c in spec], grid)
        ax.plot(grid, g, color=C1); ax.plot(grid, h, color=C2)
        ax.fill_between(grid, g, h, color="#999", alpha=0.3); ax.set_title(title, fontsize=10)
    fig.subplots_adjust(hspace=0.55)
    save("shifts")


def mixed():
    spec, C = three(28)
    rng = random.Random(1)
    xs, ys = [], []
    for _ in range(30):
        def rand():
            d = rng.randint(1, 5)
            w = [rng.random() ** 2 for _ in range(d)]
            t = sum(w)
            return [v / t for v in w]
        a, b = rand(), rand()
        S = lambda p: -sum(v * math.log(v) for v in p if v > 0)
        xs.append(abs(S(a) - S(b)))
        ys.append(l1_sorted(tensor(spec, a), tensor(spec, b)))
    plt.plot(xs, ys, "o", color=C1, label="30 random pairs of targets")
    t = np.linspace(0, max(xs), 50)
    plt.plot(t, t * math.sqrt(2 / (math.pi * C)), color="#444", ls="--", label="$|\\Delta S|\\sqrt{2/\\pi C}$")
    plt.xlabel("$|S(\\mu)-S(\\nu)|$"); plt.ylabel("error"); plt.legend(frameon=False)
    save("mixed")


def thermal(T, n, gaps):
    specs = [levels(n, math.exp(-g / T)) for g in gaps]
    C = sum(n * var_site(math.exp(-g / T)) for g in gaps)
    return (specs[0] if len(specs) == 1 else product(specs)), C


def temperature():
    Ts = np.linspace(0.15, 4, 30)
    one, many = [], []
    for T in Ts:
        s, _ = thermal(T, 75, [1.0]); one.append(error(s, 2))
        s, _ = thermal(T, 25, ALPHAS); many.append(error(s, 2))
        del s
    plt.plot(Ts, one, color=C2, label="75 systems, one gap")
    plt.plot(Ts, many, color=C1, label="25+25+25 systems, three gaps")
    plt.xlabel("temperature (in units of the smallest gap)"); plt.ylabel("error, one ebit")
    plt.legend(frameon=False)
    save("temperature")


def capacityT():
    Ts = np.linspace(0.08, 6, 300)
    one = [75 * var_site(math.exp(-1 / T)) for T in Ts]
    many = [sum(25 * var_site(math.exp(-g / T)) for g in ALPHAS) for T in Ts]
    plt.plot(Ts, one, color=C2, label="75 systems, one gap")
    plt.plot(Ts, many, color=C1, label="25+25+25 systems, three gaps")
    plt.xlabel("temperature"); plt.ylabel("heat capacity C"); plt.legend(frameon=False)
    save("capacityT")


def irrational():
    rs = np.linspace(1.0, 2.0, 201)
    for n, col in ((30, C2), (70, C1)):
        d = [error(product([levels(n, 0.35), levels(n, 0.35 ** r)]), 2) for r in rs]
        plt.plot(rs, d, color=col, lw=0.9, label=f"n={n} of each kind")
    plt.xlabel("$J_v/J_p$"); plt.ylabel("error, m=2"); plt.legend(frameon=False)
    save("irrational")


def experiment():
    def fid(spec):
        a = tensor(spec, [1.0]); b = tensor(spec, [0.5, 0.5])
        fa = np.concatenate([[math.exp(x)] * c for x, c in a])
        fb = np.concatenate([[math.exp(x)] * c for x, c in b])
        fa = np.concatenate([fa, np.zeros(len(fb) - len(fa))])
        return float(np.sum(np.sqrt(fa * fb))) ** 2, float(np.sum(np.abs(fa - fb)))
    ns = list(range(1, 15))
    one = [fid(levels(n, 0.6)) for n in ns]
    mix = []
    for n in ns:
        k = [(n + 2) // 3, (n + 1) // 3, n // 3]
        mix.append(fid(product([levels(j, 0.6 ** a) for j, a in zip(k, ALPHAS) if j])))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, i, lab in ((axs[0], 0, "squared fidelity"), (axs[1], 1, "one-sided error")):
        ax.plot(ns, [v[i] for v in one], "o-", color=C2, label="one angle")
        ax.plot(ns, [v[i] for v in mix], "s-", color=C1, label="three angles")
        ax.set_xlabel("pairs n"); ax.set_title(lab, fontsize=10); ax.legend(frameon=False, fontsize=8)
    print("experiment table", [(n, round(o[0], 3), round(x[0], 3)) for n, o, x in zip(ns, one, mix)])
    save("experiment")


def syk_spectrum(N, seed):
    q = N // 2
    dim = 1 << q
    idx = np.arange(dim)

    def parity_of(x):
        x = x.copy()
        for s in (16, 8, 4, 2, 1):
            x ^= x >> s
        return x & 1
    maj = []  # (flip mask, phases) : gamma|b> = phase[b] |b ^ mask>
    for k in range(q):
        low = (1 << k) - 1
        z = 1.0 - 2.0 * parity_of(idx & low)
        maj.append((1 << k, z.astype(complex)))
        maj.append((1 << k, 1j * z * (1.0 - 2.0 * ((idx >> k) & 1))))
    rng = np.random.default_rng(seed)
    H = np.zeros((dim, dim), dtype=np.complex64)
    scale = math.sqrt(6.0 / N ** 3) / 4.0
    for comb in combinations(range(N), 4):
        mask, ph = 0, np.ones(dim, dtype=complex)
        for c in reversed(comb):
            m, p = maj[c]
            ph = ph * p[idx ^ mask]
            mask ^= m
        H[idx ^ mask, idx] += (rng.standard_normal() * scale * 4.0) * ph
    even = idx[parity_of(idx) == 0]
    odd = idx[parity_of(idx) == 1]
    ev = [np.linalg.eigvalsh(H[np.ix_(sec, sec)].astype(complex)) for sec in (even, odd)]
    return np.sort(np.concatenate(ev))


def syk():
    E = syk_spectrum(22, 7)
    betas = np.linspace(0.3, 14, 40)
    Cs, err = [], []
    for b in betas:
        x = -b * (E - E[0])
        x -= math.log(np.sum(np.exp(x)))
        w = np.exp(x)
        C = float(np.sum(w * x * x) - np.sum(w * x) ** 2)
        spec = [(float(v), 1) for v in x]
        Cs.append(C); err.append(error(spec, 2))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    axs[0].hist(E, bins=60, color=C1); axs[0].set_xlabel("energy"); axs[0].set_title("spectrum, N=22", fontsize=10)
    axs[1].plot(betas, err, "o", ms=3, color=C1, label="exact")
    axs[1].plot(betas, [math.log(2) * math.sqrt(2 / (math.pi * c)) for c in Cs], color="#444", label="formula")
    axs[1].set_xlabel("$\\beta$"); axs[1].set_ylim(0, 1.2); axs[1].legend(frameon=False)
    print("syk C range", min(Cs), max(Cs), "ratio at beta", [(round(float(b), 1), round(e / (math.log(2) * math.sqrt(2 / (math.pi * c))), 2)) for b, e, c in list(zip(betas, err, Cs))[::6]])
    save("syk")


ALL = [schematic, staircase, circuit, parity, grading, sawtooth, plateau, Fcurve, tanh, badset, smoothg,
       ratio, loglog, blackhole, typemap, lambdabeta, toric, spectra, shifts, mixed, temperature,
       capacityT, irrational, experiment, syk]

def twosided():
    from two_sided import errors, capacity
    L = 2.0
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    t = np.linspace(0, L, 400)
    ov = np.cosh((L - 2 * t) / 4) / np.cosh(L / 4)
    one = 2 * (1 + np.exp(-L) - np.exp(t - L) - np.exp(-t)) / (1 - np.exp(-L))
    a.plot(t, 2 * np.sqrt(1 - ov ** 2), color="#1f4e8c", label="two-sided")
    a.plot(t, one, color="#c0504d", label="one-sided")
    pts = [(math.log(m) % L,) + errors((L,), 600, m) for m in range(2, 24)]
    a.plot([p[0] for p in pts], [p[2] for p in pts], "o", ms=3.5, color="#1f4e8c")
    a.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=3.5, color="#c0504d")
    a.axhline(2 * math.tanh(L / 4), ls="--", lw=0.8, color="gray")
    a.set_xlabel("t = log m modulo L")
    a.set_ylabel("error")
    a.legend(fontsize=8, loc="lower center")
    gaps = (1.0, math.sqrt(2), math.sqrt(5) / 1.3)
    ns = [8, 12, 16, 24, 32, 48, 64, 80, 100]
    res = [(capacity(gaps, n),) + errors(gaps, n, 2) for n in ns]
    b.semilogx([r[0] for r in res], [r[2] * math.sqrt(r[0]) / math.log(2) for r in res], "o-", ms=3.5,
               color="#1f4e8c", label="two-sided / (log 2 / sqrt C)")
    b.semilogx([r[0] for r in res], [r[1] / (math.log(2) * math.sqrt(2 / (math.pi * r[0]))) for r in res],
               "o-", ms=3.5, color="#c0504d", label="one-sided / (log 2 sqrt(2/(pi C)))")
    b.axhline(1.0, ls="--", lw=0.8, color="gray")
    b.set_xlabel("heat capacity C")
    b.set_ylabel("ratio")
    b.legend(fontsize=7)
    fig.tight_layout()
    save("twosided")


ALL.append(twosided)

def twospacings():
    from two_spacings import ratio
    from resonance import predicted
    golden = (1 + math.sqrt(5)) / 2
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    exact_n = [60, 100, 160, 260, 420, 680, 1100]
    line_n = [60, 80, 100, 130, 160, 205, 260, 330, 420, 535, 680, 865, 1100]
    for label, gaps, color in (("spacings 1 and golden ratio", (1.0, golden), "#1f4e8c"),
                               ("spacings 1 and sqrt 2", (1.0, math.sqrt(2)), "#c0504d")):
        ax.semilogx(line_n, [predicted(gaps, n)[0] for n in line_n], color=color, lw=1, label=label + ", formula")
        ax.semilogx(exact_n, [ratio(gaps, n)[0] for n in exact_n], "o", ms=4, color=color, label=label + ", exact")
    ax.axhline(1.0, ls="--", lw=0.8, color="gray")
    ax.set_ylim(0.97, 1.3)
    ax.set_xlabel("n (copies of each two-level system)")
    ax.set_ylabel("error / three-spacing law")
    ax.legend(fontsize=7, loc="lower left")
    save("twospacings")


ALL.append(twospacings)

if __name__ == "__main__":
    names = sys.argv[1:]
    for f in ALL:
        if not names or f.__name__ in names:
            f()
