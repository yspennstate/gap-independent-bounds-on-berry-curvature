"""Three parameters: sum_j of the integral of |B_j| over a ball, against the bound 8 pi N_D R; and the group bound."""
import io
import math

import numpy as np

from tikzplot import Plot

rng = np.random.default_rng(21)
PI = math.pi


def herm(D):
    X = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
    return (X + X.conj().T) / 2


def directions(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = PI * (1 + 5 ** 0.5) * k
    s = np.sqrt(1 - z * z)
    return np.stack((s * np.cos(phi), s * np.sin(phi), z), axis=1)


def ball_integral(A, Bs, radii, ndir=4000, per=60):
    """cumulative int_{|p|<R} sum_j |curvature vector of band j| d^3p."""
    U = directions(ndir)
    edges = [0.0] + list(radii)
    out, total = [], 0.0
    D = A.shape[0]
    for lo, hi in zip(edges, edges[1:]):
        r = lo + (np.arange(per) + 0.5) * (hi - lo) / per
        for s in range(0, per, 10):
            rr = r[s:s + 10]
            p = rr[:, None, None] * U[None, :, :]
            H = A + sum(p[..., i, None, None] * Bs[i] for i in range(3))
            E, V = np.linalg.eigh(H)
            M = [V.conj().swapaxes(-1, -2) @ B @ V for B in Bs]
            gap = E[..., :, None] - E[..., None, :] + np.eye(D)
            a = [m / gap * (1 - np.eye(D)) for m in M]
            comp = [2 * np.einsum("...kj,...kj->...j", a[i].conj(), a[k]).imag for i, k in ((1, 2), (2, 0), (0, 1))]
            norm = np.sqrt(sum(c ** 2 for c in comp)).sum(axis=-1)
            total += float((norm.mean(axis=1) * 4 * PI * rr ** 2).sum() * (hi - lo) / per)
        out.append(total)
    return out


lines = []
radii = [0.5, 1, 2, 3, 4, 6, 8]
sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.diag([1.0, -1.0]).astype(complex)
weyl = ball_integral(np.zeros((2, 2), complex), [sx, sy, sz], radii, 600, 40)
lines.append("Weyl cone p.sigma, integral / (pi R): " + ", ".join("%.3f" % (v / (PI * R)) for v, R in zip(weyl, radii)))
P = Plot((0, 8), (0, 12), xlabel=r"radius $R$", ylabel=r"$\int_{|p|<R}\sum_j|B_j|\;/\;(\pi N_DR)$",
         xticks=[0, 2, 4, 6, 8], yticks=[0, 2, 4, 6, 8])
P.line([0, 8], [8, 8], "grey", "dashed", label="bound $8$")
P.line(radii, [v / (PI * R) for v, R in zip(weyl, radii)], "black", "very thick", label=r"Weyl cone, $D=2$")
for D, col in ((3, "static"), (4, "pulse")):
    N = D * (D - 1) * (2 * D - 1) // 6
    best = None
    for trial in range(3):
        vals = ball_integral(herm(D), [herm(D) for _ in range(3)], radii, 3000, 60)
        rel = [v / (PI * N * R) for v, R in zip(vals, radii)]
        assert max(rel) < 8, rel
        lines.append("random three-parameter D=%d: integral / (pi N_D R) = " % D + ", ".join("%.3f" % v for v in rel))
        P.line(radii, rel, col, "thick", label=r"random, $D=%d$" % D if trial == 0 else None)
open("figs/weyl.tex", "w", newline="\n").write(P.render(legend_at="ne"))
print("\n".join(lines))
open("numbers_weyl.txt", "w", newline="\n").write("\n".join(lines) + "\n")
