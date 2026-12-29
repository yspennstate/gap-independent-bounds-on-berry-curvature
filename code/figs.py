"""Figures and numbers of the paper on Berry curvature and quantum volume.  Run: python figs.py"""
import itertools
import math
import os

import numpy as np
import pymupdf

from tikzplot import Plot
from zeros import det_krylov as krylov, real_zeros

os.makedirs("figs", exist_ok=True)
rng = np.random.default_rng(12)
numbers = []
PI = math.pi
NAMES = ["static", "pulse", "green", "orange", "violet"]


def save(name, P, **kw):
    open("figs/%s.tex" % name, "w", newline="\n").write(P.render(**kw) if isinstance(P, Plot) else P)


def note(s):
    numbers.append(s)
    print(s, flush=True)


def herm(D):
    X = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
    return (X + X.conj().T) / 2


def cvec(n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def omega_g(H, B, C):
    """curvature and metric of every band at the points H[...]; derivatives of H are B and C."""
    E, V = np.linalg.eigh(H)
    Bv = V.conj().swapaxes(-1, -2) @ B @ V
    Cv = V.conj().swapaxes(-1, -2) @ C @ V
    D = E.shape[-1]
    gap = E[..., :, None] - E[..., None, :] + np.eye(D)
    a = Bv / gap * (1 - np.eye(D))
    b = Cv / gap * (1 - np.eye(D))
    # column j of a is (up to sign) the derivative of v_j along x
    ab = np.einsum("...kj,...kj->...j", a.conj(), b)
    gxx = np.einsum("...kj,...kj->...j", a.conj(), a).real
    gyy = np.einsum("...kj,...kj->...j", b.conj(), b).real
    return 2 * ab.imag, gxx, gyy, ab.real


def heat(Z, xlim, ylim, name, vmax, w=5.2, h=5.2, xlabel=r"$x$", ylabel=r"$y$", ticks=None, lines=(), dots=()):
    """Z[i, k] at x_i, y_k; white 0, blue positive, red negative, square root scale."""
    n, m = Z.shape
    level = np.sqrt(np.minimum(1.0, np.abs(Z) / vmax))[:, :, None]
    colour = np.where(Z[:, :, None] > 0, np.array([0, 0, 190]), np.array([205, 0, 0]))
    img = np.rint(255 + level * (colour - 255)).astype(np.uint8)
    img = img.transpose(1, 0, 2)[::-1]
    r = max(1, 540 // n)
    img = np.ascontiguousarray(np.repeat(np.repeat(img, r, axis=0), r, axis=1))
    pymupdf.Pixmap(pymupdf.csRGB, img.shape[1], img.shape[0], img.tobytes(), False).save("figs/%s.png" % name)
    o = [r"\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\footnotesize}]",
         r"\node[anchor=south west,inner sep=0] at (0,0) {\includegraphics[width=%.3fcm,height=%.3fcm]{figs/%s.png}};" % (w, h, name)]

    def X(x):
        return w * (x - xlim[0]) / (xlim[1] - xlim[0])

    def Y(y):
        return h * (y - ylim[0]) / (ylim[1] - ylim[0])

    o.append(r"\begin{scope}\clip (0,0) rectangle (%.3f,%.3f);" % (w, h))
    for (x0, y0, x1, y1) in lines:
        o.append(r"\draw[black!45,thin] (%.3f,%.3f) -- (%.3f,%.3f);" % (X(x0), Y(y0), X(x1), Y(y1)))
    for (x, y) in dots:
        o.append(r"\draw[black,thick] (%.3f,%.3f) circle (2.5pt);" % (X(x), Y(y)))
    o.append(r"\end{scope}")
    o.append(r"\draw (0,0) rectangle (%.3f,%.3f);" % (w, h))
    for t, lab in (ticks or [(v, "%g" % v) for v in (xlim[0], 0, xlim[1])]):
        o.append(r"\draw (%.3f,0) -- (%.3f,-0.08) node[below] {$%s$};" % (X(t), X(t), lab))
        o.append(r"\draw (0,%.3f) -- (-0.08,%.3f) node[left] {$%s$};" % (Y(t), Y(t), lab))
    o.append(r"\node[below] at (%.3f,-0.5) {%s};" % (w / 2, xlabel))
    o.append(r"\node[left] at (-0.55,%.3f) {%s};" % (h / 2, ylabel))
    o.append(r"\end{tikzpicture}")
    open("figs/%s.tex" % name, "w", newline="\n").write("\n".join(o) + "\n")


# ---- massive Dirac point
masses = [1.0, 0.4, 0.15]
k = np.linspace(-3, 3, 601)
P = Plot((-3, 3), (-5.4, 3.3), xlabel=r"$x$ \ ($y=0$)", ylabel=r"eigenvalues", xticks=[-3, -1, 0, 1, 3], yticks=[-3, 0, 3])
for m, c in zip(masses, NAMES):
    P.line(k, np.sqrt(k ** 2 + m ** 2), c, "thick", label=r"$\beta=%g$" % m)
    P.line(k, -np.sqrt(k ** 2 + m ** 2), c)
save("dirac_bands", P, legend_at="sw")
r = np.linspace(0, 2, 401)
P = Plot((0, 2), (0, 24), xlabel=r"distance $r$ from the origin", ylabel=r"$|\Omega|$", xticks=[0, 0.5, 1, 1.5, 2], yticks=[0, 6, 12, 18, 24])
for m, c in zip(masses, NAMES):
    P.line(r, m / (2 * (r ** 2 + m ** 2) ** 1.5), c, "very thick", label=r"$\beta=%g$" % m)
save("dirac_omega", P, legend_at="ne")
r = np.linspace(0, 6, 401)
P = Plot((0, 6), (0, 1.12), xlabel=r"radius $R$", ylabel=r"$\frac1\pi\int_{|p|<R}|\Omega|$", xticks=[0, 1, 2, 4, 6], yticks=[0, 0.5, 1])
for m, c in zip(masses, NAMES):
    P.line(r, 1 - m / np.sqrt(r ** 2 + m ** 2), c, "very thick", label=r"$\beta=%g$" % m)
P.line([0, 6], [1, 1], "grey", "dashed")
save("dirac_flux", P, legend_at="se")

# ---- the trace of the metric is not bounded
x = np.linspace(-1.5, 1.5, 1201)
P = Plot((-1.5, 1.5), (0, 27), xlabel=r"$x$", ylabel=r"$g_{xx}$", xticks=[-1, 0, 1], yticks=[0, 5, 10, 15, 20, 25])
for e, c in zip([0.4, 0.2, 0.1], NAMES):
    P.line(x, (e / (2 * (x ** 2 + e ** 2))) ** 2, c, "very thick", label=r"$\varepsilon=%g$" % e)
save("trace_profile", P, legend_at="nw")
e = np.logspace(-3, 0, 100)
P = Plot((1e-3, 1), (0.3, 1000), xlog=True, ylog=True, xlabel=r"coupling $\varepsilon$", ylabel=r"$\int g_{xx}\,dx=\pi/8\varepsilon$",
         xticks=[0.001, 0.01, 0.1, 1], yticks=[1, 10, 100, 1000])
P.line(e, PI / (8 * e), "pulse", "very thick")
save("trace_total", P)

# ---- the average of |p X - q Y|
c = np.linspace(-1, 1, 201)
X1, Y1 = rng.exponential(size=200000), rng.exponential(size=200000)
P = Plot((-1, 1), (0, 1.15), xlabel=r"$\cos\alpha$", ylabel=r"mean of $|\mathrm{Im}\,(\bar\xi\eta)|$", xticks=[-1, -0.5, 0, 0.5, 1], yticks=[0, 0.5, 1])
P.line(c, (1 + c ** 2) / 2, "static", "very thick", label=r"$(1+\cos^2\alpha)/2$")
P.line(c, np.abs(c), "pulse", "dashed", label=r"$|\cos\alpha|$, the signed mean")
pts = np.linspace(-1, 1, 11)
P.dots(pts, [np.abs((1 + t) / 2 * X1 - (1 - t) / 2 * Y1).mean() for t in pts], "black", 2.0, label="200000 samples")
save("density", P, legend_at="sw")


# ---- zeros for one three-band family
hist = {}
best = None
for D in (2, 3, 4):
    counts = []
    for trial in range(600):
        A, B, C, w = herm(D), herm(D), herm(D), cvec(D)
        zs = real_zeros(A, B, C, w)
        counts.append(len(zs))
        if D == 3 and (best is None or len(zs) > best[0]) and all(np.abs(p).max() < 4 for p in zs):
            best = (len(zs), A, B, C, w, zs)
    hist[D] = counts
    bound = D * (D - 1) * (2 * D - 1) // 6
    note("D=%d, 600 random families: mean number of real zeros %.3f, largest %d, bound %d" % (D, np.mean(counts), max(counts), bound))
    assert max(counts) <= bound
    P = Plot((-0.6, bound + 0.6), (0, 0.75 if D > 2 else 1.05), xlabel=r"number of real zeros", ylabel=r"fraction of families",
             xticks=list(range(0, bound + 1, 1 if bound < 8 else 2)), yticks=[0, 0.25, 0.5, 0.75] if D > 2 else [0, 0.5, 1])
    vals = list(range(bound + 1))
    P.bars(vals, [counts.count(v) / len(counts) for v in vals], 0.6, "static")
    P.vline(bound + 0.45, "pulse")
    P.text(bound + 0.4, 0.68 if D > 2 else 0.95, "bound", "east")
    save("hist%d" % D, P)

nz, A, B, C, w, zs = best
n = 220
t = np.linspace(-4, 4, n)
XX, YY = np.meshgrid(t, t, indexing="ij")
F = krylov(A, B, C, w, XX, YY)


def contour(F, t):
    seg = []
    for i in range(len(t) - 1):
        for j in range(len(t) - 1):
            q = [(t[i], t[j], F[i, j]), (t[i + 1], t[j], F[i + 1, j]), (t[i + 1], t[j + 1], F[i + 1, j + 1]), (t[i], t[j + 1], F[i, j + 1])]
            cr = []
            for (x0, y0, f0), (x1, y1, f1) in zip(q, q[1:] + q[:1]):
                if (f0 > 0) != (f1 > 0):
                    s = f0 / (f0 - f1)
                    cr.append((x0 + s * (x1 - x0), y0 + s * (y1 - y0)))
            for a, b in zip(cr[::2], cr[1::2]):
                seg.append((a, b))
    return seg


P = Plot((-4, 4), (-4, 4), w=8.0, h=8.0, xlabel=r"$x$", ylabel=r"$y$", xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
for vals, col in ((F.real, "static"), (F.imag, "pulse")):
    for a, b in contour(vals, t):
        P.body.append(r"\draw[%s,thick] %s -- %s;" % ({"static": "blue!70!black", "pulse": "red!75!black"}[col], P.pt(*a), P.pt(*b)))
for p in zs:
    E, V = np.linalg.eigh(A + p[0] * B + p[1] * C)
    j = int(np.argmin(np.abs(V.conj().T @ w)))
    P.dots([p[0]], [p[1]], "black", 2.6)
    crowded = any(0 < q[0] - p[0] < 0.6 and abs(q[1] - p[1]) < 0.4 for q in zs)   # label on the left then
    P.text(p[0] - (0.8 if crowded else -0.1), p[1] + 0.2, r"$j=%d$" % (j + 1))
save("zeros", P)
note("example with %d real zeros" % nz)

# ---- the bound against the naive one
Ds = list(range(2, 11))
P = Plot((2, 10), (0.8, 3000), ylog=True, xlabel=r"$D$", ylabel=r"number of zeros", xticks=Ds, yticks=[1, 10, 100, 1000])
for f, c, lab, st in ((lambda D: (D * (D - 1) / 2) ** 2, "pulse", r"B\'ezout for the plane, $\binom D2^2$", "very thick"),
                      (lambda D: D * (D - 1) * (2 * D - 1) / 6, "static", r"on the surface, $N_D$", "very thick"),
                      (lambda D: math.comb(D, 3) + 1e-9, "green", r"vertices of $D$ planes, $\binom D3$", "thick")):
    P.line(Ds[1:] if c == "green" else Ds, [f(D) for D in (Ds[1:] if c == "green" else Ds)], c, st, label=lab)
P.dots([2, 3, 4, 5], [1, 5, 14, 30], "black", 2.4, label="complex solutions found")
save("counts", P, legend_at="nw")


# ---- lattice: d = (sin kx, sin ky, mu + cos kx + cos ky)
sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.diag([1.0, -1.0]).astype(complex)


def nn_matrices(h0, Tx, Ty, n):
    kk = (np.arange(n) + 0.5) * 2 * PI / n
    ex = np.exp(1j * kk)[:, None, None, None]
    ey = np.exp(1j * kk)[None, :, None, None]
    dag = lambda M: M.conj().swapaxes(-1, -2)
    H = h0 + ex * Tx + dag(ex * Tx) + ey * Ty + dag(ey * Ty)
    dHx = 1j * ex * Tx + dag(1j * ex * Tx)
    dHy = 1j * ey * Ty + dag(1j * ey * Ty)
    return H, dHx + 0 * ey, dHy + 0 * ex


def total(h0, Tx, Ty, n=200):
    om = omega_g(*nn_matrices(h0, Tx, Ty, n))[0] * (2 * PI / n) ** 2 / (2 * PI)
    return np.abs(om).sum(), om.sum(axis=(0, 1))


mus = np.linspace(-3.5, 3.5, 141)
vals, chern = [], []
for mu in mus:
    mu = mu + 0.013
    tot, ch = total(mu * sz, (sz - 1j * sx) / 2, (sz - 1j * sy) / 2, 300)
    vals.append(tot)
    chern.append(np.abs(ch).sum())
P = Plot((-3.5, 3.5), (0, 4.6), xlabel=r"$\mu'$", ylabel=r"sum over both bands", xticks=[-3, -2, -1, 0, 1, 2, 3], yticks=[0, 1, 2, 3, 4])
P.line(mus, vals, "static", "very thick", label=r"$\int|\Omega|/2\pi$")
P.line(mus, chern, "pulse", "thick", label=r"$\sum|C_j|$")
P.line([-3.5, 3.5], [4, 4], "grey", "dashed", label="bound")
save("lattice_mu", P, legend_at=(0.25, 4.4))
H = nn_matrices(1.0 * sz, (sz - 1j * sx) / 2, (sz - 1j * sy) / 2, 48)
om = omega_g(*H)[0]
heat(om[:, :, 0], (0, 2 * PI), (0, 2 * PI), "lattice_omega", np.abs(om).max(), xlabel=r"$k_x$", ylabel=r"$k_y$",
     ticks=[(0, "0"), (PI, r"\pi"), (2 * PI, r"2\pi")])

best_lat = {}
for D in (2, 3, 4):
    N = D * (D - 1) * (2 * D - 1) // 6
    rows = []
    for trial in range(60):
        T = [rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D)) for _ in range(2)]
        tot, ch = total(herm(D), T[0], T[1], 120)
        rows.append((tot, np.abs(np.rint(ch)).sum()))
    best_lat[D] = rows
    note("lattice D=%d, 60 random: int|Omega|/2pi mean %.2f max %.2f, sum|C| max %d, bound %d"
         % (D, np.mean([r[0] for r in rows]), max(r[0] for r in rows), max(r[1] for r in rows), 4 * N))
P = Plot((0, 4.6), (0, 1.05), xlabel=r"$\int|\Omega|\,/\,2\pi$ divided by the bound $4N_D$", ylabel=r"fraction of samples below",
         xticks=[0, 1, 2, 3, 4], yticks=[0, 0.5, 1])
P.xlim = (0, 1.05)
P.xticks = [0, 0.25, 0.5, 0.75, 1]
for D, c in zip((2, 3, 4), NAMES):
    v = np.sort([r[0] for r in best_lat[D]]) / (4 * D * (D - 1) * (2 * D - 1) / 6)
    P.line(v, (np.arange(len(v)) + 1) / len(v), c, "very thick", label=r"$D=%d$" % D)
P.vline(1, "grey")
save("lattice_cdf", P, legend_at="se")

# ---- the three-level vertex model
theta = PI / 2
K = np.exp(1j * theta) * np.triu(np.ones((3, 3)), 1)
K = K + K.conj().T
Bm = np.diag([1.0, 0, 0]).astype(complex)
Cm = np.diag([0, 1.0, 0]).astype(complex)
t = -6 + (np.arange(60) + 0.5) * 0.2
XX, YY = np.meshgrid(t, t, indexing="ij")
om = omega_g(K + XX[..., None, None] * Bm + YY[..., None, None] * Cm, Bm, Cm)[0]
vm = np.percentile(np.abs(om), 99.5)
for j in range(3):
    heat(om[:, :, j], (-6, 6), (-6, 6), "vertex%d" % (j + 1), vm, xlabel=r"$X$", ylabel=r"$Y$",
         lines=[(0, -6, 0, 6), (-6, 0, 6, 0), (-6, -6, 6, 6)])


def disk_total(A, B, C, centre, scale, R, nr=260, nphi=240):
    """sum_j int_{|p - centre| < R} |Omega_j| with r = scale sinh s."""
    S = math.asinh(R / scale)
    s = (np.arange(nr) + 0.5) * S / nr
    phi = (np.arange(nphi) + 0.5) * 2 * PI / nphi
    r = scale * np.sinh(s)[:, None]
    x = centre[0] + r * np.cos(phi)[None, :]
    y = centre[1] + r * np.sin(phi)[None, :]
    om = omega_g(A + x[..., None, None] * B + y[..., None, None] * C, B, C)[0]
    w = r * scale * np.cosh(s)[:, None] * (S / nr) * (2 * PI / nphi)
    return float((np.abs(om).sum(axis=-1) * w).sum())


Rs = [1, 2, 4, 8, 16, 32, 64, 128, 256]
kap = [disk_total(K, Bm, Cm, (0, 0), 0.5, R, 500, 1440) / (2 * PI) for R in Rs]
note("vertex model: int_{|X|<R} |Omega| / 2 pi = " + ", ".join("%.4f (R=%d)" % (v, R) for v, R in zip(kap, Rs)))
kappa = 2 * kap[-1] - kap[-2]
note("extrapolated kappa %.4f" % kappa)
P = Plot((1, 256), (0, 1.0), xlog=True, xlabel=r"radius $R$", ylabel=r"$\int_{|p|<R}\sum_j|\Omega_j|\,/\,2\pi$", xticks=Rs, yticks=[0, 0.25, 0.5, 0.75, 1])
P.line(Rs, kap, "static", "very thick")
P.dots(Rs, kap, "static", 2)
save("kappa", P)

# ---- four weakly coupled planes
a = [0.0, 0.3, -0.4, 0.9]
bs = [(1.0, 0.2), (-0.7, 0.8), (-0.3, -1.0), (0.4, 0.5)]
A0 = np.diag(a).astype(complex)
B0 = np.diag([b[0] for b in bs]).astype(complex)
C0 = np.diag([b[1] for b in bs]).astype(complex)
K4 = np.exp(1j * theta) * np.triu(np.ones((4, 4)), 1)
K4 = K4 + K4.conj().T
verts = []
for tri in itertools.combinations(range(4), 3):
    i, j, l = tri
    M = np.array([[bs[i][0] - bs[j][0], bs[i][1] - bs[j][1]], [bs[i][0] - bs[l][0], bs[i][1] - bs[l][1]]])
    verts.append(np.linalg.solve(M, [a[j] - a[i], a[l] - a[i]]))
dmin = min(np.linalg.norm(u - v) for u, v in itertools.combinations(verts, 2))
lines = []
for i, j in itertools.combinations(range(4), 2):
    n0 = np.array([bs[i][0] - bs[j][0], bs[i][1] - bs[j][1]])
    p0 = -n0 * (a[i] - a[j]) / (n0 @ n0)
    d = np.array([-n0[1], n0[0]]) / np.linalg.norm(n0)
    lines.append((*(p0 - 30 * d), *(p0 + 30 * d)))
lim = 1.25 * max(np.abs(np.array(verts)).max(), 1)
t = -lim + (np.arange(90) + 0.5) * 2 * lim / 90
XX, YY = np.meshgrid(t, t, indexing="ij")
om = omega_g(A0 + 0.12 * K4 + XX[..., None, None] * B0 + YY[..., None, None] * C0, B0, C0)[0]
tot_abs = np.abs(om).sum(axis=-1)
tk = [(-round(lim * 0.6), "%d" % -round(lim * 0.6)), (0, "0"), (round(lim * 0.6), "%d" % round(lim * 0.6))]
heat(tot_abs, (-lim, lim), (-lim, lim), "planes_heat", np.percentile(tot_abs, 99.0), w=8, h=8, ticks=tk, lines=lines,
     dots=[tuple(v) for v in verts])
eps = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]
rel = []
for e in eps:
    s = sum(disk_total(A0 + e * K4, B0, C0, v, e, dmin / 3, 300, 480) for v in verts) / (2 * PI)
    rel.append(s / (4 * kappa))
note("four planes, smallest vertex distance %.3f: disks of radius a third of it, total / (4 kappa) = " % dmin
     + ", ".join("%.4f (eps=%g)" % (v, e) for v, e in zip(rel, eps)))
P = Plot((0.002, 0.2), (0, 1.25), xlog=True, xlabel=r"coupling $\varepsilon$", ylabel=r"total over the four disks $/\,(4\kappa)$",
         xticks=[0.002, 0.01, 0.05, 0.2], yticks=[0, 0.25, 0.5, 0.75, 1])
P.line(eps[::-1], rel[::-1], "static", "very thick")
P.dots(eps, rel, "static", 2)
P.line([0.002, 0.2], [1, 1], "grey", "dashed")
save("planes_limit", P)

# ---- check of the integral inequality for planes in projective form, D = 2, 3, 4
for D in (2, 3, 4):
    A, B, C = herm(D), herm(D), herm(D)
    vals = []
    for R in (1, 4, 16, 64, 256, 1024):
        vals.append(disk_total(A, B, C, (0, 0), 0.3, R, 500, 720) / (2 * PI))
    note("one random D=%d: int_{|p|<R} |Omega|/2pi = %s ; bound %d"
         % (D, ", ".join("%.3f" % v for v in vals), D * (D - 1) * (2 * D - 1) // 6))

open("numbers.txt", "w", newline="\n").write("\n".join(numbers) + "\n")
