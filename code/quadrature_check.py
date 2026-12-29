"""Check of the lower bound for three levels.

H = diag(x, y, 0) + eps K(x, y) + delta i T, with the real couplings K12 = x - 1, K13 = y - 1, K23 = x + 1 and
T = [[0, 1, 1], [-1, 0, 1], [-1, -1, 0]].

First the double points of the real family (delta = 0) are solved for: H - lambda = s w w^T with s = +-1.
There should be four. Then sum_j int |Omega_j| / (2 pi) is computed for small delta; it should tend to 4.
The flux through each grid cell is the argument of the product of the four overlaps of neighbouring eigenvectors,
so no curvature formula is used and the grid may be uneven. Grid nodes are clustered at the double points.
Needs numpy.
"""
import numpy as np

EPS = 0.3


def double_points(starts=400, seed=1):
    rng = np.random.default_rng(seed)
    found = []
    for s in (1.0, -1.0):
        def f(w):
            x = s * (w[0] ** 2 - w[2] ** 2)
            y = s * (w[1] ** 2 - w[2] ** 2)
            return np.array([s * w[0] * w[1] - EPS * (x - 1), s * w[0] * w[2] - EPS * (y - 1),
                             s * w[1] * w[2] - EPS * (x + 1)]), (x, y)

        for _ in range(starts):
            w = rng.normal(size=3) * rng.choice([0.3, 1.0, 2.0])
            for _ in range(60):
                v = f(w)[0]
                J = np.array([(f(w + 1e-7 * e)[0] - v) / 1e-7 for e in np.eye(3)]).T
                try:
                    step = np.linalg.solve(J, v)
                except np.linalg.LinAlgError:
                    break
                w = w - step * min(1.0, 0.5 / (np.linalg.norm(step) + 1e-30))
                if np.linalg.norm(w) > 1e3:
                    break
            v, p = f(w)
            if np.linalg.norm(v) < 1e-9 and all(np.hypot(p[0] - q[0], p[1] - q[1]) > 1e-5 for q in found):
                found.append(p)
    return found


def nodes(centres, width, base=250, cluster=160):
    t = -1 + (2 * np.arange(base) + 1) / base
    out = [np.tan(np.pi * t / 2)]
    for c in centres:
        top = np.arcsinh(1.0 / width)
        out.append(c + width * np.sinh(np.linspace(-top, top, cluster)))
    return np.unique(np.concatenate(out))


def total(xs, ys, delta):
    out, prev = 0.0, None
    for x in xs:
        H = np.zeros((len(ys), 3, 3), complex)
        H[:, 0, 0] = x
        H[:, 1, 1] = ys
        H[:, 0, 1] = EPS * (x - 1) + 1j * delta
        H[:, 0, 2] = EPS * (ys - 1) + 1j * delta
        H[:, 1, 2] = EPS * (x + 1) + 1j * delta
        H[:, 1, 0] = np.conj(H[:, 0, 1])
        H[:, 2, 0] = np.conj(H[:, 0, 2])
        H[:, 2, 1] = np.conj(H[:, 1, 2])
        V = np.linalg.eigh(H)[1]
        if prev is not None:
            a = np.sum(np.conj(prev[:-1]) * V[:-1], axis=1)
            b = np.sum(np.conj(V[:-1]) * V[1:], axis=1)
            c = np.sum(np.conj(V[1:]) * prev[1:], axis=1)
            d = np.sum(np.conj(prev[1:]) * prev[:-1], axis=1)
            out += np.abs(np.angle(a * b * c * d)).sum()
        prev = V
    return out / (2 * np.pi)


if __name__ == "__main__":
    pts = double_points()
    print("double points of the real family:", len(pts), [tuple(np.round(p, 4).tolist()) for p in pts], flush=True)
    for delta in (0.03, 0.01, 0.003, 0.001, 0.0003):
        xs = nodes([p[0] for p in pts], delta)
        ys = nodes([p[1] for p in pts], delta)
        print("delta %g grid %d x %d value %.4f" % (delta, len(xs), len(ys), total(xs, ys, delta)), flush=True)
