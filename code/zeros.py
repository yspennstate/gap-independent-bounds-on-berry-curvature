"""All real common zeros of Re f and Im f, where f(x, y) = det(w, Hw, ..., H^{D-1} w) and H = A + x B + y C.

f is a complex polynomial of total degree n = D(D-1)/2.  Its coefficients are read off exactly by a
discrete Fourier transform, y is eliminated between f and its coefficient-wise conjugate with the
Sylvester matrix, and all n^2 roots in x are computed as eigenvalues of a companion matrix.  A real
root x gives one real y.  Non-real roots come in conjugate pairs, so the number of real zeros has the
parity of n; this is checked for every family.
"""
import numpy as np


def det_krylov(A, B, C, w, x, y):
    H = A + x[..., None, None] * B + y[..., None, None] * C
    cols = [np.broadcast_to(w, H.shape[:-1])]
    for _ in range(A.shape[0] - 1):
        cols.append(np.einsum("...ij,...j->...i", H, cols[-1]))
    return np.linalg.det(np.stack(cols, axis=-1))


def coefficients(A, B, C, w, n):
    N = n + 1
    root = np.exp(2j * np.pi * np.arange(N) / N)
    X, Y = np.meshgrid(root, root, indexing="ij")
    c = np.fft.fft2(det_krylov(A, B, C, w, X, Y)) / N ** 2
    i, j = np.indices(c.shape)
    assert np.abs(c[i + j > n]).max(initial=0) < 1e-9 * np.abs(c).max()
    c[i + j > n] = 0
    return c


def x_roots(c, n, shift):
    """roots x of the resultant in y of f and conj f, as 1/mu + shift with mu eigenvalues of a companion matrix."""
    size = 2 * n
    S = np.zeros((n + 1, size, size), complex)          # S[k] is the coefficient of x^k
    for r in range(n):
        for j in range(n + 1):
            for k in range(n + 1):
                S[k, r, r + n - j] += c[k, j]
                S[k, r + n, r + n - j] += np.conj(c[k, j])
    # T[m] = coefficient of t^m in S(shift + t)
    T = np.zeros_like(S)
    for k in range(n + 1):
        binom = 1.0
        for m in range(k + 1):
            T[m] += binom * shift ** (k - m) * S[k]
            binom *= (k - m) / (m + 1)
    # in mu = 1/t the leading coefficient is T[0] = S(shift), which is invertible
    top = -np.linalg.solve(T[0], np.concatenate(T[1:], axis=1))
    comp = np.zeros((n * size, n * size), complex)
    comp[:size] = top
    comp[size:, :-size] = np.eye((n - 1) * size)
    mu = np.linalg.eigvals(comp)
    # the resultant has degree n^2, so all other eigenvalues are zero
    mu = mu[np.argsort(-np.abs(mu))][: n * n]
    return shift + 1.0 / mu


def polish(A, B, C, w, p):
    p = np.array(p, float)
    for _ in range(30):
        h = 1e-6 * (1 + np.abs(p).max())
        pts = np.array([p, p + [h, 0], p - [h, 0], p + [0, h], p - [0, h]])
        f = det_krylov(A, B, C, w, pts[:, 0], pts[:, 1])
        fx, fy = (f[1] - f[2]) / (2 * h), (f[3] - f[4]) / (2 * h)
        J = np.array([[fx.real, fy.real], [fx.imag, fy.imag]])
        step = np.linalg.solve(J, [f[0].real, f[0].imag])
        p = p - step
        if np.abs(step).max() < 1e-11 * (1 + np.abs(p).max()):
            return p
    return None


def frames(count=8):
    """the identity and fixed random rotations of homogeneous coordinates (x, y, 1)."""
    rng = np.random.default_rng(5)
    return [np.eye(3)] + [np.linalg.qr(rng.standard_normal((3, 3)))[0] for _ in range(count - 1)]


def real_zeros(A, B, C, w, shift=0.3179):
    """The union of the zeros confirmed in several projective frames.  The determinant of zA + xB + yC is
    homogeneous in (x, y, z), so a rotation M of (x, y, z) moves the zeros exactly, and distant ones come
    close.  Each listed point is a zero, so the union cannot contain a false one.  Three frames are always
    used; further ones are added while the number of zeros has the wrong parity."""
    n = A.shape[0] * (A.shape[0] - 1) // 2
    found = []                                                   # unit vectors (x, y, z) up to sign
    for used, M in enumerate(frames(), 1):
        Bf, Cf, Af = (M[0, k] * B + M[1, k] * C + M[2, k] * A for k in range(3))
        for p in zeros_in_frame(Af, Bf, Cf, w, shift):
            h = M @ np.array([p[0], p[1], 1.0])
            h /= np.linalg.norm(h)
            if all(min(np.abs(h - o).max(), np.abs(h + o).max()) > 1e-6 for o in found):
                found.append(h)
        if used >= 3 and (len(found) - n) % 2 == 0:
            return [h[:2] / h[2] for h in found]
    raise AssertionError("parity")


def zeros_in_frame(A, B, C, w, shift, imag_tol=0.02):
    """Every root x with a small imaginary part is a candidate; Newton's method on the determinant itself
    decides, so a candidate is kept only if it converges to a real zero close to where it started."""
    D = A.shape[0]
    n = D * (D - 1) // 2
    c = coefficients(A, B, C, w, n)
    out = []
    for x in x_roots(c, n, shift):
        if abs(x.imag) > imag_tol * (1 + abs(x)):
            continue
        p = np.array([np.polyval(c[::-1, j], x.real) for j in range(n + 1)])   # f(x, y) = sum p[j] y^j
        ys = np.roots(p[::-1])
        other = np.abs(np.polyval(np.conj(p[::-1]), ys)) / (np.polyval(np.abs(p[::-1]), np.abs(ys)) + 1e-300)
        for y in ys[np.argsort(other)][:2]:
            start = np.array([x.real, y.real])
            q = polish(A, B, C, w, start)
            if q is None or np.abs(q - start).max() > 0.05 * (1 + np.abs(start).max()):
                continue
            if all(np.abs(q - o).max() > 1e-6 * (1 + np.abs(o).max()) for o in out):
                out.append(q)
    return out
