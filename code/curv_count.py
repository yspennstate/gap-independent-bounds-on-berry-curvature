"""H = A + x B + y C (Hermitian A, B, C), complex x, y, l.  Count the points where the same eigenvalue l has a right
eigenvector v with w^H v = 0 and a left eigenvector u with u^T w = 0.  Real (x, y) zeros of w^H v_j are among them.
Prediction: 1^2 + 2^2 + ... + (D-1)^2."""
import numpy as np

rng = np.random.default_rng(3)


def herm(D):
    X = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
    return (X + X.conj().T) / 2


def cn(n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def count(D, batch=4000, rounds=60, patience=15):
    A, B, C, w = herm(D), herm(D), herm(D), cn(D)
    # v = P s, u = Q t with the columns of P, Q spanning the vectors orthogonal to w in the two senses
    P = np.linalg.svd(w.conj()[None])[2][1:].conj().T
    Q = np.linalg.svd(w[None])[2][1:].conj().T
    a, b = cn(D - 1), cn(D - 1)
    n = 3 + 2 * (D - 1)
    found = []
    quiet = 0
    for _ in range(rounds):
        z = (rng.standard_normal((batch, n)) + 1j * rng.standard_normal((batch, n))) * rng.choice([0.3, 1.0, 3.0], (batch, 1))
        for it in range(60):
            x, y, l = z[:, 0], z[:, 1], z[:, 2]
            s, t = z[:, 3:D + 2], z[:, D + 2:]
            N = A[None] + x[:, None, None] * B + y[:, None, None] * C - l[:, None, None] * np.eye(D)
            v, u = s @ P.T, t @ Q.T
            F = np.concatenate((np.einsum("kij,kj->ki", N, v), (s @ a - 1)[:, None],
                                np.einsum("kij,ki->kj", N, u), (t @ b - 1)[:, None]), axis=1)
            J = np.zeros((len(z), 2 * D + 2, n), complex)
            J[:, :D, 0] = v @ B.T
            J[:, :D, 1] = v @ C.T
            J[:, :D, 2] = -v
            J[:, :D, 3:D + 2] = N @ P
            J[:, D, 3:D + 2] = a
            J[:, D + 1:2 * D + 1, 0] = u @ B
            J[:, D + 1:2 * D + 1, 1] = u @ C
            J[:, D + 1:2 * D + 1, 2] = -u
            J[:, D + 1:2 * D + 1, D + 2:] = N.transpose(0, 2, 1) @ Q
            J[:, 2 * D + 1, D + 2:] = b
            Jh = J.conj().transpose(0, 2, 1)
            step = np.linalg.solve(Jh @ J + 1e-12 * np.eye(n), Jh @ F[:, :, None])[:, :, 0]
            size = np.linalg.norm(step, axis=1, keepdims=True)
            z = z - step * np.minimum(1, 2.0 / (size + 1e-30))
            z = np.where(np.isfinite(z) & (np.abs(z) < 1e6), z, 1.0)
        res = np.linalg.norm(F, axis=1)
        new = 0
        for row in z[res < 1e-8]:
            key = row[:3]
            if all(np.abs(key - f).max() > 1e-4 * (1 + np.abs(f).max()) for f in found):
                found.append(key.copy())
                new += 1
        quiet = 0 if new else quiet + 1
        if quiet >= patience:
            break
    return len(found)


out = []
for D in (2, 3, 4, 5):
    k = count(D, batch=1500)
    out.append("D=%d: found %d, predicted %d, Bezout of the two Krylov determinants %d"
               % (D, k, D * (D - 1) * (2 * D - 1) // 6, (D * (D - 1) // 2) ** 2))
    print(out[-1], flush=True)
open("curv_count.txt", "w", newline="\n").write("\n".join(out) + "\n")
