"""Chern numbers of the Harper model, flux 2/q, as a q-band nearest-neighbour model on the torus (Fukui's method)."""
import numpy as np


def chern(q, p, n=90):
    k = 2 * np.pi * np.arange(n) / n
    th, ky = np.meshgrid(k, k, indexing="ij")
    H = np.zeros((n, n, q, q), complex)
    for s in range(q):
        H[..., s, s] = 2 * np.cos(ky + 2 * np.pi * p * s / q)
        if s + 1 < q:
            H[..., s, s + 1] = H[..., s + 1, s] = 1
    H[..., q - 1, 0] += np.exp(1j * th)
    H[..., 0, q - 1] += np.exp(-1j * th)
    E, V = np.linalg.eigh(H)

    def link(axis):
        u = np.einsum("...ab,...ab->...b", V.conj(), np.roll(V, -1, axis=axis))
        return u / np.abs(u)

    U1, U2 = link(0), link(1)
    F = np.angle(U1 * np.roll(U2, -1, 0) * np.roll(U1, -1, 1).conj() * U2.conj())
    return F.sum(axis=(0, 1)) / (2 * np.pi), float(np.min(np.diff(E, axis=-1)))


for q in (3, 5, 7, 9, 11):
    C, gap = chern(q, 2)
    print(q, np.round(C).astype(int).tolist(), "sum|C| =", int(round(np.abs(C).sum())), "(q^2-1)/2 =", (q * q - 1) // 2,
          "max err %.1e" % np.abs(C - np.round(C)).max(), "min gap %.3g" % gap)
