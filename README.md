# Small gaps cannot make Berry curvature or quantum volume large

Yitzchak Shmalo

[Paper (PDF)](gap-independent-bounds-on-berry-curvature.pdf)

Let H(x, y) be a D x D Hermitian matrix that depends linearly on two parameters, as in a k.p model.

- The absolute Berry curvatures of its bands, integrated over the whole plane and added up, are at most
  2 pi D(D-1)(2D-1)/6, however small the gaps are. The same holds for the quantum volumes.
- Groups of bands that stay apart from the others obey bounds of the same kind.
- For a tight-binding model the bound is multiplied by twice the area of the convex hull of the hopping
  vectors.
- Some families come arbitrarily close to 2 pi D(D^2-1)/6, so the constant is right up to a factor of
  two, and for two bands it is attained.
- The trace of the quantum metric obeys no such bound.

The exact supremum for three or more bands is left open.

## Files

- `gap-independent-bounds-on-berry-curvature.tex` and `figs/`: the source of the paper.
- `code/`: the programs behind the figures and numerical checks. No proof depends on them.

## Running the code

Python 3 with numpy and pymupdf. From this folder:

```
python code/figs.py              # figures in figs/ and numbers.txt
python code/fig_weyl.py          # the three-parameter figure, numbers_weyl.txt
python code/curv_count.py        # counts of complex zeros, curv_count.txt
python code/quadrature_check.py  # the curvature integral by quadrature
python code/harper_check.py      # a lattice example
```

`code/zeros.py` finds all real zeros of an overlap by elimination; `figs.py` uses it for the two
histograms.

Build the paper with `pdflatex gap-independent-bounds-on-berry-curvature.tex`, three times.
