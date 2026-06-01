# Numerical observations on extremal Fourier coefficients of the Syracuse random variable

This repository accompanies the preprint

> T. Toguchi, *Numerical observations on extremal Fourier coefficients of the Syracuse random variable*, 2026.

It contains the source files, the numerical data underlying Table 1 of the preprint, and verification scripts.

## Contents

| File | Description |
|------|-------------|
| `preprint.pdf` | The preprint, PDF version. |
| `preprint.tex` | LaTeX source. |
| `preprint_data_n21.json` | The numerical data underlying Table 1 of the preprint, for $n = 1, \ldots, 21$. |
| `final_data.py` | Reference implementation, suitable for $n \le 16$ in a few minutes on a laptop. |
| `final_data_highres.py` | Chunked implementation, suitable for $n \le 19$ on a laptop with 16 GB RAM. |
| `verify_psi.py` | Independent verification: computes $P_n$ from Tao's recursion (Lemma 1.12), takes its DFT, and compares with $\psi_n$ from `final_data.py`. |
| `LICENSE` | MIT license. |

## How to reproduce Table 1 of the preprint

For $n \le 16$:

```bash
python3 final_data.py
```

This produces `preprint_data.json` whose `k_canonical` and `max_abs` fields can be compared with `preprint_data_n21.json` (rows 1-16).

For $n \le 19$:

```bash
python3 final_data_highres.py --max-n 19 --out data_n19.json
```

Runtime is approximately one hour on a modern laptop with 16 GB RAM at $n = 19$.

For $n = 20$ and $n = 21$, we used a Google Compute Engine `m1-ultramem-40` instance (40 vCPU, 961 GB RAM); the implementation used was a multiprocessing-parallelised variant of `final_data_highres.py` with shared-memory arrays and a streaming top-2 search to avoid materialising an argsort over $3^{20}$ entries. The variant is not included in this repository to keep the code base small and easy to verify; the underlying recursion is identical to `final_data_highres.py`. The accompanying JSON records `a_cutoff = 80`, `eps_thresh = 1e-20`, and `precision = complex128` for every $n$.

## Independent verification

For small $n$, the dual-side computation in `final_data.py` can be cross-checked against the original-space recursion:

```bash
python3 verify_psi.py
```

This computes $P_n$ by direct evaluation of Tao's recursion, takes a discrete Fourier transform to obtain $\widehat{\Syrac}_n$, and compares with the dual-side $\psi_n$. The two agree to relative error below $10^{-10}$ at every $\xi$ for every $n \le 8$ (the range over which `verify_psi.py` runs by default). The verification is independent of `final_data.py` to the extent that the only shared input is the analytical formula at $n = 1$.

## Decay of $M_n$

The data in `preprint_data_n21.json` support a power-law fit $M_n \sim C n^{-A}$ with $A \approx 2.1$ over $9 \le n \le 21$. This is consistent with Tao's super-polynomial upper bound, although the present finite range only supports an effective power-law fit. The exponent $A$ may slowly increase with $n$ as Proposition 1.17 of Tao 2022 predicts a super-polynomial decay (faster than any fixed polynomial), but our range does not have enough leverage to distinguish a fixed $A \approx 2$ from a slow growth in $A$.

## Citation

Please cite the Zenodo record associated with this release.
An arXiv citation will be added once the preprint is posted to arXiv.

## License

- Code and data are released under the MIT License (see `LICENSE`).
- The preprint manuscript (`preprint.pdf` and `preprint.tex`) is released under CC BY 4.0.
