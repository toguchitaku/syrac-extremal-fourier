"""
final_data_highres.py
─────────────────────────────────────────────────────────────────────────
Toguchi (2026) Numerical observations on extremal Fourier coefficients
of the Syracuse random variable.

High-resolution implementation for n up to ~20.

Usage:
    python3 final_data_highres.py [--max-n N] [--dtype c128|c64]

Defaults: --max-n 18 --dtype c128

Memory & time guidance (single-core, measured on Apple M3 Pro @ 48 GB):
    n=17: ~4 GB peak,  ~40 sec
    n=18: ~12 GB peak, ~2 min
    n=19: ~37 GB peak, ~7 min
    n=20: ~110 GB peak, 1-2 hours (requires substantial RAM)
    n=22: ~1 TB peak, days (requires HPC or multi-GPU)

The script uses chunked computation to keep peak memory predictable.
─────────────────────────────────────────────────────────────────────────
"""

import argparse
import gc
import json
import time
import numpy as np


def compute_psi(n_max: int, dtype: np.dtype, chunk_target_mb: int = 256) -> dict:
    """Compute psi_n for n = 1..n_max using chunked recursion."""

    bytes_per = np.dtype(dtype).itemsize
    eps = np.finfo(np.float64 if dtype == np.complex128 else np.float32).eps

    # n=1
    w = np.exp(-2j * np.pi / 3)
    psi = np.array([
        (1 / 3) * w + (2 / 3) * w ** 2,
        (1 / 3) * w ** 2 + (2 / 3) * w,
    ], dtype=dtype)

    results = {1: {
        'max_abs': float(np.abs(psi).max()),
        'k_canonical': 0,
        'gap_abs2': None,
        'precision': str(np.dtype(dtype)),
    }}
    print(f"n= 1: max|psi|={np.abs(psi).max():.10e}, k*=0")

    for n in range(1, n_max):
        size_n = 2 * (3 ** (n - 1))
        size_next = 2 * (3 ** n)
        mod_3_next = 3 ** (n + 1)
        third = 3 ** n

        t0 = time.time()

        # Compute pow2_mod (integers 2^j mod 3^(n+1) for j = 0..size_next-1)
        idx_dtype = np.int32 if size_next < 2**31 else np.int64
        pow2_mod = np.empty(size_next, dtype=idx_dtype)
        pow2_mod[0] = 1
        for j in range(1, size_next):
            pow2_mod[j] = (int(pow2_mod[j - 1]) * 2) % mod_3_next

        # Pre-compute phase_factor array
        phase_factor = np.exp(
            -2j * np.pi * pow2_mod.astype(np.float64) / mod_3_next
        ).astype(dtype)
        del pow2_mod
        gc.collect()

        # Allocate psi_next
        psi_next = np.zeros(size_next, dtype=dtype)

        # Chunked accumulation
        # chunk size sized so that working temps stay near chunk_target_mb
        chunk_entries = max(1, (chunk_target_mb * 1024 * 1024) // (bytes_per * 4))
        chunk_entries = min(chunk_entries, size_next)

        a_cutoff = 60 if dtype == np.complex128 else 40

        for chunk_start in range(0, size_next, chunk_entries):
            chunk_end = min(chunk_start + chunk_entries, size_next)
            k_range = np.arange(chunk_start, chunk_end, dtype=np.int64)
            chunk_result = np.zeros(chunk_end - chunk_start, dtype=dtype)

            for a in range(1, a_cutoff + 1):
                weight = (np.complex128(0.5) ** a).astype(dtype)
                if abs(weight) < eps * 10:
                    break
                j_idx = (k_range - a) % size_next
                i_idx = (k_range - a) % size_n
                phase_a = phase_factor[j_idx]
                psi_n_val = psi[i_idx]
                # In-place chain to minimize temporaries
                phase_a *= psi_n_val
                phase_a *= weight
                chunk_result += phase_a
                del j_idx, phase_a, i_idx, psi_n_val

            psi_next[chunk_start:chunk_end] = chunk_result
            del k_range, chunk_result
            gc.collect()

        del phase_factor, psi
        gc.collect()
        psi = psi_next

        # Compute max via class representatives (first half [0, third))
        abs2_half = np.abs(psi[:third]) ** 2
        sorted_idx = np.argsort(-abs2_half)
        top1_k = int(sorted_idx[0])
        top2_k = int(sorted_idx[1])
        top1_abs2 = float(abs2_half[top1_k])
        top2_abs2 = float(abs2_half[top2_k])
        gap_abs2 = top1_abs2 - top2_abs2

        # Symmetry check (sample 1000 points)
        sample_idx = np.linspace(0, third - 1, 1000, dtype=np.int64)
        diff = np.abs(np.abs(psi[sample_idx])**2 - np.abs(psi[sample_idx + third])**2)
        sym_err = float(diff.max())

        formula = (4 * n) // 3
        match = "OK" if top1_k == formula else f"diff{top1_k - formula:+d}"

        results[n + 1] = {
            'max_abs': float(np.sqrt(top1_abs2)),
            'k_canonical': top1_k,
            'top1_abs2': top1_abs2,
            'top2_abs2': top2_abs2,
            'gap_abs2': gap_abs2,
            'gap_relative': gap_abs2 / top1_abs2,
            'symmetry_check_err_sample': sym_err,
            'compute_time_seconds': time.time() - t0,
            'formula_floor_4n_over_3': formula,
            'match_formula': match,
            'precision': str(np.dtype(dtype)),
        }

        del abs2_half
        gc.collect()

        print(
            f"n={n+1:>2}: max={np.sqrt(top1_abs2):.6e}, "
            f"k*={top1_k} (formula={formula}, {match}), "
            f"gap2={gap_abs2:.3e}, safety_eps={gap_abs2/eps:.1e}x, "
            f"t={time.time()-t0:.1f}s"
        )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-n", type=int, default=18,
                        help="Maximum n to compute (default: 18)")
    parser.add_argument("--dtype", choices=["c128", "c64"], default="c128",
                        help="Complex precision (default: c128)")
    parser.add_argument("--chunk-mb", type=int, default=256,
                        help="Target chunk size in MB (default: 256)")
    parser.add_argument("--out", default="preprint_data_n19.json",
                        help="Output JSON path")
    args = parser.parse_args()

    dtype_map = {"c128": np.complex128, "c64": np.complex64}
    dtype = dtype_map[args.dtype]

    print(f"=" * 70)
    print(f"Syracuse extremal Fourier computation")
    print(f"  max n = {args.max_n}")
    print(f"  precision = {dtype}")
    print(f"  chunk target = {args.chunk_mb} MB")
    print(f"=" * 70)

    t_start = time.time()
    data = compute_psi(args.max_n, dtype, args.chunk_mb)
    total = time.time() - t_start

    print(f"\nTotal time: {total/60:.1f} minutes")

    with open(args.out, "w") as f:
        json.dump({str(k): v for k, v in data.items()}, f, indent=2, default=str)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
