"""
psi recursion の正しい版 (規格化なし) + full distribution との直接比較。
"""

import numpy as np
import time


def compute_distribution(n_max):
    """全分布を Tao の Lemma 1.12 で計算"""
    dist = np.array([1.0])
    distributions = {0: dist}
    for n in range(0, n_max):
        size_prev = 3 ** n
        size_next = 3 ** (n + 1)
        period = 2 * (3 ** n)
        denom_factor = 1.0 - 0.5 ** period
        inv2 = pow(2, -1, size_next)
        y_arr = np.arange(size_prev, dtype=np.int64)
        base_arr = (3 * y_arr + 1) % size_next
        next_dist = np.zeros(size_next, dtype=np.float64)
        cur_inv2_a = 1
        # 大事: a_cutoff = min(period, 60) - period より多くサミングしない
        a_cutoff = min(period, 60)
        for a in range(1, a_cutoff + 1):
            cur_inv2_a = (cur_inv2_a * inv2) % size_next
            weight_a = (0.5 ** a) / denom_factor
            xs = (base_arr * cur_inv2_a) % size_next
            np.add.at(next_dist, xs, weight_a * dist)
        distributions[n + 1] = next_dist
        dist = next_dist
    return distributions


def compute_psi_corrected(n_max):
    """正しい psi recursion (規格化なし、infinite sum を a_cutoff で打ち切り)"""
    # n=1
    w = np.exp(-2j * np.pi / 3)
    psi_1 = np.array([
        (1 / 3) * w + (2 / 3) * w ** 2,
        (1 / 3) * w ** 2 + (2 / 3) * w,
    ])
    psi = {1: psi_1}
    for n in range(1, n_max):
        size_n = 2 * (3 ** (n - 1))
        size_next = 2 * (3 ** n)
        mod_3_next = 3 ** (n + 1)
        pow2_mod = np.zeros(size_next, dtype=np.int64)
        pow2_mod[0] = 1
        for j in range(1, size_next):
            pow2_mod[j] = (pow2_mod[j - 1] * 2) % mod_3_next
        phase_factor = np.exp(-2j * np.pi * pow2_mod / mod_3_next)
        psi_next = np.zeros(size_next, dtype=np.complex128)
        a_cutoff = 80
        k_arr = np.arange(size_next)
        for a in range(1, a_cutoff + 1):
            weight = 0.5 ** a  # 規格化なし!
            if weight < 1e-25:
                break
            j_arr = (k_arr - a) % size_next
            phase_a = phase_factor[j_arr]
            i_arr = (k_arr - a) % size_n
            psi_n_val = psi[n][i_arr]
            psi_next += weight * phase_a * psi_n_val
        psi[n + 1] = psi_next
    return psi


def phi_from_dist(dist, xi, mod):
    """分布から特性関数を直接計算 (FFT 不使用)"""
    n = len(dist)
    angles = -2 * np.pi * xi * np.arange(n) / mod
    return np.sum(dist * np.exp(1j * angles))


def main():
    N = 8
    print("Computing distributions...")
    dists = compute_distribution(N)
    print("Computing psi (corrected, no normalization)...")
    psi = compute_psi_corrected(N)

    print("\n" + "=" * 75)
    print(f"{'n':>3} | {'max|phi| (dist+FFT)':>22} | {'max|psi| (recursion)':>22} | {'ratio':>10}")
    print("-" * 75)
    for n in range(1, N + 1):
        # full distribution + FFT
        size = 3 ** n
        phi = np.fft.fft(dists[n])
        abs_phi = np.abs(phi)
        mask = (np.arange(size) % 3) != 0
        max_phi = abs_phi[mask].max()
        # psi recursion
        abs_psi = np.abs(psi[n])
        max_psi = abs_psi.max()
        ratio = max_psi / max_phi if max_phi > 0 else 0
        print(f"{n:>3} | {max_phi:>22.6e} | {max_psi:>22.6e} | {ratio:>10.6f}")

    # 特定 ξ で詳細比較 (n=4, xi=4 (= 2^2 mod 81))
    print("\n" + "=" * 75)
    print(f"Detailed comparison at n=4")
    print("=" * 75)
    n = 4
    size = 3 ** n
    for k in range(8):
        xi = pow(2, k, size)
        if xi == 0:
            continue
        # full
        phi_xi = phi_from_dist(dists[n], xi, size)
        # psi
        size_n = 2 * (3 ** (n - 1))
        psi_xi = psi[n][k % size_n]
        print(f"  k={k}: xi=2^{k} mod 3^{n}={xi}, phi={phi_xi:.6f} (|.|={abs(phi_xi):.6e}), "
              f"psi={psi_xi:.6f} (|.|={abs(psi_xi):.6e}), match={np.isclose(phi_xi, psi_xi, atol=1e-10)}")


if __name__ == "__main__":
    main()
