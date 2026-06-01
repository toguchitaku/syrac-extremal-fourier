"""
Preprint 用の最終確定データを生成。
ψ_n(k) を n=1..16 で計算、結果を JSON で出力。
"""
import numpy as np
import json
import time


def compute_psi_n16():
    w = np.exp(-2j * np.pi / 3)
    psi = np.array([
        (1 / 3) * w + (2 / 3) * w ** 2,
        (1 / 3) * w ** 2 + (2 / 3) * w,
    ])
    data = {1: {
        'max_abs': float(np.abs(psi).max()),
        'k_canonical': 0,
        'k_raw': 0,
    }}
    for n in range(1, 16):
        size_n = 2 * (3 ** (n - 1))
        size_next = 2 * (3 ** n)
        mod_3_next = 3 ** (n + 1)
        t0 = time.time()
        pow2_mod = np.zeros(size_next, dtype=np.int64)
        pow2_mod[0] = 1
        for j in range(1, size_next):
            pow2_mod[j] = (pow2_mod[j - 1] * 2) % mod_3_next
        phase_factor = np.exp(-2j * np.pi * pow2_mod / mod_3_next)
        del pow2_mod
        psi_next = np.zeros(size_next, dtype=np.complex128)
        a_cutoff = 80
        k_arr = np.arange(size_next, dtype=np.int64)
        for a in range(1, a_cutoff + 1):
            weight = 0.5 ** a
            if weight < 1e-25:
                break
            j_arr = (k_arr - a) % size_next
            phase_a = phase_factor[j_arr]
            i_arr = (k_arr - a) % size_n
            psi_n_val = psi[i_arr]
            psi_next += weight * phase_a * psi_n_val
        del phase_factor, psi
        psi = psi_next
        abs_psi = np.abs(psi)
        max_val = abs_psi.max()
        max_k_raw = int(np.argmax(abs_psi))
        third_pow = 3 ** n
        cands = [max_k_raw, size_next - max_k_raw,
                 (max_k_raw + third_pow) % size_next,
                 (size_next - max_k_raw + third_pow) % size_next]
        k_canonical = min([c for c in cands if c >= 0])
        data[n + 1] = {
            'max_abs': float(max_val),
            'k_canonical': k_canonical,
            'k_raw': max_k_raw,
            'compute_time': time.time() - t0,
        }
        print(f"n={n+1:>2}: max|ψ|={max_val:.10e}, k*={k_canonical}, t={time.time()-t0:.1f}s")
    return data


def floor_4_3(n):
    return (4 * (n - 1)) // 3


data = compute_psi_n16()

# Validation: k* と floor(4(n-1)/3) の比較
print("\n=== Validation: k*(n) vs floor(4(n-1)/3) ===")
print(f"{'n':>3} | {'k*':>4} | {'floor(4(n-1)/3)':>15} | {'match':>6}")
print("-" * 45)
for n in range(1, 17):
    k_star = data[n]['k_canonical']
    formula = floor_4_3(n)
    match = "✓" if k_star == formula else f"diff={k_star - formula}"
    print(f"{n:>3} | {k_star:>4} | {formula:>15} | {match:>6}")

# 増分パターン
print("\n=== Increment pattern (k*(n) - k*(n-1)) ===")
diffs = [data[n+1]['k_canonical'] - data[n]['k_canonical'] for n in range(1, 16)]
print(f"diffs (n=2..16, 15 increments): {diffs}")
# 3つずつグループ
print("period-3 groups:")
for i in range(0, len(diffs), 3):
    g = diffs[i:i+3]
    print(f"  steps {i+2}-{i+4}: {g}, sum={sum(g)}")

# Decay rate fitting
print("\n=== Decay fits ===")
ns = np.array(list(range(1, 17)), dtype=np.float64)
maxes = np.array([data[n]['max_abs'] for n in range(1, 17)])
log_maxes = np.log(maxes)
for n_start in [5, 9, 12]:
    mask = ns >= n_start
    A_pow, b_pow = np.polyfit(np.log(ns[mask]), log_maxes[mask], 1)
    c_exp, b_exp = np.polyfit(ns[mask], log_maxes[mask], 1)
    rss_pow = np.sum((log_maxes[mask] - (A_pow*np.log(ns[mask]) + b_pow))**2)
    rss_exp = np.sum((log_maxes[mask] - (c_exp*ns[mask] + b_exp))**2)
    print(f"fit n>={n_start} ({mask.sum()} pts):")
    print(f"   power-law A = {-A_pow:.4f}, RSS={rss_pow:.6f}")
    print(f"   exponential c = {-c_exp:.4f}, RSS={rss_exp:.6f}")

# JSON出力
with open('preprint_data.json', 'w') as f:
    json.dump({str(k): v for k, v in data.items()}, f, indent=2)
print("\nData saved to preprint_data.json")
