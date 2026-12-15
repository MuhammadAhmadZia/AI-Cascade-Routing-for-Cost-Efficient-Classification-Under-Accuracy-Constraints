"""Network-cost sensitivity (Table 5, Section 4.7).

Recomputes savings at the 95% retention floor when each offload adds a network
cost of nu times the mean remote compute per item. Uses only
results/summary_full.csv from the replication package: no model runs.

    k   = sum_i c_l(i) / sum_i c_s(i)          (cost_ratio_k)
    r   = offload rate at the 95% floor        (esc_at_95)
    S   = saving vs offloading every item      (save_at_95)
    rho = share of remote compute on offloaded items, from S = 1 - (1 + k*rho)/(1 + k)

Because offload sets are nested along the threshold sweep and every cost term is
non-negative, the operating point does not depend on nu.
Note: k and S are stored at 1 and 3 decimals, so the third decimal of the
derived values can differ slightly from a recomputation on per-item files.
"""
import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/summary_full.csv"
S = pd.read_csv(path)
k, r, s = S.cost_ratio_k, S.esc_at_95, S.save_at_95
rho = ((1 + k) * (1 - s) - 1) / k

out = S[["dataset", "small", "small_acc"]].copy()
out["offload_rate"] = r
out["rho"] = rho
for nu in (0, 1, 4):
    out[f"save_vs_offload_all_nu{nu}"] = 1 - (1 + k * (rho + nu * r)) / (1 + k * (1 + nu))
    out[f"save_vs_remote_only_nu{nu}"] = 1 - (1 / k + rho + nu * r) / (1 + nu)
out["limit_1_minus_r"] = 1 - r
out.round(4).to_csv(sys.argv[2] if len(sys.argv) > 2 else "results/network_cost_sensitivity.csv", index=False)
print(out.round(3).to_string(index=False))
