"""
exp6.py — LESS IS MORE
======================
E6  Frontiera successo / danno collaterale e test della non-interferenza.

Il protocollo fissa D_other ≤ 5%.  Qui il vincolo diventa una VARIABILE: per ogni cella (layer, coppia, metodo)
    F(d) = CR_min(TEST) del punto scelto su SELECT con D_other ≤ d,     d ∈ DGRID = {0, .5, 1, 2, 5, 10, 20}%
(stessa griglia di dosi su SELECT e TEST: l'indice scelto su SELECT è letto su TEST; nessuna scelta su TEST).
Sintesi: AUF = area sotto F(d) normalizzata a [0,1] (1 = swap completo a danno nullo).

Metodi (stessa matematica del progetto, nessun metodo nuovo):
    linear     joint_qp: QP one-sided, un solo J al WT, Q = I
    lm κ=0     joint_lm: J ricalcolato a ogni iterazione, Q = I
    lm         joint_lm: J ricalcolato, Q = I + κH_o
Con α uguale per QP e LM, linear vs lm κ=0 misura il guadagno dovuto al ricalcolo del Jacobiano e alla
risposta non lineare; lm κ=0 vs lm isola il contributo della metrica di non-interferenza. linear vs lm
misura l'effetto combinato. Confronti paired di AUF e F(1%) (mediana, IC95% bootstrap, permutazione per
inversione di segno, min–max leave-one-class-out; Bonferroni ×8: 2 layer × 2 confronti × 2 metriche).

Output: results/exp6.json, results/plots/exp6_frontier.png
"""
import time

import numpy as np

from core import *

DGRID = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20])
FRONT_LAYERS = LAYERS[2:]                       # L3, L4 (costo: 3 solve per coppia e layer)
METHODS = {"linear": ("joint_qp", None), "lm": ("joint_lm", None), "lm κ=0": ("joint_lm", {"kappa": 0.0})}
MCOL = {"linear": "#4C72B0", "lm": "#DA8BC3", "lm κ=0": "#777777"}


def frontier(site, delta, data, b_sel, b_te):
    """(F(d), D_test(d)) per d ∈ DGRID: punto scelto su SELECT (miglior CR_min con D ≤ d, a parità norma minore)."""
    rs, rt = sweep(site, delta, data.select, b_sel), sweep(site, delta, data.test, b_te)
    F, D = [], []
    for d in DGRID:
        i = max((i for i, r in enumerate(rs) if r["damage"] <= d),
                key=lambda i: (rs[i]["min_confusion"], -rs[i]["rel_norm"]))
        F.append(rt[i]["min_confusion"]); D.append(rt[i]["damage"])
    return F, D


auf = lambda F: float(np.sum((np.asarray(F)[1:] + np.asarray(F)[:-1]) / 2 * np.diff(DGRID)) / (DGRID[-1] - DGRID[0]))


def main():
    t0 = time.time()
    data, model = build_data(), load_model()
    R = {(LNAME[l], m): {"F": [], "D": [], "AUF": []} for l in FRONT_LAYERS for m in METHODS}
    for layer in FRONT_LAYERS:
        bank = LayerBank(model, layer, data)
        for pair in EVAL_PAIRS:
            site = bank.site(pair)
            b_sel, b_te = base_acc_other(site, data.select), base_acc_other(site, data.test)
            for m, (solver, cfg) in METHODS.items():
                F, D = frontier(site, solve(solver, site, cfg), data, b_sel, b_te)
                r = R[LNAME[layer], m]
                r["F"].append(F); r["D"].append(D); r["AUF"].append(auf(F))
        print(f"  {LNAME[layer]} fatto  [{time.time() - t0:.0f}s]", flush=True)
        del bank

    print(f"\n  F(d) = CR_min(TEST) a D ≤ d (scelto su SELECT);  AUF = area sotto F normalizzata;  mediana [IC95%] sulle coppie")
    print(f"  {'layer':6s}{'metodo':9s}" + "".join(f"{f'F({100 * d:g}%)':>9s}" for d in DGRID) + f"{'AUF [IC95%]':>24s}{'D_test(5%)':>12s}")
    for (ln, m), r in R.items():
        F, D = np.array(r["F"]), np.array(r["D"])
        a = boot_median_ci(r["AUF"])
        print(f"  {ln:6s}{m:9s}" + "".join(f"{np.median(F[:, j]):>9.3f}" for j in range(len(DGRID)))
              + f"{a[0]:>10.3f} [{a[1]:.3f},{a[2]:.3f}]{np.median(D[:, 4]):>12.3f}")
    j1 = int(np.argmin(np.abs(DGRID - 0.01)))
    tests = {}
    for l in FRONT_LAYERS:
        ln = LNAME[l]
        for a_, b_ in (("lm κ=0", "linear"), ("lm", "lm κ=0")):
            tests[f"{ln}: AUF {a_} − {b_}"] = paired_diff_test(R[ln, a_]["AUF"], R[ln, b_]["AUF"], 8, EVAL_PAIRS)
            tests[f"{ln}: F(1%) {a_} − {b_}"] = paired_diff_test(np.array(R[ln, a_]["F"])[:, j1], np.array(R[ln, b_]["F"])[:, j1], 8, EVAL_PAIRS)
    print("\n  Differenze paired (Bonferroni ×8; 'senza una classe' = min–max della mediana):")
    for k, t in tests.items():
        loo = t["median_diff_leave_one_class_out"]
        print(f"  {k:28s} Δmediana = {t['median_diff']:+.3f} [{t['ci_lo']:+.3f},{t['ci_hi']:+.3f}]  "
              f"senza una classe [{loo[0]:+.3f},{loo[1]:+.3f}]  p_adj = {fmt_p(t['p_adj'], t['p_adj_floor'])}")

    style()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, l in enumerate(FRONT_LAYERS):
        for m in METHODS:
            F = np.array(R[LNAME[l], m]["F"])
            q = np.quantile(F, [0.25, 0.5, 0.75], axis=0)
            ax[i].fill_between(100 * DGRID, q[0], q[2], color=MCOL[m], alpha=0.15)
            ax[i].plot(100 * DGRID, q[1], "o-", color=MCOL[m], lw=2, label=m)
        ax[i].axhline(CR_TARGET, color="k", ls="--", lw=0.8)
        ax[i].axvline(100 * DMG_TARGET, color="gray", ls=":", lw=0.8)
        ax[i].set(xlabel="danno collaterale ammesso d (%)", ylabel="F(d) = CR_min (TEST)", ylim=(-0.02, 1.02))
        ax[i].legend(loc="lower right")
        panel(ax[i], "AB"[i], f"frontiera, {LNAME[l]} (banda = IQR sulle coppie)")
    k = 0
    for l in FRONT_LAYERS:
        for m in METHODS:
            strip(ax[2], k, R[LNAME[l], m]["AUF"], MCOL[m], width=0.15, seed=k)
            k += 1
    ax[2].set_xticks(range(k), [f"{LNAME[l]}\n{m}" for l in FRONT_LAYERS for m in METHODS], fontsize=7)
    ax[2].set(ylabel="AUF (area sotto la frontiera)", ylim=(-0.02, 1.02))
    panel(ax[2], "C", "sintesi per coppia")
    savefig(fig, "exp6_frontier.png")

    dump_json({"dgrid": DGRID, "layers": [LNAME[l] for l in FRONT_LAYERS], "methods": list(METHODS),
               "results": {f"{ln}|{m}": r for (ln, m), r in R.items()}, "tests": tests, "pairs": EVAL_PAIRS},
              OUT / "exp6.json")


if __name__ == "__main__":
    main()
