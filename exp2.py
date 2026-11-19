"""
exp2.py — LESS IS MORE
======================
E2  Dose–risposta per layer.  Quanto costa (in norma relativa) fare lo swap a↔b agendo su UN layer?

Protocollo (40 coppie di valutazione), per ogni layer ℓ e per i due solver (config = core.DEFAULTS):
  linear    joint_qp   QP one-sided lineare (un solo J al WT, Q = I)
  lm κ=0    joint_lm   LM non lineare con κ = 0 (J ricalcolato, Q = I)
  lm        joint_lm   LM non lineare con κ > 0 (J ricalcolato, Q = I + κH_o)
Con α uguale fra QP e LM, linear vs lm κ=0 misura il guadagno da ricalcolo del Jacobiano/risposta non lineare;
lm κ=0 vs lm isola il contributo della metrica di non-interferenza. linear vs lm è l'effetto combinato.
Per misurare quanto costa agire su un layer, C_ℓ è quello di LM (il più potente); `linear` e `lm κ=0` separano la baseline lineare dal ricalcolo del Jacobiano; `lm` aggiunge la metrica.
  1. δ dal solver sui campioni di costruzione (J al WT)
  2. dose s* = argmin ‖sδ‖ con CR_min ≥ 0.9 e D_other ≤ 5% su SELECT (griglia log + raffinamento fine)
     →  C = ‖s*δ‖/‖W_ℓ‖
     (se nessuna scala è fattibile: C = ∞, si riporta il miglior CR_min con D ≤ 5%)
  3. TEST: CR_ab, CR_ba (IC Wilson), D_other al punto s*; curva completa CR_min(‖sδ‖)
  4. null: N_NULL direzioni casuali della stessa norma nello stesso layer → CR_min
  5. diagnostica lineare (solo K, nessun solve): ρ_MF = limite inferiore della norma relativa per margine medio γ;
     correlazione di Spearman con C (la geometria predice il costo?) e rapporto C/ρ_MF per layer
Statistica: mediana + IC95% bootstrap sulle coppie; confronti paired di log C con test di
permutazione per inversione di segno (11 confronti dichiarati, Bonferroni ×11):
  L4 vs L1, L4 vs L2, L4 vs L3 (con LM);  lm vs linear in ciascun layer (4, McNemar esatto sulla fattibilità).

Output: results/exp2.json, results/plots/exp2_dose_response.png, results/plots/exp2_effect.png
"""
import time

import numpy as np

from core import *

METRICS = {"linear": ("joint_qp", None), "lm κ=0": ("joint_lm", {"kappa": 0.0}), "lm": ("joint_lm", None)}


def null_cr(site, delta, s, X, y, rng):
    """CR_min (solo campioni a,b) di N_NULL direzioni casuali con la stessa norma di sδ."""
    sel = (y == site.a) | (y == site.b)
    f, ys = site.predictor(X[sel]), y[sel].cpu().numpy()
    norm = s * float(np.linalg.norm(delta))
    out = []
    for _ in range(N_NULL):
        g = rng.normal(size=delta.shape)
        g *= norm / max(np.linalg.norm(g), 1e-30)
        out.append(behavior_metrics(ys, f(g), site.B)["min_confusion"])
    return out


def statistics(cells: list[dict]):
    """Sintesi e test a partire dalle celle di exp2.json (ricalcolabile senza rifare l'esperimento)."""
    names = [LNAME[l] for l in LAYERS]
    pairs = [tuple(c["pair"]) for c in cells if c["layer"] == names[0] and c["metric"] == "lm"]
    C = {(n, m): np.array([c["C"] for c in cells if c["layer"] == n and c["metric"] == m]) for n in names for m in METRICS}
    summary = {}
    print(f"\n  {'layer':6s}{'metrica':8s}{'fattibili':>10s}{'C mediana [IC95%]':>26s}{'CR_min test':>13s}{'D test':>9s}{'M (miglior CR)':>16s}")
    for n in names:
        for m in METRICS:
            cs = [c for c in cells if c["layer"] == n and c["metric"] == m]
            fin = C[(n, m)][np.isfinite(C[(n, m)])]
            med = boot_median_ci(fin) if len(fin) else (float("nan"),) * 3
            summary[f"{n}|{m}"] = {"n_feasible": int(len(fin)), "C_median": med[0], "C_lo": med[1], "C_hi": med[2],
                                   "cr_min_test_median": float(np.median([c["cr_min"] for c in cs if c["status"] == "feasible"])) if len(fin) else float("nan"),
                                   "M_median": float(np.median([c["M_cr_min"] for c in cs]))}
            print(f"  {n:6s}{m:8s}{len(fin):>7d}/{len(EVAL_PAIRS)}{fmt_inf(med[0]):>12s} [{fmt_inf(med[1])},{fmt_inf(med[2])}]"
                  f"{summary[f'{n}|{m}']['cr_min_test_median']:>13.3f}"
                  f"{float(np.median([c['damage'] for c in cs if c['status'] == 'feasible'])) if len(fin) else float('nan'):>9.3f}"
                  f"{summary[f'{n}|{m}']['M_median']:>16.3f}")
    tests = {f"L4 vs {n} (lm)": paired_log_test(C[("L4", "lm")], C[(n, "lm")], 11, pairs) for n in names[:3]}
    tests.update({f"lm κ=0 vs linear ({n})": mcnemar_feasibility(C[(n, "lm κ=0")], C[(n, "linear")], 11) for n in names})
    tests.update({f"lm vs lm κ=0 ({n})": mcnemar_feasibility(C[(n, "lm")], C[(n, "lm κ=0")], 11) for n in names})
    print("\n  Confronti (famiglia dichiarata: 11 test, Bonferroni ×11).  L4 vs Lx: rapporto mediano di C paired,")
    print("  IC95% bootstrap sulle coppie e leave-one-class-out; i confronti QP/LM0 e LM0/LM sono paired McNemar.")
    for k, t in tests.items():
        if "only_a" in t:
            print(f"  {k:24s} {t['only_a']:>2d} / {t['only_b']:>2d} / {t['both']:>2d}   rapporto C={t['median_C_ratio_a_over_b']:.3f}   p_adj={fmt_p(t['p_adj'])}")
        else:
            lo_, hi_ = (math.exp(t["ci_lo"]), math.exp(t["ci_hi"])) if np.isfinite(t["ci_lo"]) else (float("nan"),) * 2
            loo = t.get("ratio_leave_one_class_out", [float("nan")] * 2)
            print(f"  {k:24s} n={t['n']:>2d}  rapporto={t['ratio']:.3f} [{lo_:.3f},{hi_:.3f}]  "
                  f"senza una classe [{loo[0]:.3f},{loo[1]:.3f}]  p_adj={fmt_p(t['p_adj'], t['p_adj_floor'])}")
    order = sorted(names, key=lambda n: (-summary[f"{n}|lm"]["n_feasible"], summary[f"{n}|lm"]["C_median"]
                                         if np.isfinite(summary[f"{n}|lm"]["C_median"]) else float("inf"),
                                         -summary[f"{n}|lm"]["M_median"]))
    best_layer = order[0]
    print(f"\n  layer con C minore con LM (ordine: più coppie fattibili, poi C mediana, poi M): {best_layer}")

    print("\n  ρ_MF (limite inferiore lineare, margine medio γ) vs C misurato (LM, coppie fattibili): Spearman [IC95% bootstrap] e C/ρ_MF mediano")
    rho = {n: np.array([c["rho_mf"] for c in cells if c["layer"] == n and c["metric"] == "lm"]) for n in names}
    allr, allc = np.concatenate([rho[n] for n in names]), np.concatenate([C[(n, "lm")] for n in names])
    sp = {"all": spearman_ci(allr, allc)}
    sp.update({n: spearman_ci(rho[n], C[(n, "lm")]) for n in names})
    for k, (r_, lo_, hi_) in sp.items():
        sel = np.ones(len(allr), bool) if k == "all" else np.array([n == k for n in names for _ in rho[n]])
        ratio = np.median((allc / allr)[sel & np.isfinite(allc)]) if (sel & np.isfinite(allc)).any() else float("nan")
        print(f"  {k:6s} rho_s = {r_:+.2f} [{lo_:+.2f},{hi_:+.2f}]   C/ρ_MF = {ratio:.2f}")
    summary["spearman_rho_mf_vs_C"] = sp

    return names, C, summary, tests, best_layer


def main():
    t0 = time.time()
    data, model = build_data(), load_model()
    rng = np.random.default_rng(0)
    cells, keep = [], {}
    for layer in LAYERS:
        bank = LayerBank(model, layer, data)
        for pair in EVAL_PAIRS:
            site = bank.site(pair)
            b_sel, b_te = base_acc_other(site, data.select), base_acc_other(site, data.test)
            geo = geometry(site)
            for metric, (solver, solver_cfg) in METRICS.items():
                delta = solve(solver, site, solver_cfg)
                pt, status, rs = choose(site, delta, data.select, b_sel)
                rt = sweep(site, delta, data.test, b_te)
                be = best_effort_point(rs)
                idx = {r["scale"]: i for i, r in enumerate(rt)}
                t_pt = sweep(site, delta, data.test, b_te, scales=[pt["scale"]])[0]
                t_be = rt[idx[be["scale"]]]
                null = null_cr(site, delta, pt["scale"], data.test.X, data.test.y, rng)
                cells.append({"layer": LNAME[layer], "metric": metric, "pair": list(pair), "status": status,
                              "rho_mf": geo["rho_mf"], "gamma_rel": geo["gamma_rel"], "c_ab": geo["c_ab"],
                              "C": pt["rel_norm"] if status == "feasible" else float("inf"),
                              "scale": pt["scale"], "rel_norm_point": pt["rel_norm"],
                              "cr_ab": t_pt["confusion_ab"], "cr_ba": t_pt["confusion_ba"],
                              "cr_min": t_pt["min_confusion"], "n_a": t_pt["n_a"], "n_b": t_pt["n_b"],
                              "damage": t_pt["damage"], "acc_other": t_pt["acc_other"],
                              "M_cr_min": t_be["min_confusion"], "M_damage": t_be["damage"],
                              "null_cr_min": null, "curve": [[r["rel_norm"], r["min_confusion"], r["damage"]] for r in rt]})
                if pair == REF_PAIR and metric == "lm":
                    keep[LNAME[layer]] = (delta, pt["scale"])
        print(f"  {LNAME[layer]} fatto  [{time.time() - t0:.0f}s]", flush=True)
        del bank

    names, C, summary, tests, best_layer = statistics(cells)

    # ── figure ───────────────────────────────────────────────────────────────
    style()
    cols_ = {n: LCOL[l] for n, l in zip(names, LAYERS)}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for c in cells:
        if c["metric"] == "lm":
            cv = np.array(c["curve"])
            ax[0].plot(cv[:, 0].clip(min=1e-3), cv[:, 1], color=cols_[c["layer"]], alpha=0.12, lw=0.8)
    for n in names:
        for metric, ls in (("linear", ":"), ("lm κ=0", "--"), ("lm", "-")):
            cv = np.array([c["curve"] for c in cells if c["layer"] == n and c["metric"] == metric])
            ax[0].plot(np.median(cv[:, :, 0], 0).clip(min=1e-3), np.median(cv[:, :, 1], 0),
                       color=cols_[n], lw=2.0 if metric == "lm" else 1.4, ls=ls,
                       label=f"{n} · {metric}")
    ax[0].axhline(CR_TARGET, color="k", ls="--", lw=0.8)
    ax[0].set(xscale="log", xlim=(1e-3, None), xlabel="norma relativa  ‖sδ‖/‖W_ℓ‖", ylabel="CR_min (TEST)", ylim=(-0.02, 1.02))
    ax[0].legend(fontsize=6, ncol=2)
    panel(ax[0], "A", "dose–risposta: QP, LM κ=0, LM")
    for i, n in enumerate(names):
        for k, (m, col, hollow) in enumerate((("lm", cols_[n], False), ("lm κ=0", "gray", False), ("linear", cols_[n], True))):
            v = C[(n, m)]
            x0 = i + (k - 1) * 0.25
            strip(ax[1], x0, v, col, width=0.12, hollow=hollow, seed=10 * i + k)
            nf = int((~np.isfinite(v)).sum())
            if nf:
                ax[1].text(x0, 0.97, f"∞×{nf}", transform=ax[1].get_xaxis_transform(),
                           ha="center", va="top", fontsize=7, color="red")
    ax[1].set_xticks(range(4), names)
    ax[1].set(yscale="log", xlim=(-0.6, 3.6), ylabel="C = ‖s*δ‖/‖W_ℓ‖  (SELECT)")
    ax[1].plot([], [], "o", color="black", label="LM κ>0")
    ax[1].plot([], [], "o", color="gray", label="LM κ=0")
    ax[1].plot([], [], "o", mfc="none", color="black", label="QP lineare")
    ax[1].legend(loc="upper left", bbox_to_anchor=(0, 0.88))
    panel(ax[1], "B", "costo C per layer (∞ = infattibile)")
    for n in names:                                           # C: geometria lineare vs costo misurato
        cs = [c for c in cells if c["layer"] == n and c["metric"] == "lm" and np.isfinite(c["C"])]
        ax[2].scatter([c["rho_mf"] for c in cs], [c["C"] for c in cs], s=14, color=cols_[n], alpha=0.7, label=n)
    lim = [1e-3, 5]
    ax[2].plot(lim, lim, "k--", lw=0.8)
    ax[2].set(xscale="log", yscale="log", xlabel="ρ_MF (limite inferiore lineare, solo da K)",
              ylabel="C misurato (LM, SELECT; ∞ omesso)")
    ax[2].legend(loc="upper left")
    panel(ax[2], "C", "la geometria predice il costo? (sopra la retta = non lineare)")
    savefig(fig, "exp2_dose_response.png")

    # figura 2: margini prima/dopo (REF_PAIR, layer migliore), steered vs null, danno collaterale
    bl = [l for l in LAYERS if LNAME[l] == best_layer][0]
    bank = LayerBank(model, bl, data)
    site = bank.site(REF_PAIR)
    delta, s_star = keep[best_layer]
    pert = perturbed(site, delta, s_star)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.1, 1.1]})
    for k, (src, tgt) in enumerate(((site.a, site.b), (site.b, site.a))):
        X = data.test.X[data.test.y == src]
        m0, m1 = true_margin(model, X, tgt), true_margin(pert, X, tgt)
        bins = np.linspace(min(m0.min(), m1.min()), max(m0.max(), m1.max()), 40)
        ax[k].hist(m0, bins=bins, color="gray", alpha=0.6, label="WT")
        ax[k].hist(m1, bins=bins, color=cols_[best_layer], alpha=0.6, label=f"perturbato (s*={s_star:.2f})")
        ax[k].axvline(0, color="k", lw=0.8)
        ax[k].set(xlabel=f"margine  f_{tgt} − max altri   (campioni di classe {src})", ylabel="n. esempi TEST")
        ax[k].legend(loc="upper center")
        panel(ax[k], "AB"[k], f"{src}→{tgt}  ({best_layer}, coppia {REF_PAIR[0]},{REF_PAIR[1]})")
    for k, n in enumerate(names):
        cs = [c for c in cells if c["layer"] == n and c["metric"] == "lm"]
        strip(ax[2], k, [c["cr_min"] for c in cs], cols_[n], width=0.12, seed=k)
        strip(ax[2], k + 0.4, [np.mean(c["null_cr_min"]) for c in cs], "gray", width=0.12, seed=50 + k)
        strip(ax[3], k, [c["damage"] for c in cs if c["status"] == "feasible"], cols_[n], width=0.2, seed=k)
    ax[2].set_xticks(np.arange(4) + 0.2, names)
    ax[2].set(ylabel="CR_min (TEST), punto s*", ylim=(-0.02, 1.02))
    ax[2].plot([], [], "o", color="gray", label="direzione casuale (media di 20)")
    ax[2].plot([], [], "o", color="black", label="controllo (colore del layer)")
    ax[2].legend(loc="center left", bbox_to_anchor=(0, 0.6))
    panel(ax[2], "C", "controllo vs null (stessa norma)")
    ax[3].set_xticks(range(4), names)
    ax[3].axhline(DMG_TARGET, color="k", ls="--", lw=0.8)
    ax[3].set(ylabel="D_other (TEST), punto s*")
    panel(ax[3], "D", "danno collaterale (solo coppie fattibili)")
    savefig(fig, "exp2_effect.png")

    dump_json({"best_layer": best_layer, "summary": summary, "tests": tests, "cells": cells,
               "cr_target": CR_TARGET, "dmg_target": DMG_TARGET}, OUT / "exp2.json")


if __name__ == "__main__":
    main()
