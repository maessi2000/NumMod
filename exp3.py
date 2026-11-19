"""
exp3.py — LESS IS MORE
======================
E3  Teoria lineare e generalizzazione dello steering, sul layer con C minore (da exp2.json).

 A  Predizione lineare vs risposta reale (joint_qp, un pannello per layer): coppia di riferimento,
    200+200 campioni TEST (mai usati per costruire δ), margine con runner-up fissato k*:
        predetto  m₀ + s*·J(x)δ     reale  [f_tgt − f_k*](θ + s*δ)
    Nel readout (L4) il margine a k* fisso è ESATTAMENTE lineare in W (h non cambia): lo scarto
    cresce con la profondità, dove le maschere ReLU cambiano.  (predetto = m₀ + s·g(x)·(Φ(x)δWᵀ):
    una backward per tutti i campioni, senza costruire J.)
 B  Curva di apprendimento: CR_min(TEST) di joint_qp vs numero di campioni n per direzione che
    definiscono J (n ∈ {10,25,50,100,200}), mediana e IQR sulle coppie.  Teoria: la risposta fuori
    campione è regressione a kernel, Δm(x) = k(x)ᵀ(K+aI)⁻¹r; linea tratteggiata = PR(K) mediano (exp1).
 C  Affidabilità per input (40 coppie, joint_qp al punto di lavoro s*, 100 campioni TEST per direzione).
    Perché alcuni input NON seguono lo steering?  Due candidati, entrambi misurabili PRIMA di perturbare:
      novelty(x)  = 1 − k(x)ᵀ(K+aI)⁻¹k(x)/k(x,x): quota della direzione di risposta di x non coperta dai
                    campioni di costruzione (varianza residua del kernel, 0 = coperto, 1 = ortogonale);
      confidenza  = −margine WT verso il bersaglio: distanza dal confine di decisione.
    Si riporta il tasso di successo per quintile di ciascuna e la correlazione di Spearman per coppia
    (mediana e IC95% bootstrap sulle coppie; unità = coppia, non campione).

Output: results/exp3.json, results/plots/exp3_linear_theory.png
"""
import numpy as np
from scipy.stats import spearmanr

from core import *
from core import _runner_up

N_GRID = (10, 25, 50, 100, 200)
N_TEST = 200
N_REL = 100


def main():
    data, model = build_data(), load_model()
    e2, e1 = load_json(OUT / "exp2.json"), load_json(OUT / "exp1.json")
    lname = e2["best_layer"]
    layer = [l for l in LAYERS if LNAME[l] == lname][0]
    pr_med = float(np.median(e1["geometry"][lname]["PR"]))
    print(f"  layer di lavoro: {lname}   PR(K) mediano = {pr_med:.1f}")
    bank = LayerBank(model, layer, data)

    # ── A: predetto vs reale (REF_PAIR, joint_qp, tutti i layer) ────────────
    scat, err = {}, {}
    for l2 in LAYERS:
        bk = bank if l2 == layer else LayerBank(model, l2, data)
        st = bk.site(REF_PAIR)
        delta = solve("joint_qp", st)
        pt, _, _ = choose(st, delta, data.select, base_acc_other(st, data.select))
        s = pt["scale"] if pt["scale"] > 0 else 1.0
        pts = []
        for src, tgt in ((st.a, st.b), (st.b, st.a)):
            X = data.test.X[data.test.y == src][:N_TEST]
            pts.append(st.margin_pair(X, tgt, _runner_up(model(X), tgt), delta, s))   # (predetto, reale)
        scat[LNAME[l2]] = (s, pts)
        allp, alla = np.concatenate([p for p, _ in pts]), np.concatenate([a for _, a in pts])
        err[LNAME[l2]] = float(np.median(np.abs(alla - allp)) / max(np.median(np.abs(alla - np.median(alla))), 1e-12))
        if l2 != layer:
            del bk
    print("\n  errore lineare relativo (mediana |reale−predetto| / MAD del margine reale), joint_qp: "
          + "  ".join(f"{k}={v:.3f}" for k, v in err.items()))

    # ── B: curva di apprendimento ───────────────────────────────────────────
    lc = {n: [] for n in N_GRID}
    for n in N_GRID:
        for pair in EVAL_PAIRS:
            st = bank.site(pair, n)
            b_sel, b_te = base_acc_other(st, data.select), base_acc_other(st, data.test)
            delta = solve("joint_qp", st)
            pt, _, _ = choose(st, delta, data.select, b_sel)
            t = sweep(st, delta, data.test, b_te, scales=[pt["scale"]])[0]
            lc[n].append((t["min_confusion"], t["damage"]))
        print(f"  B  n={n:>3d}  CR_min mediana = {np.median([c for c, _ in lc[n]]):.3f}", flush=True)

    # ── C: affidabilità per input ───────────────────────────────────────────
    U, CONF, OK, rho_u, rho_c = [], [], [], [], []
    for pair in EVAL_PAIRS:
        st = bank.site(pair)
        delta = solve("joint_qp", st)
        pt, _, _ = choose(st, delta, data.select, base_acc_other(st, data.select))
        if pt["scale"] <= 0:                                  # nessuna dose utile: niente da spiegare
            continue
        u, c, ok = [], [], []
        for src, tgt in ((st.a, st.b), (st.b, st.a)):
            X = data.test.X[data.test.y == src][:N_REL]
            u.append(st.novelty(X, tgt, _runner_up(model(X), tgt)))
            c.append(-true_margin(model, X, tgt))
            ok.append(st.predictor(X)(delta, pt["scale"]) == tgt)
        u, c, ok = np.concatenate(u), np.concatenate(c), np.concatenate(ok).astype(float)
        U.append(u); CONF.append(c); OK.append(ok)
        if ok.std() > 0:
            rho_u.append(spearmanr(u, ok)[0]); rho_c.append(spearmanr(c, ok)[0])
    Ua, Ca, Oa = np.concatenate(U), np.concatenate(CONF), np.concatenate(OK)
    bu, bc = boot_median_ci(rho_u), boot_median_ci(rho_c)
    print(f"\n  C  affidabilità per input ({len(rho_u)} coppie con successi misti, {len(Oa)} campioni)")
    print(f"     Spearman(novelty, successo)   mediana {bu[0]:+.2f} [{bu[1]:+.2f},{bu[2]:+.2f}]")
    print(f"     Spearman(confidenza, successo) mediana {bc[0]:+.2f} [{bc[1]:+.2f},{bc[2]:+.2f}]")
    quint = lambda x: np.digitize(x, np.quantile(x, [0.2, 0.4, 0.6, 0.8]))
    rel = {}
    for name, x in (("novelty", Ua), ("confidenza", Ca)):
        q = quint(x)
        rel[name] = [(float(x[q == k].mean()), float(Oa[q == k].mean()), *wilson_ci(int(Oa[q == k].sum()), int((q == k).sum())))
                     for k in range(5)]
        print(f"     successo per quintile di {name:10s}: " + "  ".join(f"{r[1]:.2f}" for r in rel[name]))

    # ── figura ──────────────────────────────────────────────────────────────
    style()
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 4)
    for j, l2 in enumerate(LAYERS):
        ax = fig.add_subplot(gs[0, j])
        s, pts = scat[LNAME[l2]]
        for (p_, a_), col, lab in zip(pts, ("#4C72B0", "#DD8452"), (f"{REF_PAIR[0]}→{REF_PAIR[1]}", f"{REF_PAIR[1]}→{REF_PAIR[0]}")):
            ax.scatter(p_, a_, s=7, alpha=0.5, color=col, label=lab)
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set(xlabel="margine predetto (lineare)", ylabel="margine reale" if j == 0 else "")
        ax.set_title(f"{'A  ' if j == 0 else ''}{LNAME[l2]}  (s={s:.2f}, err. rel. {err[LNAME[l2]]:.2f})", loc="left", fontsize=8)
        if j == 0:
            ax.legend(loc="upper left")
    ax = fig.add_subplot(gs[1, :2])
    ns = np.array(N_GRID)
    q = np.array([np.quantile([c for c, _ in lc[n]], [0.25, 0.5, 0.75]) for n in N_GRID])
    ax.fill_between(ns, q[:, 0], q[:, 2], color=LCOL[layer], alpha=0.25)
    ax.plot(ns, q[:, 1], "o-", color=LCOL[layer], lw=2)
    ax.axhline(CR_TARGET, color="k", ls="--", lw=0.8)
    ax.axvline(pr_med, color="gray", ls=":", lw=1)
    ax.text(pr_med, 0.03, " PR(K)", color="gray", fontsize=8)
    ax.set(xscale="log", xlabel="campioni per direzione che definiscono J (n)", ylabel="CR_min (TEST)",
           ylim=(-0.02, 1.02))
    panel(ax, "B", f"curva di apprendimento, joint_qp, {lname} (banda = IQR)")
    for k_, (name, col, rho_) in enumerate((("novelty", "#C44E52", bu), ("confidenza", "#4C72B0", bc))):
        ax = fig.add_subplot(gs[1, 2 + k_])
        r = np.array(rel[name])
        ax.errorbar(r[:, 0], r[:, 1], yerr=[r[:, 1] - r[:, 2], r[:, 3] - r[:, 1]], fmt="o-", color=col, capsize=3)
        ax.set(xlabel=f"{name} (media del quintile)", ylabel="tasso di successo (TEST)" if k_ == 0 else "", ylim=(-0.02, 1.02))
        panel(ax, "CD"[k_], f"{name}: ρ_s per coppia = {rho_[0]:+.2f}")
    savefig(fig, "exp3_linear_theory.png")

    dump_json({"layer": lname, "pr_median": pr_med, "linear_rel_err": err,
               "learning_curve": {str(n): lc[n] for n in N_GRID},
               "reliability": {"spearman_novelty": bu, "spearman_confidence": bc, "quintiles": rel,
                               "n_pairs": len(rho_u)},
               "pairs": EVAL_PAIRS}, OUT / "exp3.json")


if __name__ == "__main__":
    main()
