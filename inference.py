"""
inference.py — LESS IS MORE
===========================
Applica i controlli ottimi (joint_qp e joint_lm, config core.DEFAULTS) alla coppia di riferimento sul layer con
C minore (exp2.json) e li ispeziona sul TEST.  Nessuna opzione: python inference.py

Tabella stampata: CR_ab, CR_ba (IC95% Wilson), acc. altre classi, danno D_other, acc. complessiva.
Figure (results/plots/):
  inf_examples.png   immagini TEST: predizione e probabilità, WT vs modelli perturbati
  inf_confusion.png  matrici di confusione 10×10 (righe normalizzate), celle a↔b cerchiate
  inf_margins.png    istogrammi del margine verso il bersaglio, WT vs perturbato, per direzione
  inf_perclass.png   Δ accuratezza per classe (punti %) per solver
  inf_delta.png      dove agisce δ (joint_lm, un pannello per layer; L1 = energia per pixel)
  inf_logit_path.png come la distribuzione softmax di due esempi si sposta al crescere della dose s
Salva anche results/perturbed_models.pt (state_dict dei modelli perturbati + metadati).
"""
import numpy as np
from matplotlib.patches import Rectangle

from core import *


def softmax(model, X):
    return torch.softmax(logits_of(model, X), 1).numpy()


def first_correct(model, data, cls, n):
    p = predict(model, data.test.X)
    idx = np.flatnonzero((data.test.y_np == cls) & (p == cls))
    return idx[:n].tolist()


def main():
    data, model, e2 = build_data(), load_model(), load_json(OUT / "exp2.json")
    lname = e2["best_layer"]
    layer = [l for l in LAYERS if LNAME[l] == lname][0]
    a, b = REF_PAIR
    bank = LayerBank(model, layer, data)
    site = bank.site(REF_PAIR)
    base_sel = base_acc_other(site, data.select)
    X, y = data.test.X, data.test.y_np
    print(f"  coppia {a}↔{b} | layer {lname} | soglie: CR_min ≥ {CR_TARGET:.0%}, D_other ≤ {DMG_TARGET:.0%}")

    models, info = {"WT": model}, {}
    for solver in SOLVERS:
        delta = solve(solver, site)
        pt, status, _ = choose(site, delta, data.select, base_sel)
        models[solver] = perturbed(site, delta, pt["scale"])
        info[solver] = {"cfg": DEFAULTS[solver], "scale": pt["scale"], "rel_norm": pt["rel_norm"], "status": status,
                        "delta": delta}
    torch.save({"pair": REF_PAIR, "layer": layer,
                "models": {k: m.state_dict() for k, m in models.items()},
                "meta": {k: {kk: vv for kk, vv in v.items() if kk != "delta"} for k, v in info.items()}},
               OUT / "perturbed_models.pt")
    pr = {k: predict(m, X) for k, m in models.items()}
    pm = {k: pair_metrics(y, p, a, b) for k, p in pr.items()}
    base_te = pm["WT"]["acc_other"]

    ci = lambda c, n: "[{:.1f},{:.1f}]".format(*(100 * v for v in wilson_ci(int(round(c * n)), n)))
    print(f"\n  {'modello':20s}{'s*':>6s}{'‖sδ‖/‖W‖':>10s}{'stato':>13s}{'CR_ab [IC95%]':>22s}{'CR_ba [IC95%]':>22s}"
          f"{'acc altre':>10s}{'D_other':>9s}{'acc tot':>9s}")
    for k, m in pm.items():
        i = info.get(k, {})
        print(f"  {k:20s}{i.get('scale', 0):>6.2f}{i.get('rel_norm', 0):>10.4f}{i.get('status', '—'):>13s}"
              f"{100 * m['confusion_ab']:>8.1f}% {ci(m['confusion_ab'], m['n_a']):>12s}"
              f"{100 * m['confusion_ba']:>8.1f}% {ci(m['confusion_ba'], m['n_b']):>12s}"
              f"{100 * m['acc_other']:>9.1f}%{100 * relative_damage(m['acc_other'], base_te):>8.1f}%"
              f"{100 * m['overall_acc']:>8.1f}%")

    style()
    names = list(models)
    # ── 1. esempi ────────────────────────────────────────────────────────────
    others = [c for c in range(10) if c not in (a, b)]
    idxs = first_correct(model, data, a, 3) + first_correct(model, data, b, 3) + \
        first_correct(model, data, others[0], 1) + first_correct(model, data, others[1], 1)
    probs = {k: softmax(m, X[idxs]) for k, m in models.items()}
    fig, axes = plt.subplots(len(names), len(idxs), figsize=(1.55 * len(idxs), 1.75 * len(names)), squeeze=False)
    for r, k in enumerate(names):
        for c, i in enumerate(idxs):
            ax = axes[r, c]
            ax.imshow(X[i, 0].cpu().numpy(), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            p = int(probs[k][c].argmax())
            col = "tab:green" if p == y[i] else ("tab:orange" if {int(y[i]), p} == {a, b} else "tab:red")
            ax.set_title(f"{p} ({100 * probs[k][c].max():.0f}%)", fontsize=8, color=col)
            if c == 0:
                ax.set_ylabel(k.replace("joint_", ""), fontsize=8)
            if r == 0:
                ax.set_xlabel(f"vera {y[i]}", fontsize=8)
                ax.xaxis.set_label_position("top")
    fig.suptitle(f"verde = corretto, arancio = swap {a}↔{b}, rosso = altro errore", fontsize=9, y=1.0)
    savefig(fig, "inf_examples.png")

    # ── 2. confusione ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.5), squeeze=False)
    for ax, k in zip(axes[0], names):
        cm = np.zeros((10, 10))
        np.add.at(cm, (y, pr[k]), 1)
        cm = 100 * cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.grid(False)
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 1:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[i, j] > 60 else "black")
        for (i, j) in ((a, b), (b, a)):
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=1.5))
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("predetta")
        ax.set_title(k.replace("joint_", ""))
    axes[0, 0].set_ylabel("vera")
    savefig(fig, "inf_confusion.png")

    # ── 3. margini ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, len(SOLVERS), figsize=(3.3 * len(SOLVERS), 5.2), squeeze=False)
    for j, solver in enumerate(SOLVERS):
        for i, (src, tgt) in enumerate(((a, b), (b, a))):
            ax, Xs = axes[i, j], X[data.test.y == src]
            m0, m1 = true_margin(model, Xs, tgt), true_margin(models[solver], Xs, tgt)
            bins = np.linspace(min(m0.min(), m1.min()), max(m0.max(), m1.max()), 40)
            ax.hist(m0, bins=bins, color="gray", alpha=0.6, label="WT")
            ax.hist(m1, bins=bins, color=SCOL[solver], alpha=0.6, label="perturbato")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_xlabel(f"margine verso {tgt} (classe {src})")
            if j == 0:
                ax.set_ylabel("n. esempi TEST")
            if i == 0:
                ax.set_title(solver.replace("joint_", ""))
            if i == 0 and j == 0:
                ax.legend()
    savefig(fig, "inf_margins.png")

    # ── 4. per classe ────────────────────────────────────────────────────────
    acc = {k: np.array([np.mean(pr[k][y == c] == c) for c in range(10)]) * 100 for k in names}
    D = np.array([acc[s] - acc["WT"] for s in SOLVERS])
    fig, ax = plt.subplots(figsize=(8.5, 2.2))
    lim = max(abs(D).max(), 1.0)
    im = ax.imshow(D, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for i in range(D.shape[0]):
        for j in range(10):
            ax.text(j, i, f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(10), [f"{c}\n({acc['WT'][c]:.0f}%)" for c in range(10)])
    ax.set_yticks(range(len(SOLVERS)), [s.replace("joint_", "") for s in SOLVERS])
    ax.set_xlabel("classe vera (accuratezza WT)")
    fig.colorbar(im, ax=ax, label="Δ acc. (pp)", fraction=0.03)
    savefig(fig, "inf_perclass.png")

    # ── 5. dove agisce δ (joint_lm, un pannello per layer) ───────────────────
    fig, axes = plt.subplots(1, len(LAYERS), figsize=(3.6 * len(LAYERS), 3.4), squeeze=False)
    for ax, l in zip(axes[0], LAYERS):
        bk = bank if l == layer else LayerBank(model, l, data)
        st = bk.site(REF_PAIR)
        d = solve("joint_lm", st)
        pt, status, _ = choose(st, d, data.select, base_sel)
        s_show = pt["scale"] if status == "feasible" else 1.0       # infattibile: si mostra la soluzione s=1
        tag = "" if status == "feasible" else " (s=1, infatt.)"
        Wd = (s_show * d).reshape(weight_of(model, l).shape)
        if l == LAYERS[0]:
            im = ax.imshow(np.sqrt((Wd ** 2).sum(0)).reshape(28, 28), cmap="magma")
            ax.set_title(f"{LNAME[l]}: energia per pixel{tag}", fontsize=9)
        else:
            v = np.abs(Wd).max()
            im = ax.imshow(Wd, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
            ax.set_title(f"{LNAME[l]}: s·δ {Wd.shape[0]}×{Wd.shape[1]}{tag}", fontsize=9)
            ax.set_xlabel("unità in ingresso")
            ax.set_ylabel("unità in uscita")
            if l == LAYERS[-1]:
                ax.set_yticks(range(10))
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
        if l != layer:
            del bk
    savefig(fig, "inf_delta.png")

    # ── 6. cammino softmax al crescere della dose (joint_lm) ────────────────
    ex = [first_correct(model, data, a, 1)[0], first_correct(model, data, b, 1)[0]]
    delta, s_star = info["joint_lm"]["delta"], info["joint_lm"]["scale"]
    doses = [0.0, 0.5, 1.0, 1.5, 2.0]
    fig, axes = plt.subplots(len(doses) + 1, len(ex), figsize=(3.6 * len(ex), 1.25 * (len(doses) + 2)),
                             gridspec_kw={"height_ratios": [2.2] + [1] * len(doses)}, squeeze=False)
    for c, i in enumerate(ex):
        axes[0, c].imshow(X[i, 0].cpu().numpy(), cmap="gray")
        axes[0, c].set_xticks([]); axes[0, c].set_yticks([]); axes[0, c].grid(False)
        axes[0, c].set_title(f"esempio TEST, classe vera {y[i]}", fontsize=9)
        for r, f in enumerate(doses, start=1):
            pp = softmax(perturbed(site, delta, f * s_star), X[i:i + 1])[0]
            axes[r, c].bar(range(10), pp, color=["#4C72B0" if k == a else "#DD8452" if k == b else "#BBBBBB" for k in range(10)])
            axes[r, c].set_ylim(0, 1)
            axes[r, c].set_xticks(range(10) if r == len(doses) else [])
            axes[r, c].set_ylabel(f"s={f * s_star:.2f}", fontsize=7)
    fig.suptitle(f"softmax vs dose (joint_lm, {lname}); blu = classe {a}, arancio = classe {b}", fontsize=9, y=1.0)
    savefig(fig, "inf_logit_path.png")


if __name__ == "__main__":
    main()
