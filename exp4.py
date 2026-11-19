"""
exp4.py — LESS IS MORE
======================
E4  Persona vector, gate o pesi?  Tre classi di intervento sullo STESSO cavo, tre comportamenti, budget uguale.

Cavo ℓ = collegamento h_ℓ → z_{ℓ+1}.  Su di esso agiscono (stesso formalismo, vedi core.py):
  lm    h1,h2,h3   Δh = v          v da joint_lm (φ = 1)
  dm    h1,h2,h3   Δh = s·v        v = mean(H|src) − mean(H|tgt): la tecnica dei persona vectors, dose con segno
  gate  h3         Δh = π(x)v_ab + (1−π(x))v_ba   (φ = [π, 1−π]), stesso solver di lm
  W     L1–L4      Δz = δW·h(x)    pesi, joint_lm (swap: da exp2.json)

Comportamenti (stessa definizione per tutti i metodi):
  swap(a,b)   a↔b  (40 coppie)     M = CR_min(TEST) del miglior punto con D_other ≤ DMG_TARGET (scelto su SELECT)
  push(a,b)   a→b  (40 coppie)     idem, un solo verso
  suppress(c) c→∗  (10 classi)     idem: tasso con cui i campioni di c NON sono più predetti c

PARITÀ DI BUDGET: stesso solver (joint_lm, core.DEFAULTS), stessi N_JAC campioni per J, medie e centroidi, stessa
griglia di dosi; punto di lavoro = s con miglior obiettivo su SELECT sotto D ≤ 5%.

Teoria.  Per un sito costante a monte di una testa lineare, Δ(z_b−z_a) = (w_b−w_a)ᵀv per OGNI input: per lo swap
g_a = −g_b ⇒ Γ = 0 (regola di somma): impossibile.  push e suppress richiedono un segno di risposta COSTANTE
sul supporto ⇒ Γ > 0.  Gate e pesi rompono la regola perché φ dipende dall'input.  Γ_rel (exp1) è quindi un
predittore di M calcolabile senza risolvere nulla: il pannello D lo verifica (Spearman).

 A,B,C  M per metodo: swap, push, suppress (strip sulle unità: coppie o classi)
 D      traiettorie (CR_ab, CR_ba) in s, swap, coppia di riferimento (TEST)
 E      Γ_rel per metodo (swap pieno, push vuoto)
 F      M vs Γ_rel su tutte le celle
Statistica: differenze paired di M (swap e push), mediana + IC95% bootstrap sulle coppie, permutazione per
inversione di segno, min–max escludendo a turno una classe, Bonferroni ×4.  Diagnostica del gate: accuratezza del
probe e frazione di altre classi instradate su v_ab.

Output: results/exp4.json, results/plots/exp4_sites_behaviors.png
"""
import time

import numpy as np
import torch

from core import *

W_LAYERS = LAYERS                          # pesi da confrontare con push/suppress (costo: un LM per cella)
HID = list(ACT_SITES)
METHODS = [f"lm {n}" for n in HID] + [f"dm {n}" for n in HID] + ["gate h3"] + [LNAME[l] for l in W_LAYERS]
MCOL = {**{f"lm {n}": c for n, c in zip(HID, ("#8172B2", "#937860", "#000000"))},
        **{f"dm {n}": c for n, c in zip(HID, ("#B3A6D6", "#C9B49C", "#777777"))},
        "gate h3": "#E24A33", **{LNAME[l]: LCOL[l] for l in LAYERS}}
FAM = lambda m: "lm" if m.startswith("lm") else "dm" if m.startswith("dm") else "gate" if m.startswith("gate") else "pesi"
FCOL = {"lm": "#000000", "dm": "#8172B2", "gate": "#E24A33", "pesi": "#4C72B0"}


def fit(site, data, base_sel):
    """δ da joint_lm → (δ, punto) con miglior CR_min a D ≤ 5% su SELECT (a parità, norma minore)."""
    d = solve("joint_lm", site)
    return d, best_effort_point(sweep(site, d, data.select, base_sel))


def dm_vector(bank, B) -> np.ndarray:
    """Persona vector: mean(H|src) − mean(H|tgt)  (tgt = ∗: media di tutte le altre classi), su N_JAC campioni."""
    mean = lambda c: bank.cut_forward(bank.pool[c][:N_JAC])[0].mean(0)
    src, tgt = B.rules[0]
    neg = mean(tgt) if tgt is not None else torch.stack([mean(c) for c in range(10) if c != src]).mean(0)
    return (mean(src) - neg).double().cpu().numpy()


def gate_diag(site, ev, a, b):
    """(accuratezza del probe a vs b, frazione di altre classi instradate su v_ab) su TEST."""
    u, h = site.bank.split(ev)
    routed = (site.phi(u, h)[:, 0] > 0.5).cpu().numpy()
    y = ev.y_np
    return 0.5 * (routed[y == a].mean() + (~routed[y == b]).mean()), routed[~np.isin(y, [a, b])].mean()


def run_unit(B, kind, key, data, banks, swap_w, R, extra):
    """Tutti i metodi su un'unità (coppia o classe) di un comportamento: accumula in R[kind][metodo]."""
    ref = kind == "swap" and key == REF_PAIR
    put = lambda m, M, D, g: [R[kind][m][k].append(v) for k, v in zip(("M", "D", "gamma"), (M, D, g))]

    def finish(m, site, d, pt, b_te):
        t = sweep(site, d, data.test, b_te, scales=[pt["scale"]])[0]
        put(m, t["min_confusion"], t["damage"], geometry(site)["gamma_rel"])
        if ref:
            extra["traj"][m] = [(q["confusion_ab"], q["confusion_ba"]) for q in
                                sweep(site, d, data.test, b_te, signed=m.startswith("dm"))]

    for n in HID:
        site = banks[n].site(B)
        b_sel, b_te = base_acc_other(site, data.select), base_acc_other(site, data.test)
        d, pt = fit(site, data, b_sel)
        finish(f"lm {n}", site, d, pt, b_te)
        v = dm_vector(banks[n], B)
        finish(f"dm {n}", site, v, best_effort_point(sweep(site, v, data.select, b_sel, signed=True)), b_te)
        if n == "h3" and kind != "suppress":
            site = banks[n].site(B, feat="gate")
            d, pt = fit(site, data, b_sel)
            finish("gate h3", site, d, pt, b_te)
            if kind == "swap":
                pa, ro = gate_diag(site, data.test, *key)
                extra["gate"]["probe_acc"].append(pa)
                extra["gate"]["others_routed"].append(ro)
    for l in W_LAYERS:
        m, site = LNAME[l], banks[l].site(B)
        b_sel, b_te = base_acc_other(site, data.select), base_acc_other(site, data.test)
        if kind == "swap" and not ref:                               # swap: stesso risultato di exp2 (joint_lm)
            c = swap_w[(m, key)]
            put(m, c["M_cr_min"], c["M_damage"], geometry(site)["gamma_rel"])
            continue
        d, pt = fit(site, data, b_sel)
        finish(m, site, d, pt, b_te)


def main():
    t0 = time.time()
    data, model, e2 = build_data(), load_model(), load_json(OUT / "exp2.json")
    banks = {n: LayerBank(model, n, data) for n in (*HID, *W_LAYERS)}
    swap_w = {(c["layer"], tuple(c["pair"])): c for c in e2["cells"] if c["metric"] == "lm"}
    units = {"swap": [(swap(*p), p) for p in EVAL_PAIRS], "push": [(push(*p), p) for p in EVAL_PAIRS],
             "suppress": [(suppress(c), (c,)) for c in range(10)]}
    R = {k: {m: {"M": [], "D": [], "gamma": []} for m in METHODS} for k in units}
    extra = {"traj": {}, "gate": {"probe_acc": [], "others_routed": []}}
    for i, pair in enumerate(EVAL_PAIRS):
        for kind in ("swap", "push"):
            run_unit(units[kind][i][0], kind, pair, data, banks, swap_w, R, extra)
        print(f"  coppia {pair}  M(swap): " + "  ".join(f"{m}={R['swap'][m]['M'][-1]:.2f}" for m in ("lm h3", "gate h3", "L4"))
              + f"   [{time.time() - t0:.0f}s]", flush=True)
    for B, key in units["suppress"]:
        run_unit(B, "suppress", key, data, banks, swap_w, R, extra)
        print(f"  suppress {key[0]}  M: " + "  ".join(f"{m}={R['suppress'][m]['M'][-1]:.2f}" for m in ("lm h3", "dm h3", "L4"))
              + f"   [{time.time() - t0:.0f}s]", flush=True)

    # ── statistica ──
    family = [("lm h3", "L4"), ("lm h3", "gate h3"), ("dm h3", "L4"), ("gate h3", "L4")]
    tests = {kind: {f"{a} − {b}": paired_diff_test(R[kind][a]["M"], R[kind][b]["M"], len(family), EVAL_PAIRS)
                    for a, b in family} for kind in ("swap", "push")}
    print(f"\n  M = CR_min(TEST) del punto scelto su SELECT con D ≤ {DMG_TARGET:.0%}   |   Γ_rel mediano (da K, nessun solve)")
    print(f"  {'metodo':9s}" + "".join(f"{k:>34s}" for k in units))
    for m in METHODS:
        row = ""
        for kind in units:
            r = R[kind][m]
            if r["M"]:
                mm = boot_median_ci(r["M"])
                row += f"  {mm[0]:.3f} [{mm[1]:.3f},{mm[2]:.3f}]  Γ={np.median(r['gamma']):.3f}  "
            else:
                row += f"{'—':>34s}"
        print(f"  {m:9s}{row}")
    for kind, tt in tests.items():
        print(f"\n  Differenze paired di M, {kind} (Bonferroni ×{len(family)}; 'senza una classe' = min–max della mediana):")
        for k, t in tt.items():
            loo = t["median_diff_leave_one_class_out"]
            print(f"  {k:18s} Δmediana = {t['median_diff']:+.3f} [{t['ci_lo']:+.3f},{t['ci_hi']:+.3f}]  "
                  f"senza una classe [{loo[0]:+.3f},{loo[1]:+.3f}]  n = {t['n']:>2d}  p_adj = {fmt_p(t['p_adj'], t['p_adj_floor'])}")
    gam = np.array([g for k in units for m in METHODS for g in R[k][m]["gamma"]])
    Ms = np.array([x for k in units for m in METHODS for x in R[k][m]["M"]])
    sp = spearman_ci(gam, Ms)
    print(f"\n  Γ_rel predice M?  Spearman su {len(Ms)} celle = {sp[0]:+.2f} [{sp[1]:+.2f},{sp[2]:+.2f}]")
    g = extra["gate"]
    print(f"  gate: accuratezza del probe (a vs b, TEST) mediana = {np.median(g['probe_acc']):.3f};  "
          f"altre classi instradate su v_ab: mediana = {np.median(g['others_routed']):.3f}")

    # ── figure ──
    style()
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for j, kind in enumerate(units):
        a_ = ax[0, j]
        for i, m in enumerate(METHODS):
            if R[kind][m]["M"]:
                strip(a_, i, R[kind][m]["M"], MCOL[m], seed=i, width=0.16)
        a_.set_xticks(range(len(METHODS)), [m.replace(" ", "\n") for m in METHODS], fontsize=7)
        a_.axhline(CR_TARGET, color="k", ls="--", lw=0.8)
        a_.set(ylim=(-0.02, 1.02), ylabel=f"M (TEST), D ≤ {DMG_TARGET:.0%}")
        panel(a_, "ABC"[j], f"{kind}: miglior risultato a budget uguale")
    a_ = ax[1, 0]
    for m, tr in extra["traj"].items():
        tr = np.array(tr)
        a_.plot(tr[:, 0], tr[:, 1], {"lm": "--", "dm": ":", "gate": "-", "pesi": "-"}[FAM(m)], color=MCOL[m], lw=1.6)
        j = int(np.argmax(tr[:, 0] + tr[:, 1]))
        a_.annotate(m, (tr[j, 0], tr[j, 1]), color=MCOL[m], fontsize=7, fontweight="bold", xytext=(3, 3), textcoords="offset points")
    a_.plot([0, 1], [1, 0], color="gray", lw=0.6, ls=":")
    a_.set(xlabel="CR_ab (TEST)", ylabel="CR_ba (TEST)", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    panel(a_, "D", f"traiettorie in s, swap {REF_PAIR[0]}↔{REF_PAIR[1]}")
    a_ = ax[1, 1]
    for i, m in enumerate(METHODS):
        for kind, off, hollow in (("swap", -0.18, False), ("push", 0.18, True)):
            if R[kind][m]["gamma"]:
                strip(a_, i + off, R[kind][m]["gamma"], MCOL[m], width=0.12, hollow=hollow, seed=i)
    a_.set_xticks(range(len(METHODS)), [m.replace(" ", "\n") for m in METHODS], fontsize=7)
    a_.set(ylabel="Γ_rel (da K)", ylim=(-0.02, 1.02))
    a_.plot([], [], "o", color="gray", label="swap")
    a_.plot([], [], "o", mfc="none", color="gray", label="push")
    a_.legend(loc="upper left")
    panel(a_, "E", "capacità lineare Γ: swap vs push")
    a_ = ax[1, 2]
    for kind, mk in zip(units, ("o", "s", "^")):
        for f in FCOL:
            xs = [x for m in METHODS if FAM(m) == f for x in R[kind][m]["gamma"]]
            ys = [x for m in METHODS if FAM(m) == f for x in R[kind][m]["M"]]
            a_.scatter(np.clip(xs, 1e-4, None), ys, s=12, marker=mk, color=FCOL[f], alpha=0.5,
                       label=f if kind == "swap" else None)
    a_.set(xscale="log", xlabel="Γ_rel (clip 1e-4)", ylabel="M (TEST)", ylim=(-0.02, 1.02))
    a_.legend(loc="center left", fontsize=7)
    panel(a_, "F", f"Γ predice M?  Spearman = {sp[0]:+.2f}  (○ swap, □ push, △ suppress)")
    savefig(fig, "exp4_sites_behaviors.png")

    dump_json({"pairs": EVAL_PAIRS, "methods": METHODS, "results": R, "tests": tests, "spearman_gamma_M": sp,
               "trajectories_ref_pair": extra["traj"], "gate": extra["gate"]}, OUT / "exp4.json")


if __name__ == "__main__":
    main()
