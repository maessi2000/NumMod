"""
exp5.py — LESS IS MORE: TRANSFORMER SITES
==========================================
Stesso framework di exp1–exp4 applicato a TinyLM (color naming, vedi core_transformers.py).

Per ognuna delle 40 coppie di valutazione (a,b) e ognuno dei 7 siti
  W_head, W_embed          pesi
  embed, attn1, res1, attn2, res2   intervento additivo COSTANTE sulla posizione del token-colore
(mlp1, mlp2 erano duplicati esatti di res1, res2 e sono stati rimossi)

PROTOCOLLO (tutto scelto su SELECT, report su TEST; sequenze disgiunte fra gli split; soglie da core.py)
  1. solver FISSO: core.solve_lm (κ = 0, α = 1e-2, 3 linearizzazioni), nessuna griglia (costo)
  2. punto di lavoro s* = argmin ‖sδ‖/norma_sito con CR_min ≥ CR_TARGET e D_other ≤ DMG_TARGET su SELECT
     (griglia log + raffinamento fine) → C.  Infattibile: C = ∞, si riporta M
  3. due compiti, stessa definizione per tutti (tranne dove indicato):
       M_min = CR_min(TEST) del miglior punto con D ≤ DMG_TARGET (swap bidirezionale a↔b; anche per le celle infattibili)
       M_uni = CR_ab(TEST) solo a→b, vettore risolto e dose scelta per quel solo compito (come exp4)
  4. TEST: CR_ab, CR_ba, D_other al punto s*;  null: direzioni casuali di pari norma e stesso supporto
  5. curve dose–risposta (CR_ab, CR_ba, D in funzione di ρ = ‖sδ‖/norma_sito) su SELECT, per ogni cella
  6. controllo di propagazione: variazione dei logit per interventi sui siti; attn2/res2 sul token-colore
     devono essere nulli perché dopo attn2 non resta comunicazione cross-position. La deviazione della relazione
     fra i due versi è riportata solo per embed/attn1/res1 come descrittiva, non come identità della regola di somma;
     res2-query sarebbe un sanity check separato, non parte del confronto principale.
  7. probe a↔b sul residuo finale, solo celle fattibili (vedi core_transformers.probe_diagnostics):
       swap       transfer < 0.5 (caso) e refit ≥ 0.9   la direzione a↔b è invertita ma ancora separabile
       invariata  transfer ≥ 0.9 e refit ≥ 0.9          la rappresentazione non cambia, cambia solo la lettura a valle
       erasure    refit < 0.7                           la distinzione a↔b collassa
       misto      altrimenti                            (soglie dichiarate a priori)

CLAIM E LIMITI
  1. Solver: una sola configurazione, senza tuning. "Infattibile" vuol dire infattibile con QUESTO solver, non è una
     prova di impossibilità. Dove un sito è già fattibile (pesi), C è un limite superiore del C ottimizzato.
  2. Tutti i siti attivazionali iniettano un vettore costante nella posizione del token-colore, anche embed.
     Il readout legge la query finale. Dopo attn2 non esistono più operazioni cross-position: perturbare il token-colore
     in attn2 o res2 non può quindi modificare i logit. Questi siti sono controlli causali negativi, non test della
     regola di somma. La relazione res2 ≡ bias della testa (Δz = W_head p) vale soltanto nel controllo separato
     res2-query, non nel protocollo principale. Per embed/attn1/res1 l'effetto può propagarsi alla query attraverso
     uno o più blocchi di attenzione.
  3. Nessun gate è implementato (né sulla posizione né sul contenuto): exp5 NON dice se un intervento condizionato
     all'input, come il gate di exp4, risolva lo swap. Un gate sulla sola posizione del colore non rompe la regola di
     somma a res2: servirebbe un gate sul contenuto (a vs b).
  4. Fra i pesi sono testati solo W_head (readout lineare: Δz = ΔW h(x), steering gated dalla rappresentazione) e
     W_embed (lookup table: l'insieme delle etichette coincide con il vocabolario d'ingresso e lo swap è uno scambio
     di righe). Nessun peso interno (qkv, out, MLP): "pesi vs attivazioni" non si estende ai pesi interni
     (cfr. exp2, dove L1–L3 si comportano diversamente da L4).
  5. C è in unità di ‖W‖_F (pesi) o ‖h‖ (attivazioni): confrontabile solo DENTRO la famiglia. Fra famiglie: M_min,
     M_uni, fattibilità (norm-free).
  6. M_uni non è calcolato per W_embed (costo del Jacobiano); per gli altri la dose è scelta su una griglia
     dimezzata (RHO[::2]) di SELECT.
  7. Le curve dose–risposta sono su SELECT (nessun forward in più); il punto di lavoro è riportato su TEST.
  8. Il probe legge solo il residuo finale alla query (ultima posizione), distinto dalla posizione perturbata;
     è calcolato solo sulle celle fattibili: per le
     famiglie senza celle fattibili non si dice nulla sulla rappresentazione. W_head: non definito (feature identiche
     al WT per identità). res2: il refit è invariante per traslazione, informativo solo il transfer.
  9. Task sintetico, modello encoder (attenzione bidirezionale); le 40 coppie non sono indipendenti (ogni classe
     compare in più coppie): le mediane con IC bootstrap sulle coppie sono descrittive, senza test di ipotesi.

Output: results/exp5.json, results/plots/exp5_dose_response.png, results/plots/exp5_swap_vs_erasure.png
"""
import time
from collections import Counter

import numpy as np
import torch
import matplotlib.pyplot as plt

from core import (EVAL_PAIRS, CR_TARGET, DMG_TARGET, RHO, pair_metrics, best_effort_point, boot_median_ci, capacity,
                  style, savefig, panel, strip, dump_json, OUT, fmt_inf)
from core_transformers import (SITES, WEIGHT_SITES, ACT_SITES, UNI_SITES, ALPHA_TF, ITERS_TF, RHO_UNI, TFSite, TFEval,
                               load_tiny_lm, build_color_data, lm_forward, solve_tf, sweep_tf, choose_tf,
                               pick_uni, probe_diagnostics, null_cr_tf, sum_rule, NAN_PROBE)

FAM = {"pesi": list(WEIGHT_SITES), "attivazioni": ACT_SITES}
UNIT = {"pesi": "‖W‖", "attivazioni": "‖h‖"}
SITE_COLOR = {"W_head": "#C44E52", "W_embed": "#8172B2", "embed": "#4C72B0", "attn1": "#64B5CD",
              "res1": "#55A868", "attn2": "#843C39", "res2": "#DD8452"}
SITE_LABEL = {"W_head": "W_head", "W_embed": "W_embed", "embed": "embed", "attn1": "attn₁",
              "res1": "res₁", "attn2": "attn₂", "res2": "res₂"}
nan = float("nan")
K_RHO1 = int(np.argmin(np.abs(RHO - 1.0)))      # indice della griglia più vicino a ρ = 1


def curve_of(recs) -> list:
    """[[ρ, CR_ab, CR_ba, D]] sulla griglia RHO (primi len(RHO) record di choose_tf; δ = 0: curva piatta)."""
    g = recs[:len(RHO)] if len(recs) >= len(RHO) else [recs[0]] * len(RHO)
    return [[float(r_), c["confusion_ab"], c["confusion_ba"], c["damage"]] for r_, c in zip(RHO, g)]


def run_cell(site, ev_sel, ev_test, base_sel, base_test, pool, test, rng) -> dict:
    """Una cella (sito, coppia): swap bidirezionale (C, M_min), compito unidirezionale (M_uni), controlli."""
    a, b = site.a, site.b
    at_test = lambda d, s: sweep_tf(site, d, ev_test, base_test, scales=[s])[0]
    # ── swap a↔b ──
    delta = solve_tf(site)
    pt, status, recs = choose_tf(site, delta, ev_sel, base_sel)
    be = best_effort_point(recs)
    t_pt, t_be = at_test(delta, pt["scale"]), at_test(delta, be["scale"])
    # ── solo a→b (W_embed escluso) ──
    m_uni = d_uni = nan
    if site.name in UNI_SITES:
        d_u = solve_tf(site, "ab")
        p_u = pick_uni(sweep_tf(site, d_u, ev_sel, base_sel, rho=RHO_UNI))
        t_u = at_test(d_u, p_u["scale"])
        m_uni, d_uni = t_u["confusion_ab"], t_u["damage"]
    # ── capacità lineare Γ_rel (da K = JJᵀ al WT; W_embed escluso: costo del Jacobiano) ──
    gamma_rel = nan
    if site.name != "W_embed":
        J0, _ = site.system_at(None)
        gamma_rel = capacity(J0 @ J0.T) / float(np.sqrt(max(np.mean(np.sum(J0 ** 2, 1)), 1e-30)))
    # ── controlli ──
    dn = float(np.linalg.norm(delta))
    dev = nan
    if site.name in {"embed", "attn1", "res1"} and dn > 0:  # asimmetria empirica dei due versi a ρ = 1
        sr = sum_rule(site, delta, site.wnorm / dn, ev_test)
        dev = abs(sr[0] + sr[1]) / max(abs(sr[0]), abs(sr[1]), 1e-12)
    ev_ab = ev_test.sub((ev_test.y == a) | (ev_test.y == b))
    probe = probe_diagnostics(site, delta, pt["scale"], pool, test) if status == "feasible" else dict(NAN_PROBE)
    return {"site": site.name, "pair": [a, b], "status": status,
            "C": pt["rel_norm"] if status == "feasible" else float("inf"),
            "scale": pt["scale"], "rel_norm_point": pt["rel_norm"],
            "cr_ab": t_pt["confusion_ab"], "cr_ba": t_pt["confusion_ba"], "cr_min": t_pt["min_confusion"],
            "n_a": t_pt["n_a"], "n_b": t_pt["n_b"], "damage": t_pt["damage"], "acc_other": t_pt["acc_other"],
            "M_cr_min": t_be["min_confusion"], "M_damage": t_be["damage"],
            "M_uni": m_uni, "D_uni": d_uni,
            **probe,
            "null_cr_min": null_cr_tf(site, delta, pt["scale"], ev_ab, rng=rng),
            "sum_rule_dev": dev, "gamma_rel": gamma_rel, "curve": curve_of(recs),
            "delta_norm": dn, "wnorm": site.wnorm}


def classify(tr: float, rf: float) -> str:
    """Soglie a priori (caso = 0.5), vedi docstring del modulo."""
    if rf < 0.7:
        return "erasure"
    if rf >= 0.9 and tr >= 0.9:
        return "invariata"
    if rf >= 0.9 and tr < 0.5:
        return "swap"
    return "misto"


def statistics(cells: list[dict]):
    """Sintesi per sito (ricalcolabile da exp5.json).  Ordine delle celle di ogni sito = EVAL_PAIRS."""
    col = lambda s, k: np.array([c[k] for c in cells if c["site"] == s], dtype=float)
    fin_ = lambda x: x[np.isfinite(x)]
    med = lambda x: float(np.median(x)) if len(x) else nan
    ci = lambda x: boot_median_ci(fin_(x)) if len(fin_(x)) else (nan,) * 3
    summary = {}
    for s in SITES:
        cs = [c for c in cells if c["site"] == s]
        feas = [c for c in cs if c["status"] == "feasible"]
        cm, mm, mu = ci(col(s, "C")), ci(col(s, "M_cr_min")), ci(col(s, "M_uni"))
        summary[s] = {"n_feasible": len(feas), "C_median": cm[0], "C_lo": cm[1], "C_hi": cm[2],
                      "M_min_median": mm[0], "M_min_lo": mm[1], "M_min_hi": mm[2],
                      "M_uni_median": mu[0], "M_uni_lo": mu[1], "M_uni_hi": mu[2],
                      "cr_min_test_median_feasible": med([c["cr_min"] for c in feas]),
                      "damage_median_feasible": med([c["damage"] for c in feas]),
                      "cr_min_free_select_median": med([max(min(r[1], r[2]) for r in c["curve"]) for c in cs]),
                      "damage_rho1_select_median": med([c["curve"][K_RHO1][3] for c in cs]),
                      "sum_rule_dev_median": med(fin_(col(s, "sum_rule_dev"))),
                      "gamma_rel_median": med(fin_(col(s, "gamma_rel")))}
    print(f"\n  soglie: CR_min ≥ {CR_TARGET:.0%}, D_other ≤ {DMG_TARGET:.0%}  |  solver fisso LM: α = {ALPHA_TF:g}, iters = {ITERS_TF}")
    for fam, members in FAM.items():
        print(f"\n  famiglia: {fam}   (C in unità di {UNIT[fam]}; M_min, M_uni: norm-free)")
        print(f"  {'sito':9s}{'fattibili':>10s}{'C mediana [IC95%]':>26s}{'M_min [IC95%]':>24s}{'M_uni [IC95%]':>24s}"
              f"{'CR_min*':>9s}{'D*':>7s}{'CR_min lib.':>12s}{'D(ρ=1)':>8s}{'dev somma':>11s}{'Γ_rel':>8s}")
        order = sorted(members, key=lambda s: (-summary[s]["n_feasible"],
                                               summary[s]["C_median"] if np.isfinite(summary[s]["C_median"]) else float("inf"),
                                               -summary[s]["M_min_median"]))
        for s in order:
            r = summary[s]
            uni = (f"{r['M_uni_median']:>9.3f} [{r['M_uni_lo']:.3f},{r['M_uni_hi']:.3f}]"
                   if np.isfinite(r["M_uni_median"]) else f"{'n.d.':>24s}")
            print(f"  {s:9s}{r['n_feasible']:>7d}/{len(EVAL_PAIRS)}"
                  f"{fmt_inf(r['C_median']):>10s} [{fmt_inf(r['C_lo'])},{fmt_inf(r['C_hi'])}]"
                  f"{r['M_min_median']:>9.3f} [{r['M_min_lo']:.3f},{r['M_min_hi']:.3f}]{uni}"
                  f"{r['cr_min_test_median_feasible']:>9.3f}{r['damage_median_feasible']:>7.3f}"
                  f"{r['cr_min_free_select_median']:>12.3f}{r['damage_rho1_select_median']:>8.3f}"
                  f"{r['sum_rule_dev_median']:>11.1e}{r['gamma_rel_median']:>8.3f}")
    print("  (* = mediana sulle sole celle fattibili: condizionata alla fattibilità.  CR_min lib. = massimo su ρ di "
          "min(CR_ab, CR_ba) su SELECT, senza vincolo sul danno;  D(ρ=1) = danno su SELECT a ρ ≈ 1;")
    print("   dev somma = |Δab+Δba|/max|Δ| a ρ = 1: ≈0 ⇒ shift opposti per identità, swap impossibile;")
    print("   Γ_rel = dist(0, conv{J_i})/√mean‖J_i‖² da K al WT: ≈0 ⇒ nessun controllo lineare alza tutti i margini)")
    return summary


def probe_report(cells: list[dict]) -> dict:
    """Swap / invariata / erasure per sito (celle fattibili; W_head escluso: feature identiche al WT)."""
    print("\n  probe a↔b sul residuo finale, su sequenze di TEST (solo celle fattibili).  W_head: n.d. (X_p ≡ X_wt)")
    print(f"  {'sito':9s}{'n':>4s}{'tetto WT':>10s}{'transfer':>10s}{'refit':>8s}{'swap':>6s}{'invariata':>11s}{'erasure':>9s}{'misto':>7s}")
    out = {}
    for s in SITES:
        if s == "W_head":
            continue
        fin = [c for c in cells if c["site"] == s and c["status"] == "feasible"]
        if not fin:
            print(f"  {s:9s}{0:>4d}      (nessuna cella fattibile: nessuna conclusione sulla rappresentazione)")
            continue
        tr, rf = np.array([c["probe_transfer"] for c in fin]), np.array([c["probe_refit"] for c in fin])
        cnt = Counter(classify(t, r) for t, r in zip(tr, rf))
        out[s] = {"n": len(fin), **{k: cnt.get(k, 0) for k in ("swap", "invariata", "erasure", "misto")}}
        print(f"  {s:9s}{len(fin):>4d}{np.median([c['probe_wt'] for c in fin]):>10.2f}{np.median(tr):>10.2f}"
              f"{np.median(rf):>8.2f}{out[s]['swap']:>6d}{out[s]['invariata']:>11d}{out[s]['erasure']:>9d}{out[s]['misto']:>7d}")
    return out


# ─── figure ──────────────────────────────────────────────────────────────
def fig_dose_response(cells):
    """Righe: CR_min(ρ), D(ρ) su SELECT (mediana + coppie) e costo C.  Colonne: famiglie (norme diverse ⇒ assi diversi)."""
    style()
    fig, ax = plt.subplots(3, 2, figsize=(11, 10.5), gridspec_kw={"height_ratios": [1.1, 1.1, 0.9]})
    x = RHO.clip(min=1e-3)
    for j, (fam, members) in enumerate(FAM.items()):
        unit, ticks = UNIT[fam], []
        for i, s in enumerate(members):
            cs = [c for c in cells if c["site"] == s]
            cv = np.array([c["curve"] for c in cs])                               # [pairs, K, 4]: ρ, CR_ab, CR_ba, D
            for r_, y_ in enumerate((np.minimum(cv[:, :, 1], cv[:, :, 2]), cv[:, :, 3])):
                for row in y_:
                    ax[r_, j].plot(x, row, color=SITE_COLOR[s], alpha=0.08, lw=0.7)
                ax[r_, j].plot(x, np.median(y_, 0), color=SITE_COLOR[s], lw=2.2, label=SITE_LABEL[s])
            ax[0, j].plot(x, np.median(np.maximum(cv[:, :, 1], cv[:, :, 2]), 0), color=SITE_COLOR[s], lw=1.3, ls="--")
            fin = np.array([c["C"] for c in cs])
            strip(ax[2, j], i, fin, SITE_COLOR[s], seed=i)
            ticks.append(f"{SITE_LABEL[s]}\n{int(np.isfinite(fin).sum())}/{len(fin)}")
        ax[0, j].plot([], [], color="gray", lw=2.2, label="CR_min")
        ax[0, j].plot([], [], color="gray", lw=1.3, ls="--", label="max(CR_ab, CR_ba)")
        for r_, (yl, ref) in enumerate((("CR_min (SELECT)", CR_TARGET), ("D_other (SELECT)", DMG_TARGET))):
            ax[r_, j].axhline(ref, color="k", ls="--", lw=0.8)
            ax[r_, j].set(xscale="log", xlim=(1e-3, 3.5), ylim=(-0.02, 1.02), xlabel=f"norma relativa  ‖sδ‖/{unit}", ylabel=yl)
            ax[r_, j].legend(loc="upper left", fontsize=7)
        panel(ax[0, j], "AB"[j], f"swap a↔b, {fam} (mediana; sottili: coppie)")
        panel(ax[1, j], "CD"[j], f"danno alle altre classi, {fam}")
        ax[2, j].set_xticks(range(len(members)), ticks)
        ax[2, j].set(yscale="log", ylim=(1e-3, 5), xlim=(-0.6, len(members) - 0.4), ylabel=f"C = ‖s*δ‖/{unit}  (SELECT)")
        if not np.isfinite([c["C"] for c in cells if c["site"] in members]).any():
            ax[2, j].text(0.5, 0.5, "nessuna coppia fattibile (C = ∞)", transform=ax[2, j].transAxes,
                          ha="center", color="gray", fontsize=8)
        panel(ax[2, j], "EF"[j], f"costo C, {fam} (etichetta: n. coppie fattibili)")
    savefig(fig, "exp5_dose_response.png")


def fig_swap_vs_erasure(cells):
    """Riga alta: piano dello swap per sito.  Riga bassa: M_min / M_uni, probe, controllo null."""
    style()
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(15, 7.2))
    gs = fig.add_gridspec(2, len(SITES))
    by = {s: [c for c in cells if c["site"] == s] for s in SITES}
    for i, s in enumerate(SITES):
        ax, cs = fig.add_subplot(gs[0, i]), by[s]
        xy = np.array([[c["cr_ab"], c["cr_ba"]] for c in cs]) + rng.uniform(-0.02, 0.02, (len(cs), 2))
        f = np.array([c["status"] == "feasible" for c in cs])
        ax.scatter(xy[f, 0], xy[f, 1], s=14, color=SITE_COLOR[s], alpha=0.7)
        ax.scatter(xy[~f, 0], xy[~f, 1], s=14, facecolors="none", edgecolors=SITE_COLOR[s], alpha=0.8)
        ax.plot([0, 1], [0, 1], color="gray", lw=0.5, ls=":")
        ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel="CR_ab")
        if i == 0:
            ax.set_ylabel("CR_ba (TEST)")
        ax.set_title(f"{'A  ' if i == 0 else ''}{SITE_LABEL[s]}  ({int(f.sum())}/{len(f)})", loc="left", fontsize=8)
    ticks = [SITE_LABEL[s] for s in SITES]
    sep = len(WEIGHT_SITES) - 0.5

    def decorate(ax, ylab):
        ax.set_xticks(range(len(SITES)), ticks, fontsize=7, rotation=30)
        ax.axvline(sep, color="gray", lw=0.6, ls="--", alpha=0.7)
        ax.set(xlim=(-0.6, len(SITES) - 0.4), ylim=(-0.02, 1.02), ylabel=ylab)

    ax = fig.add_subplot(gs[1, 0:3])
    for i, s in enumerate(SITES):
        strip(ax, i - 0.18, [c["M_cr_min"] for c in by[s]], SITE_COLOR[s], width=0.12, seed=i)
        strip(ax, i + 0.18, [c["M_uni"] for c in by[s]], SITE_COLOR[s], width=0.12, hollow=True, seed=20 + i)
        if s not in UNI_SITES:
            ax.text(i + 0.18, 0.5, "n.d.", ha="center", fontsize=7, color="gray")
    ax.axhline(CR_TARGET, color="k", ls="--", lw=0.8)
    decorate(ax, f"TEST, D ≤ {DMG_TARGET:.0%} (scelto su SELECT)")
    ax.plot([], [], "o", color="gray", label="M_min (swap)")
    ax.plot([], [], "o", mfc="none", color="gray", label="M_uni (solo a→b)")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.5), fontsize=7)
    panel(ax, "B", "miglior risultato a budget uguale (pesi | attivazioni)")

    ax = fig.add_subplot(gs[1, 3:5])
    for i, s in enumerate(SITES):
        fin = [c for c in by[s] if c["status"] == "feasible"]
        strip(ax, i - 0.18, [c["probe_transfer"] for c in fin], SITE_COLOR[s], width=0.12, seed=i)
        strip(ax, i + 0.18, [c["probe_refit"] for c in fin], SITE_COLOR[s], width=0.12, hollow=True, seed=20 + i)
        if not fin or s == "W_head":
            ax.text(i, 0.6, "n.d.", ha="center", fontsize=7, color="gray")
    ax.axhline(0.9, color="k", ls="--", lw=0.8)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    decorate(ax, "accuratezza probe a↔b (TEST)")
    ax.plot([], [], "o", color="gray", label="transfer")
    ax.plot([], [], "o", mfc="none", color="gray", label="refit")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.35), fontsize=7)
    panel(ax, "C", "swap / invariata / erasure (celle fattibili)")

    ax = fig.add_subplot(gs[1, 5:7])
    for i, s in enumerate(SITES):
        strip(ax, i - 0.18, [c["cr_min"] for c in by[s]], SITE_COLOR[s], width=0.12, seed=i)
        strip(ax, i + 0.18, [np.mean(c["null_cr_min"]) for c in by[s]], "gray", width=0.12, seed=20 + i)
    ax.axhline(CR_TARGET, color="k", ls="--", lw=0.8)
    decorate(ax, "CR_min (TEST), punto di lavoro")
    ax.plot([], [], "o", color="black", label="controllo")
    ax.plot([], [], "o", color="gray", label="direzione casuale")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.5), fontsize=7)
    panel(ax, "D", "controllo vs null (stessa norma e supporto)")
    savefig(fig, "exp5_swap_vs_erasure.png")


def main():
    t0 = time.time()
    data, model = build_color_data(), load_tiny_lm()
    (tok_c, y_c), (tok_s, y_s), (tok_t, y_t) = data.constr, data.select, data.test
    ys, yt = y_s.cpu().numpy(), y_t.cpu().numpy()
    with torch.no_grad():      # un forward baseline per split: i residui sono riusati da tutti i siti
        z_s, h_s = lm_forward(model, tok_s, return_stages=True)
        z_t, h_t = lm_forward(model, tok_t, return_stages=True)
    p_s, p_t = z_s.argmax(1).cpu().numpy(), z_t.argmax(1).cpu().numpy()
    print(f"  modello caricato — construction {len(y_c)}, select {len(ys)}, test {len(yt)} | "
          f"acc WT select {np.mean(p_s == ys):.4f}, test {np.mean(p_t == yt):.4f}")
    print(f"  solver fisso (LM): α = {ALPHA_TF:g}, iters = {ITERS_TF} | "
          f"CR_TARGET = {CR_TARGET}, DMG_TARGET = {DMG_TARGET}")
    assert set(ACT_SITES) <= set(model.stages)

    pool = {c: tok_c[y_c == c] for c in range(10)}
    rng, cells = np.random.default_rng(0), []
    for name in SITES:
        t_site = time.time()
        stage = None if name == "W_embed" else (model.stages[-1] if name == "W_head" else name)
        ev_sel = TFEval(model, name, tok_s, y_s, h=None if stage is None else h_s[stage])
        ev_test = TFEval(model, name, tok_t, y_t, h=None if stage is None else h_t[stage])
        for pair in EVAL_PAIRS:
            a, b = int(pair[0]), int(pair[1])
            # baseline WT per COPPIA: accuratezza sulle classi diverse da a, b
            base_sel = pair_metrics(ys, p_s, a, b)["acc_other"]
            base_test = pair_metrics(yt, p_t, a, b)["acc_other"]
            cells.append(run_cell(TFSite(model, name, pair, pool), ev_sel, ev_test, base_sel, base_test,
                                  pool, (tok_t, y_t), rng))
        nf = sum(c["status"] == "feasible" for c in cells if c["site"] == name)
        print(f"  {name} fatto: fattibili {nf}/{len(EVAL_PAIRS)}  [{time.time() - t_site:.0f}s]", flush=True)

    summary = statistics(cells)
    probes = probe_report(cells)
    fig_dose_response(cells)
    fig_swap_vs_erasure(cells)

    dump_json({"sites": SITES, "pairs": [list(p) for p in EVAL_PAIRS], "cells": cells, "summary": summary,
               "probe_report": probes, "cr_target": CR_TARGET, "dmg_target": DMG_TARGET,
               "solver": {"kind": "joint_lm", "alpha": ALPHA_TF, "iters": ITERS_TF, "kappa": 0.0, "tuning": False},
               "uni_sites": UNI_SITES, "rho": RHO, "curve_columns": ["rho", "cr_ab", "cr_ba", "damage"],
               "curve_split": "SELECT"}, OUT / "exp5.json")
    print(f"\n  totale: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
