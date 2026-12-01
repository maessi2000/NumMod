"""
exp7.py — LESS IS MORE (v5, final)
==================================
E7  Capacità contro il rango: quanti gradi di libertà servono per lo swap?

Il formalismo (taglio, feature map) interpola in modo continuo fra le famiglie di exp1/exp4.  Sul layer ℓ con C
minore (exp2.json) si perturba  δW = V Pᵀ  con P = prime r componenti principali di h_in (φ = Pᵀh_in):
    r = 0         solo bias del layer (φ = 1: endpoint sinistro della curva)
    0 < r < d_in  pesi di rango r
    r = d_in      pesi pieni (= exp2)

Per ogni coppia (40) e r ∈ RANKS:
  Γ_rel(r), ρ_MF(r)    da K, nessun solve
  C(r), M(r)           joint_lm; dose scelta su SELECT, M = CR_min(TEST) al miglior punto con D ≤ 5%
  C_tr(r), M_tr(r)     troncamento SVD di δ pieno (miglior approssimazione di rango r, nessun nuovo solve):
                       C_tr = dose minima fattibile, M_tr = CR_min(TEST) al punto best-effort;
                       energia catturata Σ_{i≤r}σ_i²/Σσ_i²  (quanto è a basso rango la soluzione?)

r*.  Minimo rango NON statisticamente distinguibile dal pieno sulle 40 coppie:
  strict    paired_diff_test o McNemar (per C) vs pieno, Bonferroni ×len(ranks), soglia p_adj > 0.05
  pratico   |mediana(r) − mediana(full)| / |mediana(full)| < 5%
Si riportano entrambi (strict = inferenziale, pratico = tolleranza deterministica).
  EMPIRICO  = max(r*(M), r*(C))       — cosa serve al solver non lineare per saturare
  DIAGNOST. = max(r*(Γ), r*(ρ_MF))    — cosa dice la capacità lineare (solver-free)
  TRUNC     = r*(M_tr)                — quanto è basso-rango la soluzione in SVD
Il divario emp − diag misura il costo in rango dovuto alla non linearità del punto di lavoro.

CHIARIMENTO McNEMAR PER C.  mcnemar_feasibility confronta i pattern binari {fattibile, non-fattibile}
sulle stesse coppie: p_adj > 0.05 indica che i due ranghi hanno lo stesso PROFILO DI FEASIBILITY,
non che le C coincidano in magnitudine.  La magnitudine è coperta indirettamente da r*_prac(M), dal
troncamento SVD (M_tr) e dallo strip-plot LOO.

LOO.  Per ogni classe c ∈ {0..9} si escludono le 8 coppie che la contengono e si ricalcola r* per
emp, diag, trunc, in entrambe le varianti (strict e pratico).  Se il range [min, max] è ampio, la
conclusione dipende da una singola classe (bimodalità).

Modifiche v5 (final):
  (1)  M_tr aggiunto a _r_star_stat e _r_star_practical ⇒ r*_trunc e loo_trunc con la stessa
       infrastruttura degli altri (rimosso il calcolo ps_tr separato, era ridondante)
  (2)  campo "headline" nel JSON con r*_emp_stat come risposta principale e gap emp−diag
  (3)  sanity check: C(r=d_in) vs exp2 (stesso sito/solver/coppie ⇒ uguaglianza esatta);
       asserzioni interne gratuite: energy(d_in)=1, M_tr(d_in)=M(d_in)
  (4)  docstring chiarisce la semantica McNemar per C (vedi sopra)

Output: results/exp7.json, results/plots/exp7_rank.png, results/plots/exp7_rank_tests.png
"""
import time

import numpy as np
import torch

from core import *


RANKS = (0, 1, 2, 4, 8, 16, 32, 64)     # r=0 = bias (endpoint), r=d_in aggiunto sotto = pieno


# ═════════════════════════════════════════════════════════════════════════════
# Base held-out (C) e statistiche descrittive
# ═════════════════════════════════════════════════════════════════════════════
def _heldout_basis(bank) -> torch.Tensor:
    """P [d_in, d_in] calcolata sulla CODA del pool di costruzione (pool[c][-500:]),
    DISGIUNTA dai pool[c][:n_jac] usati per costruire J.  Ordina per varianza decrescente."""
    h = bank.cut_forward(torch.cat([bank.pool[c][-500:] for c in range(10)]))[1].double()
    return torch.linalg.eigh(h.T @ h / len(h))[1].flip(1).float()


def _site_rank(bank, pair, r: int, P: torch.Tensor):
    """Site a rango r con P esplicito (held-out PCA).  shape di P: [d_in, r]."""
    s = bank.site(pair, rank=r)
    s.P = P
    return s


def _median_ci(x):
    """Mediana + IC95% bootstrap sulle coppie; ignora i non-finiti.  (med, lo, hi, n_finite)."""
    x = np.asarray(x, dtype=float)
    fin = x[np.isfinite(x)]
    if len(fin) == 0:
        return (float("nan"),) * 3 + (0,)
    m, lo, hi = boot_median_ci(fin)
    return m, lo, hi, int(len(fin))


def _fmt(m, lo, hi, n, fmt=".3f"):
    if n == 0 or not np.isfinite(m):
        return "—"
    return f"{m:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


# ═════════════════════════════════════════════════════════════════════════════
# r* = minimo rango non statisticamente distinguibile dal pieno
# ═════════════════════════════════════════════════════════════════════════════
def _p_vs_full(va, vf, keep_mask, criterion, m_bonf):
    """p_adj del test 'va vs vf' vs pieno.  paired: paired_diff_test; mcnemar: mcnemar_feasibility
    (per C, gestisce ∞).  α_adj = 0.05/m_bonf.  In entrambi i casi keep_mask è applicata internamente."""
    if criterion == 'paired':
        ok = np.isfinite(va) & np.isfinite(vf) & keep_mask
        if ok.sum() < 4:
            return 1.0
        return paired_diff_test(va[ok], vf[ok], m_bonf)['p_adj']
    return mcnemar_feasibility(va[keep_mask], vf[keep_mask], m_bonf)['p_adj']


def _first_nonsig(ps, alpha=0.05):
    for r in sorted(ps):
        if ps[r] > alpha:
            return r
    return None


def _r_star_stat(R, ranks, full_r, keep_mask, m_bonf):
    """r* strict per M, C, M_tr, Γ_rel, ρ_MF.
    Per C, McNemar testa il PROFILO DI FEASIBILITY, non la magnitudine (vedi docstring del modulo).
    Combinati: emp = max(M, C); diag = max(Γ, ρ_MF); trunc = M_tr."""
    out = {}
    for key, crit in [('M', 'paired'), ('C', 'mcnemar'), ('M_tr', 'paired'),
                       ('gamma', 'paired'), ('rho_mf', 'paired')]:
        vf = np.asarray(R[full_r][key], float)
        ps = {r: _p_vs_full(np.asarray(R[r][key], float), vf, keep_mask, crit, m_bonf)
              for r in ranks if r < full_r}
        rs = _first_nonsig(ps)
        out[key] = {'r_star': rs if rs is not None else full_r, 'p': ps}
    out['emp'] = max(out['M']['r_star'], out['C']['r_star'])
    out['diag'] = max(out['gamma']['r_star'], out['rho_mf']['r_star'])
    out['trunc'] = out['M_tr']['r_star']
    return out


def _r_star_practical(R, ranks, full_r, keep_mask, m_bonf=None, tol: float = 0.05):
    """r* 'pratico': min r con |Δmediana| < tol·|mediana_full|.  Calcolato per M, M_tr, Γ_rel, ρ_MF.
    m_bonf ignorato: la tolleranza è deterministica, non inferenziale."""
    out = {}
    for key in ('M', 'M_tr', 'gamma', 'rho_mf'):
        vf = np.asarray(R[full_r][key], float)[keep_mask]
        okf = np.isfinite(vf)
        med_f = float(np.median(vf[okf])) if okf.any() else float('nan')
        rs = None
        for r in ranks:
            if r >= full_r:
                break
            va = np.asarray(R[r][key], float)[keep_mask]
            ok = np.isfinite(va) & np.isfinite(vf)
            if ok.sum() < 4:
                continue
            if abs(float(np.median(va[ok])) - med_f) / max(abs(med_f), 1e-10) < tol:
                rs = r; break
        out[key] = rs if rs is not None else full_r
    n = int(keep_mask.sum())
    rs_C = None
    for r in ranks:
        if r >= full_r: break
        feas = np.isfinite(np.asarray(R[r]['C'], float)[keep_mask])
        if feas.sum() >= 0.9 * n:
            rs_C = r; break
    out['C'] = rs_C if rs_C is not None else full_r
    out['emp'] = max(out['M'], out['C'])
    out['diag'] = max(out['gamma'], out['rho_mf'])
    out['trunc'] = out['M_tr']
    return out


def _loo(fn, R, ranks, full_r, m_bonf):
    """{classe: r_star_dict} per LOO (classe esclusa a turno)."""
    return {c: fn(R, ranks, full_r, np.array([c not in p for p in EVAL_PAIRS]), m_bonf)
            for c in range(10)}


# ═════════════════════════════════════════════════════════════════════════════
# Sanity check: C(r=d_in) vs exp2
# ═════════════════════════════════════════════════════════════════════════════
def _sanity_check_C_full(e2, lname, R, full_r, pairs):
    """A r=d_in, site=full, stesso solver, stesso SELECT, stesse EVAL_PAIRS di exp2 ⇒ C deve coincidere.
    Legge le celle per-pair di exp2.json e le allinea tramite l'identificatore della coppia."""
    C_ours = np.asarray(R[full_r]['C'], dtype=float)
    cells = e2.get('cells')
    if not isinstance(cells, list):
        print(f"  [sanity] exp2.json has no per-pair 'cells' list: skipped")
        return {"path": None, "max_abs_diff": None, "max_rel_diff": None,
                "n_compared": 0, "n_total": len(pairs),
                "note": "missing cells list"}

    selected = [c for c in cells if c.get('layer') == lname and c.get('metric') == 'lm']
    C_by_pair = {}
    for cell in selected:
        pair = tuple(int(v) for v in cell['pair'])
        if pair in C_by_pair:
            raise ValueError(f"Duplicate exp2 cell for pair {pair}, layer={lname}, metric=lm")
        C_by_pair[pair] = float(cell['C'])

    missing = [tuple(pair) for pair in pairs if tuple(pair) not in C_by_pair]
    if missing:
        print(f"  [sanity] exp2 cells missing {len(missing)} pair(s) for {lname}: {missing[:5]}")
        return {"path": "cells[layer,metric=lm].C_by_pair", "max_abs_diff": None,
                "max_rel_diff": None, "n_compared": 0, "n_total": len(pairs),
                "note": f"missing pairs: {missing}"}

    C_e2 = np.asarray([C_by_pair[tuple(pair)] for pair in pairs], dtype=float)
    if C_ours.shape != C_e2.shape:
        raise ValueError(f"E7/E2 cost-vector shapes differ: {C_ours.shape} vs {C_e2.shape}")
    finite2, finite7 = np.isfinite(C_e2), np.isfinite(C_ours)
    ok = finite2 & finite7
    n_status_mismatch = int(np.sum(finite2 != finite7))
    if ok.sum() == 0:
        print(f"  [sanity] C(r={full_r}) vs exp2: no finite pairs to compare")
        return {"path": "cells[layer,metric=lm].C_by_pair", "max_abs_diff": None,
                "max_rel_diff": None, "n_compared": 0, "n_total": len(pairs),
                "n_feasibility_mismatch": n_status_mismatch,
                "note": "no finite pairs"}

    diff = np.abs(C_ours - C_e2)
    max_diff = float(np.max(diff[ok]))
    rel = float(np.max(diff[ok] / np.maximum(np.abs(C_e2[ok]), 1e-12)))
    print(f"  [sanity] C(r={full_r}) vs exp2 [cells, layer={lname}, metric=lm]: "
          f"max|Δ|={max_diff:.3e}, max|Δ|/C={rel:.3e} on {int(ok.sum())}/{len(pairs)} pairs; "
          f"feasibility mismatches={n_status_mismatch}")
    return {"path": "cells[layer,metric=lm].C_by_pair", "max_abs_diff": max_diff,
            "max_rel_diff": rel, "n_compared": int(ok.sum()), "n_total": len(pairs),
            "n_feasibility_mismatch": n_status_mismatch}

# ═════════════════════════════════════════════════════════════════════════════
# main
# ═════════════════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    data, model, e2 = build_data(), load_model(), load_json(OUT / "exp2.json")
    lname = e2["best_layer"]
    layer = [l for l in LAYERS if LNAME[l] == lname][0]
    bank = LayerBank(model, layer, data)
    ranks = [r for r in RANKS if r < bank.d_in] + [bank.d_in]
    P_heldout = _heldout_basis(bank)

    keys = ("gamma", "rho_mf", "C", "M", "C_tr", "M_tr", "energy")
    R = {r: {k: [] for k in keys} for r in ranks}

    # ── sweep ────────────────────────────────────────────────────────────────
    for pair in EVAL_PAIRS:
        full = bank.site(pair)
        b_sel, b_te = base_acc_other(full, data.select), base_acc_other(full, data.test)
        d_full = solve("joint_lm", full)
        U, S, Vt = np.linalg.svd(d_full.reshape(bank.dim, bank.d_in), full_matrices=False)
        for r in ranks:
            site = (bank.site(pair, feat="bias") if r == 0
                    else full if r == bank.d_in
                    else _site_rank(bank, pair, r, P_heldout[:, :r]))
            geo = geometry(site)
            delta = d_full if site is full else solve("joint_lm", site)
            pt, status, rs = choose(site, delta, data.select, b_sel)
            be = best_effort_point(rs)
            d_tr = (np.zeros_like(d_full) if r == 0
                    else ((U[:, :r] * S[:r]) @ Vt[:r]).reshape(-1))
            pt_tr, status_tr, rs_tr = choose(full, d_tr, data.select, b_sel)
            be_tr = best_effort_point(rs_tr)

            R[r]["gamma"].append(geo["gamma_rel"]); R[r]["rho_mf"].append(geo["rho_mf"])
            R[r]["C"].append(pt["rel_norm"] if status == "feasible" else float("inf"))
            R[r]["M"].append(sweep(site, delta, data.test, b_te, scales=[be["scale"]])[0]["min_confusion"])
            R[r]["C_tr"].append(pt_tr["rel_norm"] if status_tr == "feasible" else float("inf"))
            R[r]["M_tr"].append(sweep(full, d_tr, data.test, b_te, scales=[be_tr["scale"]])[0]["min_confusion"])
            R[r]["energy"].append(float((S[:r] ** 2).sum() / (S ** 2).sum()) if r > 0 else 0.0)
        print(f"  coppia {pair} fatta  [{time.time() - t0:.0f}s]", flush=True)

    # ── sanity interne gratuite (invarianti a r=d_in) ────────────────────────
    e_full = float(np.median(R[bank.d_in]["energy"]))
    assert abs(e_full - 1.0) < 1e-9, f"energy(r=d_in) = {e_full} ≠ 1"
    assert np.allclose(R[bank.d_in]["M_tr"], R[bank.d_in]["M"]), "M_tr(r=d_in) ≠ M(r=d_in)"
    assert np.allclose(np.asarray(R[bank.d_in]["C_tr"], float),
                       np.asarray(R[bank.d_in]["C"], float)), "C_tr(r=d_in) ≠ C(r=d_in)"

    # ── sanity vs exp2 ───────────────────────────────────────────────────────
    sanity_C = _sanity_check_C_full(e2, lname, R, bank.d_in, EVAL_PAIRS)

    # ── statistiche descrittive ──────────────────────────────────────────────
    stats = {r: {k: _median_ci(R[r][k]) for k in keys} for r in ranks}

    # ── r* ────────────────────────────────────────────────────────────────────
    r_list = [r for r in ranks if r < bank.d_in]
    m_bonf = len(r_list)
    all_mask = np.ones(len(EVAL_PAIRS), dtype=bool)

    rs_stat = _r_star_stat(R, ranks, bank.d_in, all_mask, m_bonf)
    rs_prac = _r_star_practical(R, ranks, bank.d_in, all_mask)

    _loo_stat = _loo(_r_star_stat, R, ranks, bank.d_in, m_bonf)
    _loo_prac = _loo(_r_star_practical, R, ranks, bank.d_in, m_bonf)
    loo_stat_emp   = {c: d['emp']   for c, d in _loo_stat.items()}
    loo_stat_diag  = {c: d['diag']  for c, d in _loo_stat.items()}
    loo_stat_trunc = {c: d['trunc'] for c, d in _loo_stat.items()}
    loo_prac_emp   = {c: d['emp']   for c, d in _loo_prac.items()}
    loo_prac_diag  = {c: d['diag']  for c, d in _loo_prac.items()}
    loo_prac_trunc = {c: d['trunc'] for c, d in _loo_prac.items()}

    # ── stampa ────────────────────────────────────────────────────────────────
    print(f"\n  layer {lname}  (d_in = {bank.d_in});  mediane [IC95% bootstrap] su {len(EVAL_PAIRS)} coppie")
    print(f"  {'r':>3s}  {'Γ_rel [CI95%]':<24s}  {'ρ_MF [CI95%]':<22s}  {'C (fatti.)':<20s}  "
          f"{'M [CI95%]':<24s}  {'M_tr [CI95%]':<24s}  {'p(M)':>8s}  {'p(Γ)':>8s}")
    for r in ranks:
        s = stats[r]
        p_M = rs_stat['M']['p'].get(r, 1.0) if r < bank.d_in else 1.0
        p_G = rs_stat['gamma']['p'].get(r, 1.0) if r < bank.d_in else 1.0
        n_C = s["C"][3]
        c_str = f"{_fmt(*s['C'])} ({n_C}/{len(EVAL_PAIRS)})" if n_C else f"— (0/{len(EVAL_PAIRS)})"
        print(f"  {r:>3d}  {_fmt(*s['gamma']):<24s}  {_fmt(*s['rho_mf'], fmt='.3g'):<22s}  {c_str:<20s}  "
              f"{_fmt(*s['M']):<24s}  {_fmt(*s['M_tr']):<24s}  {p_M:>8.1e}  {p_G:>8.1e}")

    print(f"\n  r* STRICT  (min r con p_adj > 0.05 vs pieno, Bonferroni ×{m_bonf}):")
    print(f"    EMPIRICO  = {rs_stat['emp']:>3d}   [M: {rs_stat['M']['r_star']:>3d}, C: {rs_stat['C']['r_star']:>3d}]")
    print(f"    DIAGNOST. = {rs_stat['diag']:>3d}   [Γ_rel: {rs_stat['gamma']['r_star']:>3d}, ρ_MF: {rs_stat['rho_mf']['r_star']:>3d}]")
    print(f"    TRONCAMENTO (M_tr) = {rs_stat['trunc']:>3d}")
    gap = rs_stat['emp'] - rs_stat['diag']
    print(f"    divario emp − diag = {gap:+d}  "
          f"({'non-linearità richiede più rango' if gap > 0 else 'linearità conservativa' if gap < 0 else 'allineati'})")

    print(f"\n  r* PRATICO  (|Δmediana| < 5% del pieno):")
    print(f"    EMPIRICO  = {rs_prac['emp']:>3d}   [M: {rs_prac['M']:>3d}]")
    print(f"    DIAGNOST. = {rs_prac['diag']:>3d}   [Γ_rel: {rs_prac['gamma']:>3d}, ρ_MF: {rs_prac['rho_mf']:>3d}]")
    print(f"    TRONCAMENTO (M_tr) = {rs_prac['trunc']:>3d}")

    print(f"\n  LOO su r* (classe esclusa a turno; mediana, range):")
    def _summary(d):
        v = np.array(list(d.values()))
        return f"mediana={int(np.median(v))}, range=[{v.min()}–{v.max()}]"
    print(f"    stat  emp  : {_summary(loo_stat_emp)}")
    print(f"    stat  diag : {_summary(loo_stat_diag)}")
    print(f"    stat  trunc: {_summary(loo_stat_trunc)}")
    print(f"    prac  emp  : {_summary(loo_prac_emp)}")
    print(f"    prac  diag : {_summary(loo_prac_diag)}")
    print(f"    prac  trunc: {_summary(loo_prac_trunc)}")

    # ─── plot ────────────────────────────────────────────────────────────────
    style()
    r_sorted = sorted(ranks)
    r_pos = {r: i for i, r in enumerate(r_sorted)}
    pos_labels = [str(r) for r in r_sorted]

    # ── exp7_rank.png: 5 pannelli, con linee verticali a r* emp/diag/trunc (stat) ──
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.8))

    def band(ax_, k, color, label=None, ls="-"):
        meds = np.array([stats[r][k][0] for r in r_sorted], dtype=float)
        los  = np.array([stats[r][k][1] for r in r_sorted], dtype=float)
        his  = np.array([stats[r][k][2] for r in r_sorted], dtype=float)
        x = np.array([r_pos[r] for r in r_sorted])
        ax_.fill_between(x, los, his, color=color, alpha=0.15)
        ax_.plot(x, np.where(np.isfinite(meds), meds, np.nan), marker="o", color=color, lw=2, label=label, ls=ls)

    band(ax[0], "gamma",  LCOL[layer])
    band(ax[1], "rho_mf", LCOL[layer]); ax[1].set_yscale("log")
    band(ax[2], "M",    LCOL[layer], "solve nel sottospazio PCA")
    band(ax[2], "M_tr", "#9467BD",   "tronc. SVD di δ pieno", ls=":")
    band(ax[3], "C",    LCOL[layer]); ax[3].set_yscale("log")
    band(ax[4], "energy", "#55A868")

    for a_ in (ax[0], ax[1]):
        a_.axvline(r_pos[rs_stat['diag']], color="green", ls="--", lw=1.2, alpha=0.8,
                   label=f"r* diag (stat) = {rs_stat['diag']}")
        if rs_prac['diag'] != rs_stat['diag']:
            a_.axvline(r_pos[rs_prac['diag']], color="green", ls=":", lw=0.9, alpha=0.5,
                       label=f"r* diag (prat) = {rs_prac['diag']}")
        a_.legend(loc="best", fontsize=6)
    for a_ in (ax[2], ax[3]):
        a_.axvline(r_pos[rs_stat['emp']], color="red", ls="--", lw=1.2, alpha=0.8,
                   label=f"r* emp (stat) = {rs_stat['emp']}")
    ax[2].axvline(r_pos[rs_stat['trunc']], color="#9467BD", ls="-.", lw=1.0, alpha=0.7,
                  label=f"r* trunc (stat) = {rs_stat['trunc']}")
    ax[2].axhline(CR_TARGET, color="k", ls="--", lw=0.8)
    ax[2].legend(loc="lower right", fontsize=7)

    for a_ in ax:
        a_.set_xticks(range(len(r_sorted)), pos_labels); a_.set_xlabel("rango r")
    ax[0].set_ylabel("Γ_rel"); ax[1].set_ylabel("ρ_MF (rel.)")
    ax[2].set_ylabel("M (TEST), D ≤ 5%"); ax[2].set_ylim(-0.02, 1.02)
    ax[3].set_ylabel("C (dose rel.)")
    ax[4].set_ylabel("Σ_{i≤r}σ_i² / Σσ_i²"); ax[4].set_ylim(-0.02, 1.02)
    panel(ax[0], "A", "capacità lineare Γ(r)")
    panel(ax[1], "B", "costo lineare minimo ρ_MF(r)")
    panel(ax[2], "C", "successo vs rango (con troncamento)")
    panel(ax[3], "D", "C: dose minima fattibile")
    panel(ax[4], "E", "spettro di δ")
    savefig(fig, "exp7_rank.png")

    # ── exp7_rank_tests.png: p-value vs r + LOO strip (3 categorie) ──
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))

    for key, color, lab in [('M', LCOL[layer], 'M (empirico)'),
                             ('C', '#C44E52', 'C (McNemar)'),
                             ('M_tr', '#9467BD', 'M_tr (troncamento)'),
                             ('gamma', '#55A868', 'Γ_rel (diagnostico)'),
                             ('rho_mf', '#DD8452', 'ρ_MF (diagnostico)')]:
        ps = rs_stat[key]['p']
        rs_sorted_ = sorted(ps.keys())
        x = np.array([r_pos[r] for r in rs_sorted_])
        y = -np.log10(np.maximum([ps[r] for r in rs_sorted_], 1e-12))
        a1.plot(x, y, 'o-', color=color, lw=1.8, label=lab)
    a1.axhline(-np.log10(0.05), color='k', ls='--', lw=0.8, label='α = 0.05')
    a1.set_xticks(range(len(r_sorted)), pos_labels)
    a1.set(xlabel='rango r', ylabel='−log₁₀(p_adj) [Bonferroni]')
    a1.set_ylim(-0.2, max(4.2, a1.get_ylim()[1] * 1.05))
    a1.legend(loc='upper right', fontsize=6.5)
    panel(a1, "A", "test appaiato vs pieno (stat)")

    categories = [
        ('emp (M ∧ C)',   loo_stat_emp,   LCOL[layer], rs_stat['emp']),
        ('diag (Γ ∧ ρ)',  loo_stat_diag,  '#55A868',  rs_stat['diag']),
        ('trunc (M_tr)',  loo_stat_trunc, '#9467BD',  rs_stat['trunc']),
    ]
    for i, (lab, loo, col, _base_rs) in enumerate(categories):
        vals = np.array([r_pos[v] for v in loo.values()])
        jx = np.random.default_rng(i).uniform(-0.10, 0.10, len(vals))
        jy = np.random.default_rng(i + 100).uniform(-0.12, 0.12, len(vals))
        a2.scatter(vals + jx, np.full(len(vals), i) + jy,
                   s=60, alpha=0.7, color=col, edgecolor='black', lw=0.5, zorder=2)
        a2.axhline(i, color='gray', lw=0.4, alpha=0.3, zorder=1)
        v = np.array(list(loo.values()))
        a2.annotate(f"[{v.min()}–{v.max()}], med {int(np.median(v))}",
                    xy=(len(r_sorted) - 0.6, i), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8)
    a2.set_yticks(range(len(categories)))
    a2.set_yticklabels([c[0] for c in categories])
    a2.set_xticks(range(len(r_sorted)), pos_labels)
    a2.set_xlim(-0.5, len(r_sorted) + 1.2)
    a2.set_ylim(-0.6, len(categories) - 0.4)
    a2.set(xlabel='r* sotto leave-one-class-out')
    panel(a2, "B", "robustezza di r* (leave-one-class-out)")
    savefig(fig, "exp7_rank_tests.png")

    # ─── JSON ────────────────────────────────────────────────────────────────
    results_json = {}
    for r in ranks:
        row = {k: {"values": R[r][k], "median": stats[r][k][0], "ci_lo": stats[r][k][1],
                   "ci_hi": stats[r][k][2], "n_finite": stats[r][k][3]} for k in keys}
        if r < bank.d_in:
            row["p_M_vs_full"]     = rs_stat['M']['p'][r]
            row["p_C_vs_full"]     = rs_stat['C']['p'][r]
            row["p_Mtr_vs_full"]   = rs_stat['M_tr']['p'][r]
            row["p_gamma_vs_full"] = rs_stat['gamma']['p'][r]
            row["p_rho_vs_full"]   = rs_stat['rho_mf']['p'][r]
        results_json[str(r)] = row

    dump_json({
        # ── HEADLINE ──────────────────────────────────────────────────────────
        "headline": {
            "r_star_emp_stat":  rs_stat['emp'],
            "r_star_diag_stat": rs_stat['diag'],
            "r_star_trunc_stat": rs_stat['trunc'],
            "gap_emp_minus_diag": rs_stat['emp'] - rs_stat['diag'],
            "reading": "risposta principale = r_star_emp_stat; "
                       "confronto = r_star_diag_stat (linearità); "
                       "basso rango = r_star_trunc_stat (SVD di δ)",
        },
        "layer": lname, "ranks": ranks, "m_bonferroni": m_bonf,
        "results": results_json,
        # r* strict
        "r_star_emp_stat":  rs_stat['emp'],
        "r_star_diag_stat": rs_stat['diag'],
        "r_star_trunc_stat": rs_stat['trunc'],
        "r_star_emp_stat_components":  {'M': rs_stat['M']['r_star'], 'C': rs_stat['C']['r_star']},
        "r_star_diag_stat_components": {'gamma': rs_stat['gamma']['r_star'],
                                         'rho_mf': rs_stat['rho_mf']['r_star']},
        # r* pratico
        "r_star_emp_prac":   rs_prac['emp'],
        "r_star_diag_prac":  rs_prac['diag'],
        "r_star_trunc_prac": rs_prac['trunc'],
        "r_star_emp_prac_components":  {'M': rs_prac['M']},
        "r_star_diag_prac_components": {'gamma': rs_prac['gamma'], 'rho_mf': rs_prac['rho_mf']},
        # LOO
        "loo_stat_emp":   loo_stat_emp,
        "loo_stat_diag":  loo_stat_diag,
        "loo_stat_trunc": loo_stat_trunc,
        "loo_prac_emp":   loo_prac_emp,
        "loo_prac_diag":  loo_prac_diag,
        "loo_prac_trunc": loo_prac_trunc,
        # sanity
        "sanity_C_full_vs_exp2": sanity_C,
        # metadati
        "criterion": "r* = min r con p_adj > 0.05 vs pieno sulle 40 coppie (Bonferroni ×len(ranks)); "
                     "emp = max(M, C); diag = max(Γ_rel, ρ_MF); trunc = M_tr.  "
                     "Variante 'prac' = |Δmediana| < 5% del pieno.  "
                     "Per C, McNemar testa il profilo di feasibility, non la magnitudine.",
        "basis_PCA": "pool[c][-500:], disgiunta da pool[c][:n_jac] usata per J",
        "pairs": EVAL_PAIRS,
    }, OUT / "exp7.json")


if __name__ == "__main__":
    main()