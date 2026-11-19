"""
exp1.py — LESS IS MORE
======================
E1  Geometria della risposta (nessun controllo: solo J e K).  DOVE risponde il margine, e il comportamento è
    nel cono di risposta del sito?

Dieci siti nello stesso formalismo (taglio, feature map φ):
    pesi     L1-L4   φ = h_in        (aggiornamento denso del layer)
    costante h1-h3   φ = 1           (steering alla persona-vector)
    gate     h1-h3   φ = [π, 1-π]    (steering condizionato da un probe nearest-centroid)
Comportamento: swap(a,b) su tutte le 45 coppie (la color-blindness è solo l'istanza scelta).

Per ogni (sito, coppia), da K = (GGᵀ)⊙(ΦΦᵀ):
  S      = tr K bilanciata          suscettività totale (quota normalizzata: S·‖W_l‖², solo pesi)
  PR     = (tr K)²/tr K²            rango effettivo: quante direzioni indipendenti di risposta
  Γ_rel  = dist(0, conv{J_i})/√mean K_ii ∈ [0,1]     coerenza del cono; 0 ⇒ NESSUN controllo lineare alza
                                    tutti i margini (infattibilità certificata senza risolvere nulla)
  c_ab   = coseno fra le righe medie dei versi a→b e b→a   (-1: interferenza totale, la "regola di somma")
  ρ_MF   = limite inferiore (rilassamento sui vincoli medi) della norma relativa per margine medio γ

Controllo indipendente: J di Khatri-Rao (una backward) vs jacrev sui pesi (functional_call).

Output: results/exp1.json, results/plots/exp1_geometry.png      (nessuna opzione)
"""
import numpy as np
import torch

from core import *
from core import _margin, _rule_idx

SITES = [(n, "weights") for n in LAYERS] + [(n, "const") for n in ACT_SITES] + [(n, "gate") for n in ACT_SITES]
label = lambda n, f: LNAME[n] if f == "weights" else f"{n}\n{'cost' if f == 'const' else 'gate'}"
FCOL = {"weights": "#C44E52", "const": "#4C72B0", "gate": "#55A868"}


def check_factorization(model, site) -> float:
    """Errore relativo max fra J = g⊗φ (Khatri–Rao) e jacrev sui pesi del layer (solo siti-peso)."""
    name, W = site.bank.name, weight_of(model, site.bank.name).detach()
    err = 0.0
    for (src, tgt), (m, G, Phi) in zip(site.B.rules, site._margins(None, True)):
        X = site.samples[src].to(DEVICE)
        with torch.no_grad():
            t, c = _rule_idx(model(X), src, tgt)
        f = lambda w: _margin(torch.func.functional_call(model, {name: w.view_as(W)}, (X,)), t, c)
        J_ref = torch.func.jacrev(f)(W.reshape(-1)).double().cpu().numpy()
        J_kr = (G[:, :, None] * Phi[:, None, :]).reshape(len(G), -1).double().cpu().numpy()
        err = max(err, float(np.linalg.norm(J_kr - J_ref) / np.linalg.norm(J_ref)))
    return err


def main():
    data, model = build_data(), load_model()
    keys = ("S", "gamma_rel", "c_ab", "rho_mf", "PR", "eig")
    rec, wnorm = {}, {}
    for name, feat in SITES:
        bank = LayerBank(model, name, data)
        r = rec[label(name, feat).replace("\n", " ")] = {k: [] for k in keys}
        for pair in ALL_PAIRS:
            g = geometry(bank.site(pair, feat=feat), spectrum=True)
            for k in keys:
                r[k].append(g[k])
        wnorm[name] = bank.wnorm
        print(f"  {label(name, feat).replace(chr(10), ' '):9s} S={np.median(r['S']):.3e}  PR={np.median(r['PR']):5.1f}  "
              f"Γ_rel={np.median(r['gamma_rel']):.3f}  c_ab={np.median(r['c_ab']):+.3f}  ρ_MF={np.median(r['rho_mf']):.3g}", flush=True)
        if feat == "weights" and name == LAYERS[1]:
            err = check_factorization(model, bank.site(REF_PAIR))
            print(f"    controllo: J Khatri–Rao vs jacrev su {LNAME[name]}: errore relativo = {err:.2e}")
        del bank
    names = list(rec)
    wn = names[:4]                                                    # pesi
    S_n = np.array([np.array(rec[n]["S"]) * wnorm[l] ** 2 for n, l in zip(wn, LAYERS)])
    share_n = S_n / S_n.sum(0)
    print(f"\n  quota normalizzata di tr K (pesi, mediana): " + "  ".join(f"{n}={np.median(share_n[i]):.1%}" for i, n in enumerate(wn)))

    style()
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for i, l in enumerate(LAYERS):
        strip(ax[0], i, share_n[i], LCOL[l], seed=i)
        E = np.array(rec[wn[i]]["eig"])
        x = np.arange(1, E.shape[1] + 1)
        for e in E:
            ax[1].plot(x, e.clip(min=1e-12), color=LCOL[l], alpha=0.10, lw=0.7)
        ax[1].plot(x, np.median(E, 0).clip(min=1e-12), color=LCOL[l], lw=2)
        ax[1].annotate(wn[i], (x[len(x) // 3], np.median(E, 0)[len(x) // 3].clip(min=1e-12)), color=LCOL[l],
                       fontsize=9, fontweight="bold", xytext=(4, 4), textcoords="offset points")
    ax[0].set_xticks(range(4), wn)
    ax[0].set(ylim=(-0.02, 1.02), ylabel="quota di tr K (unità di ‖W_ℓ‖)")
    ax[1].set(xscale="log", yscale="log", xlabel="indice dell'autovalore", ylabel="λ_j / tr K", ylim=(1e-8, 1))
    for a_, k, yl in ((ax[2], "gamma_rel", "Γ_rel  (0 = infattibile al 1° ordine)"), (ax[3], "c_ab", "c_ab  (−1 = regola di somma)")):
        for i, (name, feat) in enumerate(SITES):
            strip(a_, i, rec[names[i]][k], FCOL[feat], width=0.2, seed=i)
        a_.set_xticks(range(len(SITES)), [label(n, f) for n, f in SITES], fontsize=7)
        a_.set_ylabel(yl)
        for x_ in (3.5, 6.5):
            a_.axvline(x_, color="gray", lw=0.6, ls="--")
    ax[2].set_ylim(-0.02, 1.02)
    ax[3].set_ylim(-1.05, 1.05)
    panel(ax[0], "A", "dove risponde (pesi)")
    panel(ax[1], "B", "spettro di K (45 coppie)")
    panel(ax[2], "C", "capacità Γ: famiglie di intervento")
    panel(ax[3], "D", "interferenza fra i due versi")
    savefig(fig, "exp1_geometry.png")

    dump_json({"pairs": ALL_PAIRS, "sites": names, "geometry": rec, "wnorm": wnorm,
               "share_norm": dict(zip(wn, share_n.tolist()))}, OUT / "exp1.json")


if __name__ == "__main__":
    main()
