"""
core_transformers.py — LESS IS MORE: TRANSFORMER
================================================
Estende core.py con tutto ciò che serve a exp5:

  * LM_SPEC, ColorData, split_color_data, TinyLM, lm_forward, load/save
  * TFSite: sito di steering — pesi (W_head, W_embed) OPPURE attivazioni additive
    (embed, attn1, res1, attn2, res2) iniettate sulla posizione che contiene il token-colore
  * TFEval: valutazione veloce di θ + sδ (cache del residuo al sito, si ricalcola solo il suffisso)
  * J del margine, solver LM (core.solve_lm, config FISSA), sweep/choose (griglia RHO + raffinamento fine)
  * probe lineare (numpy) per distinguere swap / erasure / rappresentazione invariata; controlli (null, regola di somma)

Task.  Sequenza di L token: un colore c ∈ {0..9} in una posizione p ∈ {0..L-2}, gli altri token delle
posizioni 0..L-2 sono filler (n_filler tipi, estratti a caso), l'ultima posizione è un token di QUERY
costante.  Etichetta = c.  Il readout legge solo l'ultima posizione: l'informazione deve passare
dall'attenzione.  (Attenzione bidirezionale: è un encoder, non un LM causale.)

Split.  Le sequenze possibili sono N = n_colors·(L-1)·n_filler^(L-2).  Construction / SELECT / TEST sono
estratti SENZA rimpiazzo dalla stessa permutazione: insiemi DISGIUNTI di sequenze (come la partizione di
MNIST in core.split_indices).  Niente sequenza di TEST/SELECT è vista in training né per costruire J.

Siti additivi (h = residuo; p = vettore costante sulla posizione del token-colore; gli altri token non sono toccati)
  embed  h0 = tok_emb + pos_emb        ≡ perturbare il residuo iniziale del token-colore (non la query)
  attn1  dopo l'attenzione del blocco 1 (residuo a metà blocco)
  res1   dopo il blocco 1               (≡ uscita dell'MLP 1: il vecchio sito mlp1 era un duplicato)
  attn2  dopo l'attenzione del blocco 2
  res2   dopo il blocco 2, sulla posizione del colore
Il readout usa invece la query (ultima posizione). Dopo attn2 non rimane alcuna operazione che trasferisca
informazione fra posizioni: MLP e readout sono position-wise. Pertanto perturbazioni su attn2/res2 al token-colore
non raggiungono la query e devono lasciare invariati i logit (controllo causale negativo). La nota
"res2 equivale al bias della testa" vale SOLO per un intervento res2 sulla query, non per il protocollo principale.
Il controllo res2-query può essere mantenuto separatamente come sanity check algebrico della regola di somma.

Solver (config FISSA, nessuna griglia: costo).  `solve_tf`: core.solve_lm (Levenberg–Marquardt, κ = 0)
con α relativo = `ALPHA_TF` e `ITERS_TF` linearizzazioni.  TFSite espone a solve_lm la stessa interfaccia di
core.Site: `system(δ)` = (J, r) bilanciati linearizzati in θ+δ e `residual(δ)` = r bilanciato (solo forward).

Convenzione sulle coordinate di δ:
  * TFSite.*  (solve, system_at, logits, expand_delta)   δ nelle coordinate del SITO: 64 per le attivazioni,
    640 per W_head, 448 per W_embed (solo le righe a, b, filler, query: le altre hanno derivata nulla);
  * TFEval.*  (logits, predict)                           δ PIENO (960 per W_embed): la conversione
    `site.expand_delta` è fatta in `sweep_tf`, `sum_rule` e `null_cr_tf`.
C = ‖s*δ‖/norma del sito: ‖W‖_F per i pesi, ‖h‖ medio (allo stadio del sito) per le attivazioni ⇒ C è
confrontabile SOLO dentro la stessa famiglia; fra famiglie si usano M_min, M_uni.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from core import (DEVICE, GAMMA, DMG_TARGET, RHO, DEFAULTS, pair_metrics, relative_damage, pick_point,
                  _runner_up, solve_lm)

# ─── specifiche del task ─────────────────────────────────────────────────
LM_SPEC = {
    "n_constr": 45_000, "n_select": 5_000, "n_test": 10_000,
    "seed": 0, "L": 8, "n_colors": 10, "n_filler": 4,
}
VOCAB = LM_SPEC["n_colors"] + LM_SPEC["n_filler"] + 1        # colori | filler | query
CKPT_LM = Path("checkpoints/tiny_lm.pt")

WEIGHT_SITES = {"W_head": "head.weight", "W_embed": "embed.weight"}
ACT_SITES = ["embed", "attn1", "res1", "attn2", "res2"]
SITES = list(WEIGHT_SITES) + ACT_SITES
UNI_SITES = [s for s in SITES if s != "W_embed"]      # M_uni: W_embed escluso (costo del Jacobiano)

ALPHA_TF, ITERS_TF = 1e-2, 3     # solver fisso: α relativo, numero di linearizzazioni
N_JAC_TF = 80                    # campioni per direzione che costruiscono J
PROBE_N = 500                    # campioni per classe (construction, disgiunti da quelli di J) per il probe
RHO_UNI = RHO[::2]               # griglia dimezzata per la dose di M_uni (massimo, non norma minima)
JAC_CHUNK = 16                   # uscite per pullback nel Jacobiano di W_embed (memoria)


@dataclass
class ColorData:
    constr: tuple[torch.Tensor, torch.Tensor]    # (tok [n,L], y [n])  su DEVICE
    select: tuple[torch.Tensor, torch.Tensor]
    test:   tuple[torch.Tensor, torch.Tensor]


def _decode(idx: torch.Tensor, spec: dict):
    """Indice di sequenza → (tok [n,L], colore [n]).  idx = colore + V·(pos + (L-1)·cifre_filler in base F)."""
    L, V, F = spec["L"], spec["n_colors"], spec["n_filler"]
    color = idx % V
    r = idx // V
    pos = r % (L - 1)
    r = r // (L - 1)
    digits = torch.stack([(r // F ** j) % F for j in range(L - 2)], 1)       # [n, L-2]
    q = torch.arange(L - 1)[None, :]
    rank = (q - (q > pos[:, None]).long()).clamp(max=L - 3)                  # indice fra le posizioni filler
    body = torch.where(q == pos[:, None], color[:, None], V + torch.gather(digits, 1, rank))
    tok = torch.cat([body, torch.full((len(idx), 1), V + F, dtype=torch.long)], 1)
    return tok, color


def split_color_data(spec: dict):
    """(construction, SELECT, TEST) come (tok, y) su CPU: partizione DISGIUNTA delle sequenze possibili
    (UNICA definizione, usata anche da train_tiny_lm.py)."""
    N = spec["n_colors"] * (spec["L"] - 1) * spec["n_filler"] ** (spec["L"] - 2)
    n1, n2, n3 = spec["n_constr"], spec["n_select"], spec["n_test"]
    assert n1 + n2 + n3 <= N, f"servono {n1 + n2 + n3} sequenze distinte, ne esistono {N}"
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(spec["seed"]))
    return tuple(_decode(p, spec) for p in (perm[:n1], perm[n1:n1 + n2], perm[n1 + n2:n1 + n2 + n3]))


def build_color_data() -> ColorData:
    parts = [(t.to(DEVICE), y.to(DEVICE)) for t, y in split_color_data(LM_SPEC)]
    return ColorData(*parts)


# ─── modello ────────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """Pre-norm, attenzione scritta a mano (jacrev-safe).  Espone i due rami; il forward è `lm_forward`."""
    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0
        self.d, self.heads, self.dh = d, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d); self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def attn_out(self, h):
        B, L, _ = h.shape
        qkv = self.qkv(self.ln1(h)).view(B, L, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) / self.dh ** 0.5).softmax(-1)
        return self.out((attn @ v).transpose(1, 2).reshape(B, L, self.d))

    def mlp_out(self, h):
        return self.mlp(self.ln2(h))


class TinyLM(nn.Module):
    def __init__(self, vocab=VOCAB, d=64, heads=4, n_layers=2, n_classes=10, L=LM_SPEC["L"]):
        super().__init__()
        self.d_model = d; self.L = L
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(L, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads) for _ in range(n_layers)])
        self.head = nn.Linear(d, n_classes)
        self.stages = ["embed"] + [f"{k}{i}" for i in range(1, n_layers + 1) for k in ("attn", "res")]

    def forward(self, tok):
        return lm_forward(self, tok)


def _inject(h, p, target_pos=None):
    # Iniezione mirata solo sul token temporale target
    if p is None:
        return h

    if target_pos is None:
        return torch.cat([h[:, :-1], h[:, -1:] + p.reshape(1, 1, -1)], dim=1)

    h_mod = h.clone()
    batch_indices = torch.arange(h.size(0), device=h.device)
    h_mod[batch_indices, target_pos, :] += p.reshape(1, -1)
    return h_mod


def lm_forward(base: TinyLM, tok, act_pert: dict | None = None, start: str | None = None, h=None,
               stop: str | None = None, embed_weight=None, head_weight=None, return_stages: bool = False):
    """UNICO forward del modello.  act_pert = {stadio: p}.  start/h: riparte dal residuo `h` (completo, [B,L,d],
    PRIMA dell'iniezione) calcolato allo stadio `start`.  stop: restituisce il residuo completo a quello stadio
    (dopo l'eventuale iniezione) invece dei logit.  embed_weight / head_weight sostituiscono un singolo
    parametro senza copiare il modello.  return_stages: restituisce (logits, {stadio: residuo})."""
    P = act_pert or {}
    states = {} if return_stages else None

    n_colors = LM_SPEC["n_colors"]
    color_mask = tok < n_colors
    target_pos = color_mask.to(dtype=torch.long).argmax(dim=1)  # posizione del token colore (prima occorrenza)

    if start is None:
        emb = base.embed(tok) if embed_weight is None else torch.nn.functional.embedding(tok, embed_weight)
        h = emb + base.pos(torch.arange(tok.size(1), device=tok.device))
    i0 = 0 if start is None else base.stages.index(start)
    for k, name in enumerate(base.stages):
        if k < i0:
            continue
        if name != "embed" and not (k == i0 and start is not None):
            blk = base.blocks[int(name[-1]) - 1]
            h = h + (blk.attn_out(h) if name.startswith("attn") else blk.mlp_out(h))

        p_val = P.get(name)
        if p_val is not None:
            h = _inject(h, p_val, target_pos=target_pos)

        if return_stages:
            states[name] = h
        if name == stop:
            return h
    logits = (base.head(h[:, -1]) if head_weight is None
              else torch.nn.functional.linear(h[:, -1], head_weight, base.head.bias))
    return (logits, states) if return_stages else logits


def load_tiny_lm(path: Path = CKPT_LM) -> TinyLM:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("spec") != LM_SPEC:
        raise RuntimeError("il checkpoint non è stato addestrato con questo LM_SPEC "
                           "(split/task diversi): rilancia train_tiny_lm.py")
    m = TinyLM(**ck["model_kwargs"])
    m.load_state_dict(ck["model_state_dict"])
    return m.to(DEVICE).eval()


def save_tiny_lm(model: TinyLM, path: Path, extra: dict | None = None):
    ck = {"model_state_dict": model.state_dict(), "model_kwargs": {
        "vocab": model.embed.num_embeddings, "d": model.d_model,
        "heads": model.blocks[0].heads, "n_layers": len(model.blocks),
        "n_classes": model.head.out_features, "L": model.L},
        "spec": LM_SPEC, **(extra or {})}
    torch.save(ck, path)


@torch.no_grad()
def predict_tf(model, tok):
    return model(tok).argmax(1).cpu().numpy()


# ─── valutazione veloce ──────────────────────────────────────────────────
class TFEval:
    """Valutazione di θ + sδ su (tok, y), con δ PIENO.  Siti attivazionali: il residuo allo stadio del sito è
    calcolato UNA volta (cache) e per ogni dose si ricalcola solo il suffisso; W_head: cache del residuo finale;
    W_embed: forward completo con la tabella di embedding sostituita (nessuna copia del modello)."""

    def __init__(self, base, name, tok, y, h=None):
        self.base, self.name, self.tok, self.y = base, name, tok, y
        self.y_np = y.cpu().numpy()
        if h is None and name != "W_embed":
            with torch.no_grad():
                h = lm_forward(base, tok, stop=base.stages[-1] if name == "W_head" else name)
        self.h, self._z0 = h, None

    def sub(self, mask) -> "TFEval":
        return TFEval(self.base, self.name, self.tok[mask], self.y[mask], None if self.h is None else self.h[mask])

    @torch.no_grad()
    def logits(self, delta=None, s: float = 1.0):
        if delta is None or s == 0 or not np.any(delta):
            if self._z0 is None:
                self._z0 = self._forward(None, 0.0)
            return self._z0
        return self._forward(delta, s)

    def _forward(self, delta, s):
        b = self.base
        if self.name == "W_head":
            W = b.head.weight
            if delta is not None:
                W = W + torch.as_tensor(s * delta, dtype=W.dtype, device=W.device).view_as(W)
            return (self.h[:, -1] @ W.T + b.head.bias).cpu()
        if self.name == "W_embed":
            W = b.embed.weight
            if delta is not None:
                W = W + torch.as_tensor(s * delta, dtype=W.dtype, device=W.device).view_as(W)
            return lm_forward(b, self.tok, embed_weight=W).cpu()
        P = None if delta is None else {self.name: torch.as_tensor(s * delta, dtype=torch.float32, device=DEVICE)}
        return lm_forward(b, self.tok, P, start=self.name, h=self.h).cpu()

    @property
    def z0(self):
        return self.logits(None)

    def predict(self, delta, s: float) -> np.ndarray:
        return self.logits(delta, s).argmax(1).numpy()


# ─── sito di controllo ───────────────────────────────────────────────────
def _balance(J, r, sizes):
    """Righe dei blocchi pesate 1/√n (come core.Site._w)."""
    i = 0
    for n in sizes:
        s = 1.0 / math.sqrt(max(n, 1))
        J[i:i + n] *= s
        r[i:i + n] *= s
        i += n


class TFSite:
    """Sito + coppia (a,b) + campioni di costruzione fissi.  δ nelle coordinate del sito (vedi docstring del modulo).
    `direction` (None = swap a↔b, 'ab' / 'ba' = un solo verso) è letto da system / residual, cioè dall'interfaccia
    che core.solve_lm si aspetta da un sito."""

    def __init__(self, base: TinyLM, name: str, pair, pool: dict, n_jac: int = N_JAC_TF):
        self.base, self.name = base, name
        self.is_weight = name in WEIGHT_SITES
        self.param_name = WEIGHT_SITES.get(name)
        self.a, self.b = int(pair[0]), int(pair[1])
        self.gamma = GAMMA
        self.direction = None
        self.samples = {(self.a, self.b): pool[self.a][:n_jac], (self.b, self.a): pool[self.b][:n_jac]}
        self.active_embed_rows = None
        if self.is_weight:
            W = dict(base.named_parameters())[self.param_name].detach()
            self.wnorm, self.dim = float(W.norm()), W.numel()
            if name == "W_embed":
                # Nei campioni della coppia compaiono solo a, b, i filler e la query: le altre righe hanno
                # derivata esattamente nulla (la soluzione a norma minima le lascia a zero).
                other = range(LM_SPEC["n_colors"], base.embed.num_embeddings)
                self.active_embed_rows = np.asarray(sorted({self.a, self.b, *other}), dtype=np.int64)
                self.dim = len(self.active_embed_rows) * base.d_model
        else:       # ‖h‖ medio allo stadio del sito, sulla posizione del token-colore
            with torch.no_grad():
                tok = torch.cat([pool[self.a][:32], pool[self.b][:32]])
                h = lm_forward(base, tok, stop=name)
                pos = (tok < LM_SPEC["n_colors"]).long().argmax(dim=1)
                idx = torch.arange(len(tok), device=tok.device)
                h_color = h[idx, pos]
            self.wnorm, self.dim = float(h_color.norm(dim=1).mean()), base.d_model

    def _keys(self, direction):
        return {None: [(self.a, self.b), (self.b, self.a)], "ab": [(self.a, self.b)], "ba": [(self.b, self.a)]}[direction]

    def expand_delta(self, delta):
        """Coordinate del sito → forma piena (identità tranne W_embed: righe inattive = 0).
        Accetta array NumPy e tensori Torch (la mappa Torch è differenziabile)."""
        if self.name != "W_embed":
            return delta
        vocab, d = self.base.embed.weight.shape
        rows = self.active_embed_rows
        assert delta.shape[-1] == len(rows) * d, \
            f"W_embed: δ ha {delta.shape[-1]} coordinate, attese {len(rows) * d} (righe attive × d)"
        if torch.is_tensor(delta):
            full = torch.zeros((vocab, d), dtype=delta.dtype, device=delta.device)
            return full.index_copy(0, torch.as_tensor(rows, dtype=torch.long, device=delta.device),
                                   delta.reshape(len(rows), d)).reshape(-1)
        arr = np.asarray(delta)
        full = np.zeros((vocab, d), dtype=arr.dtype)
        full[rows] = arr.reshape(len(rows), d)
        return full.reshape(-1)

    @torch.no_grad()
    def logits(self, tok, delta=None, s: float = 1.0, stop=None):
        """Forward del modello perturbato θ + sδ (δ nelle coordinate del sito), senza copiare i pesi."""
        if delta is not None and (s == 0 or not np.any(delta)):
            delta = None
        if delta is None:
            return lm_forward(self.base, tok, stop=stop)
        dW = torch.as_tensor(s * delta, dtype=torch.float32, device=DEVICE)
        if self.name == "W_embed":
            W = self.base.embed.weight
            return lm_forward(self.base, tok, stop=stop, embed_weight=W + self.expand_delta(dW).view_as(W))
        if self.name == "W_head":
            W = self.base.head.weight
            return lm_forward(self.base, tok, stop=stop, head_weight=W + dW.view_as(W))
        return lm_forward(self.base, tok, {self.name: dW}, stop=stop)

    def system_at(self, delta=None, direction=None):
        """(J, r) bilanciati linearizzati in θ + δ.  direction: None = a→b e b→a (swap), 'ab' / 'ba' = un solo verso."""
        if delta is not None and not np.any(delta):
            delta = None
        Js, rs = [], []
        for src, tgt in self._keys(direction):
            tok = self.samples[(src, tgt)]
            k = _runner_up(self.logits(tok, delta), tgt)
            m, J = margin_jacobian_tf(self, tok, tgt, k, delta)
            Js.append(J); rs.append(self.gamma - m)
        sizes = [len(r) for r in rs]
        J, r = np.vstack(Js), np.concatenate(rs)
        _balance(J, r, sizes)
        return J, r

    def system(self, delta=None):
        """Interfaccia di core.solve_lm: (J, r) bilanciati in θ + δ per la direzione corrente."""
        return self.system_at(delta, self.direction)

    @torch.no_grad()
    def residual(self, delta) -> np.ndarray:
        """r bilanciato in θ + δ (solo forward, runner-up ricalcolato al punto corrente)."""
        rs = []
        for src, tgt in self._keys(self.direction):
            z = self.logits(self.samples[(src, tgt)], delta)
            m = z[:, tgt] - z.gather(1, _runner_up(z, tgt)[:, None]).squeeze(1)
            rs.append((self.gamma - m).double().cpu().numpy() / math.sqrt(max(len(m), 1)))
        return np.concatenate(rs)


def margin_jacobian_tf(site: TFSite, tok, tgt, k_idx, delta_base=None, chunk=256):
    """(margini [n], J [n,dim]) di f_tgt − f_{k_i} (runner-up k_i fisso) rispetto al vettore del sito, in θ + δ_base."""
    base = site.base
    db = None if delta_base is None else torch.as_tensor(delta_base, dtype=torch.float32, device=DEVICE)

    if site.name == "W_head":
        # Il readout è lineare: J rispetto a W_head è esatto con le feature finali (niente jacrev del Transformer).
        ms, Js = [], []
        W = base.head.weight.detach()
        if db is not None:
            W = W + db.view_as(W)
        for s0 in range(0, tok.size(0), chunk):
            tok_c, k_c = tok[s0:s0 + chunk], k_idx[s0:s0 + chunk]
            with torch.no_grad():
                h_c = lm_forward(base, tok_c, stop=base.stages[-1])[:, -1]
                z = torch.nn.functional.linear(h_c, W, base.head.bias)
                ms.append((z[:, tgt] - z.gather(1, k_c[:, None]).squeeze(1)).double().cpu().numpy())
                Jc = torch.zeros((len(tok_c), W.shape[0], W.shape[1]), dtype=h_c.dtype, device=h_c.device)
                r = torch.arange(len(tok_c), device=h_c.device)
                Jc[r, tgt, :] = h_c
                Jc[r, k_c, :] -= h_c
            Js.append(Jc.reshape(len(tok_c), -1).double().cpu().numpy())
        return np.concatenate(ms), np.vstack(Js)

    ms, Js = [], []
    for s0 in range(0, tok.size(0), chunk):
        tok_c, k_c = tok[s0:s0 + chunk], k_idx[s0:s0 + chunk]
        if site.name == "W_embed":
            W0 = base.embed.weight.detach()
            if db is not None:
                W0 = W0 + site.expand_delta(db).view_as(W0)

            def f(v, tok_c=tok_c, k_c=k_c, W0=W0):
                out = lm_forward(base, tok_c, embed_weight=W0 + site.expand_delta(v).view_as(W0))
                return out[:, tgt] - out.gather(1, k_c[:, None]).squeeze(1)
        else:
            with torch.no_grad():
                h_c = lm_forward(base, tok_c, stop=site.name)
            base_v = db if db is not None else torch.zeros(site.dim, device=DEVICE)

            def f(v, tok_c=tok_c, k_c=k_c, h_c=h_c):
                out = lm_forward(base, tok_c, {site.name: base_v + v}, start=site.name, h=h_c)
                return out[:, tgt] - out.gather(1, k_c[:, None]).squeeze(1)
        v0 = torch.zeros(site.dim, device=DEVICE)
        if site.name == "W_embed":
            # vjp + pullback a blocchi di uscite: stesso J di jacrev, picco di memoria limitato
            values, pullback = torch.func.vjp(f, v0)
            eye = torch.eye(values.numel(), dtype=values.dtype, device=values.device)
            Jc = torch.cat([torch.vmap(lambda c: pullback(c)[0])(eye[j0:j0 + JAC_CHUNK])
                            for j0 in range(0, values.numel(), JAC_CHUNK)])
            ms.append(values.detach())
        else:
            Jc = torch.func.jacrev(f)(v0)
            with torch.no_grad():
                ms.append(f(v0))
        Js.append(Jc.detach().double().cpu().numpy())
    return torch.cat(ms).double().cpu().numpy(), np.vstack(Js)


# ─── sweep, choose, solver ───────────────────────────────────────────────
def sweep_tf(site: TFSite, delta: np.ndarray, ev: TFEval, base_acc: float, scales=None, rho=None) -> list[dict]:
    """Metriche su `ev` per ogni dose.  Default: griglia RHO in norma relativa ρ = ‖sδ‖/norma_sito (come core.sweep);
    `rho` = sottogriglia; `scales` = scale esplicite.  δ nelle coordinate del sito."""
    dn = float(np.linalg.norm(delta))
    if scales is None:
        scales = (RHO if rho is None else rho) * site.wnorm / dn if dn > 0 else [0.0]
    d_full = site.expand_delta(delta)
    recs = []
    for s in scales:
        m = pair_metrics(ev.y_np, ev.predict(d_full, float(s)), site.a, site.b)
        m.update(scale=float(s), rel_norm=float(s) * dn / site.wnorm,
                 damage=relative_damage(m["acc_other"], base_acc))
        recs.append(m)
    return recs


def choose_tf(site: TFSite, delta: np.ndarray, ev: TFEval, base_acc: float):
    """(punto, stato, recs): sweep su RHO, poi 8 punti fini fra il punto precedente e il primo fattibile (come
    core.choose).  `recs` = griglia RHO (primi len(RHO) elementi) + eventuali punti fini."""
    recs = sweep_tf(site, delta, ev, base_acc)
    pt, status = pick_point(recs)
    if status == "feasible":
        i = [r["scale"] for r in recs].index(pt["scale"])
        if i > 0:
            lo = max(recs[i - 1]["scale"], pt["scale"] / 1.15)
            fine = np.geomspace(lo, pt["scale"], 10)[1:-1]
            recs = recs + sweep_tf(site, delta, ev, base_acc, scales=fine)
            pt, status = pick_point(recs)
    return pt, status, recs


def pick_uni(recs: list[dict]) -> dict:
    """Task unidirezionale a→b: massimo CR_ab con D ≤ DMG_TARGET (a parità, norma minore).  s = 0 garantisce l'esistenza."""
    lim = [r for r in recs if r["damage"] <= DMG_TARGET]
    return max(lim, key=lambda r: (r["confusion_ab"], -r["rel_norm"]))


def solve_tf(site: TFSite, direction=None) -> np.ndarray:
    """δ da core.solve_lm (κ = 0, α = ALPHA_TF, ITERS_TF linearizzazioni).  direction: None = swap a↔b,
    'ab' = solo a→b.  Restituisce δ nelle coordinate del sito."""
    site.direction = direction
    try:
        return solve_lm(site, {**DEFAULTS["joint_lm"], "alpha": ALPHA_TF, "kappa": 0.0, "iters": ITERS_TF})
    finally:
        site.direction = None


# ─── probe lineare (numpy) ───────────────────────────────────────────────
def _fit_probe(X, y, lam: float = 1e-3):
    """Ridge in forma chiusa su feature standardizzate; intercetta NON penalizzata.  y ∈ {0,1}."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    R = lam * len(X) * np.eye(Z.shape[1])
    R[-1, -1] = 0.0
    return mu, sd, np.linalg.solve(Z.T @ Z + R, Z.T @ y)


def _probe_acc(probe, X, y) -> float:
    mu, sd, w = probe
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return float(((Z @ w > 0.5) == (y > 0.5)).mean())


NAN_PROBE = {"probe_wt": float("nan"), "probe_transfer": float("nan"), "probe_refit": float("nan")}


def probe_diagnostics(site: TFSite, delta: np.ndarray, s_star: float, pool: dict, test) -> dict:
    """Probe a vs b sul residuo finale (res2, ultima posizione: a valle di OGNI sito).
       fit: campioni di costruzione disgiunti da quelli di J;  valutazione: TEST (sequenze mai viste).  Caso = 0.5.
         probe_wt        probe WT su feature WT            (tetto di riferimento)
         probe_transfer  probe WT su feature perturbate    (≈1: rappresentazione invariata; < 0.5: direzione invertita)
         probe_refit     probe ri-addestrato sul perturbato (≈1: ancora separabile; < 0.7: collasso)
    W_head: la testa è a valle del residuo ⇒ le feature non cambiano per identità ⇒ non definita (NaN).
    res2: X_p = X_wt + p ⇒ il refit è invariante per traslazione: informativo solo il transfer."""
    if site.name == "W_head":
        return dict(NAN_PROBE)
    a, b, fin = site.a, site.b, site.base.stages[-1]
    feats = lambda tok, d, s: site.logits(tok, d, s, stop=fin)[:, -1].double().cpu().numpy()
    tr = torch.cat([pool[a][N_JAC_TF:N_JAC_TF + PROBE_N], pool[b][N_JAC_TF:N_JAC_TF + PROBE_N]])
    y_tr = np.r_[np.ones(PROBE_N), np.zeros(PROBE_N)]
    te_tok, te_y = test
    sel = (te_y == a) | (te_y == b)
    tok_te, y_te = te_tok[sel], (te_y[sel] == a).cpu().numpy().astype(float)
    wt, refit = _fit_probe(feats(tr, None, 0.0), y_tr), _fit_probe(feats(tr, delta, s_star), y_tr)
    X_wt, X_p = feats(tok_te, None, 0.0), feats(tok_te, delta, s_star)
    return {"probe_wt": _probe_acc(wt, X_wt, y_te), "probe_transfer": _probe_acc(wt, X_p, y_te),
            "probe_refit": _probe_acc(refit, X_p, y_te)}


# ─── controlli ───────────────────────────────────────────────────────────
def null_cr_tf(site: TFSite, delta: np.ndarray, s: float, ev_ab: TFEval, n_null: int = 20, rng=None):
    """CR_min (campioni a,b di TEST) di n_null direzioni casuali con la stessa norma di sδ e lo STESSO supporto
    di δ (nelle coordinate del sito: per W_embed solo le righe attive), nello stesso sito."""
    rng = np.random.default_rng(0) if rng is None else rng
    norm = s * float(np.linalg.norm(delta))
    out = []
    for _ in range(n_null):
        g = rng.normal(size=delta.shape)
        g *= norm / max(np.linalg.norm(g), 1e-30)
        out.append(pair_metrics(ev_ab.y_np, ev_ab.predict(site.expand_delta(g), 1.0), site.a, site.b)["min_confusion"])
    return out


def sum_rule(site: TFSite, delta: np.ndarray, s: float, ev: TFEval) -> list[float]:
    """Variazioni medie dei due margini direzionali a dose s (TEST).

    Nel protocollo principale la perturbazione è sul token-colore: per embed/attn1/res1 i valori
    sono una diagnostica empirica, non devono soddisfare un'identità generale. Per attn2/res2
    sul token-colore i logit sono invariati per assenza di comunicazione cross-position. La vera
    identità di somma si verifica solo in un controllo distinto che perturba res2 sulla query."""
    d = (ev.logits(site.expand_delta(delta), s) - ev.z0).double()
    ia, ib = torch.as_tensor(ev.y_np == site.a), torch.as_tensor(ev.y_np == site.b)
    return [float((d[ia][:, site.b] - d[ia][:, site.a]).mean()),
            float((d[ib][:, site.a] - d[ib][:, site.b]).mean())]
