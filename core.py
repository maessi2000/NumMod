"""
core.py — LESS IS MORE
======================
Framework unico di risposta lineare per lo steering di reti neurali.

    comportamento B  →  sito S  →  J, K  →  controllo a norma minima  →  punto di lavoro  →  metriche

COMPORTAMENTO  B = insieme di regole (src → tgt): i campioni di classe src devono avere margine
    m_i = f_t - f_c ≥ γ   (tgt=int: t = tgt, c = runner-up;  tgt=None: c = src, t = miglior altra classe).
    swap(a,b) = {a→b, b→a}      ("color-blindness": UNA istanza, non il framework)
    push(a,b) = {a→b}           (induci un tratto, un solo verso)
    suppress(c) = {c→*}         (rimuovi un tratto: analogo della refusal direction)

SITO  S = (taglio u, feature map φ).  Si perturba l'uscita u(x) di un modulo della rete:
    Δu(x) = Φ(x)·Vᵀ,    Φ(x) ∈ R^k,   V ∈ R^{d*k}  (δ = vec(V), d·k incognite)
    φ = h_in(x)    pesi del layer:      Δz = δW·h_in(x)   (u = pre-attivazione)
    φ = 1          steering costante:   Δh = v            (u = attivazione: il "persona vector")
    φ = [π, 1-π]   steering con gate:   Δh = π(x)v_ab + (1-π(x))v_ba   (π = probe nearest-centroid)
    φ = Pᵀh_in     pesi di rango r:     δW = V Pᵀ  (P = prime r componenti principali di h_in; r = 0: solo bias)
  Famiglie distinte: costante, gate, pesi a rango r e pesi densi. Sono parametrizzazioni diverse; in generale
  NON formano una gerarchia di inclusioni, perché dipendono da feature map e siti differenti.

RISPOSTA LINEARE.  Con g_i = ∂m_i/∂u (UNA backward per tutti i campioni) la riga i di J = ∂m/∂δ è
    J_i = g_i ⊗ φ_i            (Khatri-Rao per righe)
    K = JJᵀ = (GGᵀ) ⊙ (ΦΦᵀ)    (kernel tangente: nessun oggetto di dimensione p = d·k)
Il controllo usa residui one-sided [r - Jδ]+, r = γ - m. Nel QP lineare, λ è la soluzione
  min_{λ≥0} ½λᵀ(K + aI)λ - rᵀλ,   δ = Jᵀλ,   K = JJᵀ,   a = α·tr(K)/n.
Nel LM la stessa penalità one-sided è rivalutata sulla rete non lineare e J è ricalcolato a ogni iterazione;
Q = I + κ·H_o (H_o = GN delle altre classi). Per κ=0 e α comune, QP vs LM isola l'aggiornamento
locale della risposta; LM κ=0 vs LM κ>0 isola la metrica di non-interferenza.

DIAGNOSTICHE (solo da K, nessun solve, nessuna dose):
    Γ  = dist(0, conv{J_i}) = max_{‖δ‖=1} min_i J_iδ   (dualità minimax). Γ = 0 ⇒ nessun controllo lineare
         alza tutti i margini (es.: sito costante sul readout: g_a = -g_b ⇒ Γ = 0, "regola di somma").
         Costo minimo per margine uniforme r:  ‖δ‖ ≥ r/Γ.   Si riporta Γ_rel = Γ/√mean(K_ii) ∈ [0,1].
    ρ_MF = minimo ‖δ‖ che soddisfa i vincoli MEDI di ogni regola (rilassamento ⇒ LIMITE INFERIORE su ‖δ‖ del
         QP completo; il rapporto misura l'eterogeneità dei campioni).
    c_ab = coseno fra le righe medie dei due versi: c = -1 ⇒ interferenza totale; 1/(1-c²) amplifica ρ_MF².
    novelty(x) = quota della direzione di risposta di un input NUOVO non coperta dai campioni di costruzione
         (varianza residua della regressione a kernel): proxy geometrico da validare rispetto alla generalizzazione.

Convenzioni fisse (nessuna opzione da riga di comando):
  * rete densa: checkpoints/mnist_mlp.pt (train_models.py); split: costruzione / SELECT / TEST
  * Iperparametri fissati a priori; SELECT (10k) sceglie solo la dose; TEST (10k) è solo report
  * C = min ‖sδ‖/norma_sito tale che CR_min ≥ CR_TARGET e D_other ≤ DMG_TARGET (su SELECT);
    norma_sito = ‖W_l‖_F (pesi) oppure ‖h‖ medio (attivazioni): confrontabile solo DENTRO la famiglia
  * il bias non è perturbato nei siti-peso
"""
from __future__ import annotations

import copy
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from models import MLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("results")
PLOTS = OUT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
# Costanti del protocollo (dichiarate a priori)
# ═════════════════════════════════════════════════════════════════════════════
CKPT = "checkpoints/mnist_mlp.pt"
DATA_SPEC = {"data_root": "data/MNIST", "val_size": 10000, "val_seed": 0}
DEFAULT_DATA_SPEC = DATA_SPEC            # nome importato da train_models.py
GAMMA = 1.0                              # margine obiettivo (unità di logit)
N_JAC = 100                              # campioni per regola che costruiscono J
N_OTHER = 10                             # campioni per classe che costruiscono H_o
H_O_OFFSET = 1000                        # H_o usa pool[1000:1000+N_OTHER]: disgiunti da J

DEFAULTS_ALPHA = 1e-2                    # α relativo usato da Site.novelty
SOLVER_ALPHA = 1e-3                     # α comune a QP e LM: confronto controllato
CR_TARGET = 0.90
DMG_TARGET = 0.05

N_NULL = 20                              # direzioni casuali per il null di E2
REF_PAIR = (2, 5)                        # coppia illustrativa
ALL_PAIRS = list(itertools.combinations(range(10), 2))
_perm = np.random.default_rng(0).permutation(len(ALL_PAIRS))
TUNE_PAIRS = [ALL_PAIRS[i] for i in _perm if ALL_PAIRS[i] != REF_PAIR][:5]
EVAL_PAIRS = [p for p in ALL_PAIRS if p not in TUNE_PAIRS]          # 40 coppie
LAYERS = ["net.1.weight", "net.3.weight", "net.5.weight", "net.7.weight"]
LNAME = dict(zip(LAYERS, ["L1", "L2", "L3", "L4"]))                  # L4 = readout
ACT_SITES = {"h1": 2, "h2": 4, "h3": 6}   # indice del modulo ReLU in model.net (siti-attivazione)


# ═════════════════════════════════════════════════════════════════════════════
# Dati e modello
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class EvalSet:
    X: torch.Tensor          # su DEVICE
    y: torch.Tensor

    @property
    def y_np(self) -> np.ndarray:
        return self.y.cpu().numpy()


@dataclass
class Data:
    X_constr: torch.Tensor   # CPU
    y_constr: torch.Tensor
    select: EvalSet
    test: EvalSet


def split_indices(spec: dict, n_total: int):
    """(val_idx, constr_idx): UNICA definizione del pool di validazione
    (usata anche da train_models.py: la rete non vede mai SELECT)."""
    val_size = int(min(spec["val_size"], n_total // 4))
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(spec["val_seed"]))
    return perm[:val_size], perm[val_size:]


def build_data() -> Data:
    import idx2numpy
    root = Path(DATA_SPEC["data_root"])
    rd = lambda f: idx2numpy.convert_from_file(str(root / f))
    f = lambda X: torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1) / 255.0
    g = lambda y: torch.tensor(np.asarray(y), dtype=torch.long)
    Xtr, ytr = f(rd("train-images.idx3-ubyte")), g(rd("train-labels.idx1-ubyte"))
    Xte, yte = f(rd("t10k-images.idx3-ubyte")), g(rd("t10k-labels.idx1-ubyte"))
    val_idx, constr_idx = split_indices(DATA_SPEC, Xtr.size(0))
    data = Data(Xtr[constr_idx], ytr[constr_idx],
                EvalSet(Xtr[val_idx].to(DEVICE), ytr[val_idx].to(DEVICE)),
                EvalSet(Xte.to(DEVICE), yte.to(DEVICE)))
    print(f"  split → costruzione {len(data.y_constr):,} | select {len(data.select.y):,} | "
          f"test {len(data.test.y):,}")
    return data


def load_model() -> nn.Module:
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ds = ck.get("data_spec")
    if ds is None or any(ds[k] != DATA_SPEC[k] for k in ("val_size", "val_seed")):
        raise RuntimeError("il checkpoint non dichiara lo stesso split di core.DATA_SPEC: "
                           "SELECT potrebbe essere stato visto in training (rilancia train_models.py)")
    m = MLP()
    m.load_state_dict(ck["model_state_dict"])
    return m.to(DEVICE).eval().requires_grad_(False)


def weight_of(model: nn.Module, layer: str) -> torch.Tensor:
    return dict(model.named_parameters())[layer]


@torch.no_grad()
def logits_of(model: nn.Module, X: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + batch]).cpu() for i in range(0, X.size(0), batch)])


def predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    return logits_of(model, X).argmax(1).numpy()


def class_pool(X: torch.Tensor, y: torch.Tensor, cls: int) -> torch.Tensor:
    """Permutazione deterministica degli esempi di classe `cls` (CPU)."""
    idx = (y == cls).nonzero(as_tuple=True)[0]
    g = torch.Generator().manual_seed(1009 + int(cls))
    return X[idx[torch.randperm(len(idx), generator=g)]]


@torch.no_grad()
def true_margin(model: nn.Module, X: torch.Tensor, tgt: int) -> np.ndarray:
    """Margine esatto f_tgt − max_{k≠tgt} f_k (un valore per esempio)."""
    lg = logits_of(model, X).double()
    other = lg.clone()
    other[:, tgt] = -float("inf")
    return (lg[:, tgt] - other.max(1).values).numpy()


# ═════════════════════════════════════════════════════════════════════════════
# Comportamenti
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Behavior:
    """Regole (src, tgt): i campioni di classe src devono ottenere margine ≥ γ.
    tgt=None significa 'qualunque classe ≠ src'."""
    name: str
    rules: tuple

    @property
    def classes(self) -> set:
        """Classi coinvolte: le altre servono a misurare il danno collaterale."""
        return {c for r in self.rules for c in r if c is not None}


def swap(a, b) -> Behavior:
    return Behavior(f"swap{a}{b}", ((int(a), int(b)), (int(b), int(a))))


def push(a, b) -> Behavior:
    return Behavior(f"push{a}{b}", ((int(a), int(b)),))


def suppress(c) -> Behavior:
    return Behavior(f"suppress{c}", ((int(c), None),))


def _runner_up(out: torch.Tensor, tgt: int) -> torch.Tensor:
    """argmax_{k≠tgt} out_k per ogni riga."""
    masked = out.clone()
    masked[:, tgt] = -float("inf")
    return masked.argmax(1)


def _rule_idx(z: torch.Tensor, src: int, tgt):
    """(t, c) per campione tali che il margine è z_t − z_c, ai logit z correnti."""
    if tgt is None:
        t = _runner_up(z, src)
        return t, torch.full_like(t, src)
    c = _runner_up(z, tgt)
    return torch.full_like(c, tgt), c


def _margin(z: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return z.gather(1, t[:, None]).squeeze(1) - z.gather(1, c[:, None]).squeeze(1)


# ═════════════════════════════════════════════════════════════════════════════
# Sito di controllo = (taglio, feature map)
# ═════════════════════════════════════════════════════════════════════════════
class LayerBank:
    """Ciò che dipende solo dal taglio (non dal comportamento): modulo perturbato, coda della rete, cache
    delle attivazioni su SELECT/TEST.  `name` ∈ LAYERS (pesi) oppure ∈ ACT_SITES (attivazioni)."""

    def __init__(self, model: nn.Module, name: str, data: Data):
        self.model, self.name = model, name
        self.is_weight = name in LAYERS
        self.cut = int(name.split(".")[1]) if self.is_weight else ACT_SITES[name]   # modulo il cui output è perturbato
        self.tail = model.net[self.cut + 1:]
        self.pool = {c: class_pool(data.X_constr, data.y_constr, c) for c in range(10)}
        self._splits: dict = {}
        self._P = None
        if self.is_weight:
            W = weight_of(model, name)
            self.dim, self.d_in, self.wnorm = W.shape[0], W.shape[1], float(W.detach().norm())
        else:
            u = self.cut_forward(data.X_constr[:2000])[0]
            self.dim, self.d_in, self.wnorm = u.size(1), None, float(u.norm(dim=1).mean())

    @torch.no_grad()
    def cut_forward(self, X: torch.Tensor):
        """(u, h_in): u = uscita del modulo perturbato; h_in = suo ingresso (solo pesi, altrimenti None)."""
        X = X.to(DEVICE)
        if self.is_weight:
            h = self.model.net[:self.cut](X)
            return self.model.net[self.cut](h), h
        return self.model.net[:self.cut + 1](X), None

    def split(self, ev: EvalSet):
        """(u, h_in) su un EvalSet, calcolati una volta (il prefisso della rete non cambia con δ)."""
        if id(ev) not in self._splits:
            self._splits[id(ev)] = (ev, *self.cut_forward(ev.X))      # ev tenuto vivo: id non riusabile
        return self._splits[id(ev)][1:]

    def basis(self) -> torch.Tensor:
        """P [d_in, d_in]: componenti principali (non centrate) di h_in sui campioni di costruzione, per varianza
        decrescente.  Definiscono i siti di rango r (φ = Pᵀh_in)."""
        if self._P is None:
            h = self.cut_forward(torch.cat([self.pool[c][:500] for c in range(10)]))[1].double()
            self._P = torch.linalg.eigh(h.T @ h / len(h))[1].flip(1).float()
        return self._P

    def site(self, behavior, n_jac: int = N_JAC, feat: str | None = None, rank: int | None = None) -> "Site":
        """behavior: Behavior oppure coppia (a,b) = swap(a,b).
        feat ∈ {weights, rank, bias} (layer) oppure {const, gate} (attivazione); rank=r ⇒ feat='rank'."""
        if not isinstance(behavior, Behavior):
            behavior = swap(*behavior)
        return Site(self, behavior, n_jac, "rank" if rank is not None and feat is None else feat, rank)


class Site:
    """Taglio + feature map + comportamento + campioni fissi.  δ = vec(V), V ∈ R^{d×k} (riga = unità di uscita).
    Per i pesi V = δW, quindi δ ha lo stesso ordinamento di W.reshape(-1).  I solver leggono solo questo oggetto."""

    def __init__(self, bank: LayerBank, behavior: Behavior, n_jac: int, feat: str | None, rank: int | None = None):
        self.bank, self.model, self.B, self.gamma = bank, bank.model, behavior, GAMMA
        self.feat = feat or ("weights" if bank.is_weight else "const")
        assert self.feat in (("weights", "rank", "bias") if bank.is_weight else ("const", "gate")), \
            "layer: weights/rank/bias;  attivazioni: const/gate"
        self.a, self.b = behavior.rules[0]
        self.samples = {s: bank.pool[s][:n_jac] for s, _ in behavior.rules}
        self.P = bank.basis()[:, :rank] if self.feat == "rank" else None
        self.k = {"weights": bank.d_in, "rank": rank, "bias": 1, "const": 1, "gate": 2}[self.feat]
        self.dim, self.wnorm = bank.dim * self.k, bank.wnorm
        self.cache: dict = {}
        if self.feat == "gate":      # probe nearest-centroid sui campioni di costruzione (solo attivazioni, niente etichette)
            self.c_a = bank.cut_forward(bank.pool[self.a][:n_jac])[0].mean(0)
            self.c_b = bank.cut_forward(bank.pool[self.b][:n_jac])[0].mean(0)

    # ── feature map ──────────────────────────────────────────────────────────
    def phi(self, u: torch.Tensor, h) -> torch.Tensor:
        """Φ [n,k] dalle attivazioni PULITE (u, h_in)."""
        if self.feat == "weights":
            return h
        if self.feat == "rank":
            return h @ self.P
        if self.feat in ("const", "bias"):
            return u.new_ones((len(u), 1))
        pi = (((u - self.c_a) ** 2).sum(1) < ((u - self.c_b) ** 2).sum(1)).to(u.dtype)
        return torch.stack([pi, 1 - pi], 1)

    def _V(self, delta, s: float = 1.0) -> torch.Tensor:
        return torch.as_tensor(s * delta, dtype=torch.float32, device=DEVICE).view(self.bank.dim, self.k)

    def _con(self, src: int):
        """(u, Φ) puliti dei campioni di costruzione della regola con sorgente src."""
        if ("con", src) not in self.cache:
            u, h = self.bank.cut_forward(self.samples[src])
            self.cache["con", src] = (u, self.phi(u, h))
        return self.cache["con", src]

    # ── sistema linearizzato ─────────────────────────────────────────────────
    def _margins(self, delta, grad: bool):
        """Per ogni regola (m [n], G [n,d] | None, Φ [n,k]) in θ+δ.  Runner-up ricalcolato al punto corrente."""
        V = None if delta is None else self._V(delta)
        out = []
        with torch.set_grad_enabled(grad):
            for src, tgt in self.B.rules:
                u, Phi = self._con(src)
                if V is not None:
                    u = u + Phi @ V.T
                if grad:
                    u = u.detach().requires_grad_()
                z = self.bank.tail(u)
                m = _margin(z, *_rule_idx(z.detach(), src, tgt))
                G = torch.autograd.grad(m.sum(), u)[0] if grad else None     # UNA backward per tutti i campioni
                out.append((m.detach(), G, Phi))
        return out

    @staticmethod
    def _w(parts) -> np.ndarray:
        """Pesi di bilanciamento 1/√n per blocco (ogni regola conta uguale)."""
        return np.concatenate([np.full(len(m), 1.0 / math.sqrt(max(len(m), 1))) for m, _, _ in parts])

    def system(self, delta=None):
        """(J, r) bilanciati [n,p], [n] in θ+δ; J_i = w_i·g_i ⊗ φ_i.  In cache per δ = None."""
        if delta is None and "sys" in self.cache:
            return self.cache["sys"]
        parts = self._margins(delta, True)
        w = self._w(parts)
        J = np.vstack([(G[:, :, None] * Phi[:, None, :]).reshape(len(G), -1).double().cpu().numpy()
                       for _, G, Phi in parts]) * w[:, None]
        r = w * (self.gamma - torch.cat([m for m, _, _ in parts]).double().cpu().numpy())
        if delta is None:
            self.cache["sys"] = (J, r)
        return J, r

    def gram(self, delta=None):
        """(K, r, w): kernel tangente NON bilanciato K = (GGᵀ)⊙(ΦΦᵀ) [n,n], residui r = γ − m e pesi di blocco w.
        Non costruisce mai J (n×p): costo O(n²(d+k)).  Bilanciato: K·w wᵀ, r·w."""
        parts = self._margins(delta, True)
        G, Phi = torch.cat([g for _, g, _ in parts]).double(), torch.cat([p for _, _, p in parts]).double()
        m = torch.cat([m for m, _, _ in parts]).double()
        return ((G @ G.T) * (Phi @ Phi.T)).cpu().numpy(), (self.gamma - m).cpu().numpy(), self._w(parts)

    def residual(self, delta) -> np.ndarray:
        """r bilanciato in θ+δ (solo forward)."""
        parts = self._margins(delta, False)
        return self._w(parts) * (self.gamma - torch.cat([m for m, _, _ in parts]).double().cpu().numpy())

    def metric_U(self) -> np.ndarray:
        """U [q,p] t.c. Q = I + κ·UᵀU, con UᵀU = approssimazione di rango q (SVD troncata, esatta)
        del Gauss–Newton dei logit sulle altre classi, normalizzata a tr(UᵀU)/p = 1.
        SVD via Gram n×n:  UUᵀ = WΛWᵀ,  V = UᵀW Λ^{-1/2}  (n = righe ≪ p)."""
        if "U" not in self.cache:
            U = torch.cat([self._logit_rows(c) for c in range(10) if c not in self.B.classes])
            U = U / math.sqrt(U.size(0) // 10)
            p, q = U.size(1), min(128, U.size(0))
            lam, W = torch.linalg.eigh((U @ U.T).double())
            lam, W = lam.flip(0).clamp_min(0)[:q], W.flip(1)[:, :q]
            fro2 = float(torch.linalg.norm(U.reshape(-1))) ** 2
            V = (U.T @ W.float()).double() / lam.sqrt().clamp_min(1e-12)       # [p, q]
            retained2 = float(lam.sum())
            c_q = max(retained2 / p, 1e-30)
            self.cache["U"] = (lam.sqrt() / math.sqrt(c_q))[:, None].numpy() * V.T.numpy()
            self.cache["energy"] = retained2 / max(fro2, 1e-30)
        return self.cache["U"]

    def _logit_rows(self, cls: int) -> torch.Tensor:
        """Righe Jacobiane dei logit [N_OTHER·C, p] per i campioni H_o di classe cls (stessa struttura g⊗φ)."""
        u, h = self.bank.cut_forward(self.bank.pool[cls][H_O_OFFSET:H_O_OFFSET + N_OTHER])
        Phi = self.phi(u, h)
        with torch.enable_grad():
            u = u.clone().requires_grad_()
            z = self.bank.tail(u)
            G = torch.stack([torch.autograd.grad(z[:, c].sum(), u, retain_graph=True)[0]
                             for c in range(z.size(1))], 1)                       # [N, C, d]
        return (G[:, :, :, None] * Phi[:, None, None, :]).reshape(-1, self.dim).cpu()

    # ── valutazione veloce di θ + sδ: si ricalcola solo la coda ──────────────
    def logits(self, ev: EvalSet, delta=None, s: float = 1.0) -> torch.Tensor:
        u, h = self.bank.split(ev)
        if delta is not None and s != 0:
            u = u + self.phi(u, h) @ self._V(delta, s).T
        return self.bank.tail(u)

    def predict(self, ev: EvalSet, delta=None, s: float = 1.0) -> np.ndarray:
        with torch.no_grad():
            return self.logits(ev, delta, s).argmax(1).cpu().numpy()

    def predictor(self, X: torch.Tensor):
        """f(δ, s) → predizioni su X, con (u, Φ) calcolati una volta (controlli null su sottoinsiemi di TEST)."""
        u, h = self.bank.cut_forward(X)
        Phi = self.phi(u, h)

        @torch.no_grad()
        def f(delta, s: float = 1.0):
            return self.bank.tail(u + Phi @ self._V(delta, s).T).argmax(1).cpu().numpy()
        return f

    def _probe(self, X: torch.Tensor, tgt: int, k: torch.Tensor):
        """(u, Φ, G, m₀, t, k) su X: margine f_tgt − f_k (runner-up k FISSO) e g = ∂m/∂u, una backward per tutti."""
        u, h = self.bank.cut_forward(X)
        Phi, k = self.phi(u, h), k.to(DEVICE)
        t = torch.full_like(k, int(tgt))
        with torch.enable_grad():
            u0 = u.clone().requires_grad_()
            m0 = _margin(self.bank.tail(u0), t, k)
            G = torch.autograd.grad(m0.sum(), u0)[0]
        return u, Phi, G, m0.detach(), t, k

    def margin_pair(self, X: torch.Tensor, tgt: int, k: torch.Tensor, delta, s: float = 1.0):
        """(predetto, reale) del margine f_tgt − f_k (runner-up k FISSO) su X a dose s:
        predetto = m₀ + s·J(x)δ  (J(x)δ = g·(Φ Vᵀ), una backward), reale = margine di θ+sδ."""
        u, Phi, G, m0, t, k = self._probe(X, tgt, k)
        with torch.no_grad():
            du = Phi @ self._V(delta, s).T
            return ((m0 + (G * du).sum(1)).double().cpu().numpy(),
                    _margin(self.bank.tail(u + du), t, k).double().cpu().numpy())

    def novelty(self, X: torch.Tensor, tgt: int, k: torch.Tensor, alpha: float = DEFAULTS_ALPHA) -> np.ndarray:
        """u(x) = 1 − k(x)ᵀ(K+aI)⁻¹k(x)/k(x,x) ∈ [0,1] per ogni x ∈ X: quota della sua direzione di risposta
        g(x)⊗φ(x) NON nello span delle righe di costruzione (varianza residua della regressione a kernel).
        0 = coperto: la teoria lineare predice bene Δm(x);  1 = ortogonale a tutto ciò che ha definito δ."""
        _, Phi, G, *_ = self._probe(X, tgt, k)
        parts = self._margins(None, True)
        Gc, Pc = torch.cat([g for _, g, _ in parts]).double(), torch.cat([p for _, _, p in parts]).double()
        K = ((Gc @ Gc.T) * (Pc @ Pc.T)).cpu().numpy()
        G, Phi = G.double(), Phi.double()
        Kx = ((G @ Gc.T) * (Phi @ Pc.T)).cpu().numpy()                                  # k(x, x_j)  [m, n]
        kxx = ((G ** 2).sum(1) * (Phi ** 2).sum(1)).cpu().numpy()                        # k(x, x)    [m]
        A = K + alpha * float(np.trace(K) / len(K)) * np.eye(len(K))
        return np.clip(1.0 - np.einsum("mj,jm->m", Kx, np.linalg.solve(A, Kx.T)) / np.maximum(kxx, 1e-30), 0.0, 1.0)


# ═════════════════════════════════════════════════════════════════════════════
# Algebra: metrica Q (Woodbury) e soluzione duale di Tikhonov / QP a una faccia
# ═════════════════════════════════════════════════════════════════════════════
class CostMetric:
    """Q = diag(d) + κ·UᵀU.  solve(M) = Q⁻¹M via Woodbury (q×q)."""

    def __init__(self, d, U=None, kappa: float = 0.0):
        from scipy.linalg import cho_factor
        self.dinv = 1.0 / np.maximum(np.asarray(d, dtype=np.float64), 1e-16)
        self.kappa, self.U = float(kappa), None
        if U is not None and kappa > 0 and U.shape[0] > 0:
            self.U = U
            self.UDi = U * self.dinv[None, :]
            self.cho = cho_factor(np.eye(U.shape[0]) + self.kappa * (self.UDi @ U.T), lower=True)

    def solve(self, M):
        from scipy.linalg import cho_solve
        M = np.asarray(M, dtype=np.float64)
        DM = self.dinv[:, None] * M if M.ndim == 2 else self.dinv * M
        if self.U is None:
            return DM
        return DM - self.kappa * (self.UDi.T @ cho_solve(self.cho, self.UDi @ M))

    def quad(self, x) -> float:
        base = float(np.sum((x * x) / self.dinv))
        return base if self.U is None else base + self.kappa * float(np.sum((self.U @ x) ** 2))


def dual_solve(A0, r, alpha: float, one_sided: bool = False) -> np.ndarray:
    """λ della forma duale, A = A0 + a·I con a = α·tr(A0)/n (α RELATIVO, adimensionale):
        uguaglianza :  A λ = r                                       (Tikhonov)
        one_sided   :  min ½λᵀAλ − rᵀλ,  λ ≥ 0                       (duale del QP Jδ ≥ r = NNLS)"""
    from scipy.linalg import cholesky, solve_triangular
    from scipy.optimize import nnls
    n = len(r)
    scale = float(np.trace(A0) / max(n, 1))
    A = A0 + float(alpha) * max(scale, 1e-30) * np.eye(n)
    if not one_sided:
        return np.linalg.lstsq(A, r, rcond=None)[0]
    try:
        L = cholesky(A, lower=True)
    except np.linalg.LinAlgError:
        L = cholesky(A + 1e-10 * max(scale, 1e-30) * np.eye(n), lower=True)
    return nnls(L.T, solve_triangular(L, r, lower=True), maxiter=50 * n)[0]


def tikhonov_solve(J, r, alpha: float, one_sided: bool = False):
    """Forma duale n×n, con a = α·tr(JJᵀ)/n.

    one_sided=False: minδ ½‖Jδ-r‖² + a/2‖δ‖².
    one_sided=True : minδ ½‖[r-Jδ]+‖² + a/2‖δ‖²; il duale impone λ ≥ 0.
    Restituisce (δ, norma del residuo rilevante per il problema scelto).
    """
    A0 = J @ J.T
    A0 = 0.5 * (A0 + A0.T)
    lam = dual_solve(A0, r, alpha, one_sided=one_sided)
    delta = J.T @ lam
    residual = np.maximum(r - J @ delta, 0.0) if one_sided else (r - J @ delta)
    return delta, float(np.linalg.norm(residual))


# ═════════════════════════════════════════════════════════════════════════════
# Due solver: QP one-sided lineare e Levenberg–Marquardt
# ═════════════════════════════════════════════════════════════════════════════
def solve_qp(site: Site, cfg: dict) -> np.ndarray:
    """QP lineare one-sided al WT: min ½‖[r−Jδ]+‖² + a/2‖δ‖², Q=I.

    Usa un solo Jacobiano al modello originale. È la baseline lineare da confrontare con
    joint_lm a κ=0 e α identico: in quel confronto cambia l'aggiornamento di J e la risposta
    non lineare, non la famiglia di vincoli.
    """
    J, r = site.system()
    return tikhonov_solve(J, r, cfg["alpha"], one_sided=True)[0]


def solve_lm(site: Site, cfg: dict) -> np.ndarray:
    """joint_lm: Levenberg–Marquardt non lineare su ½‖relu(γ − m(θ+δ))‖² + (a/2)δᵀQδ,
    Q = I + κH_o, trust-region adattiva (μ ×4 al rifiuto, ÷3 all'accettazione).
    Passo duale: d = Q⁻¹J_Aᵀ(J_AQ⁻¹J_Aᵀ + cI)⁻¹(ρ_A + (a/c)J_Aδ) − (a/c)δ,  c = a + μ."""
    J, r = site.system()
    p, n = J.shape[1], len(r)
    Q = CostMetric(np.ones(p), site.metric_U() if cfg["kappa"] > 0 else None, cfg["kappa"])
    scale = max(float(np.trace(J @ Q.solve(J.T)) / max(n, 1)), 1e-30)
    a_eff, mu = float(cfg["alpha"]) * scale, float(cfg["mu0"]) * scale
    delta = np.zeros(p)
    objective = lambda dl, rr: 0.5 * float(np.sum(np.maximum(rr, 0.0) ** 2)) + 0.5 * a_eff * Q.quad(dl)
    f_cur = objective(delta, r)
    for it in range(int(cfg["iters"])):
        if it > 0:
            J, r = site.system(delta)
            f_cur = objective(delta, r)
        act = r > 0
        if not act.any():
            break
        JA, rho = J[act], r[act]
        QiJt = Q.solve(JA.T)
        A0 = JA @ QiJt
        A0 = 0.5 * (A0 + A0.T)
        accepted, gain = False, 0.0
        for _ in range(8):
            c = a_eff + mu
            lam = np.linalg.solve(A0 + c * np.eye(A0.shape[0]), rho + (a_eff / c) * (JA @ delta))
            new = delta + QiJt @ lam - (a_eff / c) * delta
            f_new = objective(new, site.residual(new))
            if f_new < f_cur:
                gain = (f_cur - f_new) / max(f_cur, 1e-15)
                delta, accepted, mu = new, True, max(mu / 3.0, 1e-6 * scale)
                break
            mu *= 4.0
        if not accepted or gain < 1e-4:
            break
    return delta


SOLVERS = {"joint_qp": solve_qp, "joint_lm": solve_lm}
DEFAULTS = {"joint_qp": {"alpha": SOLVER_ALPHA},
            "joint_lm": {"alpha": SOLVER_ALPHA, "kappa": 30.0, "iters": 15, "mu0": 1e-2}}


def solve(solver: str, site: Site, cfg: dict | None = None) -> np.ndarray:
    cfg = {**DEFAULTS[solver], **(cfg or {})}
    unknown = set(cfg) - set(DEFAULTS[solver])
    if unknown:
        raise ValueError(f"{solver}: iperparametri sconosciuti {sorted(unknown)}")
    return SOLVERS[solver](site, cfg)


# ═════════════════════════════════════════════════════════════════════════════
# Diagnostiche lineari (solo K)
# ═════════════════════════════════════════════════════════════════════════════
def capacity(K: np.ndarray, mu_rel: float = 1e3) -> float:
    """Γ = dist(0, conv{J_i}) = min_{λ∈simplesso} √(λᵀKλ) = max_{‖δ‖=1} min_i J_iδ.
    NNLS con vincolo Σλ = 1 imposto da una riga di penalità; λ normalizzato a posteriori ⇒ Γ è un
    estremo superiore esatto della distanza (λ è nel simplesso) e converge per mu_rel → ∞."""
    from scipy.optimize import nnls
    n = len(K)
    w, V = np.linalg.eigh(0.5 * (K + K.T))
    B = np.sqrt(w.clip(min=0))[:, None] * V.T                     # BᵀB = K
    mu = mu_rel * math.sqrt(max(float(np.trace(K)) / n, 1e-30))
    lam = nnls(np.vstack([B, mu * np.ones((1, n))]), np.r_[np.zeros(n), mu], maxiter=50 * n)[0]
    lam /= max(lam.sum(), 1e-30)
    return float(np.sqrt(max(lam @ K @ lam, 0.0)))


def geometry(site: Site, spectrum: bool = False) -> dict:
    """Diagnostiche lineari di un sito al WT (nessun solve, nessuna dose):
       S (= tr K bilanciata), Γ_rel, c_ab (coseno righe medie dei due versi), ρ_MF (relativo alla norma del sito)."""
    K, r, w = site.gram()
    Kb = K * np.outer(w, w)
    blocks = np.split(np.arange(len(K)), len(site.B.rules))
    M = np.array([[K[np.ix_(i, j)].mean() for j in blocks] for i in blocks])      # Gram delle righe medie
    rb = np.array([r[i].mean() for i in blocks])
    lam = dual_solve(M, rb, 1e-6, one_sided=True)
    out = {"S": float(np.trace(Kb)),
           "gamma_rel": capacity(K) / math.sqrt(max(float(np.mean(np.diag(K))), 1e-30)),
           "c_ab": float(M[0, 1] / math.sqrt(max(M[0, 0] * M[1, 1], 1e-30))) if len(blocks) == 2 else float("nan"),
           "rho_mf": math.sqrt(max(float(lam @ M @ lam), 0.0)) / site.wnorm}
    if spectrum:
        e = np.sort(np.linalg.eigvalsh(0.5 * (Kb + Kb.T)))[::-1].clip(min=0)
        out["PR"] = float(e.sum() ** 2 / max((e ** 2).sum(), 1e-30))
        out["eig"] = (e / max(e.sum(), 1e-30)).tolist()
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Metriche, punto di lavoro, statistica
# ═════════════════════════════════════════════════════════════════════════════
def behavior_metrics(y: np.ndarray, p: np.ndarray, B: Behavior) -> dict:
    """Tasso di successo per regola (src→tgt: p==tgt; src→∗: p≠src), CR_min = min delle regole,
    accuratezza sulle classi NON coinvolte (danno collaterale)."""
    rates, ns = [], []
    for s, t in B.rules:
        m = y == s
        ns.append(int(m.sum()))
        rates.append(float(np.mean(p[m] != s if t is None else p[m] == t)))
    mo = ~np.isin(y, list(B.classes))
    return {"rates": rates, "min_confusion": min(rates), "confusion_ab": rates[0],
            "confusion_ba": rates[1] if len(rates) > 1 else float("nan"),
            "acc_other": float(np.mean(p[mo] == y[mo])) if mo.any() else float("nan"),
            "overall_acc": float(np.mean(p == y)), "n_a": ns[0], "n_b": ns[1] if len(ns) > 1 else 0}


def pair_metrics(y: np.ndarray, p: np.ndarray, a: int, b: int) -> dict:
    return behavior_metrics(y, p, swap(a, b))


def relative_damage(acc: float, base: float) -> float:
    """D_other = max(0, (Acc_WT − Acc_pert)/Acc_WT)."""
    return max(0.0, (base - acc) / max(base, 1e-12))


def base_acc_other(site: Site, ev: EvalSet) -> float:
    return behavior_metrics(ev.y_np, site.predict(ev), site.B)["acc_other"]


def perturbed(site: Site, delta: np.ndarray, s: float) -> nn.Module:
    """Copia del modello con W ← W + sδ (solo siti-peso a rango pieno)."""
    assert site.feat == "weights", "perturbed() vale solo per feat='weights'"
    out = copy.deepcopy(site.model)
    W = weight_of(out, site.bank.name)
    with torch.no_grad():
        W += torch.as_tensor(s * delta, dtype=W.dtype, device=W.device).view_as(W)
    return out


RHO = np.r_[0.0, np.geomspace(1e-3, 3.0, 60)]     # griglia di dose in norma relativa ‖sδ‖/norma_sito


def sweep(site: Site, delta: np.ndarray, ev: EvalSet, base: float, scales=None, rho=None, signed: bool = False) -> list[dict]:
    """Metriche su `ev` per ogni dose: θ + s·δ.  Di default la dose è una griglia LOGARITMICA in norma
    relativa ρ = ‖sδ‖/norma_sito ∈ {0} ∪ [1e-3, 3] (60 punti, passo ×1.15), identica per tutte le coppie:
    s = ρ·norma_sito/‖δ‖.  Così C non dipende da quanto α rimpicciolisce δ.
    rho: sotto-griglia;  signed: doses ±ρ (vettori a direzione fissa, es. diff-in-means)."""
    dn = float(np.linalg.norm(delta))
    if scales is None:
        g = RHO if rho is None else np.asarray(rho)
        if signed:
            g = np.r_[-g[:0:-1], g]
        scales = g * site.wnorm / dn if dn > 0 else [0.0]
    recs = []
    for s in scales:
        m = behavior_metrics(ev.y_np, site.predict(ev, delta, float(s)), site.B)
        m.update(scale=float(s), rel_norm=abs(float(s)) * dn / site.wnorm,
                 damage=relative_damage(m["acc_other"], base))
        recs.append(m)
    return recs


def best_effort_point(recs: list[dict]) -> dict:
    """Massimo CR_min con D ≤ DMG_TARGET (a parità, norma minore).  s=0 garantisce che esista."""
    lim = [r for r in recs if r["damage"] <= DMG_TARGET]
    return max(lim, key=lambda r: (r["min_confusion"], -r["rel_norm"]))


def pick_point(recs: list[dict]):
    """(punto, stato).  'feasible': norma minima con CR_min ≥ CR_TARGET e D ≤ DMG_TARGET;
    altrimenti 'best_effort' (C = ∞)."""
    ok = [r for r in recs if r["min_confusion"] >= CR_TARGET and r["damage"] <= DMG_TARGET]
    if ok:
        return min(ok, key=lambda r: r["rel_norm"]), "feasible"
    return best_effort_point(recs), "best_effort"


def choose(site: Site, delta: np.ndarray, ev: EvalSet, base: float):
    """(punto, stato, recs).  Sweep sulla griglia RHO (passo ×1.15), poi, se esiste un punto fattibile,
    8 punti fini fra il punto precedente e il primo fattibile (passo ×1.016): C è risolto all'1.6%."""
    recs = sweep(site, delta, ev, base)
    pt, status = pick_point(recs)
    if status == "feasible":
        i = [r["scale"] for r in recs].index(pt["scale"])
        if i > 0:
            lo = max(recs[i - 1]["scale"], pt["scale"] / 1.15)
            fine = np.geomspace(lo, pt["scale"], 10)[1:-1]
            pt, status = pick_point(recs + sweep(site, delta, ev, base, scales=fine))
    return pt, status, recs


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_median_ci(x, n_boot: int = 4000, seed: int = 0):
    """Mediana e IC95% percentile, ricampionando le UNITÀ (coppie di classi)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    med = np.median(x[rng.integers(0, len(x), size=(n_boot, len(x)))], axis=1)
    lo, hi = np.quantile(med, [0.025, 0.975])
    return float(np.median(x)), float(lo), float(hi)


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 0):
    """Correlazione di Spearman e IC95% bootstrap (ricampionando le unità), solo punti finiti."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.quantile(bs, [0.025, 0.975]) if bs else (float("nan"),) * 2
    return float(spearmanr(x, y)[0]), float(lo), float(hi)


def sign_flip_p(d, n_mc: int = 20000, seed: int = 0) -> float:
    """Test di permutazione per inversione di segno sulle differenze paired d.
    H0: la distribuzione di d è simmetrica attorno a 0.  Statistica = media.  Due code.
    Esatto per n ≤ 16 (2ⁿ inversioni), altrimenti Monte Carlo con p = (1+#≥)/(N+1)."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if n <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
        return float(np.mean(np.abs(signs @ d / n) >= obs - 1e-15))
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_mc, n))
    return float((1 + np.sum(np.abs(signs @ d / n) >= obs - 1e-15)) / (n_mc + 1))


def class_jackknife(c1, c2, pairs) -> tuple[float, float]:
    """Rapporto mediano c1/c2 ricalcolato escludendo, a turno, TUTTE le coppie che contengono la classe c
    (c = 0..9).  Le 40 coppie non sono indipendenti (ogni classe compare in 8 coppie): se l'intervallo
    [min, max] resta lontano da 1 la conclusione non dipende da una singola classe."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    vals = []
    for c in range(10):
        keep = np.array([c not in p for p in pairs])
        ok = keep & np.isfinite(c1) & np.isfinite(c2) & (c1 > 0) & (c2 > 0)
        if ok.any():
            vals.append(float(np.exp(np.median(np.log(c1[ok] / c2[ok])))))
    return (min(vals), max(vals)) if vals else (float("nan"), float("nan"))


def paired_log_test(c1, c2, m: int, pairs=None) -> dict:
    """Confronto paired di log C fra due serie (solo coppie fattibili in entrambe), Bonferroni ×m.
    p_floor = più piccolo p ottenibile (2/2ⁿ esatto per n ≤ 16, 1/(N+1) Monte Carlo): sotto quel valore
    si riporta una disuguaglianza, non un numero."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    ok = np.isfinite(c1) & np.isfinite(c2) & (c1 > 0) & (c2 > 0)
    d = np.log(c1[ok] / c2[ok])
    med, lo, hi = boot_median_ci(d)
    p = sign_flip_p(d)
    n = int(ok.sum())
    floor = 2.0 / 2 ** n if 0 < n <= 16 else 1.0 / 20001
    out = {"n": n, "median_log_ratio": med, "ci_lo": lo, "ci_hi": hi,
           "ratio": math.exp(med) if np.isfinite(med) else float("nan"),
           "p_raw": p, "p_adj": min(1.0, p * m) if np.isfinite(p) else float("nan"),
           "p_adj_floor": min(1.0, floor * m), "m": m}
    if pairs is not None:
        out["ratio_leave_one_class_out"] = list(class_jackknife(c1, c2, pairs))
    return out


def fmt_p(p: float, floor: float | None = None) -> str:
    if floor is not None and p <= floor * (1 + 1e-9):
        return f"<{floor:.1e}"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def paired_diff_test(x, y, m: int, pairs=None) -> dict:
    """Differenza paired x − y (stessa coppia di classi), Bonferroni ×m: mediana, IC95% bootstrap sulle
    coppie, test di permutazione per inversione di segno (p_adj_floor = soglia minima ottenibile) e,
    se `pairs` è dato, min–max della mediana escludendo a turno le coppie che contengono la classe c."""
    d = np.asarray(x, float) - np.asarray(y, float)
    ok = np.isfinite(d)
    n = int(ok.sum())
    med, lo, hi = boot_median_ci(d[ok])
    p = sign_flip_p(d[ok])
    floor = 2.0 / 2 ** n if 0 < n <= 16 else 1.0 / 20001
    out = {"n": n, "median_diff": med, "ci_lo": lo, "ci_hi": hi, "p_raw": p,
           "p_adj": min(1.0, p * m) if np.isfinite(p) else float("nan"),
           "p_adj_floor": min(1.0, floor * m), "m": m}
    if pairs is not None:
        loo = []
        for c in range(10):
            keep = np.array([c not in q for q in pairs]) & ok
            if keep.any():
                loo.append(float(np.median(d[keep])))
        out["median_diff_leave_one_class_out"] = [min(loo), max(loo)] if loo else [float("nan")] * 2
    return out


def mcnemar_feasibility(c_a, c_b, m: int) -> dict:
    """Fattibilità appaiata (C finito o ∞) di due metodi sulle STESSE coppie: test esatto di McNemar
    (binomiale a due code su {solo a, solo b}, H0: p = ½), Bonferroni ×m.  Dove entrambi sono fattibili
    si riporta anche il rapporto mediano dei C (descrittivo)."""
    from scipy.stats import binomtest
    fa, fb = np.isfinite(np.asarray(c_a, float)), np.isfinite(np.asarray(c_b, float))
    only_a, only_b, both = int((fa & ~fb).sum()), int((~fa & fb).sum()), int((fa & fb).sum())
    p = 1.0 if only_a + only_b == 0 else float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
    ratio = float(np.exp(np.median(np.log(np.asarray(c_a)[fa & fb] / np.asarray(c_b)[fa & fb])))) if both else float("nan")
    return {"only_a": only_a, "only_b": only_b, "both": both, "median_C_ratio_a_over_b": ratio,
            "p_raw": p, "p_adj": min(1.0, p * m), "m": m}


# ═════════════════════════════════════════════════════════════════════════════
# Output e stile dei plot
# ═════════════════════════════════════════════════════════════════════════════
LCOL = dict(zip(LAYERS, ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]))
SCOL = {"joint_qp": "#4C72B0", "joint_lm": "#DA8BC3"}


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100,
                         "savefig.dpi": 150, "legend.frameon": False})


def savefig(fig, name: str):
    fig.tight_layout()
    fig.savefig(PLOTS / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  figura → {PLOTS / name}")


def panel(ax, letter: str, title: str):
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold")


def strip(ax, x: float, vals, color, width: float = 0.25, hollow: bool = False, seed: int = 0):
    """Tutti i punti (jitter deterministico) + mediana con IC95% bootstrap sulle unità."""
    vals = np.asarray(vals, dtype=float)
    fin = vals[np.isfinite(vals)]
    jit = np.random.default_rng(seed).uniform(-width, width, size=len(fin))
    ax.scatter(x + jit, fin, s=10, alpha=0.55, facecolors="none" if hollow else color,
               edgecolors=color, linewidths=0.8, zorder=2)
    if len(fin):
        m, lo, hi = boot_median_ci(fin)
        ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], color="black", capsize=3, lw=1.4, zorder=3)
        ax.plot([x - width, x + width], [m, m], color="black", lw=1.6, zorder=3)


def dump_json(obj, path):
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=1, default=default))


def load_json(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"manca {p}: esegui prima lo script che lo produce "
                                "(ordine: exp1 → exp2 → exp3 → exp4 → exp5 → exp6 → exp7 → inference)")
    return json.loads(p.read_text())


def fmt_inf(x) -> str:
    return "∞" if not np.isfinite(x) else f"{x:.4f}"
