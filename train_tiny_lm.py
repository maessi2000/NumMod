"""
train_tiny_lm.py — LESS IS MORE: TINY LM
========================================
Addestra un piccolo transformer sul task sintetico di "color naming" (vedi core_transformers.py):
sequenza di L token, un colore in una posizione casuale ∈ {0..L-2}, filler casuali altrove, ultima
posizione = token di query costante; il readout legge solo l'ultima posizione, quindi l'informazione
passa dall'attenzione.

Protocollo identico al MLP (train_models.py):
  * construction / SELECT / TEST sono una PARTIZIONE di sequenze distinte (core_transformers.split_color_data)
  * il modello si addestra SOLO sulla construction; si salva il checkpoint dell'ULTIMA epoca
  * SELECT e TEST sono solo monitor / report: nessuna selezione di checkpoint su di essi
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from core_transformers import LM_SPEC, VOCAB, TinyLM, split_color_data, save_tiny_lm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH = Path("checkpoints"); SAVE_PATH.mkdir(exist_ok=True)

EPOCHS = 5
BATCH = 128
LR = 1e-3
WD = 1e-4


def accuracy(model, loader, device):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for tok, y in loader:
            tok, y = tok.to(device), y.to(device)
            correct += (model(tok).argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total


def main():
    torch.manual_seed(0); np.random.seed(0)
    train_pool, val_pool, test_pool = split_color_data(LM_SPEC)
    print(f"  construction {len(train_pool[1]):,} | select {len(val_pool[1]):,} | test {len(test_pool[1]):,}")

    train_loader = DataLoader(TensorDataset(*train_pool), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(TensorDataset(*val_pool), batch_size=512)
    test_loader = DataLoader(TensorDataset(*test_pool), batch_size=512)

    model = TinyLM(vocab=VOCAB, d=64, heads=4, n_layers=2, n_classes=LM_SPEC["n_colors"], L=LM_SPEC["L"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        run_loss = 0.0
        for tok, y in train_loader:
            tok, y = tok.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(tok), y)
            loss.backward(); opt.step()
            run_loss += loss.item()
        print(f"  epoch {epoch + 1:2d}/{EPOCHS} | loss={run_loss / len(train_loader):.4f} "
              f"| select acc={accuracy(model, val_loader, DEVICE):.4f}")

    model.eval()
    va, te = accuracy(model, val_loader, DEVICE), accuracy(model, test_loader, DEVICE)
    print(f"\n  ultima epoca: select = {va:.4f} | test = {te:.4f}")

    save_tiny_lm(model, SAVE_PATH / "tiny_lm.pt",
                 extra={"test_accuracy": te, "select_accuracy": va,
                        "epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "wd": WD})
    print(f"  checkpoint → {SAVE_PATH / 'tiny_lm.pt'}")


if __name__ == "__main__":
    main()