from pathlib import Path

import pickle
import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split, TensorDataset
from torchvision import datasets, transforms

from models import MLP, Conv2, Conv4, Conv6

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

DATASET_PATH = Path("data/CIFAR-10")
SAVE_PATH = Path("checkpoints")
SAVE_PATH.mkdir(exist_ok=True)

MODEL_NAME = "mlp"        # "mlp", "conv2", "conv4", or "conv6"
MODEL_CONFIG = {
    "conv2": {"class": Conv2, "iterations": 3000, "lr": 3e-4},
    "conv4": {"class": Conv4, "iterations": 3000, "lr": 3e-4},
    "conv6": {"class": Conv6, "iterations": 3000, "lr": 3e-4},
}

MLP_LR = 1.2e-3          # stessi iperparametri usati dall'IMP in pipeline.py
MLP_EPOCHS = 20
MLP_BATCH = 256
MLP_REWIND_EPOCH = 1     # stato di rewind "early" (late rewinding, Frankle et al. 2020)


def train_mlp():
    """Addestra il denso SOLO sul set di costruzione (50k): il pool di validazione
    (10k, usato da pipeline/tuning per SELECT e BOOT) NON viene mai visto, né dal
    checkpoint finale né dagli stati di rewind.  Salva θ_0 e θ dopo
    MLP_REWIND_EPOCH epoche per il rewind dell'IMP."""
    from core import DEFAULT_DATA_SPEC, split_indices
    dataset_path = Path("./data/MNIST")
    import idx2numpy

    X_train = idx2numpy.convert_from_file(str(dataset_path / "train-images.idx3-ubyte"))
    y_train = idx2numpy.convert_from_file(str(dataset_path / "train-labels.idx1-ubyte"))
    X_test = idx2numpy.convert_from_file(str(dataset_path / "t10k-images.idx3-ubyte"))
    y_test = idx2numpy.convert_from_file(str(dataset_path / "t10k-labels.idx1-ubyte"))

    X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1) / 255.0
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1) / 255.0
    y_test = torch.tensor(y_test, dtype=torch.long)

    val_idx, constr_idx = split_indices(DEFAULT_DATA_SPEC, X_train.size(0))
    X_val, y_val = X_train[val_idx], y_train[val_idx]
    X_train, y_train = X_train[constr_idx], y_train[constr_idx]
    print(f"MLP | construction {len(y_train):,} | held-out validation pool {len(y_val):,}")

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=MLP_BATCH, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=512, shuffle=False)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512, shuffle=False)

    torch.manual_seed(0)
    model = MLP().to(DEVICE)
    snap = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_state, rewind_state = snap(), None
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    epochs = MLP_EPOCHS

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"MLP | Epoch {epoch+1:2d}/{epochs} | Loss = {running_loss/len(train_loader):.4f}")
        if epoch + 1 == MLP_REWIND_EPOCH:
            rewind_state = snap()

    def accuracy(loader):
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                correct += (model(images).argmax(dim=1) == labels).sum().item()
                total += labels.size(0)
        return correct / total

    accuracy_test, accuracy_val = accuracy(test_loader), accuracy(val_loader)
    print(f"\nMNIST MLP validation accuracy = {accuracy_val:.4f} | test accuracy = {accuracy_test:.4f}")

    checkpoint = {
        "model_state_dict": snap(),
        "init_state_dict": init_state,
        "rewind_state_dict": rewind_state,
        "rewind_epoch": MLP_REWIND_EPOCH,
        "test_accuracy": accuracy_test,
        "val_accuracy": accuracy_val,
        "epochs": epochs,
        "batch_size": MLP_BATCH,
        "learning_rate": MLP_LR,
        "architecture": [128, 96, 64],
        "trained_on": "construction split only (val pool excluded)",
        "data_spec": dict(DEFAULT_DATA_SPEC),
    }
    checkpoint_path = SAVE_PATH / "mnist_mlp.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint salvato in {checkpoint_path}")


def train_cnn():
    config = MODEL_CONFIG[MODEL_NAME]

    cifar_dir = DATASET_PATH / "cifar-10-batches-py"

    def load_cifar_batch(filename):
        with open(cifar_dir / filename, "rb") as f:
            batch = pickle.load(f, encoding="bytes")

        data = batch[b"data"].reshape(-1, 3, 32, 32)
        labels = np.asarray(batch[b"labels"], dtype=np.int64)

        data = torch.tensor(data, dtype=torch.float32) / 255.0
        labels = torch.tensor(labels, dtype=torch.long)

        return data, labels

    train_images = []
    train_labels = []

    for batch_number in range(1, 6):
        images, labels = load_cifar_batch(
            f"data_batch_{batch_number}"
        )
        train_images.append(images)
        train_labels.append(labels)

    X_train = torch.cat(train_images, dim=0)
    y_train = torch.cat(train_labels, dim=0)

    X_test, y_test = load_cifar_batch("test_batch")

    full_train = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_dataset, val_dataset = random_split(
        full_train,
        [45_000, 5_000],
        generator=torch.Generator().manual_seed(0),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
    )

    model = config["class"]().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    train_iterator = iter(train_loader)
    for iteration in range(1, config["iterations"] + 1):
        try:
            images, labels = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            images, labels = next(train_iterator)

        model.train()
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        if iteration == 1 or iteration % 100 == 0:
            model.eval()
            correct = total = 0
            vloss = 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    out = model(x)
                    vloss += criterion(out, y).item()
                    correct += (out.argmax(1) == y).sum().item()
                    total += y.size(0)
            print(f"{MODEL_NAME.upper()} | {iteration:5d}/{config['iterations']} | "
                  f"train loss={loss.item():.4f} | val loss={vloss/len(val_loader):.4f} | "
                  f"val acc={correct/total:.4f}")

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    test_accuracy = correct / total
    print(f"\n{MODEL_NAME.upper()} test accuracy = {test_accuracy:.4f}")

    checkpoint = {
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "test_accuracy": test_accuracy,
        "iterations": config["iterations"],
        "batch_size": 128,
        "learning_rate": config["lr"],
        "architecture": MODEL_NAME,
    }
    checkpoint_path = SAVE_PATH / f"cifar10_{MODEL_NAME}.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"\nCheckpoint salvato in {checkpoint_path}")

if __name__ == "__main__":
    if MODEL_NAME == "mlp":
        train_mlp()
    elif MODEL_NAME in MODEL_CONFIG:
        train_cnn()
    else:
        raise ValueError("MODEL_NAME must be 'mlp', 'conv2', 'conv4', or 'conv6'")