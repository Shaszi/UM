import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score

DATA = Path(__file__).parent / "WISDM_ar_v1.1_raw.txt"
OUT = Path(__file__).parent / "models"
ACTIVITIES = ["Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"]
WINDOW = 80  # 4 s przy 20 Hz
STRIDE = 40
MAX_GAP_NS = 1_000_000_000
SEED = 42

# Adam na DirectML liczy jedną operację (lerp) na CPU; działa poprawnie, tylko ostrzega przy każdym starcie.
warnings.filterwarnings("ignore", message=".*not currently supported on the DML backend.*")


def pick_device(force_cpu, gpu):
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        backend = "ROCm" if torch.version.hip else "CUDA"
        print(f"Urządzenie: {backend} {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    try:
        import torch_directml
        names = [torch_directml.device_name(i).strip("\x00") for i in range(torch_directml.device_count())]
        if gpu is None:
            # Zintegrowane karty mają w nazwie "Graphics" (np. "AMD Radeon(TM) Graphics"), więc bierzemy pierwszą inną.
            gpu = next((i for i, n in enumerate(names) if "Graphics" not in n), 0)
        print("Karty DirectML: " + ", ".join(f"{i}: {n}" for i, n in enumerate(names)))
        print(f"Urządzenie: DirectML {names[gpu]}")
        return torch_directml.device(gpu)
    except ImportError:
        print("Urządzenie: CPU (brak torch-directml)")
        return torch.device("cpu")


def load_records(path):
    # Plik ma uszkodzone linie: kilka rekordów w jednej linii, końcowe ",", brakujące osie, rekordy z zerami.
    records = []
    for rec in path.read_text().replace("\n", ";").split(";"):
        parts = [p.strip() for p in rec.split(",")]
        if len(parts) < 6 or parts[1] not in ACTIVITIES:
            continue
        try:
            user, ts = int(parts[0]), int(parts[2])
            xyz = [float(v) for v in parts[3:6]]
        except ValueError:
            continue
        if ts == 0:
            continue
        records.append((user, ACTIVITIES.index(parts[1]), ts, xyz))
    return records


def make_windows(records):
    X, y, users = [], [], []
    segment = []

    def flush():
        sig = np.asarray([r[3] for r in segment], dtype=np.float32)
        for start in range(0, len(sig) - WINDOW + 1, STRIDE):
            X.append(sig[start:start + WINDOW].T)
            y.append(segment[0][1])
            users.append(segment[0][0])

    for r in records:
        if segment:
            prev = segment[-1]
            gap = r[2] - prev[2]
            if r[0] != prev[0] or r[1] != prev[1] or gap < 0 or gap > MAX_GAP_NS:
                flush()
                segment = []
        segment.append(r)
    if segment:
        flush()
    return np.stack(X), np.asarray(y), np.asarray(users)


def split_users(users):
    ids = sorted(set(users.tolist()))
    random.Random(SEED).shuffle(ids)
    test, val = set(ids[:6]), set(ids[6:11])
    train = set(ids[11:])
    return train, val, test


class CNN(nn.Module):
    def __init__(self, c=3, n=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(128, n))

    def forward(self, x):
        return self.net(x)


class LSTM(nn.Module):
    def __init__(self, c=3, n=6, h=64):
        super().__init__()
        self.lstm = nn.LSTM(c, h, num_layers=2, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(h, n)

    def forward(self, x):
        out, _ = self.lstm(x.transpose(1, 2))
        return self.fc(out[:, -1])


def predict(model, X, dev, batch=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            preds.append(model(X[i:i + batch].to(dev)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def train(name, model, data, dev, epochs):
    Xtr, ytr, Xva, yva, Xte, yte = data
    model.to(dev)
    counts = np.bincount(ytr.numpy(), minlength=len(ACTIVITIES))
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(dev))
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)

    best_f1, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(dev)), yb.to(dev))
            loss.backward()
            opt.step()
            total += loss.item()
        val_f1 = f1_score(yva.numpy(), predict(model, Xva, dev), average="macro")
        mark = ""
        if val_f1 > best_f1:
            best_f1, mark = val_f1, " *"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{name}] epoka {ep + 1:>2}/{epochs}  loss {total / len(dl):.4f}  val macro-F1 {val_f1:.3f}{mark}")

    model.load_state_dict(best_state)
    pred = predict(model, Xte, dev)
    print(f"\n[{name}] TEST (najlepsza epoka, val macro-F1 {best_f1:.3f})")
    print(classification_report(yte.numpy(), pred, labels=range(len(ACTIVITIES)),
                                target_names=ACTIVITIES, digits=3, zero_division=0))
    print("Macierz pomyłek (wiersze = prawda, kolumny = predykcja):")
    print(confusion_matrix(yte.numpy(), pred, labels=range(len(ACTIVITIES))))
    return best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "lstm", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", type=int, help="numer karty DirectML (domyślnie pierwsza dedykowana)")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = pick_device(args.cpu, args.gpu)

    print("Wczytywanie danych...")
    X, y, users = make_windows(load_records(DATA))
    train_u, val_u, test_u = split_users(users)
    print(f"Okna: {len(X)}  osoby trening/walidacja/test: {len(train_u)}/{len(val_u)}/{len(test_u)}")
    print(f"Osoby testowe: {sorted(test_u)}")

    def subset(ids):
        m = np.isin(users, list(ids))
        return X[m], y[m]

    Xtr, ytr = subset(train_u)
    Xva, yva = subset(val_u)
    Xte, yte = subset(test_u)
    mean = Xtr.mean(axis=(0, 2), keepdims=True)
    std = Xtr.std(axis=(0, 2), keepdims=True)
    data = []
    for Xs, ys in ((Xtr, ytr), (Xva, yva), (Xte, yte)):
        data += [torch.from_numpy((Xs - mean) / std), torch.from_numpy(ys).long()]
    print(f"Okna trening/walidacja/test: {len(Xtr)}/{len(Xva)}/{len(Xte)}\n")

    OUT.mkdir(exist_ok=True)
    models = {"cnn": CNN, "lstm": LSTM}
    names = list(models) if args.model == "both" else [args.model]
    for name in names:
        print(f"\n=== {name.upper()} ===")
        model_dev = dev
        if name == "lstm" and dev.type == "privateuseone":
            print("DirectML nie obsługuje treningu LSTM, ten model liczy się na CPU")
            model_dev = torch.device("cpu")
        try:
            state = train(name, models[name](), data, model_dev, args.epochs)
        except RuntimeError as e:
            if model_dev.type == "cpu":
                raise
            print(f"{name} nie działa na {model_dev} ({str(e).splitlines()[0][:150]}), liczę na CPU")
            state = train(name, models[name](), data, torch.device("cpu"), args.epochs)
        torch.save({"state_dict": state, "mean": mean, "std": std,
                    "activities": ACTIVITIES, "window": WINDOW}, OUT / f"{name}.pt")
        print(f"Zapisano {OUT / f'{name}.pt'}")


if __name__ == "__main__":
    main()
