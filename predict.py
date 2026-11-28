import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from train import CNN, LSTM, STRIDE

MODEL_HZ = 20


def read_xyz(path, cols):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        raise SystemExit(f"Brak kolumn {missing} w pliku. Dostępne: {list(rows[0])}")
    return np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float32)


def resample(sig, hz):
    if hz == MODEL_HZ:
        return sig
    n_out = round(len(sig) * MODEL_HZ / hz)
    src = np.arange(len(sig))
    dst = np.linspace(0, len(sig) - 1, n_out)
    return np.stack([np.interp(dst, src, sig[:, i]) for i in range(3)], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="plik CSV z nagłówkiem i kolumnami przyspieszenia (m/s², z grawitacją)")
    ap.add_argument("--model", choices=["cnn", "lstm"], default="cnn")
    ap.add_argument("--cols", default="x,y,z", help="nazwy kolumn osi x,y,z w pliku")
    ap.add_argument("--hz", type=float, default=MODEL_HZ, help="częstotliwość nagrania")
    args = ap.parse_args()

    ckpt = torch.load(Path(__file__).parent / "models" / f"{args.model}.pt", weights_only=False)
    model = {"cnn": CNN, "lstm": LSTM}[args.model]()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    window, activities = ckpt["window"], ckpt["activities"]

    sig = resample(read_xyz(args.csv, args.cols.split(",")), args.hz)
    if len(sig) < window:
        raise SystemExit(f"Nagranie za krótkie: potrzeba co najmniej {window / MODEL_HZ:.0f} s.")

    starts = range(0, len(sig) - window + 1, STRIDE)
    X = np.stack([sig[s:s + window].T for s in starts])
    X = torch.from_numpy((X - ckpt["mean"]) / ckpt["std"]).float()
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).numpy()

    for s, p in zip(starts, probs):
        t0, t1 = s / MODEL_HZ, (s + window) / MODEL_HZ
        print(f"{t0:7.1f}–{t1:7.1f} s  {activities[p.argmax()]:<11} {p.max():.0%}")

    print("\nPodsumowanie:")
    counts = np.bincount(probs.argmax(1), minlength=len(activities))
    for name, c in sorted(zip(activities, counts), key=lambda x: -x[1]):
        if c:
            print(f"  {name:<11} {c / len(probs):.0%}")


if __name__ == "__main__":
    main()
