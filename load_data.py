"""Load the monthly files and build forecasting sequences."""
import glob
import numpy as np


def load(folder="."):
    files = sorted(glob.glob(f"{folder}/hmi512_*.npz"))
    parts = [np.load(f) for f in files]
    data = np.concatenate([p["data"] for p in parts])
    time = np.concatenate([p["time"] for p in parts])
    return data, time


def sequences(time, inputs=(-18, -12, -6, 0), lead=6):
    """Index arrays (N, len(inputs)) and (N,). Sequences crossing a data gap are skipped."""
    pos = {t: i for i, t in enumerate(time.astype("datetime64[h]"))}
    X, Y = [], []
    for t in pos:
        need = [t + np.timedelta64(h, "h") for h in (*inputs, lead)]
        if all(n in pos for n in need):
            ids = [pos[n] for n in need]
            X.append(ids[:-1])
            Y.append(ids[-1])
    return np.array(X), np.array(Y)
