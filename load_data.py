"""Load the monthly HMI files."""
import glob
import numpy as np


def load(folder="."):
    files = sorted(glob.glob(f"{folder}/hmi512_*.npz"))
    parts = [np.load(f) for f in files]
    data = np.concatenate([p["data"] for p in parts])
    time = np.concatenate([p["time"] for p in parts])
    return data, time
