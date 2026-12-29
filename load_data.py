"""Load the monthly HMI files."""
import glob
import numpy as np


def load(folder="."):
    files = sorted(glob.glob(f"{folder}/hmi512_*.npz"))
    times = [np.load(f)["time"] for f in files]
    time = np.concatenate(times)
    data = np.empty((len(time), 512, 512), np.float16)   # about 4.4 GB for 3 years
    i = 0
    for f, t in zip(files, times):
        data[i:i + len(t)] = np.load(f)["data"]
        i += len(t)
    return data, time
