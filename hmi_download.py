"""
Download HMI 512x512 magnetograms (NASA SDOMLv2, public data) and upload them to your GitHub.

Run in Google Colab:
    !wget -q -O hmi_download.py https://raw.githubusercontent.com/UnnatiMD09/hmi-forecasting-code/main/hmi_download.py
    %run hmi_download.py

It tests a few days first, then asks for your GitHub token (typing is hidden).
If Colab disconnects, run it again: finished months are skipped.
"""

# ---------- SETTINGS ----------
YEARS         = [2012, 2013, 2014]        # SDOMLv2 covers 2010-2020
CADENCE_HOURS = 3
COMPONENT     = "Bz"                      # Bx, By or Bz
REPO_NAME     = "hmi-512-forecasting"     # created as a PUBLIC repo
RELEASE_TAG   = "v1.0"
WORKERS       = 12                        # parallel downloads
MAX_GAP_MIN   = 15                        # frame must be this close to the wanted time

# ---------- DATA FUNCTIONS ----------
import subprocess, sys
try:
    import numcodecs
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numcodecs"])
    import numcodecs
import io, os, re, json, time, base64, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

S3 = "https://gov-nasa-hdrl-data1.s3.amazonaws.com/contrib/fdl-sdoml/fdl-sdoml-v2/sdomlv2_hmi.zarr"
META_KEYS = ["QUALITY", "CRLT_OBS", "CRLN_OBS", "RSUN_OBS", "R_SUN",
             "CDELT1", "CRPIX1", "CRPIX2", "CROTA2", "OBS_VR"]

def fetch(url, tries=6):
    """Bytes, or None if the object does not exist."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200:
                return r.content
            if r.status_code in (403, 404):
                return None
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(min(2 ** k, 30))
    raise RuntimeError(f"Download failed after {tries} tries ({err}): {url}")

def parse_times(raw):
    """Accepts '2012.01.01_00:00:00_TAI' and ISO strings."""
    s = pd.Series(raw, dtype="object").astype(str)
    s = s.str.replace(r"_(TAI|UTC)$", "", regex=True).str.replace("Z", "", regex=False)
    s = s.str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})_", r"\1-\2-\3T", regex=True)
    return pd.to_datetime(s, errors="coerce", format="ISO8601").to_numpy("datetime64[ns]")

class Year:
    """One year of one component, read straight from the zarr v2 chunks."""
    def __init__(self, year, comp):
        self.url = f"{S3}/{year}/{comp}"
        z, a = fetch(self.url + "/.zarray"), fetch(self.url + "/.zattrs")
        if z is None or a is None:
            raise RuntimeError(f"Cannot open {self.url}. That year or component may be missing.")
        z, a = json.loads(z), json.loads(a)
        self.shape, self.chunks = z["shape"], z["chunks"]
        if self.shape[1:] != [512, 512]:
            raise RuntimeError(f"Expected 512x512, found {self.shape}")
        self.dtype, self.order = np.dtype(z["dtype"]), z.get("order", "C")
        self.sep = z.get("dimension_separator", ".")
        self.codec = numcodecs.get_codec(z["compressor"]) if z["compressor"] else None
        self.filters = [numcodecs.get_codec(f) for f in (z.get("filters") or [])]
        n = self.shape[0]
        tkey = next((k for k in ("T_REC", "T_OBS", "DATE-OBS", "DATE_OBS")
                     if len(a.get(k, [])) == n), None)
        if tkey is None:
            raise RuntimeError(f"No usable time stamps. Attributes: {list(a)[:40]}")
        self.time_key, self.times = tkey, parse_times(a[tkey])
        self.meta = {k: pd.to_numeric(pd.Series(a[k]), errors="coerce").to_numpy(float)
                     if len(a.get(k, []) if isinstance(a.get(k), list) else []) == n
                     else np.full(n, np.nan) for k in META_KEYS}

    def pick(self, wanted):
        """Nearest frame index for each wanted time, or -1 if there is a gap."""
        ok = np.flatnonzero(~np.isnat(self.times))
        ok = ok[np.argsort(self.times[ok], kind="stable")]
        t = self.times[ok]
        j = np.clip(np.searchsorted(t, wanted), 1, len(t) - 1)
        j = np.where(np.abs(wanted - t[j - 1]) <= np.abs(t[j] - wanted), j - 1, j)
        good = np.abs(t[j] - wanted) <= np.timedelta64(MAX_GAP_MIN, "m")
        return np.where(good, ok[j], -1)

    def _chunk(self, c, frames):
        ct, cy, cx = self.chunks
        out = np.full((len(frames), 512, 512), np.nan, np.float32)
        nbytes = 0
        for iy, ix in itertools.product(range(-(-512 // cy)), range(-(-512 // cx))):
            raw = fetch(f"{self.url}/" + self.sep.join(map(str, (c, iy, ix))))
            if raw is None:
                continue
            nbytes += len(raw)
            buf = self.codec.decode(raw) if self.codec else raw
            for f in reversed(self.filters):
                buf = f.decode(buf)
            arr = np.frombuffer(buf, self.dtype).reshape(self.chunks, order=self.order)
            y, x = iy * cy, ix * cx
            out[:, y:y+cy, x:x+cx] = arr[[f - c * ct for f in frames], :512-y, :512-x]
        return frames, out, nbytes

    def read(self, idx):
        """Frames for the given indices, plus the number of bytes downloaded."""
        idx = np.asarray(idx)
        where = {int(i): n for n, i in enumerate(idx)}
        groups = {}
        for i in where:
            groups.setdefault(i // self.chunks[0], []).append(i)
        out, total = np.empty((len(idx), 512, 512), np.float32), 0
        with ThreadPoolExecutor(WORKERS) as ex:
            for frames, data, nb in ex.map(lambda g: self._chunk(*g), groups.items()):
                out[[where[f] for f in frames]] = data
                total += nb
        return out, total

def grid(start, end, hours=None):
    return pd.date_range(start, end, freq=f"{hours or CADENCE_HOURS}h", inclusive="left").to_numpy("datetime64[ns]")

print("Functions ready")

# ---------- TEST ON A FEW DAYS (nothing is uploaded) ----------
import matplotlib.pyplot as plt

print("Reading the index for this year (about 100 MB)...")
src = Year(YEARS[0], COMPONENT)
print(f"{YEARS[0]} {COMPONENT}: {src.shape[0]} frames, chunks {src.chunks}, times from {src.time_key}")

want = grid(f"{YEARS[0]}-03-05", f"{YEARS[0]}-03-10")
idx  = src.pick(want); have = idx >= 0
if have.sum() < 10:
    raise RuntimeError("Too few frames in the test window; please send this output to Claude.")
t0 = time.time()
test, nbytes = src.read(idx[have]); tt = want[have]
secs = time.time() - t0
finite = np.isfinite(test).mean()
print(f"Got {len(test)} of {len(want)} frames, {finite:.0%} finite pixels, "
      f"range {np.nanmin(test):.0f} to {np.nanmax(test):.0f} G")
if finite < 0.5 or not (100 < np.nanmax(np.abs(test)) < 1e4):
    raise RuntimeError("Values do not look like a magnetogram in Gauss; stopping before any upload.")

# Orientation: with north up, features drift left -> right (~27 px in 12 h at disk centre).
def drift_score(sign):
    s, step = [], np.timedelta64(12, "h")
    pos = {t: n for n, t in enumerate(tt)}
    for t, n in pos.items():
        if t + step in pos:
            a = np.clip(np.nan_to_num(test[n]), -500, 500)[176:336]
            b = np.clip(np.nan_to_num(test[pos[t + step]]), -500, 500)[176:336]
            s.append([np.corrcoef(a[:, 170:342].ravel(),
                      b[:, 170+sign*L:342+sign*L].ravel())[0, 1] for L in range(18, 37)])
    return float(np.nanmean(s, axis=0).max()) if s else np.nan
right, left = drift_score(+1), drift_score(-1)
print(f"Drift correlation: rightward {right:.2f}, leftward {left:.2f}")
if not abs(right - left) > 0.05:
    raise RuntimeError("Orientation is unclear; please send this output to Claude.")
ROTATE_180 = bool(left > right)
print("Images are upside down, so they will be rotated 180°" if ROTATE_180 else "Orientation is already north-up")

n_total = sum(len(grid(f"{y}-01-01", f"{y+1}-01-01")) for y in YEARS)
print(f"\nFull job: about {n_total} frames, {nbytes/len(test)*n_total/1e9:.0f} GB streamed "
      f"(not stored), roughly {secs/len(test)*n_total/60:.0f} min plus upload time")

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
k = int(np.searchsorted(tt, tt[0] + np.timedelta64(6, "h")))
show = test[:, ::-1, ::-1] if ROTATE_180 else test
for a, im, title in zip(ax, (show[0], show[k], show[k] - show[0]),
                        (str(tt[0])[:16], str(tt[k])[:16], "Difference")):
    a.imshow(im, origin="lower", cmap="gray", vmin=-200, vmax=200); a.set_title(title); a.axis("off")
plt.show()

# ---------- CONNECT TO GITHUB AND CREATE THE REPO ----------
API, UPLOADS = "https://api.github.com", "https://uploads.github.com"
MARK = "SDO/HMI 512x512 magnetograms from SDOMLv2 for forecasting"

try:
    from google.colab import userdata
    token = userdata.get("GITHUB_TOKEN")
except Exception:
    from getpass import getpass
    token = getpass("GitHub token (hidden): ")
gh = requests.Session()
gh.headers.update({"Authorization": f"Bearer {token.strip()}", "Accept": "application/vnd.github+json"})
del token

def call(method, url, ok=(200, 201, 204), **kw):
    r = gh.request(method, url if url.startswith("http") else API + url, timeout=900, **kw)
    if r.status_code not in ok:
        raise RuntimeError(f"GitHub {method} failed: {r.status_code} {r.text[:300]}")
    return r

owner = call("GET", "/user").json()["login"]
R = f"/repos/{owner}/{REPO_NAME}"
r = call("GET", R, ok=(200, 404))
if r.status_code == 404:
    call("POST", "/user/repos", json={"name": REPO_NAME, "private": False,
                                      "auto_init": True, "description": MARK})
    time.sleep(3)
    print("Created public repo")
elif r.json().get("description") != MARK:
    raise RuntimeError(f"You already have a different repo called {REPO_NAME}. Change REPO_NAME in Settings.")
else:
    print("Continuing with the existing repo")

def put_file(path, text):
    old = call("GET", f"{R}/contents/{path}", ok=(200, 404))
    body = {"message": f"Update {path}", "content": base64.b64encode(text.encode()).decode()}
    if old.status_code == 200:
        if base64.b64decode(old.json()["content"]).decode() == text:
            return
        body["sha"] = old.json()["sha"]
    call("PUT", f"{R}/contents/{path}", json=body)

LOADER = '''"""Load the monthly files and build forecasting sequences."""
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
'''
README = f"""# {REPO_NAME}

SDO/HMI {COMPONENT} full-disk magnetograms, 512x512, every {CADENCE_HOURS} hours, {YEARS[0]}-{YEARS[-1]}.
The data files are in **[Releases](https://github.com/{owner}/{REPO_NAME}/releases/tag/{RELEASE_TAG})**, one `.npz` per month.

## Contents of each file
- `data`: float16, (frames, 512, 512), Gauss
- `time`: nominal grid time; `time_obs`: actual time stamp from the source header ({src.time_key})
- Header values per frame: {", ".join(META_KEYS)}

## Notes
- `{COMPONENT}` comes from HMI vector magnetograms. It is not the `hmi.M_720s` line-of-sight product.
- SDOMLv2 rescales every image so that the solar disk has a constant size.
- 180 degree rotation applied here: {ROTATE_180}. CRPIX1 and CRPIX2 are adjusted for it; CROTA2 is the source value.
- Missing times are left out, not interpolated. Check `QUALITY` before training.

## Use
```python
from load_data import load, sequences
data, time = load("folder_with_npz_files")
X, Y = sequences(time)   # inputs T-18, T-12, T-6, T; target T+6 h
```

## Source and credit
Solar Dynamics Observatory (SDO) Machine Learning Dataset, https://registry.opendata.aws/sdoml-fdl
Galvez et al. 2019, ApJS 242, 7. Data courtesy of NASA/SDO and the HMI science team.
"""
put_file("README.md", README)
put_file("load_data.py", LOADER)

r = call("GET", f"{R}/releases/tags/{RELEASE_TAG}", ok=(200, 404))
rel = r.json() if r.status_code == 200 else call("POST", f"{R}/releases", json={
    "tag_name": RELEASE_TAG, "name": f"HMI {COMPONENT} 512x512, {CADENCE_HOURS} h cadence"}).json()
print(f"Repo ready: https://github.com/{owner}/{REPO_NAME}")

# ---------- FULL RUN: one file per month, safe to re-run ----------
def assets():
    out, page = {}, 1
    while True:
        batch = call("GET", f"{R}/releases/{rel['id']}/assets?per_page=100&page={page}").json()
        out.update({a["name"]: a for a in batch})
        if len(batch) < 100:
            return out
        page += 1

def upload(name, blob, tries=4):
    for k in range(tries):
        old = assets().get(name)
        if old and old["state"] == "uploaded" and old["size"] == len(blob):
            return
        if old:                                   # leftover from a broken upload
            call("DELETE", f"{R}/releases/assets/{old['id']}")
        try:
            call("POST", f"{UPLOADS}{R}/releases/{rel['id']}/assets?name={name}", data=blob,
                 headers={"Content-Type": "application/octet-stream"})
            return
        except (RuntimeError, requests.RequestException) as e:
            print("  upload retry:", str(e)[:150]); time.sleep(10 * (k + 1))
    raise RuntimeError(f"Could not upload {name}. Run this cell again to continue.")

done = {n for n, a in assets().items() if a["state"] == "uploaded"}
for y in YEARS:
    months = [(m, f"hmi512_{COMPONENT}_{CADENCE_HOURS}h_{y}-{m:02d}.npz") for m in range(1, 13)]
    if all(n in done for _, n in months):
        print(y, "already uploaded"); continue
    src = Year(y, COMPONENT)
    for m, name in months:
        if name in done:
            print(name, "already uploaded"); continue
        t0 = time.time()
        start = pd.Timestamp(y, m, 1)
        want = grid(start, start + pd.offsets.MonthBegin(1))
        idx = src.pick(want); have = idx >= 0
        if not have.any():
            print(name, "no data this month, skipped"); continue
        data, _ = src.read(idx[have])
        keep = np.isfinite(data).mean(axis=(1, 2)) > 0.5      # drop frames missing at the source
        if not keep.any():
            print(name, "no valid frames, skipped"); continue
        data, sel, nominal = data[keep], idx[have][keep], want[have][keep]
        meta = {k: v[sel].copy() for k, v in src.meta.items()}
        if ROTATE_180:
            data = data[:, ::-1, ::-1]
            for k in ("CRPIX1", "CRPIX2"):
                meta[k] = 513 - meta[k]
        buf = io.BytesIO()
        np.savez_compressed(buf, data=data.astype(np.float16), time=nominal,
                            time_obs=src.times[sel], **meta)
        blob = buf.getvalue()
        upload(name, blob)
        print(f"{name}: {len(data)}/{len(want)} frames, {len(blob)/1e6:.0f} MB, {time.time()-t0:.0f} s")
print("\nFinished")

# ---------- CHECK: download one uploaded file, as anyone else would ----------
final = assets()
print(f"{len(final)} files, {sum(a['size'] for a in final.values())/1e9:.2f} GB in total")
first = final[sorted(final)[0]]
raw = requests.get(first["browser_download_url"], timeout=600)   # no token used
raw.raise_for_status()
with np.load(io.BytesIO(raw.content)) as f:
    print(first["name"], f["data"].shape, f["data"].dtype, f["time"][0], "to", f["time"][-1])
print(f"Public link: https://github.com/{owner}/{REPO_NAME}/releases/tag/{RELEASE_TAG}")
