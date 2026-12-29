# HMI 512x512 data

SDO/HMI Bz full-disk magnetograms, 512x512, every 3 hours, 2012-2014.
The data files are in **[Releases](https://github.com/UnnatiMD09/hmi-forecasting-code/releases/tag/hmi-512-data)**, one `.npz` per month.

## Contents of each file
- `data`: float16, (frames, 512, 512), Gauss
- `time`: nominal grid time; `time_obs`: actual time stamp from the source header (T_REC)
- Header values per frame: QUALITY, CRLT_OBS, CRLN_OBS, RSUN_OBS, R_SUN, CDELT1, CRPIX1, CRPIX2, CROTA2, OBS_VR

## Notes
- `Bz` comes from HMI vector magnetograms. It is not the `hmi.M_720s` line-of-sight product.
- SDOMLv2 rescales every image so that the solar disk has a constant size.
- 180 degree rotation applied here: False. CRPIX1 and CRPIX2 are adjusted for it; CROTA2 is the source value.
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
