# hmi-forecasting-code

Code and data for forecasting SDO/HMI full-disk magnetograms 6 hours ahead.

**Status:** 36 monthly files for 2012-2014 are on the [Releases page](https://github.com/UnnatiMD09/hmi-forecasting-code/releases/tag/hmi-512-data).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UnnatiMD09/hmi-forecasting-code/blob/main/view_hmi_data.ipynb) View the files and sample images.

`download_hmi.py` builds the files from NASA's public SDOMLv2 dataset (HMI Bz, 512x512, one frame every 3 hours) and runs on GitHub Actions. `download_hmi.ipynb` is a Colab version of the same job.

Bz comes from HMI vector magnetograms, not the `hmi.M_720s` line-of-sight product. Solar rotation is not removed.

Source: [SDOML on the AWS Open Data Registry](https://registry.opendata.aws/sdoml-fdl/); Galvez et al. 2019, ApJS 242, 7.
