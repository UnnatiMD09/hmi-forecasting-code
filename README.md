# hmi-forecasting-code

Code and data for forecasting SDO/HMI full-disk magnetograms 6 hours ahead.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UnnatiMD09/hmi-forecasting-code/blob/main/download_hmi.ipynb)

`download_hmi.ipynb` downloads HMI Bz at 512x512 from NASA's public SDOMLv2 dataset (one frame every 3 hours, 2012-2014) and uploads monthly files to this repo's Releases page.

Bz comes from HMI vector magnetograms, not the `hmi.M_720s` line-of-sight product. Solar rotation is not removed.

Source: [SDOML on the AWS Open Data Registry](https://registry.opendata.aws/sdoml-fdl/); Galvez et al. 2019, ApJS 242, 7.
