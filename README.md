# hmi-forecasting-code

Code for forecasting SDO/HMI full-disk magnetograms 6 hours ahead.

## Build the 512x512 dataset

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UnnatiMD09/hmi-forecasting-code/blob/main/hmi_512_to_github.ipynb)

`hmi_512_to_github.ipynb` streams HMI Bz from NASA's public SDOMLv2 dataset, keeps one frame every 3 hours for 2012-2014, and uploads one file per month to the Releases page of a separate public repo, `hmi-512-forecasting`.

### Quickest way: one Colab cell

```
!wget -q -O hmi_download.py https://raw.githubusercontent.com/UnnatiMD09/hmi-forecasting-code/main/hmi_download.py
%run hmi_download.py
```

### Or use the notebook

1. Run the first three code cells (settings, functions, test). They need no token and upload nothing.
2. If the test looks right, add a GitHub token to Colab Secrets as `GITHUB_TOKEN` (classic token, `public_repo` scope only). Never put the token in a cell.
3. Choose Runtime > Run all. After a disconnect, choose Run all again; finished months are skipped.

## Notes

- Bz comes from HMI vector magnetograms. It is not the `hmi.M_720s` line-of-sight product.
- Solar rotation is not removed. Derotate the inputs to the target time before training.
- Source: [SDOML on the AWS Open Data Registry](https://registry.opendata.aws/sdoml-fdl/); Galvez et al. 2019, ApJS 242, 7.
