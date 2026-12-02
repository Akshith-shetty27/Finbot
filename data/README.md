# Data

`data/raw/` is not committed (80 MB). Recreate it with:

    python scripts/download_data.py

Source: FNSPID, Dong, Fan & Peng (2024), "FNSPID: A Comprehensive Financial News
Dataset in Time Series", arXiv:2402.06698. Hugging Face: `Zihan1004/FNSPID`.
Licence: CC BY-NC 4.0 (non-commercial use, attribution required).

The script downloads only the first 80 MB of `Stock_news/nasdaq_exteral_data.csv`
(full file: 23 GB) with an HTTP range request.

SHA-256 of the slice used for the reported metrics:
`47d816ccae22aac78b284d0617e3587e94a35cbe606457ca28b45addeff8b77d`
