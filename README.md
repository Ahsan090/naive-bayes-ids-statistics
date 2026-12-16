# Naive Bayes variants for intrusion detection: a statistical re-evaluation

Code for the paper in `paper/Group1_Naive_Bayes_Intrusion_Detection.pdf`.

## Data
CIC-IDS2017, file `Wednesday-workingHours.pcap_ISCX.csv` (about 225 MB), from the
Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/ids-2017.html).
The copy used here came from https://huggingface.co/datasets/c01dsnap/CIC-IDS2017.
Save it as `data/Wednesday.csv`. The data file is not committed.

## Run (from the project folder)
    pip install -r requirements.txt
    python -P src/profile_data.py data/Wednesday.csv     # optional data overview
    python -P src/experiments.py data/Wednesday.csv results
    python -P src/build_paper.py

The experiments take about five minutes and write `results/results.json`.
`build_paper.py` draws the figures and writes the PDF. It uses the Times New Roman
fonts in `C:/Windows/Fonts`, so on another system change the font paths.

## Interactive results page
https://ahsan090.github.io/naive-bayes-ids-statistics/ shows the data, model comparison, confusion matrices,
cross-validation and a base-rate simulation. Rebuild with `python -P src/build_site.py`.

## Contents
| Path | Purpose |
|---|---|
| `src/profile_data.py` | row counts, missing and negative values, duplicates |
| `src/experiments.py` | reproduction, models, statistical tests (seed 42) |
| `src/build_paper.py` | figures and two-column PDF |
| `src/build_site.py` | builds the interactive results page in `docs/` (GitHub Pages) |
| `results/results.json` | every number reported in the paper |

## Base study
T. Ige and C. Kiekintveld, arXiv:2308.11834.
