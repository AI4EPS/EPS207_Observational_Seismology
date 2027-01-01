# EPS 207 · Laboratory in Observational Seismology

From seismograms to earthquakes, faults and the Earth between them, with the machine learning behind each step.

> Draft of the redesigned course. The notebooks are tested week by week; each one says at the top what has been run.

## How a week works

1. **Slides.** The seismology question, then the machine learning that answers it.
2. **Notebook, first part.** You write the three lines that matter, and test them on one small example.
3. **Notebook, second part.** You run the research code on The Geysers, our shared example.
4. **Homework.** You run the same research code on **your own region**.

You need some Python and linear algebra. You do not need seismology or machine learning.

## Schedule

| Week | Topic | Slides | Notebook | Machine learning | You write | Research code |
|---|---|---|---|---|---|---|
| 1 | Your region and its data |  | [notebook](00_region.ipynb) |  | Maps, catalogues, waveforms | ObsPy |
| 2 | Magnitude and b-value | [slides](https://claude.ai/artifact/Gb8xAW2TNsEfpg2SFcsThS) | [notebook](01_magnitude.ipynb) | Least squares, maximum likelihood | Least squares, b-value | SeismoStats |
| 3–4 | Phase picking | [slides](https://claude.ai/artifact/FiadHDmK9knCpUNPvkgEmG) | [notebook](02_picking.ipynb) | Convolutional networks, training, precision and recall | A small picker | PhaseNet |
| 5 | Phase association | [slides](https://claude.ai/artifact/W6xP2yGrcA1HDTsjueVbLm) | [notebook](03_association.ipynb) | Gaussian mixtures, expectation-maximization | One-dimensional mixture | GaMMA |
| 6 | Earthquake location | [slides](https://claude.ai/artifact/7Jw4F1CtGL5s4Rz761n7rg) | [notebook](04_location.ipynb) | Gauss–Newton, robust loss, uncertainty | Locate one earthquake | ADLoc |
| 7 | Template matching | [slides](https://claude.ai/artifact/LBJ63wP7iPzAmx2rvVN3Bq) | [notebook](05_template_matching.ipynb) | Similarity, detection thresholds | Sliding correlation | CCTorch |
| 8 | Earthquake relocation | [slides](https://claude.ai/artifact/NtmTorVke7bk5kXyNdit9Q) | [notebook](06_relocation.ipynb) | Sparse least squares, regularisation | Double difference | HyperDD |
| 9 | Focal mechanism | [slides](https://claude.ai/artifact/TX2RVa9fggMVU3gt78VP6L) | [notebook](07_focal_mechanism.ipynb) | Classification, grid search, sets of answers | First-motion grid search | SKHASH |
| 10 | Moment tensor | [slides](https://claude.ai/artifact/V3jmmvpp4rhNYuR1hTYixU) | [notebook](08_moment_tensor.ipynb) | Linear inversion, cross-validation | Waveform inversion | TDMT, gCAP |
| 11 | Seismic tomography | [slides](https://claude.ai/artifact/TcxxdseD8Y55fAsCWByFCn) | [notebook](09_tomography.ipynb) | Automatic differentiation, smoothing, tests | Straight-ray tomography | ADTomo |
| 12 | The whole chain on your region |  | [notebook](10_quakeflow.ipynb) |  | Project proposals | QuakeFlow |
| 13–14 | Project work | | | | | |
| 15 | Project reports | | | | | |

## Grading

Homework 40%, project 60%.

- **Homework.** One or two pages a week: a figure from your region, the answer to the week's questions, and what you do not trust.
- **Project.** One question about your region, answered with the methods of the course. The proposal is one page, due in week 13.
  The report shows at least one test that could have proved you wrong.

## Code

| Folder | What is in it |
|---|---|
| [`eps207/`](../eps207) | The minimal implementations, one short file for each topic, and `research.py`, which runs the research codes for any region |
| [`examples/`](../examples) | Each minimal implementation tested on a case with a known answer |

Slides follow [these rules](SLIDE_STYLE.md).

To run a notebook, open it on Colab with the button at its top. Weeks 3, 4 and 7 need a GPU: choose *Runtime, Change runtime type, T4 GPU*.
