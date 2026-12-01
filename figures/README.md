# SIIBA figures

The four main figures use a shared model order and region palette. The plotting code is in `siiba_figures/`. The aggregate estimates used in the quantitative panels are in `inputs/`. The manifest identifies each input and its SHA-256 checksum.

## Build

The repository homepage displays the manuscript version of [Figure 1](../assets/figure1.png). To regenerate it, use the figure command below with `--figures 1` and the group inputs. The separate [workflow schematic](../assets/study-workflow.png) can be regenerated with `python figures/study_workflow.py` using the inputs in this repository. The remaining manuscript previews are [Figure 2](../assets/figure2.png), [Figure 3a–c](../assets/figure3-abc.png), [Figure 3d–g](../assets/figure3-defg.png) and [Figure 4](../assets/figure4.png).

Use Python 3.11–3.13 and the package versions in `requirements.txt`. Figure 1 also uses Chrome, Edge or Chromium and Poppler’s `pdftoppm`. Set `SIIBA_CHROME` and `SIIBA_PDFTOPPM` if the executables are outside the search path. The original figures use Arial.

From the repository root, run:

```sh
python -m pip install -r figures/requirements.txt
python figures/render_figures.py --private-inputs /path/to/private_inputs --output /path/to/review_outputs
```

The group input folder has subfolders `figure1/` through `figure4/`, with paths listed as `group` in the manifest. It contains clinical image examples and internal audit metadata. The Figure 1 preview on the homepage includes eye masking in all photographs. For a single figure add `--figures 3`. To verify all published inputs on a standalone checkout, run `python figures/render_figures.py --check-public`.

Figure 3 also produces `Figure3_two_pages.pdf`, with panels a–c on page 1 and d–g on page 2 at the same native scale. For the manuscript, save this PDF as `figures/fig3.pdf` and use [fig3.tex](fig3.tex). The template includes both pages at the same width and assigns the corresponding caption to each page. For Figures [1](fig1.tex), [2](fig2.tex) and [4](fig4.tex), use the matching single-page PDF and caption template.

## Data represented

| Figure | Panels and source |
| --- | --- |
| 1 | Cohort selection, paired capture, six skin-tone strata, valid regions and experimental design. The figure uses the annotated layout derived from the approved SVG. |
| 2 | Regional mutual information, sensitivity to sampling and resolution, and six ITA strata. Five CSVs contain the pooled estimates and sampling variability. The full-face paired sign test uses one RGB–UV and one RGB–PLH estimate per individual. See the [aggregate result](inputs/figure2/full_face_paired_mi.json) and [analysis code](../research/mutual_information/paired_capture_mi.py). |
| 3 | Matched UV, PLH and PLV crops from one held-out individual. Each row shows the measured target and five RGB-based reconstructions. The remaining panels show regional L1, paired full-face L1, regional ICC(A,1), UV object performance and spatial-shift sensitivity. |
| 4 | Measured UV, predicted uncertainty and absolute error from one calibration example. Regional uncertainty, error ranking and joint interval coverage precede the full-face screening comparison for spot counts and local intensities. [Calibration aggregates](inputs/figure4/regional_assessment.csv) · [Screening aggregates](inputs/figure4/uncertainty_screening.csv) |

Figure 3 includes all five models for UV, PLH and PLV. Panel b plots 60 regional L1 estimates (five models × three targets × four regions). Panel c shows the 10 paired full-face comparisons, and panel d plots 270 ICC estimates across six facial regions including the full face, three colour channels and all 15 model–target combinations.

In Figure 4c, red circles represent porphyrin spots and blue squares represent UV spots. At each retention level, the lines show the median count-error reduction across the five models and the matching shaded bands span the minimum and maximum reductions. Panel d shows each model’s change in local intensity error at 80% retention with paired 95% bootstrap confidence intervals. The two panels use the same full-face uncertainty score and eligible cohort.
