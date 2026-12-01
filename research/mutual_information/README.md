# Regional mutual information

The CPU estimator operates on paired RGB and target vectors in native pixel coordinates. For discrete 8-bit images it first dequantizes each sampled observation with deterministic, pixel- and modality-specific noise. KSG-1 estimates are reported in bits. The study computes the sample standard deviation across three pixel draws.

Run the synthetic tests from the repository root:

```sh
python research/mutual_information/test_mi.py -v
```

The tests construct four synthetic modalities and an F/P/D/O partition, run all 54 estimates in the original six-comparison CPU protocol, and exercise sampling, resume, and invalid-input handling. To use that protocol with authorized data:

```sh
python research/mutual_information/estimator/mi_atlas_six_metrics.py --phase all --manifest /path/to/manifest.json --output-dir /path/to/new-output
```

The module docstring describes the manifest fields and mask checks. The test fixture gives a minimal working example. For continuous observations, the underlying estimator is `tools/mi_knn_estimator_v1.py`.

The full TEST experiment extends the comparisons to RGB–UV, RGB–PLH and RGB–PLV in each eligible region. `full_test/mi_work.py` holds the GPU execution and aggregation, including the participant-sampling and neighbour-count analyses. `ita/` and `ita_extension/` provide the stratified analysis. The original full-cohort workflows read frozen cohort orders, sampling metadata and cache receipts from the controlled study tree. The final plotted cohort aggregates are in [the Figure 2 inputs](../../figures/inputs/figure2/).

The [ITA implementation](../ita_labelling/full_face_skin_tone.py) converts native RGB inside the original F mask to CIELAB, takes the componentwise median, and derives the angle and stratum. `evaluate_full_f(image, mask)` accepts a PIL RGB image and a same-size NumPy uint8 mask with values 0 and 255.

## Full-face paired comparison in Figure 2a

The bars pool pixels across the eligible cohort. The paired analysis estimates full-face MI for RGB–UV and RGB–PLH separately within each acquisition (KSG-1, five neighbours, 1,000 matched pixels per draw). For each acquisition it averages the estimates across the same three draws and subtracts RGB–UV MI from RGB–PLH MI. A two-sided exact sign test compares the numbers of positive and negative differences, omitting ties. Each individual contributes one paired difference to the test.

Run the [paired analysis](paired_capture_mi.py) from the repository root:

```sh
python research/mutual_information/paired_capture_mi.py features.json --workers 8
```

The JSON manifest contains one entry per eligible individual. Each entry includes `sample_id`, `native_width` and a `feature` object with the `path` and `sha256` of its frozen feature NPZ. Relative paths resolve against the manifest directory. The command emits an aggregate JSON report with the paired median difference, sign counts and exact two-sided p-value in scientific notation.

## Resolution analysis in Figure 2c

The [screening code](../resolution/prepare.py) reads the test catalogue in reproducible, hash-based pseudorandom order. The catalogue is sorted by sample IDs derived from the SHA-256 hashes of the relative sample-directory paths. The analysis retained the first 1,000 individuals whose P, D, O and F regions each contained at least 1,000 pixels at all four resolutions (native width and height and 1/2, 1/4 and 1/8 of each dimension). The same individuals were evaluated at every resolution for all six modality pairs.

Within each individual, region and resolution, each of three draws sampled 1,000 pixel locations without replacement. All four modalities used the same coordinates within a draw.
