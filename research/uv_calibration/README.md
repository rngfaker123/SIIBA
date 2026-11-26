# Figure 4 uncertainty, split conformal calibration and selective risk

The study compares a model's predicted UV RGB mean and its per-pixel Gaussian standard deviation against the paired UV image. The study retrospectively split the 21,899 held-out test individuals into 10,949 calibration (CAL) and 10,950 evaluation (EVAL) individuals before excluding records with invalid geometry. All models use the same split. Each individual contributed one paired four-image set and is the unit of calibration and resampling.

From the repository root, Python 3.10+, NumPy and SciPy suffice for both public commands.

```bash
python research/uv_calibration/smoke_test.py
python research/uv_calibration/evaluate_arrays.py --cal inputs/CAL --eval inputs/EVAL > calibration_summary.json
```

Each NPZ holds the data for one individual with valid facial geometry. The filename stem identifies that individual’s record. Provide disjoint CAL and EVAL directories. The program reads one model at a time and writes aggregate JSON to stdout.

| NPZ field | Required content |
|---|---|
| `truth`, `prediction` | Encoded RGB in [0, 1], shape (3, H, W). The study used 1024 × 1024. |
| `sigma` | Positive Gaussian standard deviation, shape (H, W), in the same encoded-intensity units. |
| `P`, `D`, `O`, `F` | Frozen fractional supports, shape (H, W). Porphyrin (P), dark spot (D) and the remaining facial region (O) sum to the full valid face (F). |
| `P_count_truth`, `P_count_prediction`, `D_count_truth`, `D_count_prediction` | Optional EVAL integer scalars from the object detector. Supply each observed truth/prediction pair together. |

For each individual in the calibration set, the estimator finds the weighted 95th percentile of absolute error divided by sigma within each nonempty region, pooling the three channel components with equal weight. The maximum across regions is that individual’s score. With *n* individuals in the calibration set, the frozen multiplier is the order statistic at rank `ceil(0.95 × (n + 1))`. A rank larger than *n* yields an infinite interval. The absolute-error comparator uses the same procedure without dividing by sigma.

## Manuscript screening analysis

[Full-face screening](full_face_screening.py) ranks individuals separately for each model by mean uncertainty across the full valid face. Of 10,682 eligible individuals, the primary 80% comparison retains 8,546 per model, using the same individuals for both signals and both tasks. For the pixel error intervals, 4,000 paired bootstrap draws resample individuals, repeat the ranking, and recompute the retained and full-cohort means. The script takes the private conformal output directory and measured count table as inputs and uses PyTorch with CUDA. Public aggregate values and their plotting code are in the [Figure 4 guide](../../figures/README.md).

## Additional regional analysis

The output includes Gaussian, scale-normalized conformal and constant-width conformal results. Coverage is the fraction of weighted RGB components covered, averaged equally across eligible EVAL individuals. Width uses the original, unclipped interval. The joint score event and its direct weighted-coverage check are reported separately. Intensity-risk curves rank individual records by the region's mean sigma. Count-risk curves rank individual records by full-face mean sigma and measure absolute count error. Empty regions and infinite widths remain explicit.

[`numerics.py`](numerics.py) contains the original CPU and CUDA scores, finite-sample thresholds, scalar-task equations and risk curves. [`conformal_phase.py`](conformal_phase.py) contains the archive's paired 2,000-draw bootstrap over individuals, frozen retention orders and six object-task summaries. The array command returns point estimates. The archived collector additionally requires the ordered split, technical-missingness records, model-specific outputs and signed cohort manifests. The published chart uses the released table of estimates and confidence intervals in [figures](../../figures/README.md).

The smoke test constructs all arrays in memory or in a temporary directory. It checks known results for UV/PL reconstruction, interval width, intensity and count risk, spatial object matching, candidate-shift selection, full-face partition conservation and ICC(A,1).
