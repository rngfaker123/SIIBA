"""Reproduce the manuscript UV uncertainty and task-specific screening panels."""
from pathlib import Path
from .input_paths import INPUT_ROOT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image


INPUT = INPUT_ROOT / 'figure4'
WIDTH, HEIGHT = 612, 648
MODELS = {
    "unet_single": "Single-target U-Net",
    "unet_multi": "Multi-target U-Net",
    "unetplusplus": "U-Net++",
    "swin": "Swin Transformer",
    "ldm": "Latent diffusion model",
}
SOURCE_NAMES = {"Single U-Net": "unet_single", "Multi U-Net": "unet_multi",
                "U-Net++": "unetplusplus", "Swin": "swin", "LDM": "ldm"}
RAW, CONFORMAL = "Gaussian_1.96_sigma", "group_conformal_sigma"
SIGNALS = {"P": ("Porphyrin", "#C34359", "o"), "D": ("UV spots", "#416FA3", "s")}
INK, ZERO_LINE, GRID = "#000000", "#505861", "#DDE1E4"
PAIR_LINE = "#263B52"
AXIS_LABEL_FONT = FontProperties(family="Arial", size=10, weight="normal", style="normal")
RC = {
    "font.family": "Arial", "font.size": 9.5, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#717982", "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 10,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5, "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white", "axes.unicode_minus": True,
}


def box(fig, x, top, w, h):
    return fig.add_axes([x / WIDTH, 1 - (top + h) / HEIGHT, w / WIDTH, h / HEIGHT])


def text(fig, x, y, string, **options):
    return fig.text(x / WIDTH, 1 - y / HEIGHT, string, va="center", **options)


def heading(fig, x, y, letter, title):
    text(fig, x, y, letter, fontsize=14, weight="bold")
    text(fig, x + 18, y, title, fontsize=11, weight="bold")


def estimates(error_file):
    all_errors = pd.read_csv(error_file)
    counts = all_errors.loc[all_errors.task.eq("count")].copy()
    intensity = all_errors.loc[all_errors.task.eq("pixel") & all_errors.retention.eq(.8)].copy()
    models, signals = list(MODELS), list(SIGNALS)
    for frame, columns, levels in [
        (counts, ["model", "signal", "retention"], [models, signals, [.5, .8, .9, 1]]),
        (intensity, ["model", "signal"], [models, signals]),
    ]:
        idx = pd.MultiIndex.from_frame(frame[columns])
        expected = pd.MultiIndex.from_product(levels, names=columns)
        if idx.has_duplicates or len(idx.symmetric_difference(expected)):
            raise ValueError(f"Unexpected or missing estimates for {columns}")
    for frame in [counts, intensity]:
        np.testing.assert_allclose(frame.reduction_pct, 100 * (1 - frame.mean_kept / frame.mean_all))
    for frame in [counts.loc[counts.retention.eq(.8)], intensity]:
        if not frame.n_kept.eq(8546).all() or not frame.n_total.eq(10682).all():
            raise ValueError("Unexpected evaluation cohort")
    return counts, intensity.set_index(["signal", "model"])


def assessment_estimates(source):
    results = pd.read_csv(source, encoding="utf-8-sig")
    results["model"] = results.model.map(SOURCE_NAMES)
    regional = results.loc[
        results.table.eq("4A") & results.method.eq("original") &
        results.metric.isin(["mean_sigma", "rank_corr"]) & results.region_or_task.isin(SIGNALS)
    ]
    joint = results.loc[
        results.table.eq("4B.1") & results.metric.eq("coverage") &
        results.region_or_task.eq("all_nonempty_P_D_O_F") & results.method.isin([RAW, CONFORMAL])
    ]
    if not joint.n.eq(10710).all() or not joint.estimate.between(0, 1).all():
        raise ValueError("Unexpected evaluation cohort or event probability in joint coverage")
    expected_models = list(MODELS)
    for frame, dims in [(regional, {"model": expected_models, "region_or_task": list(SIGNALS),
                                     "metric": ["mean_sigma", "rank_corr"]}),
                        (joint, {"model": expected_models, "method": [RAW, CONFORMAL]})]:
        expected = pd.MultiIndex.from_product(dims.values(), names=dims)
        actual = pd.MultiIndex.from_frame(frame[list(dims)])
        if actual.has_duplicates or len(actual.symmetric_difference(expected)) or not np.isfinite(frame.estimate).all():
            raise ValueError("Missing, duplicate or invalid assessment rows")
    regional = regional.pivot(index="model", columns=["metric", "region_or_task"], values="estimate").reindex(MODELS)
    joint = 100 * joint.pivot(index="model", columns="method", values="estimate").reindex(MODELS)
    return regional, joint


def case_images(fig, image_dir):
    heading(fig, 12, 15, "a", "Uncertainty and error in one RGB-to-UV reconstruction")
    specs = [("Measured UV", "measured_uv.png"), ("Predicted uncertainty (σ)", "uncertainty.png"),
             ("Absolute UV error", "absolute_error.png")]
    faces = []
    side = 133
    gap = 32
    left = (WIDTH - len(specs) * side - (len(specs) - 1) * gap) / 2
    for j, (name, filename) in enumerate(specs):
        x = left + j * (side + gap)
        text(fig, x + side / 2, 34, name, ha="center", fontsize=10.5, weight="bold")
        with Image.open(image_dir / filename) as source:
            if source.size != (1024, 1024):
                raise ValueError("The registered example must be the original 1024 px triplet")
            image = np.asarray(source.convert("RGB"))
        ax = box(fig, x, 43, side, side)
        ax.imshow(image, interpolation="none")
        ax.set_axis_off()
        faces.append(ax)
    text(fig, 288, 185, "σ and absolute error", fontsize=9.5)
    text(fig, 385, 185, "0", ha="right", fontsize=9.5)
    key = box(fig, 391, 182, 69, 6)
    key.imshow(np.linspace(0, 1, 256)[None, :], cmap="gray", vmin=0, vmax=1,
               interpolation="nearest", aspect="auto")
    key.set_axis_off()
    text(fig, 466, 185, "≥0.14", fontsize=9.5)
    return faces


def signal_key(fig, x, y):
    handles = [Line2D([], [], marker=m, ls="none", ms=5.3, color=c, label=f"{s}  {n}")
               for s, (n, c, m) in SIGNALS.items()]
    fig.legend(handles=handles, frameon=False, ncol=2, loc="center left",
               bbox_to_anchor=(x/WIDTH, 1-y/HEIGHT), borderaxespad=0, handlelength=.8,
               handletextpad=.35, columnspacing=1.45, fontsize=9.5)


def counting(fig, counts):
    heading(fig, 12, 404, "c", "Spot-count error after uncertainty screening")
    ax = box(fig, 52, 437, 202, 159)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.55)
    ax.axvline(80, color=INK, ls=(0, (4, 3)), lw=.8, zorder=1.9)
    for signal, (_, color, marker) in SIGNALS.items():
        model_estimates = counts.loc[counts.signal.eq(signal)]
        summary = model_estimates.groupby("retention").reduction_pct.agg(["min", "median", "max"])
        retained = 100 * summary.index.to_numpy()
        ax.fill_between(retained, summary["min"].to_numpy(), summary["max"].to_numpy(),
                        color=color, alpha=.14, linewidth=0)
        ax.plot(retained, summary["median"], color=color, marker=marker, lw=1.55,
                ms=4, mec="white", mew=.55)
    key = [Line2D([], [], color="#48535D", lw=1.6, label="Five-model median"),
           Patch(facecolor="#D5D9DD", edgecolor="none", label="Model range (min–max)")]
    fig.legend(handles=key, loc="center left", bbox_to_anchor=(30/WIDTH, 1-421/HEIGHT),
               ncol=2, fontsize=9.5, frameon=False, borderaxespad=0,
               handlelength=1.3, handletextpad=.45, columnspacing=1.4)
    ax.set_xlim(47, 103)
    ax.set_ylim(-1.5, 51)
    ax.set_xticks([50, 80, 90, 100])
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.tick_params(length=2.3, pad=3)
    ax.set_xlabel("Captures retained (%)", labelpad=4, fontproperties=AXIS_LABEL_FONT)
    ax.set_ylabel("Count MAE reduction (%)", labelpad=4, fontproperties=AXIS_LABEL_FONT)
    return ax


def local_intensity(fig, intensity):
    heading(fig, 278, 404, "d", "Pixel intensity error in UV signal regions")
    ax = box(fig, 386, 437, 201, 159)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.55)
    ax.axvline(0, lw=.9, color=ZERO_LINE)
    for signal, (_, color, _) in SIGNALS.items():
        values = intensity.loc[signal].reindex(MODELS)
        ys = np.arange(len(MODELS)) + (-.105 if signal == "P" else .105)
        ax.barh(ys, values.reduction_pct, height=.29, color=color, alpha=.92, zorder=2)
        # Whiskers are offset by signal so a CI crossing zero remains visible.
        ax.hlines(ys, values.ci_low, values.ci_high, color=INK, linewidth=.78, zorder=3)
        ax.vlines(values.ci_low, ys-.075, ys+.075, color=INK, linewidth=.78, zorder=3)
        ax.vlines(values.ci_high, ys-.075, ys+.075, color=INK, linewidth=.78, zorder=3)
    ax.set_yticks(range(len(MODELS)), list(MODELS.values()))
    ax.set_ylim(4.55, -.55)
    ax.set_xlim(-2.15, 5)
    ax.set_xticks([-2, 0, 2, 4])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=2.3, pad=3)
    ax.set_xlabel("Pixel MAE reduction (%)", labelpad=4, fontproperties=AXIS_LABEL_FONT)
    ax.set_ylabel("Model", labelpad=4, fontproperties=AXIS_LABEL_FONT)
    return ax


def assess_uncertainty(fig, regional, joint):
    heading(fig, 12, 204, "b", "Regional uncertainty and interval calibration")
    signal_key(fig, 142, 223)
    handles = [
        Line2D([], [], ls="none", marker="o", mec=ZERO_LINE, mfc=fill,
               markersize=5.2, label=name)
        for fill, name in [("white", "Raw Gaussian"), (ZERO_LINE, "Conformal")]
    ]
    fig.legend(handles=handles, frameon=False, ncol=2, loc="center left",
               bbox_to_anchor=(425/WIDTH, 1-223/HEIGHT), borderaxespad=0, handlelength=.8,
               handletextpad=.35, columnspacing=1.15, fontsize=9.5)
    panels = [
        ("Uncertainty magnitude", "Mean predicted σ", (.043, .107), [.05, .07, .09]),
        ("Local error ranking", "Mean Spearman ρ", (-.10, .40), [-.1, 0, .2, .4]),
        ("Joint regional coverage", "Captures meeting target (%)", (-3, 101), [0, 25, 50, 75, 95]),
    ]
    axes = []
    positions = np.arange(len(MODELS))
    for j, (title, xlabel, limits, ticks) in enumerate(panels):
        x, w = 125 + 164*j, 133
        text(fig, x+w/2, 243, title, ha="center", fontsize=10.5, weight="bold")
        ax = box(fig, x, 254, w, 99)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.55)
        if j < 2:
            metric = ("mean_sigma", "rank_corr")[j]
            if metric == "rank_corr":
                ax.axvline(0, color=ZERO_LINE, lw=.8)
            ax.hlines(positions, regional[(metric, "P")], regional[(metric, "D")],
                      color=PAIR_LINE, linewidth=.85, zorder=2)
            for signal, (_, colour, marker) in SIGNALS.items():
                ax.scatter(regional[(metric, signal)], positions, s=30, marker=marker,
                           color=colour, linewidths=.45, edgecolors="white", zorder=3)
        else:
            ax.axvline(95, color=INK, ls=(0, (4, 3)), lw=.8, zorder=2)
            ax.hlines(positions, joint[RAW], joint[CONFORMAL],
                      color=PAIR_LINE, linewidth=.85, zorder=2)
            for method, fill in [(RAW, "white"), (CONFORMAL, ZERO_LINE)]:
                ax.scatter(joint[method], positions, marker="o", s=27, facecolor=fill,
                           edgecolor=ZERO_LINE, linewidth=.9, zorder=3)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        if j == 1:
            ax.set_xticklabels(["−0.1", "0", "0.2", "0.4"])
        ax.set_yticks(positions, list(MODELS.values()) if j == 0 else [""] * len(MODELS))
        ax.set_ylim(4.45, -.45)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=2.3, pad=3)
        ax.set_xlabel(xlabel, labelpad=3, fontproperties=AXIS_LABEL_FONT)
        axes.append(ax)
    return axes


CAPTION_EN = """Figure 4. The benefit of uncertainty screening varies by UV signal and measurement task.
(a) Measured UV image, predicted uncertainty (σ), and absolute reconstruction error for the same face.
(b) Left, mean predicted σ in the porphyrin (P) and UV-spot (D) regions. Centre, Spearman correlation between σ and channel-averaged absolute pixel error, calculated within each region of each capture and then averaged across captures. Right, percentage of captures meeting the joint coverage criterion before calibration (open circles) and after split conformal calibration (filled circles). A capture met the criterion if the prediction intervals covered at least 95% of measured channel intensities in every nonempty region among P, D, other valid skin (O), and the full valid face (F), with pixels weighted by their regional membership. The dashed line marks the target of 95% of captures. In all three plots, each horizontal line connects estimates for the same model.
(c) Each model ranked captures by mean full-face σ and retained those with the lowest values. Curves show the percentage reduction in whole-face spot-count mean absolute error (MAE) relative to retaining all eligible captures. The red curve with circles represents porphyrin spots, and the blue curve with squares represents UV spots. At each retention level, the curve shows the median error reduction across the five models, and the shaded band of the same colour spans their minimum and maximum reductions.
(d) Percentage reduction in pixel MAE within P and D for the same 80% of captures retained by each model. Positive values indicate lower error relative to all eligible captures. Error bars show paired 95% bootstrap confidence intervals.
"""

CAPTION_CN = """图 4　不确定性筛选的收益随 UV 信号类型和测量任务而变化。
（a）同一张面部图像的实测 UV、预测不确定性（σ）和绝对重建误差。
（b）左图为卟啉区（P）和 UV 斑区（D）的平均预测 σ。中图为 σ 与三个通道平均绝对像素误差的 Spearman 相关系数，先在每条记录的各区域内计算，再对记录取平均。右图为校准前（空心圆）和分割共形校准后（实心圆）满足联合覆盖要求的记录比例。对 P、D、其余有效皮肤区（O）和全脸有效区域（F），若每个非空区域内至少 95% 的实测通道强度落入相应区间，这条记录即达标。像素按其区域归属比例加权。虚线标示 95% 的记录达标这一目标。三个子图中的每条横线均连接同一模型的两个估计值。
（c）各模型按全脸平均 σ 为记录排序，优先保留不确定性最低的记录。曲线表示相对于全部合格记录，全脸亮点计数平均绝对误差（MAE）的降幅。带圆点的红色曲线代表卟啉亮点，带方块的蓝色曲线代表 UV 斑。在每个保留率下，曲线表示五个模型误差降幅的中位数，同色阴影表示这五个模型误差降幅的最小值至最大值。
（d）在每种模型以同一规则保留的 80% 记录中，计算 P 和 D 区像素 MAE 的百分比降幅。正值表示误差低于全部合格记录的平均水平。误差线为配对自助法估计的 95% 置信区间。
"""


def build(output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts, intensity = estimates(INPUT / "uncertainty_screening.csv")
    regional, joint = assessment_estimates(INPUT / "regional_assessment.csv")
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(8.5, 9))
        case_images(fig, INPUT)
        assess_uncertainty(fig, regional, joint)
        signal_key(fig, 296, 421)
        count_axis = counting(fig, counts)
        intensity_axis = local_intensity(fig, intensity)
        for ax in (count_axis, intensity_axis):
            bounds = ax.get_position()
            ax.xaxis.set_label_coords(bounds.x0 + bounds.width / 2, 1 - 616 / HEIGHT,
                                      transform=fig.transFigure)
        fig.savefig(out / "Figure4.pdf", dpi=350,
                    metadata={"Title": "The benefit of uncertainty screening varies by UV signal and measurement task"})
        fig.savefig(out / "Figure4.svg", dpi=350)
        fig.savefig(out / "Figure4.png", dpi=350)
        plt.close(fig)
    with Image.open(out / "Figure4.png") as preview:
        preview.thumbnail((1190, 1260), Image.Resampling.LANCZOS)
        preview.save(out / "Figure4_preview.png")
    (out / "Figure4_caption_EN.txt").write_text(CAPTION_EN, encoding="utf8")
    (out / "Figure4_caption_CN.txt").write_text(CAPTION_CN, encoding="utf8")
    return out / "Figure4.pdf"
