"""Build the manuscript cohort and experimental-design figure from its editable SVG."""

import base64
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from .input_paths import INPUT_ROOT
from .svg_export import export_svg


CAPTION_EN = """Figure 1. Study cohort and experimental design.
(a) Four-modality images were acquired from 115,382 individuals. The flowchart shows exclusions, cohort allocation, and eligibility for ITA-stratified analysis. After quality control and removal of one duplicate four-image set, 109,489 individuals remained.
(b) White-light RGB, UV-excited fluorescence, parallel-polarized light (PLH), and cross-polarized light (PLV) images from one capture.
(c) Counts and individual typology angle (ITA) thresholds for six skin-tone strata before filtering by region size.
(d) Measured UV defines the porphyrin-signal region (P), UV-spot region (D), and other valid skin (O) within the full valid facial domain (F), so F = P ∪ D ∪ O. The forehead, image-left cheek, image-right cheek, nose, and chin are projected from canonical facial coordinates (Section 3.3).
(e) Regional mutual information measures how much information RGB shares with each target. Repeating the analysis within ITA strata tests whether the ordering holds across skin tones. Comparing model predictions with measured images tests reconstruction at multiple scales. For UV reconstruction, we tested whether screening by mean full-face predictive uncertainty reduced errors in whole-face spot counts and local signal intensity.
"""

CAPTION_CN = """图 1　研究队列与实验设计。
（a）采集了 115,382 名受试者的四模态面部图像。流程图展示了样本剔除、队列划分和纳入 ITA 分层分析的过程。经质量控制并剔除一套完全重复的四模态图像后，最终纳入 109,489 名受试者。
（b）同一次采集中获得的白光彩色图像（RGB）、紫外激发荧光图像（UV）、平行偏振光图像（PLH）和交叉偏振光图像（PLV）。
（c）按区域大小筛选前，六个肤色层级各自的人数及对应的个体类型角（ITA）阈值。
（d）根据实测 UV 图像，将全脸有效区域（F）划分为卟啉信号区（P）、UV 斑区（D）和其余有效皮肤区（O），即 F = P ∪ D ∪ O。额头、图像左颊、图像右颊、鼻部和下巴五个解剖区域由标准面部坐标投影得到（第 3.3 节）。
（e）区域互信息用于衡量 RGB 与各目标模态共享多少信息。在各 ITA 肤色层内重复分析，检验不同肤色中区域间的互信息排序是否一致。通过比较模型预测与实测图像，评估不同测量尺度上的重建准确性。对于 UV 重建，进一步检验按全脸平均预测不确定性筛选能否降低全脸亮点计数和局部信号强度的误差。
"""


def build(output_dir):
    """Embed the verified component images and export the final figure and captions."""
    source = INPUT_ROOT / "figure1"
    provenance = json.loads((source / "provenance.json").read_text(encoding="utf8"))
    layout = (source / provenance["layout"]).read_bytes()
    if hashlib.sha256(layout).hexdigest() != provenance["layout_sha256"]:
        raise ValueError("The Figure 1 SVG differs from its recorded checksum.")

    for relative in provenance["image_assets"]:
        reference = b'"' + relative.encode("ascii") + b'"'
        if layout.count(reference) != 1:
            raise ValueError(f"Expected one image reference for {relative} in the Figure 1 layout.")
        image = (source / relative).read_bytes()
        layout = layout.replace(reference, b'"data:image/png;base64,' + base64.b64encode(image) + b'"')

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    svg = output / "Figure1.svg"
    svg.write_bytes(layout)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    export_svg(svg)
    (output / "Figure1_caption_EN.txt").write_text(CAPTION_EN, encoding="utf8")
    (output / "Figure1_caption_CN.txt").write_text(CAPTION_CN, encoding="utf8")
    return svg.with_suffix(".pdf")
