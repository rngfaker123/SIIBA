"""Render Figure 3 from accepted tables and matched UV, PLH and PLV crops."""
from pathlib import Path
from .input_paths import INPUT_ROOT
import hashlib
import json
from shutil import copyfile
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image
from . import style, icc_panel
from .reconstruction_axes import regional_errors, spatial_matching

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT = INPUT_ROOT / 'figure3'
PAIR_TABLE_MODELS = list(style.MODEL_ORDER)
MODEL_NAMES = ('Single-target U-Net', 'Multi-target U-Net', 'U-Net++',
               'Swin Transformer', 'Latent diffusion model')
KEYS = ['unet_single', 'unet_multi', 'unetplusplus', 'swin', 'ldm']
CN = ['单目标 U-Net', '多目标 U-Net', 'U-Net++', 'Swin', 'LDM']
# Wrap at word boundaries while keeping the spelling used in panel a.
WRAPPED_NAMES = [name.replace('target U-Net', 'target\nU-Net')
                 .replace('Swin Transformer', 'Swin\nTransformer')
                 .replace('Latent diffusion model', 'Latent\ndiffusion model')
                 for name in MODEL_NAMES]
MODEL_TICK_LABELS = ('Single-\ntarget\nU-Net', 'Multi-\ntarget\nU-Net', 'U-Net++',
                     'Swin\nTransformer', 'Latent\ndiffusion\nmodel')
REGIONS = list(style.REGION_ORDER)
COLORS = [style.REGION_COLORS[r] for r in REGIONS]
TARGETS = list(style.TARGET_ORDER)
TARGET_COLORS = ['#414953', '#B77B64', '#79668F']
INK, GRID = '#20252A', '#E4E7E9'

class Panel:
    """Position an independently sized panel on the two-page figure canvas."""
    def __init__(self, figure, top, height, total):
        self.figure = figure
        self.top = top
        self.height = height
        self.total = total

    def xy(self, x, y):
        return (x, 1 - (self.top + (1 - y) * self.height) / self.total)

    def add_axes(self, box):
        x, y, width, height = box
        return self.figure.add_axes((*self.xy(x, y), width, height * self.height / self.total))

    def text(self, x, y, *args, **kwargs):
        return self.figure.text(*self.xy(x, y), *args, **kwargs)

    def legend(self, **kwargs):
        x, y, w, h = kwargs.pop("bbox_to_anchor")
        return self.figure.legend(bbox_to_anchor=(*self.xy(x, y), w, h * self.height / self.total), **kwargs)


def _build(output_dir):
    OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((INPUT/'source_manifest.json').read_text(encoding='utf8'))
    for name, entry in manifest['packaged_files'].items():
        assert hashlib.sha256((INPUT/name).read_bytes()).hexdigest() == entry['sha256'], name
    a = pd.read_csv(INPUT/'reconstruction.csv',float_precision='round_trip')
    assert a.status.eq('accepted').all()
    a = a.set_index(['model','target','region']).sort_index()
    reference = pd.read_csv(INPUT/'Table3A_L1_reference.csv').set_index(['model','target','region'])
    assert reference.index.is_unique and a.index.is_unique
    assert set(reference.index) == set(a.index)
    for index, row in a.iterrows():
        assert f"{row['mean']:.3f} ± {row['sd']:.3f}" == reference.at[index,'L1_mean_SD']
    pairs = pd.read_csv(INPUT/'paired_full_face.csv',float_precision='round_trip').set_index(['model','PL_target'])
    shift = pd.read_csv(INPUT/'spatial_shift.csv',float_precision='round_trip')
    assert set(a.index) == {(model,target,region) for model in KEYS for target in TARGETS for region in REGIONS}
    assert pairs.index.is_unique and set(pairs.index) == {(model,target) for model in PAIR_TABLE_MODELS for target in TARGETS[1:]}
    assert len(shift) == 75
    C = pd.read_csv(INPUT/'Table3C.csv')
    D = pd.read_csv(INPUT/'Table3D.csv')
    B = pd.read_csv(INPUT/'Table3B.csv',na_values=['TBD']).set_index(['Model','Anatomical region'])
    assert B.shape == (30, 9) and B.index.is_unique and B.notna().all().all()

    plt.rcParams.update({'font.family':style.FONT,'font.size':10,'text.color':INK,
        'axes.labelcolor':INK,'axes.edgecolor':'#737A80','xtick.color':INK,'ytick.color':INK,
        'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white'})
    row_step = .85
    crop_header_space = .19
    W, page_height = 8.5, 9.0
    second_height = 674 / 72
    H = page_height + second_height
    fig = plt.figure(figsize=(W,H),facecolor='white')
    section_offset = 0.

    def text(x,y,s,**kw):
        return fig.text(x/W,1-(section_offset+y)/H,s,va='center',**kw)

    def heading(y,letter,s):
        text(.10,y,letter,fontsize=14,weight='bold')
        text(.41,y,s,fontsize=11,weight='bold')

    def axis(x,top,w,h,grid='y'):
        ax = fig.add_axes([x/W,1-(section_offset+top+h)/H,w/W,h/H])
        ax.tick_params(pad=2,labelsize=9.5)
        ax.set_axisbelow(True)
        if grid:
            ax.grid(axis=grid,color=GRID,lw=.55)
        return ax

    def title(ax,s):
        ax.set_title(s,loc='left',fontsize=10.5,weight='bold',pad=4)

    def region_legend(y, regions, x):
        style.add_region_legend(fig, regions, (x/W, 1-(section_offset+y)/H),
                                fontsize=10, loc='center left', borderaxespad=0)

    def legend(y,labels,colors,markers,x=.45,size=10,ncol=None,marker_size=5.6):
        handles = [Line2D([], [], ls='none', marker=marker, ms=marker_size, color=color,
                          markeredgewidth=.9, label=label)
                   for label, color, marker in zip(labels, colors, markers)]
        fig.legend(handles=handles,loc='center left',bbox_to_anchor=(x/W,1-(section_offset+y)/H),
            ncol=ncol or len(labels),frameon=False,fontsize=size,handletextpad=.4,
            columnspacing=.95,handlelength=1.05,borderaxespad=0)

    def horizontal_model_names(ax, centres):
        ax.set_xticks(centres, MODEL_TICK_LABELS, ha='center', va='top',
                      multialignment='center', rotation=0, linespacing=1.22)
        ax.tick_params(axis='x', labelsize=9.5, pad=3, length=2.4)

    def panel(top, height):
        return Panel(fig, section_offset * 72 + top, height, H * 72)

    # Fixed, audited ROI.
    heading(.16,'a','Reconstruction of UV, PLH and PLV in the same nasal region')
    provenance = json.loads((INPUT/'ROI_provenance.json').read_text(encoding='utf8'))
    assert provenance['independent_audit']['status']=='passed'
    with np.load(INPUT/provenance['roi_file'],allow_pickle=False) as bundle:
        roi = {name:bundle[name].copy() for name in bundle.files}
    for name,arr in roi.items():
        assert arr.shape == tuple(provenance['crop_shape'])
        assert str(arr.dtype) == provenance['dtype']
        assert hashlib.sha256(arr.tobytes(order='C')).hexdigest() == provenance['array_sha256'][name]
    columns = ['truth', *['prediction_' + key for key in KEYS]]
    images = {('UV', name): arr for name, arr in roi.items()}
    pl_info = json.loads((INPUT/'polarized_roi_provenance.json').read_text(encoding='utf8'))
    assert pl_info['case_index'] == provenance['case_index'] and pl_info['crop_xyxy'] == provenance['crop_xyxy']
    with np.load(INPUT/'polarized_roi.npz', allow_pickle=False) as bundle:
        assert set(bundle.files) == {target + '_' + name for target in ('plh','plv') for name in columns}
        for key in bundle.files:
            modality, name = key.split('_', 1)
            arr = bundle[key]
            assert arr.shape == tuple(provenance['crop_shape']) and arr.dtype == np.float32
            assert np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1
            assert hashlib.sha256(arr.tobytes(order='C')).hexdigest() == pl_info['array_sha256'][key]
            images[modality.upper(), name] = arr
    crop_labels = ['Ground truth', *MODEL_NAMES]
    for j,label in enumerate(crop_labels):
        label = label.replace('target U-Net','target\nU-Net').replace('diffusion model','diffusion\nmodel')
        text(1.19+j*1.31,.55,label,ha='center',fontsize=10.5,weight='bold' if j==0 else 'normal')
    for i,target in enumerate(TARGETS):
        top = .58 + crop_header_space + i * row_step
        text(.30,top+.395,target,ha='center',fontsize=11,weight='bold')
        for j,name in enumerate(columns):
            ax = axis(.64+j*1.31,top,1.10,.79,grid=None)
            ax.imshow(images[target, name].transpose(1,2,0),
                      interpolation='none', resample=False)
            ax.set_axis_off()

    heading(3.56,'b','Regional reconstruction error')
    region_legend(3.56,REGIONS,x=3.91)
    regional_errors(panel(268, 166), a)

    heading(6.28,'c','Paired full-face reconstruction error')
    legend(6.28,['UV','UV − PL','PLH','PLV'],[TARGET_COLORS[0],'#CED4D8',*TARGET_COLORS[1:]],['s']*4,x=5.02)
    for ti,target in enumerate(TARGETS[1:]):
        ax=axis(.60+ti*4.02,6.74,3.63,1.52)
        title(ax,'RGB → '+target+' vs RGB → UV')
        for j,model in enumerate(PAIR_TABLE_MODELS):
            q=pairs.loc[(model,target)]
            uv,delta=q.UV_reference_mean,q.mean_UV_minus_PL
            pl=a.loc[(KEYS[j],target,'F'),'mean']
            assert q.n_paired==21422 and abs(uv-pl-delta)<1e-8
            assert max(uv,pl) < .07
            ax.bar(j-.25,uv,width=.18,color=TARGET_COLORS[0],zorder=3)
            ax.bar(j,delta,bottom=pl,width=.18,color='#CED4D8',edgecolor='#8A949B',lw=.55,zorder=3)
            ax.bar(j+.25,pl,width=.18,color=TARGET_COLORS[ti+1],zorder=3)
            ax.plot([j-.16,j-.09],[uv,uv],color='#7C858B',lw=.6)
            ax.plot([j+.09,j+.16],[pl,pl],color='#7C858B',lw=.6)
        ax.set(xlim=(-.5,4.5),ylim=(0,.07),yticks=[0,.02,.04,.06])
        horizontal_model_names(ax, range(5))
        if ti==0:
            ax.set_ylabel('L1 error',labelpad=3)

    # Page 2 uses its own top-origin coordinates, with room below for the paper caption.
    page_one = [artist for artist in fig.get_children() if artist is not fig.patch]
    section_offset = page_height
    icc_panel.draw(panel(0, icc_panel.HEIGHT), INPUT / "Table3B.csv")

    heading(358.36/72,'e','UV counts, area and local detection')
    region_legend(358.36/72,REGIONS[:2],x=5.62)
    ctitles=['Count MAE','Count ICC','Area MAE\n(pp)','Area ICC','Local\nAUROC','Local\nPR-AUC']
    limits=[(-20,630),(-.03,1.),(-.08,2.55),(-.03,1.),(.49,.82),(.48,.92)]
    ticks=[[0,300,600],[0,.5,1],[0,1,2],[0,.5,1],[.5,.65,.8],[.5,.7,.9]]
    plotted=0
    for i,(name,lim,xt) in enumerate(zip(ctitles,limits,ticks)):
        ax=axis(1.58+i*1.14,387.74/72,.90,.73,grid='x')
        ax.set_title(name,fontsize=10,weight='bold',pad=5)
        for si,signal in enumerate('PD'):
            row=C.loc[C.iloc[:,0]==signal].iloc[i]
            for j,model in enumerate(CN):
                cell=str(row[model])
                value=float(cell.split()[0]);y=4-j+(.14 if si==0 else -.14)
                if '[' in cell:
                    lo,hi=map(float,re.search(r'\[([^\]]+)\]',cell).group(1).split(','))
                    ax.plot([lo,hi],[y,y],lw=.85,color=COLORS[si])
                ax.plot([value],[y],**style.region_line_style(signal, scale=1.25))
                plotted+=1
        ax.set(ylim=(-.55,4.55),yticks=range(5),yticklabels=MODEL_NAMES[::-1] if i==0 else [],xlim=lim,xticks=xt)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
    assert plotted==60

    heading(462.74/72,'f','Spatial matching of UV objects')
    region_legend(462.74/72,REGIONS[:2],x=5.62)
    spatial_matching(panel(469, 127), D)

    heading(594.8/72,'g','Sensitivity to spatial shifts')
    region_legend(594.8/72,REGIONS[:3],x=4.15)
    for j,key in enumerate(KEYS):
        ax=axis(.60+j*1.59,625.76/72,1.35,.31)
        title(ax,WRAPPED_NAMES[j])
        for ri,region in enumerate(REGIONS[:3]):
            q=shift[(shift.model==key)&(shift.region==region)].sort_values('shift_px')
            assert list(q.shift_px)==[0,1,2,3,5]
            ax.plot(q.shift_px,q.relative_mean_change_percent,
                    **style.region_line_style(region, scale=1.25))
        ax.set(xlim=(-.18,5.18),ylim=(-.5,10.5),yticks=[0,5,10],xticks=[0,1,2,3,5])
        if j==0:
            ax.set_ylabel('ΔL1 (%)',labelpad=3)
        else:
            ax.tick_params(labelleft=False)
    text(4.48,666.67/72,'Predicted UV displacement (px)',ha='center',fontsize=10.5)

    for suffix in ['pdf','svg','png']:
        fig.savefig(OUT/('Figure3.'+suffix), dpi=350, pad_inches=0)
    page_two = [artist for artist in fig.get_children()
                if artist is not fig.patch and artist not in page_one]
    with PdfPages(OUT/'Figure3_two_pages.pdf') as pages:
        for hidden, bottom, top in [(page_two, second_height, H), (page_one, 0, second_height)]:
            for artist in hidden:
                artist.set_visible(False)
            pages.savefig(fig, bbox_inches=Bbox.from_extents(0, bottom, W, top),
                          dpi=350, pad_inches=0)
            for artist in hidden:
                artist.set_visible(True)
    plt.close(fig)
    with Image.open(OUT/'Figure3.png') as im:
        im.thumbnail((1800,2668),Image.Resampling.LANCZOS)
        im.save(OUT/'Figure3_preview.png')
    provenance['numeric_counts']={'3A_L1':len(a),'full_face_paired_differences':len(pairs),'3B_ICC':int(B.size),'3C':60,'3D':60,'spatial_shift':len(shift)}
    assert provenance['numeric_counts'] == manifest['numeric_counts']
    provenance['polarized_crops'] = pl_info
    (OUT/'Figure3_ROI_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf8')

    caption_en='''Figure 3. Reconstruction of UV and polarized images from RGB across measurement scales.
(a) Measured and reconstructed images of the same nasal region in one individual from the held-out test set. From top to bottom, the rows show UV-excited fluorescence (UV), parallel-polarized light (PLH), and cross-polarized light (PLV). From left to right, the columns show the measured image (Ground truth) followed by reconstructions from the same RGB input by Single-target U-Net, Multi-target U-Net, U-Net++, Swin Transformer, and the latent diffusion model (LDM).
(b) Points show the mean absolute error (L1) between reconstructed and measured images in the porphyrin-signal region (P), UV-spot region (D), other valid skin (O), and full valid face (F). Error bars show one standard deviation across captures.
(c) Full-face L1 for UV is compared with PLH (left) and PLV (right) for each model. Grey segments show the mean paired difference, calculated by subtracting the polarized-target L1 from the UV L1 within each capture.
(d) For UV and each polarized target, the absolute-agreement intraclass correlation coefficient, ICC(A,1), measures agreement between reconstructed and measured regional mean intensities in the red, green and blue channels (Supplementary Table S66). Values closer to 1 indicate stronger agreement. Symbols identify models. Each horizontal line connects the lowest and highest model estimates for a given region and channel.
(e) Count mean absolute error (MAE) is the absolute difference between predicted and measured object counts per capture, averaged across captures. Area MAE is the mean absolute difference between predicted and measured signal area fractions, expressed in percentage points of valid facial area. Count ICC and area ICC measure absolute agreement in counts and area fractions across captures. Local AUROC and PR-AUC assess detection of measured signals in 64 × 64-pixel windows using the predicted area fraction as the score.
(f) Mask Dice measures overlap between predicted and measured signal masks. Precision, recall and F1 summarize object matching at a 5-pixel centroid-distance tolerance. Centre error is the distance between matched centroids. Matched captures are those with at least one matched object, reported in thousands.
(g) Curves show the percentage change in L1 error relative to zero shift when the predicted UV image is shifted without additional blurring.'''
    caption_cn='''图 3　从 RGB 重建 UV 和偏振图像在不同测量尺度上的表现。
（a）比较独立测试集中同一名受试者鼻部同一位置的实测图像与重建图像。三行依次为紫外激发荧光（UV）、平行偏振光（PLH）和交叉偏振光（PLV）。第一列为实测图像（Ground truth），右侧五列依次为 Single-target U-Net、Multi-target U-Net、U-Net++、Swin Transformer 和 Latent diffusion model 从同一张 RGB 图像得到的重建结果。
（b）各模型在三种目标模态上的区域重建误差。点表示重建与实测图像之间的平均绝对误差（L1），误差线表示采集记录间的一个标准差。P 为卟啉信号区，D 为 UV 斑区，O 为其余有效皮肤，F 为全脸有效区域。
（c）比较同一模型重建 UV 和偏振图像时的全脸 L1 误差。左图比较 UV 与 PLH，右图比较 UV 与 PLV。对每次采集，用 UV 误差减去相应的偏振图像误差。灰色区段表示该差值的平均值。
（d）比较重建图像与实测图像在各面部区域及全脸的平均红、绿、蓝通道强度。横轴为绝对一致性组内相关系数 ICC(A,1)（补充表 S66），越接近 1 表示一致性越高。符号代表模型，水平线连接同一区域内各模型的最低值和最高值。
（e）比较卟啉信号和 UV 斑的数量、面积占比及局部检出表现。数量和面积占比均用平均绝对误差（MAE）及 ICC 评价，面积占比误差以百分点计。AUROC 和 PR-AUC 衡量模型辨别 64 × 64 像素局部区域内有无相应信号的能力。
（f）比较重建与实测 UV 图像中信号的位置。Dice 衡量信号掩膜的重叠程度。以 5 像素为质心距离容限匹配单个信号，报告精确率、召回率、F1、匹配后的质心距离，以及至少有一个匹配信号的采集记录数（单位为千）。
（g）固定实测 UV 图像和区域掩膜，在不额外施加模糊的条件下将重建 UV 图像平移 0、1、2、3 或 5 像素。曲线表示 P、D、O 三区的平均 L1 误差相对于未平移时的变化百分比。'''
    (OUT/'Figure3_caption_EN.txt').write_text(caption_en,encoding='utf8')
    (OUT/'Figure3_caption_CN.txt').write_text(caption_cn,encoding='utf8')
    # Export the caption source alongside the manuscript artwork.
    copyfile(PROJECT_ROOT / "fig3.tex", OUT / "fig3.tex")
    return {name: OUT/name for name in ['Figure3.pdf','Figure3_two_pages.pdf','Figure3.svg','Figure3.png','Figure3_preview.png']}


def build(output_dir):
    """Render the accepted Figure 3 from the bundled inputs."""
    with plt.rc_context():
        return _build(output_dir)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=PROJECT_ROOT/'outputs'/'figure3')
    args = parser.parse_args()
    build(args.output_dir)
