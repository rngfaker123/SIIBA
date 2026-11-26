"""Re-space Figure 3d, preserving its 3-by-3 facets, glyphs and all five fitted models."""
import csv

from matplotlib.lines import Line2D
import numpy as np

from .icc_marker_spacing import MODELS, MARKERS, pack_rows

WIDTH = 612
HEIGHT = 350
REGIONS = ("Forehead", "Image-left cheek", "Image-right cheek", "Nose", "Chin", "Full valid face (F)")
LABELS = (*REGIONS[:-1], "Full face")
TITLES = ("Single-target U-Net", "Multi-target U-Net", "U-Net++", "Swin Transformer", "Latent diffusion model")
CHANNELS = (("R", "Red", "#A14A59"), ("G", "Green", "#52775F"), ("B", "Blue", "#416FA3"))
AXES = (
    ("UV", (.285, 1.014), (.3, .5, .7, .9, 1.0)),
    ("PLH", (.909, 1.005), (.92, .94, .96, .98, 1.00)),
    ("PLV", (.850, 1.007), (.85, .90, .95, 1.00)),
)
INK = "#20252A"
MARKER_SIZE = 5.51
OUTLINE = .45
CLEARANCE = .82


def draw(fig, source):
    height = HEIGHT
    with source.open(encoding="utf-8-sig", newline="") as f:
        observations = list(csv.DictReader(f))
    values = {(r["Model"], r["Anatomical region"]): r for r in observations}
    if set(values) != {(m, r) for m in MODELS for r in REGIONS} or len(observations) != 30:
        raise ValueError("Expected all five models and six anatomical regions in Table 3B.")
    def text(x, y, value, size, **opts):
        fig.text(x/WIDTH, 1-y/height, value, fontsize=size, va="center", **opts)
    text(7,9.5,"d",14,weight="bold")
    text(29,9.5,"Agreement in regional mean colour intensity",11,weight="bold")
    # The model key uses the same five symbols in the original left-to-right order.
    icons=[Line2D([],[],marker=marker, markersize=8.4,markeredgewidth=0,
                  linestyle="none",color="#4F585F",label=label)
           for marker,label in zip(MARKERS,TITLES)]
    fig.legend(handles=icons,loc="upper left",bbox_to_anchor=(.044,1-19/height, .914, 0.0),
               ncol=5,mode="expand",frameon=False,borderaxespad=0,borderpad=0,
               handlelength=1,handletextpad=.35,columnspacing=1.25,fontsize=10.0)
    left,right,gutter = 100,604,28
    top,bottom,vgap = 43,23.5,3
    axis_width = (right-left-2*gutter)/3
    # Each channel shares region centres across all three targets. Extra height goes
    # to anatomical rows with many near-identical ICCs; labels and symbols scale uniformly.
    prepared = {}
    row_heights = np.empty((3, 6))
    for ci, (c, _, _) in enumerate(CHANNELS):
        for ti, (target, limits, _) in enumerate(AXES):
            for ri, reg in enumerate(REGIONS):
                xs = np.array([float(values[m, reg][target + "_" + c]) for m in MODELS])
                if not np.all((limits[0] <= xs) & (xs <= limits[1])):
                    raise ValueError("An ICC falls outside its displayed axis.")
                prepared[ci, ti, ri] = xs, None
    # Allocate vertical space jointly across adjacent rows and across the three modalities.
    # This keeps the glyphs at the diameter in the supplied figure and preserves every ICC.
    for ci in range(3):
        coordinates = [
            [(prepared[ci,ti,ri][0] - lower) * axis_width/(upper-lower) for ri in range(6)]
            for ti, (_, (lower,upper), _) in enumerate(AXES)
        ]
        row_heights[ci], offsets = pack_rows(coordinates,MARKER_SIZE,OUTLINE,CLEARANCE)
        for ti in range(3):
            for ri in range(6):
                prepared[ci,ti,ri] = prepared[ci,ti,ri][0], offsets[ti,ri]
    height_for_axes=height-top-bottom-2*vgap
    spare=height_for_axes-row_heights.sum()
    if spare<0:
        raise ValueError(f"The marker geometry requires {-spare:.2f} more vertical points.")
    row_heights+=spare/18
    axis_heights=row_heights.sum(axis=1)
    drawn=[]
    for ci,(c,channel,color) in enumerate(CHANNELS):
        ytop=top+axis_heights[:ci].sum()+ci*vgap
        axis_height=axis_heights[ci]
        centers=row_heights[ci].cumsum()-row_heights[ci]/2
        text(9,ytop+axis_height/2,channel,10.5,color=color,rotation=90,ha="center",weight="bold")
        for ti,(target,limits,ticks) in enumerate(AXES):
            xstart=left+ti*(axis_width+gutter)
            ax=fig.add_axes([xstart/WIDTH,1-(ytop+axis_height)/height,axis_width/WIDTH,axis_height/height])
            ax.set_xlim(*limits)
            ax.set_ylim(axis_height,0)
            ax.set_yticks(centers,LABELS if ti==0 else [""]*6)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{v:.1f}" if ti==0 else f"{v:.2f}" for v in ticks])
            for r in [1,3,5]:
                ax.axhspan(centers[r]-row_heights[ci,r]/2,centers[r]+row_heights[ci,r]/2,facecolor="#F5F6F7",edgecolor="none",zorder=0)
            for v in ticks:
                ax.axvline(v,lw=.55,color="#E4E7E9",zorder=1)
            for pos,reg in enumerate(REGIONS):
                xs,dy=prepared[ci,ti,pos]
                ax.hlines(centers[pos], xs.min(), xs.max(), lw=.7,color=color,alpha=.5,zorder=2)
                for mi,marker in enumerate(MARKERS):
                    # Position on the ICC axis is the observed value. Lane shifts use physical points.
                    ax.plot(xs[mi],centers[pos]-dy[mi],ls="none",marker=marker,ms=MARKER_SIZE,
                            color=color,markeredgecolor="white",mew=OUTLINE,zorder=3)
                    drawn.append((target,c,reg,MODELS[mi],xs[mi],float(dy[mi])))
            for k,spine in ax.spines.items():
                spine.set_visible(k=='bottom')
                spine.set_color("#6F777D")
                spine.set_linewidth(.55)
            ax.tick_params(axis="y",length=0,pad=4,labelsize=10.0)
            ax.tick_params(axis="x",length=2.3 if ci==2 else 0,
                           width=.55,color="#6F777D",pad=1.15,labelsize=9.5,labelbottom=ci==2)
            if ci==0:
                text(xstart,top-6,f"RGB → {target}",10.5,weight="bold")
            if ci==2:
                ax.set_xlabel("ICC(A,1)",labelpad=0.95,fontsize=10)
    assert len(drawn)==len(set(r[:4] for r in drawn))==270
