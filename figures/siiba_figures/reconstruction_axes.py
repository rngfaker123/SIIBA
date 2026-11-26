"""Model axes for regional error and five-pixel spatial matching."""
import numpy as np
from matplotlib.ticker import FormatStrFormatter
from .style import REGION_COLORS as COL, REGION_MARKERS as MARK

MODELS = ("unet_single", "unet_multi", "unetplusplus", "swin", "ldm")
LABELS = ("Single-\ntarget\nU-Net", "Multi-\ntarget\nU-Net", "U-Net++", "Swin\nTransformer", "Latent\ndiffusion\nmodel")
CENTRES = (9.2, 40.7, 74.2, 113.3, 159.0)
AXIS_W = 167.6

def axes(fig,height,left,top,width,depth):
    ax=fig.add_axes([left/612,1-(top+depth)/height,width/612,depth/height])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E4E7E9",linewidth=.55)
    ax.set_xlim(0,AXIS_W)
    ax.tick_params(axis="y",labelsize=9.5,pad=2,length=2.3)
    ax.tick_params(axis="x",labelsize=8.75,pad=4,length=2.4)
    ax.spines[["right","top"]].set_visible(False)
    ax.set_xticks(CENTRES)
    return ax

def model_labels(ax):
    ax.set_xticks(CENTRES,labels=LABELS,ha="center",va="top",rotation=0,linespacing=1.23)

def regional_errors(fig, a):
    assert len(a)==60 and a.index.is_unique and a.status.eq("accepted").all()
    h=166
    for ci,target in enumerate(["UV","PLH","PLV"]):
        ax=axes(fig,h,36.2+ci*200,18.6,AXIS_W,94.4)
        ax.set_title("RGB → "+target,loc="left",fontsize=10.5,weight="bold",pad=8.5)
        hi=.16 if ci==0 else .032
        ax.set_ylim(0,hi); ax.set_yticks(np.linspace(0,hi,5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f" if ci==0 else "%.3f"))
        if ci==0:
            fig.text(7/612,1-(18.6+47.2)/h,"L1 error",rotation=90,va="center",ha="center",fontsize=10)
        model_labels(ax)
        for j,m in enumerate(MODELS):
            for i,r in enumerate("PDOF"):
                row=a.loc[m,target,r]; color=COL[r]
                ax.errorbar(CENTRES[j]+(i-1.5)*4.3,row["mean"],yerr=row.sd,
                            fmt=MARK[r],ms=6 if r=="F" else 4.25,mew=1 if r=="F" else .5,
                            mfc="white" if r=="F" else color,mec=color,ecolor=color,
                            capsize=1.35,capthick=.6,elinewidth=.72,zorder=3,clip_on=False)

def spatial_matching(fig, d):
    d=d.copy()
    d.columns=["signal","metric","statistic",*MODELS]
    h=127
    defs=[("Mask Dice",(0,.51),[0,.25,.5]),("Precision",(0,.51),[0,.25,.5]),("Recall",(0,.51),[0,.25,.5]),
          ("F1",(0,.51),[0,.25,.5]),("Centre error (px)",(2,3.12),[2,2.5,3]),("Matched captures (k)",(0,23),[0,10,20])]
    for i,(title,yr,yt) in enumerate(defs):
        ax=axes(fig,h,41.9+i%3*197.0,16.4 if i<3 else 61.4,AXIS_W,22.8 if i<3 else 23.3)
        ax.set_title(title,loc="left",fontsize=10.5,weight="bold",pad=6.8)
        ax.set_ylim(*yr);ax.set_yticks(yt)
        if i<4: ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        if i<3: ax.tick_params(labelbottom=False)
        else: model_labels(ax)
        for sig in "PD":
            group=d[d.signal==sig].iloc[:6]
            vec=np.array([float(str(group.iloc[i][m]).split()[0]) for m in MODELS])
            if i==5: vec/=1000
            ax.plot(CENTRES,vec,color=COL[sig],lw=1.05,ms=4.1,marker=MARK[sig],
                    mew=.6,mec=COL[sig],mfc=COL[sig],ls="-" if sig=="P" else "--")
