import itertools
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from matplotlib.markers import MarkerStyle

MODELS = ('Single-target U-Net','Multi-target U-Net','U-Net++','Swin','LDM')
MARKERS = ('o','s','^','D','v')


@lru_cache(None)
def shape(model, size):
    marker = MarkerStyle(MARKERS[model])
    points = marker.get_path().transformed(marker.get_transform()).to_polygons(closed_only=True)[0][:-1]
    if model == 0:
        angles = np.linspace(0, 2*np.pi, 48, endpoint=False)
        points = np.c_[np.cos(angles), np.sin(angles)] * .5
    return points * size


@lru_cache(None)
def forbidden_boundary(i, j, size, clearance):
    # Minkowski difference predicts whether two marker silhouettes at fixed ICC overlap.
    a, b = shape(i, size), shape(j, size)
    cloud = (a[:, None, :] - b[None, :, :]).reshape(-1, 2)
    angles = np.linspace(0, 2*np.pi, 40, endpoint=False)
    pad = 1.004 * clearance * np.c_[np.cos(angles), np.sin(angles)]
    points = (cloud[:, None] + pad[None]).reshape(-1, 2)
    vertices = points[ConvexHull(points).vertices]
    return vertices, vertices[:,0].min(), vertices[:,0].max()


def required_gap(i, j, dx, size, clearance):
    hull, xmin, xmax = forbidden_boundary(i, j, size, clearance)
    if not xmin < dx < xmax:
        return None
    heights = []
    for a,b in zip(hull, np.roll(hull,-1,axis=0)):
        if min(a[0],b[0])-1e-10 <= dx <= max(a[0],b[0])+1e-10 and abs(b[0]-a[0])>1e-10:
            heights.append(a[1] + (b[1]-a[1]) * ((dx-a[0])/(b[0]-a[0])))
    return max(heights) if heights else None


def place_markers(x_positions, size, clearance=1.05):
    gaps = {}
    groups = [{i} for i in range(5)]
    for i,j in itertools.permutations(range(5),2):
        y = required_gap(i,j,x_positions[j]-x_positions[i],size,clearance)
        if y is not None:
            gaps[i,j]=y
            gi = next(group for group in groups if i in group)
            gj = next(group for group in groups if j in group)
            if gi is not gj:
                gi.update(gj)
                groups.remove(gj)
    center = np.zeros(5)
    for group in groups:
        if len(group)==1:
            continue
        best = None
        for order in itertools.permutations(sorted(group)):
            yy = {}
            for pos,k in enumerate(order):
                yy[k] = max([0.0] + [yy[h] + gaps[h,k] for h in order[:pos] if (h,k) in gaps])
            low = min(yy[k]+shape(k,size)[:,1].min() for k in order)
            high = max(yy[k]+shape(k,size)[:,1].max() for k in order)
            shift=.5*(high+low)
            # Only near-coincident symbols require an additional lane.
            cost=(round(high-low,6), round(sum((v-shift)**2 for v in yy.values()),5), order)
            if best is None or cost<best[0]:
                best=cost,{k:v-shift for k,v in yy.items()}
        for k,v in best[1].items(): center[k]=v
    low=min(center[i]+shape(i,size)[:,1].min() for i in range(5))
    high=max(center[i]+shape(i,size)[:,1].max() for i in range(5))
    return center, max(-low,high)*2, len(gaps)//2



def pack_rows(columns, size, outline, clearance, height_budget=None):
    """Solve six shared row heights and individual up/down shifts for three target axes."""
    count = 3 * 6 * 5
    h0 = count
    abs0 = h0 + 6
    nvar = abs0 + count
    cons, upper = [], []
    def index(t, r, m):
        return 30*t + 5*r + m
    def constrain(items, maximum):
        a = np.zeros(nvar)
        for idx, value in items:
            a[idx] += value
        cons.append(a)
        upper.append(maximum)

    for t, rows in enumerate(columns):
        for r, xs in enumerate(rows):
            trial, _, _ = place_markers(xs, size, clearance)
            for i in range(5):
                ii = index(t, r, i)
                constrain([(ii, 1), (abs0 + ii, -1)], 0)
                constrain([(ii, -1), (abs0 + ii, -1)], 0)
                # Keep marker centres in their region, permitting less than 1.8 pt
                # of a symbol into the neighbouring background band where it is clear.
                extent = shape(i, size)[:, 1]
                high = extent.max() + outline/2
                low = -extent.min() + outline/2
                constrain([(ii, 1), (h0+r, -.5)], -high+(1.8 if r else 0))
                constrain([(ii,-1), (h0+r, -.5)], -low+(1.8 if r < 5 else 0))
            for i in range(5):
                for j in range(i):
                    a,b = (j,i) if trial[j] <= trial[i] else (i,j)
                    sep = required_gap(a,b,xs[b]-xs[a],size,clearance)
                    if sep is not None:
                        constrain([(index(t,r,a),1),(index(t,r,b),-1)], -sep)
            if r:
                old = rows[r-1]
                for i in range(5):
                    for j in range(5):
                        sep = required_gap(j,i,old[i]-xs[j],size,clearance)
                        if sep is not None:
                            constrain([(index(t,r-1,i),-1),(index(t,r,j),1),
                                       (h0+r-1,-.5),(h0+r,-.5)], -sep)
    bounds = [(None,None)]*count + [(11.75,None)]*6 + [(0,None)]*count
    obj = np.zeros(nvar)
    obj[h0:abs0] = 1
    obj[abs0:] = .0001
    if height_budget is not None:
        constrain([(h0+i, 1) for i in range(6)], height_budget)
        obj[h0:abs0] = .00001
        obj[abs0:] = 1
    p=linprog(obj, A_ub=cons, b_ub=upper, bounds=bounds)
    if not p.success:
        raise ValueError(p.message)
    return p.x[h0:abs0], p.x[:count].reshape(3,6,5)
