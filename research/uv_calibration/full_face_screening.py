"""Compare six UV endpoints after one full-face uncertainty ranking per model."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


TASKS = [(signal, task) for signal in ("P", "D") for task in ("count", "area", "pixel")]
FRACTIONS = (.5, .8, .9, 1.)
GAUSSIAN = 1.959963984540054


def data_label(model, name, fraction="1.0"):
    return "|".join((model, "selective_risk_fixed_EVAL_order", name,
                     "mean_sigma_keep_" + fraction, "mean_absolute_error"))


def raw_record(folder, model, index):
    with gzip.open(folder / "eval" / "records" / model / ("%06d.json.gz" % index), "rt") as f:
        return json.load(f)


def load_paired(folder):
    all_ids, groups, values = [], [], []
    with (folder / "paired_values.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        models = list(dict.fromkeys(h.split("|")[0] for h in header[2:]))
        names = [s if t == "pixel" else s + "_" + ("area_fraction" if t == "area" else t)
                 for s, t in TASKS]
        cols = [header.index(col) for m in models for col in
                ([m+"|pixel_region|F|Gaussian_1.96_sigma|width"] +
                 [data_label(m, name) for name in names] + [data_label(m, "P_count", "0.8")])]
        for row in reader:
            all_ids.append(int(row[0]))
            groups.append(row[1])
            values.append([float(row[j]) if row[j] else np.nan for j in cols])
    ids = np.asarray(all_ids)
    assert (np.diff(ids) > 0).all() and len(set(groups)) == len(ids) and len(models) == 5
    values = np.array(values).reshape(len(ids), len(models), 8)
    values[:, :, 0] /= 2 * GAUSSIAN
    finite = np.isfinite(values[:, :, :7]).all(axis=(1, 2))
    # Validate that the score reconstructed from unclipped Gaussian width recovers
    # the published full-cohort count selection, before restricting eligibility.
    for m in range(len(models)):
        order = np.lexsort((ids, values[:, m, 0]))
        expected = np.zeros(len(ids), dtype=bool)
        expected[order[:math.ceil(.8 * len(ids))]] = True
        assert np.array_equal(expected, np.isfinite(values[:, m, 7])), models[m]
    anchors = []
    for i in np.flatnonzero(finite)[::500]:
        for m, model in enumerate(models):
            rec = raw_record(folder, model, ids[i])
            assert rec["index"] == ids[i] and rec["group_id"] == groups[i] and rec["status"] == "ok"
            r = rec["scores"]["regions"]
            actual = [r["F"]["mean_sigma"]]
            actual += [r[s]["mean_absolute_error"] if t == "pixel" else
                       rec["tasks"][s + ("_count" if t == "count" else "_area_fraction")]["error"]
                       for s,t in TASKS]
            diffs = np.abs(np.array(actual) - values[i, m, :7])
            assert max(diffs) < 1e-12
            anchors.append(diffs.tolist())
    assert np.all(values[finite,:,:7] >= 0)
    missing = ~np.isfinite(values[:, :, :7])
    missing = {s + "_" + t: int(missing[:, :, 1+j].any(axis=1).sum())
               for j, (s,t) in enumerate(TASKS)}
    metadata = dict(n_eval=len(ids), n_common=int(finite.sum()), missing_by_endpoint=missing,
                    common_ids_sha256=hashlib.sha256(ids[finite].astype("<i8").tobytes()).hexdigest(),
                    raw_records_checked=len(anchors), max_raw_score_difference=float(np.max(anchors, axis=0)[0]),
                    max_raw_outcome_difference=float(np.max(np.array(anchors)[:,1:])))
    return models, ids[finite], np.array(groups)[finite], values[finite,:,:7], metadata


def read_burden_counts(path, groups, model):
    wanted = set(groups)
    truth = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row["model"] == model and row["roi"] == "F" and row["metric"] == "count"
                    and row["signal"] in ("P","D") and row["group_id"] in wanted):
                key = (row["group_id"], row["signal"])
                assert key not in truth
                truth[key] = float(row["truth"])
    return {s:np.array([truth[g,s] for g in groups]) for s in ("P","D")}


def write_csv(out, name, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gpu_intervals(y, strata, n_draws, seed):
    # y is in ascending score order. Resample captures with replacement, then
    # re-rank each bootstrap draw. Both means use exactly the same draw.
    n = len(y)
    yy = torch.as_tensor(y, device="cuda", dtype=torch.float64)
    strata_gpu = torch.as_tensor(strata, device="cuda")
    rng = torch.Generator(device="cuda")
    rng.manual_seed(seed)
    results = {r:[] for r in FRACTIONS[:-1]}
    null = {r:[] for r in FRACTIONS[:-1]}
    adjusted = []
    for start in range(0, n_draws, 48):
        b = min(48, n_draws-start)
        bootstrap_idx = torch.randint(n,(b,n),generator=rng,device="cuda").sort(dim=1)[0]
        boot_values = yy[bootstrap_idx]
        boot_sum = boot_values.cumsum(1)
        boot_full = boot_sum[:,-1,:]/n
        random_idx = torch.rand((b,n),generator=rng,device="cuda",dtype=torch.float64).argsort(dim=1)
        random_sum = yy[random_idx].cumsum(1)
        # Keep measured-count boundaries fixed. Reweight the selected means to
        # the stratum proportions of the complete cohort in each bootstrap draw.
        k80 = math.ceil(.8*n)
        bs = strata_gpu[bootstrap_idx]
        standard = torch.zeros_like(boot_full)
        for signal in range(2):
            section = slice(3*signal,3*signal+3)
            for h in range(4):
                mask = bs[:,:,signal] == h
                kept = mask[:,:k80]
                count = kept.sum(1)
                weighted = (kept[:,:,None]*boot_values[:,:k80,section]).sum(1)
                standard[:,section] += weighted/count[:,None] * (mask.sum(1).double()/n)[:,None]
        adjusted.append((100*(1-standard/boot_full)).cpu().numpy())
        for r in results:
            k = math.ceil(r*n)
            results[r].append((100*(1-boot_sum[:,k-1,:]/k/boot_full)).cpu().numpy())
            null[r].append((100*(1-random_sum[:,k-1,:]/k/yy.mean(0))).cpu().numpy())
    return ({r:np.quantile(np.concatenate(a),[.025,.975],axis=0) for r,a in results.items()},
            {r:np.quantile(np.concatenate(a),[.025,.975],axis=0) for r,a in null.items()},
            np.quantile(np.concatenate(adjusted),[.025,.975],axis=0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conformal",type=Path,required=True)
    p.add_argument("--count-truth",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--draws",type=int,default=4000)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    models, ids, groups, raw, audit = load_paired(a.conformal)
    print("Complete cases",len(ids), "models", models, flush=True)
    ref = "unet_single"
    truth = read_burden_counts(a.count_truth,groups,ref)
    # Check the second table's measured counts against the frozen uncertainty records.
    for i in range(0,len(ids),500):
        record=raw_record(a.conformal,ref,ids[i])
        for s in ("P","D"):
            assert truth[s][i] == record["tasks"][s+"_count"]["truth"]
    rows, strata_rows, select = [],[],[]
    for m, model in enumerate(models):
        order=np.lexsort((ids,raw[:,m,0]))
        y=raw[order,m,1:]
        full=y.mean(0)
        n=len(y)
        strata=np.column_stack([np.searchsorted(np.quantile(truth[s],[.25,.5,.75]),truth[s][order],side="left") for s in ("P","D")])
        assert all(len(np.unique(strata[:,j])) == 4 for j in range(2))
        ci, null, adjusted_ci=gpu_intervals(y,strata,a.draws,20261122)
        assert np.isfinite(adjusted_ci).all()
        for r in FRACTIONS:
            k=math.ceil(n*r)
            mu=y[:k].mean(0)
            gain=100*(1-mu/full)
            fingerprint=hashlib.sha256(np.sort(ids[order[:k]]).astype("<i8").tobytes()).hexdigest()
            select.append(dict(model=model,retention=r,n_kept=k,subset_sha256=fingerprint,
                               tied_scores=int(n-len(np.unique(raw[:,m,0])))))
            for j,(s,t) in enumerate(TASKS):
                lower,upper=(0.,0.) if r==1 else ci[r][:,j]
                nl,nh=(0.,0.) if r==1 else null[r][:,j]
                rows.append(dict(model=model,signal=s,task=t,retention=r,n_total=n,n_kept=k,
                                 mean_all=full[j],mean_kept=mu[j],reduction_pct=gain[j],
                                 ci_low=lower,ci_high=upper,random_low=nl,random_high=nh,
                                 error_unit={"count":"spots/capture","area":"fraction of valid face",
                                             "pixel":"encoded intensity"}[t]))
                if r != .8: continue
                tr=truth[s][order]
                edges=np.unique(np.quantile(tr,[.25,.5,.75]))
                bins=np.searchsorted(edges,tr,side="left")
                standard=0.
                for b in np.unique(bins):
                    ix=(bins==b)
                    kept=ix & (np.arange(n)<k)
                    assert kept.sum()>0
                    mean_within=y[kept,j].mean()
                    standard+=ix.mean()*mean_within
                    strata_rows.append(dict(model=model,signal=s,task=t,stratum=int(b+1),
                        true_count_min=int(tr[ix].min()),true_count_max=int(tr[ix].max()),
                        n_total=int(ix.sum()),n_kept=int(kept.sum()),mean_all=y[ix,j].mean(),
                        mean_kept=mean_within,reduction_pct=100*(1-mean_within/y[ix,j].mean())))
                rows[-1]["burden_standardized_reduction_80"]=100*(1-standard/full[j])
                rows[-1]["standardized_ci_low_80"],rows[-1]["standardized_ci_high_80"]=adjusted_ci[:,j]
        print("Finished", model, torch.cuda.get_device_name(0),flush=True)
    for row in rows:
        for key in ("burden_standardized_reduction_80","standardized_ci_low_80","standardized_ci_high_80"):
            row.setdefault(key,"")
    write_csv(a.out,"common_face_results.csv",rows)
    write_csv(a.out,"count_strata_sensitivity.csv",strata_rows)
    write_csv(a.out,"selection_audit.csv",select)
    audit.update(device=torch.cuda.get_device_name(0),torch=torch.__version__,draws=a.draws,seed=20261122,
                 models=models,task_order=TASKS,input=str(a.conformal),ranking="ascending mean sigma over study F within model; original evaluation index breaks ties",
                 intervals="capture bootstrap; re-rank within each draw; paired selected versus full; percentile 95%",
                 random="uniform subsets without replacement with the same n_kept; 95% random-selection reference range",
                 case_mix="80% subset means standardized to full distribution of quartiles of measured P or D count separately; bootstrap with fixed original quartile cutpoints; same re-ranked draws")
    (a.out/"run_audit.json").write_text(json.dumps(audit,indent=2))
    print("Done",flush=True)


if __name__ == "__main__":
    main()
