"""Export matched scores. Never choose, change or sort methods by test performance."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from .bootstrap import PROJECT, digest
from .experiment import read


def write(path, rows):
    if not rows:
        return
    with path.open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def references(name):
    with (PROJECT/"references"/name).open() as f:
        return {(r["dataset"],r["setting"],int(r["horizon"])):r for r in csv.DictReader(f)}


def compare(job, method, candidate, control, other, reason):
    row = dict(**job,method=method,control=control,contrast=reason)
    for metric in ("mse","mae"):
        value, base = candidate[metric],other[metric]
        row[metric] = value
        row["control_"+metric] = base
        row["delta_"+metric] = value-base
        row["gain_pct_"+metric] = 100*(base-value)/base if base else None
    return row


def summarize(pairs):
    groups = defaultdict(list)
    fields = ("dataset","horizon","setting","variant","method","control","contrast")
    for row in pairs:
        groups[tuple(row[k] for k in fields)].append(row)
    results = []
    for key,rows in groups.items():
        row = dict(zip(fields,key))
        row["seeds"] = len(rows)
        for metric in ("mse","mae"):
            changes = [r["delta_"+metric] for r in rows]
            row["mean_"+metric] = mean(r[metric] for r in rows)
            row["mean_delta_"+metric] = mean(changes)
            row["sd_delta_"+metric] = stdev(changes) if len(changes)>1 else None
            row["wins_"+metric] = sum(d<0 for d in changes)
        results.append(row)
    return results


def report(project):
    project = Path(project)
    if (project/"lock.json").exists():
        entries = read(project/"lock.json")["entries"]
        paths = [project/e["path"] for e in entries]
        if any(digest(p/"fit.json")!=e["fit_sha"] for p,e in zip(paths,entries)):
            raise ValueError("A frozen fit was modified")
    else:
        paths = sorted(f.parent for f in project.glob("*/*/*/*/*/fit.json"))
    if not paths:
        raise ValueError(f"No completed fits in {project}")
    paper = references("olivia_tslib.csv")
    history = references("etth2_historical.csv")
    validation,results,pairs,diag = [],[],[],[]
    by_path = {}
    for path in paths:
        record = read(path/"fit.json")
        s = record["spec"]
        meta = {k:s[k] for k in ("dataset","horizon","setting","seed","variant","batch")}
        selected = record["selected"]
        for epoch in record["history"]:
            validation.append(dict(**meta,epoch=epoch["epoch"],val_mse=epoch["mse"],
                val_mae=epoch["mae"],val_recon=epoch["recon"],train_seconds=epoch.get("train_seconds"),
                trainable=record["trainable"],peak_mib=record["peak_mib"],
                selected_by=" ".join(k for k,v in selected.items() if v==epoch["epoch"]),
                steps_per_epoch=record["steps_per_epoch"],source_sha=s["source"],data_sha=s["data"]))
        if not (path/"test.json").exists():
            continue
        test = read(path/"test.json")
        if test["fit_sha"]!=digest(path/"fit.json"):
            raise ValueError("Test record mismatch")
        scores = test["scores"]
        by_path[path] = (meta,s,scores)
        for method,v in scores.items():
            if method=="zero" and s["variant"]!="baseline":
                continue
            key = (s["dataset"],"zero" if method=="zero" else s["setting"],s["horizon"])
            row = dict(**meta,method=method,epoch=0 if method=="zero" else
                       selected.get(method,selected["forecast"]),windows=test["windows"],**v)
            for tag,reference,prefix in (("paper",paper,""),("historical",history,"all_")):
                for k in ("mse","mae"):
                    ref = float(reference[key][prefix+k]) if key in reference else None
                    row[f"{tag}_{k}"] = ref
                    row[f"delta_vs_{tag}_{k}"] = v[k]-ref if ref is not None else None
            results.append(row)
        for k,v in test["diagnostics"].items():
            if isinstance(v,list):
                for i,value in enumerate(v):
                    diag.append(dict(**meta,term=k,index_1based=i+1,value=value))
            else:
                diag.append(dict(**meta,term=k,index_1based=None,value=v))
    write(project/"validation.csv",validation)
    print(f"Validation report covers {len(paths)} fits, {len(by_path)} tested")
    if not by_path:
        return validation
    if len(paths)!=len(by_path):
        raise RuntimeError("Partial test coverage. Finish the locked list before summarizing.")
    for path,(meta,s,scores) in by_path.items():
        parent = s["control"]["parent"]
        if parent:
            _,other,base = by_path[path.parent/parent]
            for k,v in s.items():
                if k not in ("variant","control") and other[k]!=v:
                    raise ValueError("Unmatched parent for "+k)
            for method in ("forecast","joint","fallback"):
                pairs.append(compare(meta,method,scores[method],parent+"."+method,base[method],"variant"))
        for method,base,label in (("joint","zero","adaptation"),("forecast","zero","adaptation"),
                    ("forecast","joint","selection"),("fallback","forecast","epoch_zero"),
                    ("global_blend","forecast","shrinkage"),("band_blend","global_blend","multiband")):
            pairs.append(compare(meta,method,scores[method],s["variant"]+"."+base,scores[base],label))
    write(project/"scores.csv",results)
    write(project/"paired.csv",pairs)
    write(project/"summary.csv",summarize(pairs))
    write(project/"attribution.csv",diag)
    print("Saved all-window comparisons in",project)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs"))
    parser.add_argument("--study",default="pilot")
    a = parser.parse_args()
    report(a.root/"studies"/a.study)


if __name__ == "__main__":
    main()
