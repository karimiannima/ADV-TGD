"""Fixed, retrospective 70-90% band around the 80% retention cutoff."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from flow_risk import extract
from selective_risk import PARENTS, require

RULES = ["boundary","flow_distance","random_band","visible_only","oracle"]


def band_risk(indices, loss, order, a, k, b):
    """Each row already lists a bootstrap sample in boundary order."""
    prefix = loss[indices[:,:a]].sum(1)
    band = indices[:,a:b]
    values = loss[band]
    flow, visible = (np.take_along_axis(values,
                     np.argsort(o[band],axis=1)[:,:k-a],axis=1).sum(1) for o in order)
    boundary = values[:,:k-a].sum(1)
    oracle = np.sort(values,axis=1)[:,:k-a].sum(1)
    sums = np.stack([boundary,flow,values.mean(1)*(k-a),visible,oracle],axis=1)
    return (sums+prefix[:,None])/k


def compare(s,e,labels,seed):
    n = len(labels)
    cuts = (n*70//100,n*80//100,n*90//100)
    rng = np.random.Generator(np.random.PCG64(seed))
    reps = 10000
    counts = np.zeros((reps+1,n),np.int16)
    counts[0] = 1
    for cat in sorted(set(labels)):
        g = np.flatnonzero(labels==cat)
        ix = rng.integers(0,len(g),size=(reps,len(g)))
        np.add.at(counts,(np.arange(1,reps+1)[:,None],g[ix]),1)
    scores = np.zeros((reps+1,6,len(RULES)))
    for j in range(6):
        base = np.argsort(s[:,j,1],kind="stable")
        # Absolute roster-ordered ranks avoid inheriting the boundary tie break.
        rank = [np.argsort(np.argsort(s[:,j,i],kind="stable")) for i in (0,2)]
        for l in range(0,len(counts),96):
            w = counts[l:l+96,base]
            idx = np.repeat(np.tile(base,len(w)),w.ravel()).reshape(len(w),n)
            scores[l:l+len(w),j] = band_risk(idx,e[:,j],rank,*cuts)
    mean = scores.mean(1)
    require(np.all(mean.min(1)>=mean[:,4]-1e-10),"oracle")
    delta = mean[:,[0,2]]-mean[:,[1]]
    return dict(n=n,cuts=cuts,rules=RULES,mean=mean[0].tolist(),
                by_fit=scores[0].reshape(2,3,-1).mean(0).tolist(),
                gains=delta[0].tolist(),
                ci_lower_upper=np.percentile(delta[1:],[0.625,99.375],axis=0,method="linear").tolist(),
                oracle_headroom=float(mean[0,0]-mean[0,4]))


def fixture():
    # Deliberately reverse the order of two boundary ranks in the reranker.
    idx = np.array([[0,2,1,3,4],[0,2,2,1,4]])
    z = band_risk(idx,np.array([2.,7.,1.,4.,8.]),[np.arange(5),-np.arange(5)],1,2,4)
    np.testing.assert_allclose(z,[[1.5,4.5,3.,3.,1.5],[1.5,4.5,2.5,1.5,1.5]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--study",choices=PARENTS)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--reference",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    fixture()
    if not args.study:
        print("PASS: restricted band, multiplicity, expectation and roster order")
        raise SystemExit
    start = time.process_time()
    require(not args.out.exists(),"new output required")
    data = compare(*extract(args.archive,args.study),{"DTD":3617,"Pet":3619}[args.study])
    same = json.loads(args.reference.read_bytes())
    require(same["study"]==args.study,"study")
    np.testing.assert_allclose(np.array(same["by_fit"])[:,1],np.array(data["by_fit"])[:,0],
                               atol=1e-10,rtol=0)
    data["cpu_seconds"] = time.process_time()-start
    with args.out.open("x") as dest:
        json.dump(data,dest,indent=2,allow_nan=False)
        dest.write("\n")
    print(args.study,data)
