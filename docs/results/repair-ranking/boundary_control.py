"""Falsification on the C32 cohorts: drop the border, then remove core DC bias."""
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np

from selective_risk import (PARENTS, bound_file, ordered, require, resampled,
                            risks, scatter, sha)


def edges(window, inside):
    def perimeter(k):
        return np.stack((window[k,4:-4],window[-k-1,4:-4],
                         window[4:-4,k],window[4:-4,-k-1])).astype(np.int64)
    edge = np.stack((inside[:,0],inside[:,-1],inside[:,:,0],inside[:,:,-1]),axis=1)
    seam = np.square(edge-perimeter(3)).sum((1,2,3))
    exterior = np.square(perimeter(2)-perimeter(3)).sum()
    return seam, exterior


def losses(point, truth):
    def rms(x):
        return np.sqrt(np.square(x).mean((-1,-2,-3)))
    d = point.astype(float)-truth[:,:,None]
    c = d[:,:,:,8:-8,8:-8]
    return np.stack((rms(d),rms(c),rms(c-c.mean((-3,-2),keepdims=True))),axis=-1)


def extract(folder, name):
    pin,n,cats,_ = PARENTS[name]
    check = json.loads(bound_file(folder/"VERIFIED.json",pin))
    roster = json.loads(bound_file(folder/"ROSTER.json",check["roster"]))
    images = np.load(io.BytesIO(bound_file(folder/"test.npy",roster["array_sha256"]["test"])),
                     allow_pickle=False)
    labels = np.array([row["category"] for row in roster["test"]])
    require(len(labels)==n and len(set(labels))==cats and check["status"]=="PASS", "parent")
    rank = np.empty((n,2,3,3),np.int64)
    loss = np.empty((n,2,3,3))
    cursor = 0
    for g in check["shards"]:
        l,u = g["start"],g["end"]
        require(cursor==l<u<=n,"shard")
        with np.load(io.BytesIO(bound_file(folder/g["file"],g["sha256"])),allow_pickle=False) as z:
            truth, point, flow = z["truth"],z["direct"],z["flow"]
        for k,row in enumerate(roster["test"][l:u]):
            require(sha(images[l+k].tobytes()) == row["crop_sha256"], "photo")
            for m,(y,x) in enumerate(row["coords"]):
                w = images[l+k,y-4:y+52,x-4:x+52].copy()
                require(sha(truth[k,m].tobytes())==row["tiles"][m] and
                        np.array_equal(w[4:-4,4:-4],truth[k,m]), "tile")
                w[4:-4,4:-4] = 0
                a,b = edges(w,point[k,m])
                rank[l+k,m,:,0] = a
                rank[l+k,m,:,1] = scatter(flow[k,m],1).sum((1,2,3))
                rank[l+k,m,:,2] = b
        loss[l:u] = losses(point,truth)
        cursor = u
    require(cursor==n and np.all(rank>=0) and np.isfinite(loss).all(), "incomplete")
    return rank.reshape(n,6,3),loss.reshape(n,6,3),labels


def intervals(ranks,error,labels,seed):
    n,b = len(error),10000
    counts = np.zeros((b,n),np.int16)
    rng = np.random.Generator(np.random.PCG64(seed))
    for c in sorted(set(labels)):
        g = np.flatnonzero(labels==c)
        k = len(g)
        idx = g[rng.integers(0,k,size=(b,k))]
        np.add.at(counts,(np.arange(b)[:,None],idx),1)
    require(np.all(counts.sum(1)==n),"multiplicities")
    order = ordered(ranks)
    sim = np.concatenate([resampled(error,order,counts[j:j+96],n*80//100)
                          for j in range(0,b,96)])
    return np.percentile(sim[:,1:]-sim[:,[0]],[0.625,99.375],axis=0,method="linear")


def fixture():
    w = np.zeros((56,56,3),np.uint8)
    p = np.zeros((3,48,48,3),np.uint8)
    w[2,6,1],w[3,6,1] = 9,5
    a,b = edges(w,p)
    require((a==25).all() and b==16, "normal offset")
    w[4:-4,4:-4] = 255
    require((edges(w,p)[0]==a).all() and edges(w,p)[1]==b,"hidden")
    p[:,8:40,8:40] = [5,7,8]
    e = losses(p[None,None],np.zeros((1,1,48,48,3),np.uint8))
    require((e[...,2]==0).all() and (e[...,1]>e[...,0]).all(), "core centering")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--study",choices=PARENTS)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--reference",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    fixture()
    if not args.study:
        print("PASS: normal offsets, hidden pixel invariance and channel bias")
        raise SystemExit
    start = time.process_time()
    require(not args.out.exists(), "new output required")
    rank,loss,labels = extract(args.archive,args.study)
    risk = np.stack([risks(rank,loss[...,i],80) for i in range(3)])
    mean = risk.mean(1)
    ref = json.loads(args.reference.read_bytes())
    require(ref["study"]==args.study and ref["rules"][3]=="seam", "reference")
    np.testing.assert_allclose(mean[0,:2],np.array(ref["risks"])[[3,0]],atol=1e-10,rtol=0)
    seed = {"DTD":3417,"Pet":3419}[args.study]
    ci = intervals(rank,loss[...,2],labels,seed)
    result = dict(study=args.study,n=len(labels),loss=["full","core","centered_core"],
                  rules=["seam","flow","exterior"],risk=mean.tolist(),
                  centered_control_minus_seam=(mean[2,1:]-mean[2,0]).tolist(),
                  ci_lower_upper=ci.tolist(),cpu_seconds=time.process_time()-start,
                  by_fit=risk.reshape(3,2,3,3).mean(1).tolist())
    with args.out.open("x") as dest:
        json.dump(result,dest,indent=2,allow_nan=False)
        dest.write("\n")
    print(args.study,mean,ci)
