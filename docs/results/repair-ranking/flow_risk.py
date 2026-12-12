"""Compare a direct loss proxy from eight flow draws against two boundary proxies."""
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np

from boundary_control import edges, intervals
from selective_risk import PARENTS, bound_file, require, risks, sha


def expected_loss(point, flow):
    diff = flow.astype(np.float64) - point[:,:,:,None]
    return np.sqrt(np.square(diff).mean(axis=(-3,-2,-1))).mean(axis=-1)


def extract(folder, name):
    pin,n,cats,_ = PARENTS[name]
    v = json.loads(bound_file(folder/"VERIFIED.json",pin))
    roster = json.loads(bound_file(folder/"ROSTER.json",v["roster"]))
    images = np.load(io.BytesIO(bound_file(folder/"test.npy",roster["array_sha256"]["test"])),
                     allow_pickle=False)
    labels = np.array([row["category"] for row in roster["test"]])
    require(len(labels)==n and len(set(labels))==cats and v["status"]=="PASS", "parent")
    scores = np.empty((n,2,3,3))
    error = np.empty((n,2,3))
    cursor = 0
    for g in v["shards"]:
        l,u = g["start"],g["end"]
        require(cursor==l<u<=n,"inventory")
        with np.load(io.BytesIO(bound_file(folder/g["file"],g["sha256"])),allow_pickle=False) as z:
            point, flow, truth = z["direct"], z["flow"], z["truth"]
        for i in range(l,u):
            row = roster["test"][i]
            require(sha(images[i].tobytes()) == row["crop_sha256"],"crop")
            for j,(y,x) in enumerate(row["coords"]):
                window = images[i,y-4:y+52,x-4:x+52].copy()
                require(sha(truth[i-l,j].tobytes()) == row["tiles"][j] and
                        np.array_equal(window[4:-4,4:-4],truth[i-l,j]),"truth")
                window[4:-4,4:-4] = 0
                scores[i,j,:,1], scores[i,j,:,2] = edges(window,point[i-l,j])
        scores[l:u,:,:,0] = expected_loss(point,flow)
        error[l:u] = np.sqrt(np.square(point.astype(float)-truth[:,:,None]).mean((-3,-2,-1)))
        cursor = u
    require(cursor==n and np.isfinite(scores).all(),"scores")
    return scores.reshape(n,6,3),error.reshape(n,6),labels


def fixture():
    p = np.full((1,1,3,4,4,3),20,dtype=np.uint8)
    x = np.broadcast_to(p[:,:,:,None],(1,1,3,8,4,4,3)).copy()
    x[:,:,:,:2] = 0
    np.testing.assert_equal(expected_loss(p,x),5)
    np.testing.assert_equal(expected_loss(p,x+20),15)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--study",choices=PARENTS)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--reference",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    fixture()
    if not args.study:
        print("PASS: mean RMS, not RMS of means; sensitivity to common shifts")
        raise SystemExit
    start = time.process_time()
    require(not args.out.exists(),"new output required")
    s,e,l = extract(args.archive,args.study)
    risk = risks(s,e,80)
    mean = risk.mean(0)
    ref = json.loads(args.reference.read_bytes())
    require(ref["study"]==args.study and ref["rules"]==["seam","flow","exterior"],"reference")
    np.testing.assert_allclose(mean[1:], np.array(ref["risk"])[0,[0,2]],atol=1e-10,rtol=0)
    # The shared helper returns comparator minus first rule. Negate AND swap endpoints.
    ci = -intervals(s,e,l,{"DTD":3517,"Pet":3519}[args.study])[::-1]
    result = dict(study=args.study,n=len(l),rules=["expected_loss","seam","exterior"],
                  risk=mean.tolist(),proxy_minus_control=(mean[0]-mean[1:]).tolist(),
                  ci_lower_upper=ci.tolist(),by_fit=risk.reshape(2,3,3).mean(0).tolist(),
                  vs_dispersion=mean[0]-ref["risk"][0][1],cpu_seconds=time.process_time()-start)
    with args.out.open("x") as dest:
        json.dump(result,dest,indent=2,allow_nan=False)
        dest.write("\n")
    print(args.study,mean,ci)
