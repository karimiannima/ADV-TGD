"""Output-space ensemble swap. NumPy only; run with --self-test.

Call swap_scores(flow, empirical, direct, truth) for a batch of RGB8 patches:
draw axes are [case, 8, height, width, RGB]; points omit the draw axis.
The output scores have axes [case, regime, cell] (see names below).
"""
import numpy as np

CELLS = ("FF","FE","EF","EE","PF","PE")
REGIMES = ("unbounded","clipped_rgb8")
EFFECTS = ("gain","center","draw","center_minus_draw","interaction","center_at_F",
           "center_at_E","draw_at_F","draw_at_E","point_center","point_draw","point_remainder")


def _distance(a,b):
    return np.sqrt(np.square(a-b).mean(axis=-1))/255.


def _spread(x):
    # Half the mean ordered-pair distance equals the sum over i<j divided by K squared.
    return sum(_distance(x[:,i:i+1],x[:,:i]).sum(axis=1) for i in range(1,8))/64


def swap_scores(flow, empirical, direct, truth):
    """Return the finite energy scores, out-of-range channel counts, and RMS(E-P)."""
    arrays = [np.asarray(a) for a in (flow,empirical,direct,truth)]
    f,e,p,y = arrays
    if any(a.dtype!=np.uint8 for a in arrays):
        raise TypeError("Inputs must be saved RGB8 predictions and truth")
    if (f.ndim!=5 or not f.size or f.shape[1]!=8 or f.shape[-1]!=3 or e.shape!=f.shape
        or p.shape!=y.shape or p.shape!=f.shape[:1]+f.shape[2:]):
        raise ValueError("Incompatible batch, K=8, or RGB patch shapes")
    b = len(f)
    f,e = (x.reshape(b,8,-1).astype(np.float64) for x in (f,e))
    p,y = (x.reshape(b,1,-1).astype(np.float64) for x in (p,y))
    centers = [f.mean(1,keepdims=True),e.mean(1,keepdims=True),p]
    deviations = [f-centers[0],e-centers[1]]
    spreads = [_spread(f),_spread(e)]
    es = np.empty((b,2,6))
    outside = np.empty((b,6),dtype=np.int64)
    for i,c in enumerate(centers):
        for j,dev in enumerate(deviations):
            k = 2*i+j
            s = c+dev
            assert np.array_equal(s.mean(1,keepdims=True),c)
            outside[:,k] = ((s<0)|(s>255)).sum(axis=(1,2))
            es[:,0,k] = _distance(s,y).mean(1)-spreads[j]
            if i==j:
                assert np.array_equal(s,(f,e)[i]) and not outside[:,k].any()
                es[:,1,k] = es[:,0,k]
            else:
                bounded = np.rint(np.clip(s,0,255))
                es[:,1,k] = _distance(bounded,y).mean(1)-_spread(bounded)
    return es,outside,np.sqrt(np.square(centers[1]-p).mean(axis=(1,2)))


def effects(scores):
    """Return paired effects. Positive center/draw effects favor empirical over flow."""
    ff,fe,ef,ee,pf,pe = np.moveaxis(scores,-1,0)
    cf,ce,df,de = ff-ef,fe-ee,ff-fe,ef-ee
    c,d = (cf+ce)/2,(df+de)/2
    cp,dp = (ff-pf+fe-pe)/2,(ff-fe+pf-pe)/2
    np.testing.assert_allclose(c+d,ff-ee,atol=1e-13,rtol=0)
    np.testing.assert_allclose(c-d,fe-ef,atol=1e-13,rtol=0)
    np.testing.assert_allclose(cp+dp+pe-ee,ff-ee,atol=1e-13,rtol=0)
    return np.stack((ff-ee,c,d,c-d,cf-ce,cf,ce,df,de,cp,dp,pe-ee),axis=-1)


def self_test():
    def draw(v):
        return np.tile(np.array(v,np.uint8)[None,:,None,None,None],(1,1,1,1,3))
    def pt(v):
        return np.full((1,1,1,3),v,np.uint8)
    f = draw([2]*4+[6]*4)
    e = draw([0]*4+[2]*4)
    a,o,m = swap_scores(f,e,pt(1),pt(1))
    # ES for an equally weighted two-point distribution is mean error minus range/4.
    np.testing.assert_allclose(a[0,0]*255,[2,2.5,1,.5,1,.5])
    np.testing.assert_allclose(a[0,1]*255,[2,2.5,.75,.5,.75,.5])
    assert o.tolist()==[[0,0,12,0,12,0]] and not m.any()
    q = effects(a)
    np.testing.assert_allclose(q[...,10],q[...,2]); np.testing.assert_allclose(q[...,11],0)
    for flip in (True,False):
        y = pt(1)
        ff,ee = (255-f,255-e) if flip else (f,e)
        point = 255-y if flip else y
        got = swap_scores(ff[:,::-1],ee[:,::-1],point,point)[0]
        np.testing.assert_allclose(got,a,atol=1e-13)
    f = draw([0]*7+[1])
    a,o,m = swap_scores(f,f,pt(0),pt(0))
    assert not effects(a)[...,0].any() and m.item()==.125 and o[0,4]>0
    # Known origin of gain: change only the point or only a zero-mean draw set.
    for left,right,target,allocation in (([2]*8,[1]*8,1,[1,0]),
                                          ([0]*4+[4]*4,[2]*8,2,[0,1])):
        q=effects(swap_scores(draw(left),draw(right),pt(target),pt(target))[0])
        np.testing.assert_allclose(q[0,0,1:3]*255,allocation,rtol=0,atol=1e-13)
    print("PASS: analytical swap scores, clipping, permutation, sign, fractional means and effect identities")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true",required=True)
    p.parse_args()
    self_test()

