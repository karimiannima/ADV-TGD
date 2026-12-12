"""Four matched-center ensemble cells for a spread-versus-shape diagnostic."""
import numpy as np

I, J = np.triu_indices(8, 1)


def energy(x, truth):
    # Work in differences from truth to recover both terms from an 8x8 Gram matrix.
    d = x - truth
    g = (d @ d.swapaxes(-1, -2)) / d.shape[-1]
    diagonal = np.diagonal(g, axis1=-2, axis2=-1)
    sq = diagonal[:, I] + diagonal[:, J] - 2 * g[:, I, J]
    if np.min(sq) < -1e-7:
        raise ValueError("Invalid squared pairwise distance")
    # Re-evaluate near-coincident draws by subtraction to avoid cancellation.
    for row, pair in zip(*np.nonzero(sq < 1e-7)):
        delta = x[row, I[pair]] - x[row, J[pair]]
        sq[row, pair] = np.mean(delta * delta)
    credit = np.sqrt(np.maximum(0, sq)).sum(axis=1) / (64 * 255)
    return np.sqrt(diagonal).mean(axis=1) / 255 - credit, credit


def effects(s):
    ff, fe, ef, ee = np.moveaxis(s, -1, 0)
    at_f, at_e = ef-ff, ee-fe
    shape = (at_f + at_e)/2
    scale = ((fe-ff) + (ee-ef))/2
    np.testing.assert_allclose(shape + scale, ee-ff, atol=1e-12, rtol=0)
    return np.stack((shape, scale, ee-ff, at_f, at_e), axis=-1)


def score(flow, empirical, point, truth):
    """RGB8 input [B,8,H,W,3] or [B,H,W,3]. Returns ES/credit[B,2,4]."""
    if (flow.ndim != 5 or flow.shape[1] != 8 or flow.shape[-1] != 3 or
        flow.shape != empirical.shape or point.shape != truth.shape or
        point.shape != flow.shape[:1]+flow.shape[2:] or
        any(x.dtype != np.uint8 for x in (flow,empirical,point,truth))):
        raise ValueError("Invalid RGB8 ensemble inputs")
    b = flow.shape[0]
    p, y = (q.reshape(b,1,-1).astype(np.float64) for q in (point,truth))
    x = [q.reshape(b,8,-1).astype(np.float64) for q in (flow,empirical)]
    dev = [q-q.mean(axis=1,keepdims=True) for q in x]
    radius = [energy(d, 0.0)[1] for d in dev]
    if np.any((radius[0] == 0) != (radius[1] == 0)):
        raise ValueError("Cannot map a zero spread to a positive target")
    es, credits = (np.empty((b,2,4)) for _ in range(2))
    outside = np.zeros((b,4), dtype=np.int64)
    for s in range(2):
        for t in range(2):
            k = 2*s+t
            ratio = np.divide(radius[t],radius[s],out=np.ones(b),where=radius[s]!=0)
            tiled = p + dev[s]*ratio[:,None,None]
            np.testing.assert_allclose(tiled.mean(axis=1),p[:,0],rtol=0,atol=1e-10)
            es[:,0,k],credits[:,0,k] = energy(tiled,y)
            np.testing.assert_allclose(credits[:,0,k],radius[t],rtol=0,atol=1e-11)
            outside[:,k] = ((tiled<0)|(tiled>255)).sum(axis=(1,2))
            returned = np.rint(np.clip(tiled,0,255))
            es[:,1,k],credits[:,1,k] = energy(returned,y)
    return es, credits, outside


def self_test():
    def rgb(v):
        return np.broadcast_to(np.array(v,np.uint8).reshape(1,8,1,1,1),(1,8,1,1,3))
    p = np.full((1,1,1,3),127,np.uint8)
    f,e = rgb([110,110,110,110,144,144,144,144]),rgb([98,98,98,98,156,156,156,156])
    s, credit, outside = score(f,e,p,p)
    np.testing.assert_allclose(s*255, [[[8.5,14.5,8.5,14.5]]*2],atol=1e-11)
    np.testing.assert_allclose(effects(s)[...,0],0,atol=1e-12)
    assert not outside.any()
    np.testing.assert_allclose(credit*255, [[[8.5,14.5,8.5,14.5]]*2],atol=1e-11)
    q = np.zeros_like(p)
    a,_,out = score(f,e,q,q)
    assert out.min() == 12 and not np.array_equal(a[:,0],a[:,1])
    flat = rgb([127]*8)
    assert not score(flat,flat,p,p)[0].any()
    try:
        score(flat,e,p,p)
    except ValueError as exc:
        assert "zero spread" in str(exc)
    else:
        raise AssertionError("Undefined scaling accepted")


if __name__ == "__main__":
    self_test()
    print("PASS: analytic shape/scale, clipping, flat and undefined fixtures")
