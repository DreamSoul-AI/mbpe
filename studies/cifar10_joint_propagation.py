"""Matched pixel vs symbol faults, integer inverse replay and diagnostic feedback clamps."""
from pathlib import Path

import numpy as np
import psutil

import cifar10_fm_joint_pixel as base
from cifar10_med_joint import ROOT, SOURCE, codec, digest, inputs, read, save, setup, sha

OLD = ROOT/'run-r01'
ARMS = ('med','joint')
ROLES = ('fit','dev','291203','291204')
POS = np.array([*base.byte.FAULTS,(8,0),(0,8),(4,4),(4,16),(12,8),(20,20)])
AMP = np.array([1,16])
METRICS = ['pixels','max_distance','far_count','far_l1','injection_wrap','green_wrap','large']
Y,X = np.indices((32,32))
CLAMP = np.isin(Y,[7,15,23])|np.isin(X,[7,15,23])
assert CLAMP.sum()==183 and not CLAMP[tuple(POS.T)].any()


def guard():
    if psutil.virtual_memory().available<4*1024**3:
        raise RuntimeError('Less than 4 GiB host memory')


def arrays(out,name,**kwargs):
    with (out/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f,**kwargs)


def source():
    meta,w = base.binding(OLD)
    panel = read(OLD/'panels.json')
    assert sha(OLD/'panels.json')==read(OLD/'fm-report.json')['panels']
    assert panel['lock']==sha(OLD/'fm-lock.json')
    items = {}
    for role in ROLES:
        for arm in ARMS:
            key = role+'_'+arm
            if role in ('fit','dev'):
                images = inputs(role=='dev')
                rows = read(OLD/f'{role}-rows.json')[arm]
                with np.load(OLD/f'{role}-tokens.npz') as z:
                    ids = z[arm]
                assert all(digest(row.tobytes())==it['tokens_sha256'] for row,it in zip(ids,rows,strict=True))
            else:
                cell = panel['cells'][key]
                path = OLD/f'{role}-{arm}.npz'
                assert cell['attempts']==cell['successes']==12 and sha(path)==cell['sha256']
                with np.load(path) as z:
                    images,ids = z['rgb'],z['tokens']
                for rgb,rec,who in zip(images,cell['rows'],meta['identity'],strict=True):
                    assert digest(rgb.tobytes())==rec['sha256'] and rec['failure'] is None
                    assert all(rec[k]==v for k,v in who.items())
            grids = np.stack([codec.med.offset_inverse(row,32,32) for row in ids])
            for image,row,grid in zip(images,ids,grids,strict=True):
                real = base.inverse(grid,w) if arm=='joint' else codec.med.restore(grid,'med')
                np.testing.assert_array_equal(real,image)
                np.testing.assert_array_equal(codec.encode(image,arm,w),row)
            items[key] = images,grids
    return items,w


def domain(rgb,arm):
    r,g,b = rgb.astype(np.int32).transpose(3,0,1,2)
    p = np.stack([g,r-g,b-g],-1)
    return p if arm=='joint' else p&255


def encode(images,arm,w):
    p = domain(images,arm)
    pred = np.zeros_like(p)
    pred[:,:,1:] = p[:,:,:-1]
    l,u,d = p[:,1:,:-1],p[:,:-1,1:],p[:,:-1,:-1]
    if arm=='med':
        pred[:,1:,1:] = np.clip(l+u-d,np.minimum(l,u),np.maximum(l,u))
    else:
        for c,wc in enumerate(np.split(w.astype(np.int32),[6,13])):
            features = np.concatenate([u-l,d-l,(p[:,1:,1:]-l)[...,:c]],-1)
            pred[:,1:,1:,c] += (features@wc+512)//1024
    return ((p-pred)&255).astype(np.uint8),pred[...,0]


def decode(grids,arm,w,truth=None):
    # Overwrite only the propagation buffer after emitting each full pixel.
    n = len(grids)
    p = np.zeros_like(grids,dtype=np.int32)
    emitted = np.empty_like(grids)
    green = np.zeros((n,32,32),np.int32)
    coeff = np.split(w.astype(np.int32),[6,13])
    for k in range(63):
        y = np.arange(max(0,k-31),min(k,31)+1)
        x = k-y
        l = p[:,y,x-1]
        u = p[:,y-1,x]
        d = p[:,y-1,x-1]
        interior = (x>0)&(y>0)
        v = np.empty_like(l)
        for c,wc in enumerate(coeff):
            if arm=='med':
                pred = np.clip(l[...,c]+u[...,c]-d[...,c],
                               np.minimum(l[...,c],u[...,c]),np.maximum(l[...,c],u[...,c]))
            else:
                z = np.concatenate([u-l,d-l,v[...,:c]-l[...,:c]],-1)
                pred = l[...,c]+(z@wc+512)//1024
            pred = np.where(interior,pred,np.where(x==0,0,l[...,c]))
            if c==0:
                green[:,y,x] = pred
            s = (pred+grids[:,y,x,c])&255
            if arm=='joint' and c:
                s = ((s+v[...,0])&255)-v[...,0]
            v[...,c] = s
        g = v[...,0]
        emitted[:,y,x] = np.stack([(v[...,1]+g)&255,g,(v[...,2]+g)&255],-1)
        if truth is not None:
            v = np.where(CLAMP[y,x][None,:,None],truth[:,y,x],v)
        p[:,y,x] = v
    return emitted,green


def strata(rgb):
    g = rgb[...,1].astype(np.int32)
    tag = np.zeros_like(g)
    tag[:,0,1:] = 1
    diag = g[:,:-1,:-1]
    tag[:,1:,1:] = 2+(np.maximum(abs(g[:,1:,:-1]-diag),abs(g[:,:-1,1:]-diag))>=16)
    return tag[:,POS[:,0],POS[:,1]]


def faults(images,grids,arm,w):
    original,pred0 = encode(images,arm,w)
    np.testing.assert_array_equal(original,grids)
    n = len(images)
    loc = np.repeat(POS,len(AMP),axis=0)
    y,x = np.tile(loc,(n,1)).T
    a = np.tile(AMP,n*len(POS))
    idx = np.arange(len(a))
    pic = np.repeat(images,len(loc),axis=0)
    baseline = np.repeat(grids,len(loc),axis=0)
    changed = baseline.copy()
    initial = changed[idx,y,x,0].astype(np.int32)
    changed[idx,y,x,0] = (initial+a)&255
    np.testing.assert_array_equal((changed[idx,y,x,0].astype(np.int32)-a)&255,initial)
    pixels = pic.copy()
    pixels[idx,y,x,1] = (pic[idx,y,x,1].astype(np.int32)+a)&255
    tokens,_ = encode(pixels,arm,w)
    np.testing.assert_array_equal(decode(tokens,arm,w)[0],pixels)
    assert np.all((pixels!=pic).sum((1,2,3))==1)
    recoded = np.count_nonzero(tokens!=baseline,(1,2,3))
    dist = Y+X-y[:,None,None]-x[:,None,None]
    far = dist>=8
    anchor = domain(pic,arm)
    stats,outs = [],[]
    for ref in (None,anchor):
        rgb,pred = decode(changed,arm,w,ref)
        diff = abs(rgb.astype(np.int16)-pic)
        affected = diff.any(-1)
        assert not np.any(affected&((Y<y[:,None,None])|(X<x[:,None,None])))
        assert np.all(affected[idx,y,x])
        raw_g = pic[...,1].astype(np.int32)+pred-np.repeat(pred0,len(loc),axis=0)
        raw_g[idx,y,x] += a
        np.testing.assert_array_equal(raw_g&255,rgb[...,1])
        if ref is None:
            np.testing.assert_array_equal(encode(rgb,arm,w)[0],changed)
        else:
            assert not np.any(affected&((Y//8!=y[:,None,None]//8)|(X//8!=x[:,None,None]//8)))
        m = [affected.sum((1,2)),(affected*dist).max((1,2)),(affected&far).sum((1,2)),
             (diff.sum(-1)*far).sum((1,2))/3072,initial+a>=256,
             ((raw_g<0)|(raw_g>255)).sum((1,2)),(diff>127).sum((1,2,3))]
        stats.append(np.stack(m,-1))
        outs.append(rgb)
    shape = (n,len(POS),len(AMP))
    return (np.stack(stats,1).reshape(*shape,2,len(METRICS)),recoded.reshape(*shape),
            np.stack(outs,1).reshape(*shape,2,32,32,3))


def run(out):
    items,w = source()
    old = read(SOURCE/'faults.json')['cases']
    numbers,maps,proof = {},{},{}
    for key,(images,grids) in items.items():
        guard()
        role,arm = key.split('_')
        stat,recoded,rgb = faults(images,grids,arm,w)
        arrays(out,key+'-rgb',rgb=rgb)
        numbers[key] = stat
        maps[key+'_strata'] = strata(images)
        maps[key+'_recoded'] = recoded
        proof[key] = dict(n=len(images),rgb=digest(images.tobytes()),residual=digest(grids.tobytes()),
                          faults=sha(out/(key+'-rgb.npz')))
        if role in ('fit','dev') and arm=='med':
            for i,row in enumerate(old[role]['med']):
                for j,(y,x) in enumerate(POS[:4]):
                    check = row[f'{y},{x}']
                    assert check['pixels']==stat[i,j,0,0,0] and check['maximum_manhattan']==stat[i,j,0,0,1]
        print(key,len(images),stat[:,:,0,0,:4].mean((0,1)),flush=True)
    arrays(out,'faults',**numbers,**maps)
    save(out/'sources.json',dict(proof=proof,inputs=sha(OLD/'panels.json'),protocol=sha(out.parent/'protocol.md'),
         faults=sha(out/'faults.npz'),positions=POS.tolist(),amplitudes=AMP.tolist(),metrics=METRICS,
         closed_then_anchor=True,formal=False))


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='faults'
    run(folder)
