"""Capture native draws without extra model calls, then branch the last categorical read."""
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.overrides import TorchFunctionMode

from cifar10_joint_propagation import guard
from cifar10_med_last_pair import (ARMS, DEN, N, OLD, ORDER, R, base, codec, exact_pick, integer_cdf,
                                   locked, read, save, setup, sha)


class Capture(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.refresh = []
        self.multinomial = []

    def __torch_function__(self,func,types,args=(),kwargs=None):
        kw = kwargs or {}
        if func is torch.rand and len(self.refresh)==15:
            self.before = kw['generator'].get_state().numpy().copy()
        value = func(*args,**kw)
        if func is torch.rand:
            step = len(self.refresh)
            assert value.shape==(N,)
            self.refresh.append(int((value<1/(16-step)).sum()))
            if step==15:
                self.mask_values = value.numpy().copy()
        if func is torch.multinomial:
            self.multinomial.append(int(len(value)))
            if len(self.refresh)==16:
                self.weights = args[0].numpy().copy()
                self.after = kw['generator'].get_state().numpy().copy()
        return value


def native(model,key,z,i):
    captured = Capture()
    last = {}
    def head(layer,args,value):
        last['logits'] = value[0].T.contiguous().numpy()
    hook = model.head.register_forward_hook(head)
    try:
        with captured:
            row,ids,rgb,states = base.request(model,key,'med',None)
    finally:
        hook.remove()
    assert len(captured.refresh)==16 and captured.refresh==captured.multinomial
    assert captured.refresh[-1]==N and row['work']==base.FORWARD
    for name,a in [('tokens',ids),('rgb',rgb),('states',states)]:
        np.testing.assert_array_equal(a,z[name][i])
    w = captured.weights
    assert w.dtype==np.float32 and w.shape==(N,256) and (w>0).all() and np.isfinite(w).all()
    np.testing.assert_array_equal(torch.from_numpy(last['logits']).softmax(1).numpy(),w)
    return dict(state=states[-1],native_tokens=ids,native_rgb=rgb,weights=w,torch_before=captured.before,
                torch_after=captured.after,mask=captured.mask_values,**last),row,captured.refresh


def plan(pairs,lock,flow_seed):
    a,b,far,g = (pairs[k] for k in ('a','b','far','groups'))
    assert np.array_equal(np.sort(a),np.sort(far)) and len(np.unique(np.r_[a,b]))==2700
    cut = np.array([v['numerator'] for v in lock['groups']])[g]
    flip = np.array([v['reflect'] for v in lock['groups']])[g]
    assert (cut>=0).all() and (cut<DEN).all()
    source = np.broadcast_to(np.arange(N),(R,3,N)).copy()
    reflect = np.zeros_like(source,bool)
    draws = np.empty((R,N),np.uint64)
    switch = np.empty((R,len(a)),np.uint64)
    for r in range(R):
        generator = np.random.PCG64([291213701,flow_seed,r])
        draws[r] = generator.random_raw(N)
        switch[r] = generator.random_raw(len(b))
        active = (switch[r]>>44)<cut
        for j,donors in enumerate([a,far],1):
            source[r,j,b[active]] = donors[active]
            reflect[r,j,b[active]] = flip[active]
        np.testing.assert_array_equal(source[r,1]!=source[r,0],source[r,2]!=source[r,0])
    return draws,switch,source,reflect


def draw(weights,pairs,lock,seed):
    draws,switch,source,reflection = plan(pairs,lock,seed)
    tokens = np.empty((R,3,N),np.uint8)
    extensions = {}
    max_depth = 0
    for i,values in enumerate(weights[:,ORDER]):
        cdf = integer_cdf(values)
        for r in range(R):
            for j in range(3):
                donor = int(source[r,j,i])
                def extra(depth):
                    bank = extensions.setdefault((r,donor),[])
                    if len(bank)<=depth:
                        stream = np.random.PCG64([291213702,seed,r,donor])
                        bank[:] = stream.random_raw(depth+1).tolist()
                    return bank[depth]
                idx,depth = exact_pick(cdf,int(draws[r,donor]),reflection[r,j,i],extra)
                tokens[r,j,i] = ORDER[idx]
                max_depth = max(max_depth,depth)
    active = (source[:,1]!=np.arange(N))
    assert not ((tokens[:,1:]!=tokens[:,0:1])&~active[:,None]).any()
    counts = dict(uniform64=int(draws.size),switch64=int(switch.size),
                  extra64=sum(map(len,extensions.values())),max_refinement=max_depth,
                  shared=active.sum(1).tolist(),categorical=int(tokens.size))
    return dict(tokens=tokens,u=draws,switch=switch,source=source.astype(np.uint16),flip=reflection),counts


def decode(folder,stem,tokens):
    records = []
    rgb = np.empty((R,3,32,32,3),np.uint8)
    for r,j in np.ndindex(R,3):
        ids = tokens[r,j]
        raw = base.byte.pilot.pixel_rows(base.byte.BYTE_WORDS,ids)
        domain = base.byte.pilot.pixels(raw)
        image = codec.med.restore(domain,'med')
        assert image.dtype==np.uint8 and image.shape==(32,32,3)
        np.testing.assert_array_equal(codec.med.scan(codec.med.residual(image,'med')),ids)
        path = folder/f'{stem}-{r}-{ARMS[j]}.png'
        Image.fromarray(image).save(path)
        with Image.open(path) as check:
            np.testing.assert_array_equal(np.array(check),image)
        rgb[r,j] = image
        records.append(dict(stream=r,arm=ARMS[j],png=sha(path),tokens=base.digest(ids.tobytes()),
                            rgb=base.digest(image.tobytes())))
    return rgb,records


@torch.inference_mode()
def run(out):
    lock = locked(out)
    folder = out/'images'
    folder.mkdir()
    rows = []
    old = read(OLD/'panels.json')
    for seed in base.SEEDS:
        p = OLD/f'{seed}-med.npz'
        cell = old['cells'][f'{seed}_med']
        assert sha(p)==cell['sha256'] and cell['attempts']==cell['successes']==12
        model,checkpoint = base.load(OLD,seed,'med')
        assert checkpoint==cell['checkpoint']
        with np.load(out/'pairs.npz') as pairs,np.load(p) as z:
            controls = dict(z)
            for i,key in enumerate(lock['roster']):
                guard()
                stem = f'{seed}-{i:02}'
                record = dict(seed=seed,index=i,checkpoint=checkpoint,planned=R*3,**key)
                try:
                    assert all(cell['rows'][i][k]==v for k,v in key.items())
                    t0 = perf_counter()
                    data,info,refresh = native(model,key,controls,i)
                    t1 = perf_counter()
                    samples,cost = draw(data['weights'],pairs,lock,key['flow_seed'])
                    t2 = perf_counter()
                    rgb,images = decode(folder,stem,samples['tokens'])
                    t3 = perf_counter()
                    path = out/(stem+'.npz')
                    with path.open('xb') as f:
                        np.savez_compressed(f,**data,**samples,rgb=rgb)
                    record.update(successes=len(images),images=images,original=info,refresh=refresh,
                                  draws=cost,native_s=t1-t0,draw_s=t2-t1,decode_verify_s=t3-t2,
                                  sha256=sha(path),failure=None)
                except Exception as error:
                    record.update(failure=repr(error),successes=0)
                rows.append(record)
                save(out/(stem+'.json'),record)
                print(stem,record['failure'],record['successes'],flush=True)
                if record['failure']:
                    break
        if record['failure']:
            break
    successes = sum(x['successes'] for x in rows)
    save(out/'endpoints.json',dict(rows=rows,planned=288,successes=successes,attempted_panels=len(rows),
           pending_panels=24-len(rows),lock=sha(out/'lock.json'),source=sha(Path(__file__)),formal=False))
    assert successes==288


if __name__=='__main__':
    folder,phase = setup()
    assert phase=='sample'
    run(folder)
