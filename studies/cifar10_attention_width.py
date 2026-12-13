"""One width intervention on the archived B2 attention workload. CPU, no updates."""
import csv
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_attention_cross as net
from cifar10_fm_visible_mask import WORDS, guard, locked, read, save, setup, sha, write_rows

OLD=Path('tmp/2026-12-13-cifar-attention-cross/run-r01')
D=384
SECTIONS=('qkv','project','expand','contract','qk','av','head')


def csvrows(path):
    with path.open(encoding='utf8') as src:
        return list(csv.DictReader(src))


def context():
    assert net.D==24 and net.W==256 and net.ARMS=={'raw':256,'bpe':1280}
    return patch.object(net,'D',D)


def prior():
    return {(j['name'],j['mode'],j['arm']):j for j in csvrows(OLD/'measured.csv')
            if j['series'] in ('fit','dev')}


def prepare(out):
    ids,book=locked()
    lock=read(OLD/'lock.json')
    assert sha(WORDS)==lock['words'] and not lock['formal']
    assert sha(Path(net.__file__))==sha(OLD/'report-source.py')
    assert sha(OLD/'inputs.npz')==lock['inputs']
    old=prior()
    assert len(old)==200
    old_images=csvrows(OLD/'images.csv')
    images=[]
    jobs=[]
    lengths=np.array(list(map(len,book[1])))
    with np.load(OLD/'inputs.npz') as z:
        pairs=z['pairs']
        assert pairs.shape==(50,2)
        assert sorted(pairs[:40].ravel())==list(range(80))
        assert sorted(pairs[40:].ravel())==list(range(80,100))
        for i,identity in enumerate(ids['fit']+ids['ref']):
            guard()
            j=old_images[i]
            assert i==int(j['i']) and j['rgb_sha']==identity
            raw,bpe=z[f'raw{i}'],z[f'bpe{i}']
            scan=OLD/f'wire/{i}.rgbscan'
            wire=OLD/f'wire/{i}.mbp'
            assert sha(scan)==j['raw_sha'] and sha(wire)==j['bpe_sha']
            assert raw.tobytes()==scan.read_bytes()
            rgb=net.tiles.offset_inverse(raw,32,32)
            assert net.digest(rgb)==identity==net.tiles.read_stream(wire,rgb,book,'frame')
            shell=wire.read_bytes()
            count,=net.tiles.COUNT.unpack_from(shell,net.tiles.HEADER.size)
            seq=net.tiles.unpack(shell[net.tiles.HEADER.size+net.tiles.COUNT.size:],count)
            assert np.array_equal(seq,bpe)
            assert b''.join(book[1][t] for t in seq)==scan.read_bytes()
            w=lengths[seq]
            mask=np.random.default_rng([131217,i]).random(3072)[w.cumsum()-w]<.5
            keep=np.repeat(mask,w)
            assert np.array_equal(keep,z[f'keep{i}']) and net.digest(keep)==j['mask_sha']
            row=dict(j)
            for a,t,m in [('raw',raw,keep),('bpe',bpe,mask)]:
                v=net.ARMS[a]
                noise=np.random.default_rng([131217,i,v]).integers(v,size=len(t))
                x=z[f'{a}_input{i}']
                assert np.array_equal(np.where(m,t,noise),x)
                row[a+'_noisy']=net.digest(x)
            images.append(row)
        assert len(images)==100
        with context():
            for k,(a,b) in enumerate(pairs):
                role='fit' if k<40 else 'dev'
                name=role+str(k)
                for arm,v in net.ARMS.items():
                    sizes=[len(z[arm+str(i)]) for i in (a,b)]
                    spec=net.paid(2,max(sizes),v,'global')
                    for mode in net.MODES:
                        src=old[name,mode,arm]
                        assert src['images']==f'{a} {b}' and int(src['active'])==sum(sizes)
                        assert src['executed']=='True' and sha(OLD/f'{name}-{mode}-{arm}.json')==src['proof']
                    jobs.append(dict(role=role,name=name,left=int(a),right=int(b),arm=arm,
                         active=sum(sizes),pad=abs(sizes[0]-sizes[1]),D=D,**spec))
    write_rows(out/'images.csv',images)
    write_rows(out/'shapes.csv',jobs)
    save(out/'lock.json',dict(d=D,heads=1,depth=1,ff=4,seed=291203,torch=torch.__version__,
        threads=torch.get_num_threads(),protocol=sha(out.parent/'protocol.md'),old=sha(OLD/'lock.json'),
        receipts=sha(OLD/'measured.csv'),core=sha(Path(net.__file__)),shapes=sha(out/'shapes.csv'),
        images=sha(out/'images.csv'),inputs=lock['inputs'],dictionary=lock['words'],formal=False))
    print('verified',len(images),'images,',len(old),'prior traces, new jobs',len(jobs))


def frozen(out):
    info=read(out/'lock.json')
    assert info['d']==D and info['shapes']==sha(out/'shapes.csv')
    assert info['images']==sha(out/'images.csv') and info['protocol']==sha(out.parent/'protocol.md')
    assert info['inputs']==sha(OLD/'inputs.npz') and info['receipts']==sha(OLD/'measured.csv')
    assert info['core']==sha(Path(net.__file__)) and info['dictionary']==sha(WORDS)
    return csvrows(out/'shapes.csv')


def admit(spec):
    p,v=spec['paid'],spec['V']
    params=12*D*D+19*D+(2*v+1)*D+v
    reserve=(4*spec['matrix_bytes']+512*1024**2+5*spec['logit_bytes']
             +80*4*p*D+8*params)
    free=psutil.virtual_memory().available
    return dict(reserved=reserve,free=free,ok=free-reserve>=4*net.GIB)


def run(out,first):
    jobs=frozen(out)
    if not first:
        assert read(out/'first.json')['complete']
    with np.load(OLD/'inputs.npz') as src:
        data={key:src[key] for i in range(100) for key in
              (f'raw{i}',f'bpe{i}',f'raw_input{i}',f'bpe_input{i}')}
    receipts=[]
    with context():
        for row in jobs:
            name,arm=row['name'],row['arm']
            if (name in ('fit0','dev40'))!=first:
                continue
            gc.collect()
            guard()
            spec=net.paid(2,int(row['L']),net.ARMS[arm],'global')
            gate=admit(spec)
            tag=f'{name}-global-{arm}'
            save(out/f'guard-{tag}.json',gate)
            if not gate['ok']:
                raise MemoryError((tag,gate))
            pair=[int(row['left']),int(row['right'])]
            record=net.experiment(out,data,name,pair,'global',arm)
            assert record['executed'] and record['specs']==spec
            assert record['active']==int(row['active'])
            receipts.append([tag,sha(out/f'{tag}.json')])
    assert len(receipts)==(4 if first else 96)
    save(out/('first.json' if first else 'remaining.json'),dict(complete=True,files=receipts))


def pad_check(out):
    """Perturb PAD values in both encodings without changing labels or active queries."""
    frozen(out)
    checks={}
    with context(),np.load(OLD/'inputs.npz') as z:
        for arm,v in net.ARMS.items():
            ids=z['pairs'][40]
            x,y,valid=net.inputs(z,ids,arm)
            # Raw has no PAD in the real B2. Introduce a synthetic tail for its negative control.
            if arm=='raw':
                valid[-1,-17:]=False
                x[~valid]=v
                y[~valid]=-100
            assert (~valid).any() and (x[~valid]==v).all()
            gate=admit(net.paid(*x.shape,v,'global'))
            if not gate['ok']:
                raise MemoryError(gate)
            model=net.Denoiser(v)
            def forward_backward(query):
                model.zero_grad(set_to_none=True)
                guard()
                z=model(query,valid,'global')
                loss=net.F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')/valid.sum()
                loss.backward()
                guard()
                grad=torch.cat([t.grad.flatten() for t in model.parameters()])
                assert torch.isfinite(loss) and torch.isfinite(grad).all()
                assert not torch.count_nonzero(model.embedding.weight.grad[v])
                return dict(logits=net.digest(z.detach()[valid].numpy()),loss=loss.item(),
                            gradient=net.digest(grad.numpy()))
            base=forward_backward(x)
            other=forward_backward(x.masked_fill(~valid,17))
            assert base==other
            checks[arm]=dict(original=base,replaced=other,real_pad=arm=='bpe',
                             active=int(valid.sum()),pad=int((~valid).sum()),admit=gate)
            print(arm,'masked tail',checks[arm]['pad'],'OK')
    save(out/'pad-check.json',checks)


def cost(D0,p,e,v):
    return 6*D0*((12*D0+v)*p+2*e)


def crossing(raw,bpe,percent):
    """After cancellation of positive 6D, desired savings require slope*D >= intercept."""
    pr,er=raw
    pb,eb=bpe
    slope=12*((100-percent)*pr-100*pb)
    intercept=100*(1280*pb+2*eb)-(100-percent)*(256*pr+2*er)
    if slope<=0:
        # Here a reduction in paid length smaller than the target cannot cover the head.
        assert intercept>0
        return dict(slope=slope,intercept=intercept,root=None,min_even=None)
    n=2*max(1,-(-intercept//(2*slope)))
    def passes(d):
        return 100*cost(d,pb,eb,1280)<=(100-percent)*cost(d,pr,er,256)
    assert passes(n) and (n==2 or not passes(n-2))
    return dict(slope=slope,intercept=intercept,root=intercept/slope,min_even=n)


def receipt(path,job,d,mode):
    a=read(path)
    s=a['specs']
    arm=job['arm']
    assert a['executed'] and a['name']==job['name'] and a['arm']==arm and a['mode']==mode
    assert a['indices']==[int(job['left']),int(job['right'])] and a['active']==int(job['active'])
    assert np.isfinite(a['loss'])
    v=net.ARMS[arm]
    with patch.object(net,'D',d):
        assert s==net.paid(2,int(job['L']),v,mode)
    assert s['total']==cost(d,s['paid'],s['edges'],v)
    assert len(a['matmul'])==21
    for k in SECTIONS:
        ops=[m for m in a['matmul'] if m['section']==k]
        assert [m['phase'] for m in ops]==['forward','backward','backward']
        for m in ops:
            assert 6*int(np.prod(m['z']))*m['x'][-1]==3*m['flop']==s[k]
    assert a['params_bytes']==4*(12*d*d+15*d+(2*v+1)*d+v)
    for ph,peak in a['peaks'].items():
        assert peak['bytes']==sum(t['size'] for t in peak['tensors'])
        assert peak['bytes']==max(o['live'] for o in a['ops'] if o['phase']==ph)
    high=max(a['peaks'].values(),key=lambda x:x['bytes'])
    assert high['op'] in ('aten._log_softmax_backward_data.default','aten._softmax_backward_data.default')
    nclass=4 if high['op'].startswith('aten._log_softmax') else 1
    nattn=1 if nclass==4 else 3
    logits=[t for t in high['tensors'] if t['shape']==[s['paid'],v]]
    if mode=='global':
        assert len(logits)==nclass
        assert sum(t['shape']==[2,s['L'],s['L']] for t in high['tensors'])==nattn
    acts={}
    for layer,expected in [('_softmax',s['edges']),('_log_softmax',s['paid']*v),
                           ('gelu',s['paid']*4*d),('native_layer_norm',s['paid']*d*3)]:
        for phase in ('forward','backward'):
            op=layer+('' if phase=='forward' else '_backward'+('_data' if 'softmax' in layer else ''))
            cells=sum(int(np.prod(o['shapes'][0])) for o in a['ops'] if o['op']=='aten.'+op+'.default')
            assert cells==expected
            acts[f'{phase}_{layer.lstrip("_")}']=cells
    cm=nclass*s['logit_bytes']
    am=nattn*s['matrix_bytes']
    return dict(role=job['role'],name=a['name'],arm=arm,D=d,mode=mode,
                left=job['left'],right=job['right'],active=a['active'],pad=s['paid']-a['active'],
                **s,**acts,forward=a['peaks']['forward']['bytes'],backward=a['peaks']['backward']['bytes'],
                peak=high['bytes'],op=high['op'],classes=cm,attention=am,
                params=a['params_bytes'],other=high['bytes']-cm-am-a['params_bytes'],
                free=a['available_min'],rss=a['rss_sampled_max'],trunk=a['trunk_hash'],proof=sha(path))


def summary(rows,d,idx):
    a,b=rows['raw'],rows['bpe']
    def totals(group):
        cols=('active','paid','pad','edges','total','ideal',*SECTIONS,
              'forward_softmax','forward_log_softmax','forward_native_layer_norm','forward_gelu')
        t={k:sum(j[k] for j in group) for k in cols}
        mx=max(group,key=lambda j:j['peak'])
        t.update(peak=mx['peak'],op=mx['op'],name=mx['name'],params=mx['params'],
                 max_fwd=max(j['forward'] for j in group),max_bwd=max(j['backward'] for j in group),
                 peak_classes=mx['classes'],peak_attention=mx['attention'],peak_other=mx['other'],
                 class_peaks=sum('log_softmax' in j['op'] for j in group))
        return t
    ra,be=totals(a),totals(b)
    assert [j['name'] for j in a]==[j['name'] for j in b]
    samples=[np.array([j['total'] for j in group])[idx].sum(1) for group in (a,b)]
    q=np.quantile(1-samples[1]/samples[0],[.025,.975])
    linear=sum(ra[k]-be[k] for k in SECTIONS[:4])
    interactions=ra['av']+ra['qk']-be['av']-be['qk']
    head=be['head']-ra['head']
    assert linear+interactions-head==ra['total']-be['total']
    return dict(raw=ra,bpe=be,D=d,linear_saved=linear,pairs_saved=interactions,
                extra_head=head,net_saved=linear+interactions-head,saving=1-be['total']/ra['total'],
                ci=q.tolist(),ideal_saving=1-be['ideal']/ra['ideal'],peak_delta=be['peak']/ra['peak']-1,
                gate=be['total']*100<=95*ra['total'] and be['peak']<=ra['peak'],
                meets5=sum(y['total']*100<=95*x['total'] for x,y in zip(a,b)),
                meets0=sum(y['total']<=x['total'] for x,y in zip(a,b)),
                meets_mem=sum(y['peak']<=x['peak'] for x,y in zip(a,b)),
                both=sum(y['total']*100<=95*x['total'] and y['peak']<=x['peak'] for x,y in zip(a,b)))


def report(out):
    jobs=frozen(out)
    old=prior()
    new=dict(read(out/'first.json')['files']+read(out/'remaining.json')['files'])
    assert len(new)==100
    assert set(read(out/'pad-check.json'))==set(net.ARMS)
    imgs=csvrows(out/'images.csv')
    records=[]
    for j in jobs:
        name,arm=j['name'],j['arm']
        lengths=[int(imgs[int(j[col])][arm]) for col in ('left','right')]
        for d,mode in ((24,'global'),(24,'window'),(D,'global')):
            tag=f'{name}-{mode}-{arm}'
            path=(OLD if d==24 else out)/(tag+'.json')
            if d==D:
                assert read(out/f'guard-{tag}.json')['ok']
            trace=receipt(path,j,d,mode)
            assert trace['proof']==(new[tag] if d==D else old[name,mode,arm]['proof'])
            trace['ideal']=sum(cost(d,l,l*l if mode=='global' else ((l+255)//256)*256**2,
                                   trace['V']) for l in lengths)
            records.append(trace)
    assert len(records)==300
    for d in (24,D):
        assert len({j['trunk'] for j in records if j['D']==d})==1
    result={}
    pairs=[]
    for role,n in [('fit',40),('dev',10)]:
        idx=np.random.default_rng(131218).integers(n,size=(4096,n))
        results={}
        for d,mode in ((24,'global'),(24,'window'),(D,'global')):
            rows={a:[j for j in records if j['role']==role and j['arm']==a and
                              j['mode']==mode and j['D']==d] for a in net.ARMS}
            assert all(len(group)==n for group in rows.values())
            st=summary(rows,d,idx)
            results[f'{mode}{d}']=st
            for name,x,y in [('all',st['raw'],st['bpe'])]+[(u['name'],u,v) for u,v in zip(rows['raw'],rows['bpe'])]:
                pr=(x['paid'],x['edges'])
                pb=(y['paid'],y['edges'])
                pair=dict(role=role,name=name,D=d,mode=mode,raw=x['total'],bpe=y['total'],
                    saving=1-y['total']/x['total'],raw_peak=x['peak'],bpe_peak=y['peak'])
                for percent in (0,5):
                    boundary=crossing(pr,pb,percent)
                    for k,v in boundary.items():
                        pair[f'p{percent}_{k}']=v
                    assert (boundary['min_even'] is not None and boundary['min_even']<=d)==(
                        100*y['total']<=(100-percent)*x['total'])
                    if name=='all':
                        st[f'boundary{percent}']=boundary
                pairs.append(pair)
            if mode=='window':
                l={a:cost(D,st[a]['paid'],st[a]['edges'],net.ARMS[a]) for a in net.ARMS}
                results['window384_formula_only']=dict(**l,saving=1-l['bpe']/l['raw'])
        narrow,wide=results['global24'],results['global384']
        for k,mul in [('linear_saved',256),('pairs_saved',16),('extra_head',16)]:
            assert wide[k]==narrow[k]*mul
        for a in net.ARMS:
            assert wide[a]['edges']==narrow[a]['edges'] and wide[a]['paid']==narrow[a]['paid']
        result[role]=results
    write_rows(out/'traces.csv',records)
    write_rows(out/'paired.csv',pairs)
    ran=[j for j in records if j['D']==D]
    save(out/'summary.json',dict(panels=result,nominate=all(x['global384']['gate'] for x in result.values()),
         min_free=min(j['free'] for j in ran),max_rss=max(j['rss'] for j in ran),
         new=len(ran),prior=len(records)-len(ran),updates=0,formal=False))
    print('checked',len(ran),'actual wide batches and',len(records)-len(ran),'archived batches')


if __name__=='__main__':
    out,phase=setup()
    guard()
    {'prepare':prepare,'first':lambda p:run(p,True),'remaining':lambda p:run(p,False),
     'controls':pad_check,'report':report}[phase](out)
