"""CPU replication. Change only the initialization of the two tile denoisers."""
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
import torch

import cifar10_tile_flow as flow
from cifar10_tile_flow import (ARMS, t, net, old, sha, read, save, write, rows, guard, write_rows,
                               shared, qualify_lock, draw, book)

OLD=Path('tmp/2026-12-13-cifar-tile-flow/run-r01')
INIT=291204
DATA=291203
BASE_INIT=flow.make_model
HANDLERS={}


def initialized(arm,seed):
    # The historical constructor always resets to 291203. Replay layer initialization
    # in the exact same order, then share literal rows as in the original pair.
    m=net.Denoiser(ARMS[arm])
    torch.manual_seed(seed)
    for layer in m.children():
        layer.reset_parameters()
    if arm=='rect':
        raw=initialized('raw',seed)
        with torch.no_grad():
            for name,p in m.named_parameters():
                if name in ('embedding.weight','head.weight','head.bias'):
                    p[:256].copy_(raw.state_dict()[name][:256])
    return m


def make_model(arm):
    return initialized(arm,INIT)


def prepare(out):
    start=perf_counter()
    manifest=read(OLD.parent/'manifest.json')
    assert manifest['study_sha256']==sha(Path(flow.__file__))
    for name,(size,checksum) in manifest['objects'].items():
        obj=OLD.parent/name
        assert obj.stat().st_size==size and sha(obj)==checksum,name
    cfg=flow.lock(OLD)
    assert cfg['ready'] and len(cfg['roster'])==12 and len(set(cfg['identities']))==100
    assert [r['rgb'] for r in rows(flow.SRC/'real.csv')]==cfg['identities']
    assert all(v['ok'] for v in cfg['shape_gate'].values())
    oldinit=cfg.pop('init')
    hashes,initial={},{}
    for arm in ARMS:
        ref=BASE_INIT(arm)
        rep=initialized(arm,DATA)
        assert all(torch.equal(w,rep.state_dict()[k]) for k,w in ref.state_dict().items())
        assert shared(rep)==oldinit[arm]
        model=make_model(arm)
        assert shared(model)!=oldinit[arm]
        for name in ('qkv','project','expand','contract','embedding','head'):
            assert not torch.equal(getattr(model,name).weight,getattr(rep,name).weight)
        initial[arm]=shared(model)
        p=out/f'init-{arm}.pt'
        with p.open('xb') as file:
            torch.save(dict(model=model.state_dict(),seed=INIT,updates=0),file)
        hashes[arm]=sha(p)
    assert initial['raw']==initial['rect']
    write(out/'shape.csv',(OLD/'shape.csv').read_bytes())
    (out/'states').mkdir()
    for j in rows(out/'shape.csv'):
        write(out/j['file'],(OLD/j['file']).read_bytes())
        orig=flow.materialize(out,j)
        fresh=flow.plan_batch(int(j['step']),[int(j['i']),int(j['j'])],j['arm'],book(j['arm']))
        for a,b in zip(orig,fresh,strict=True):
            assert a.keys()==b.keys()
            for key in a:
                np.testing.assert_array_equal(a[key],b[key],strict=True)
    cfg.update(init=initial,network_seed=INIT,data_seed=DATA,initial_files=hashes,
               source_sha=sha(Path(flow.__file__)),old_lock=sha(OLD/'lock.json'),init_protocol=sha(out.parent/'initial.md'),
               support_protocol=sha(out.parent/'support.md'),protocol=sha(out.parent/'protocol.md'),
               prepare_s=perf_counter()-start)
    save(out/'lock.json',cfg)
    print('Original snapshot verified, common initialization',initial,'same inputs',cfg['states'])


def check(out):
    cfg=flow.lock(out)
    assert (cfg['network_seed'],cfg['data_seed'])==(INIT,DATA)
    assert cfg['source_sha']==sha(Path(flow.__file__)) and cfg['old_lock']==sha(OLD/'lock.json')
    assert cfg['init_protocol']==sha(out.parent/'initial.md') and cfg['support_protocol']==sha(out.parent/'support.md')
    for arm in ARMS:
        assert sha(out/f'init-{arm}.pt')==cfg['initial_files'][arm]
        start=torch.load(out/f'init-{arm}.pt',map_location='cpu',weights_only=True)
        assert start['seed']==INIT and start['updates']==0
        assert all(torch.equal(p,start['model'][k]) for k,p in make_model(arm).state_dict().items())
    return cfg


def train(out):
    assert read(out/'initial.json')['completed']==24
    # The original function writes SEED as checkpoint metadata. The only
    # training inputs are already materialized at the original data seed.
    flow.SEED=INIT
    try:
        flow.train(out)
    finally:
        flow.SEED=DATA


def initial(out):
    cfg=qualify_lock(out)
    assert not (out/'training.json').exists() and not (out/'score.json').exists()
    protocol=sha(out.parent/'initial.md')
    roster=cfg['roster']
    folder=out/'initial-panel'
    folder.mkdir()
    models={arm:(make_model(arm).eval(),book(arm)) for arm in ARMS}
    qual=read(out/'qualification.json')['traces']
    for arm,(model,assets) in models.items():
        assert shared(model)==cfg['init'][arm]
        spec=qual[arm]['initial_draw']
        wire=(out/f'pre-{arm}.wire').read_bytes()
        assert hashlib.sha256(wire).hexdigest()==spec['wire']
        rgb=t.image(wire) if arm=='raw' else t.decode(wire,*assets[:2])[0]
        assert net.digest(rgb)==spec['rgb'] and spec['identity']==roster[0]['identity']
        for ext,buf in [('wire',wire),('rgb',rgb.tobytes()),('npz',(out/f'pre-{arm}.npz').read_bytes())]:
            write(folder/f'00-{arm}.{ext}',buf)
        save(folder/f'00-{arm}.json',spec)
    allowed,access=old.guard_files(t.DRAW)
    allowed.clear()
    for i,key in enumerate(roster[1:],1):
        for arm in (('raw','rect') if i%2==0 else ('rect','raw')):
            guard()
            tag=f'{i:02d}-{arm}'
            try:
                entry,proof,wire,rgb=draw(*models[arm],arm,key)
                assert entry['nfe']==16 and not access
                write(folder/(tag+'.wire'),wire)
                write(folder/(tag+'.rgb'),rgb.tobytes())
                with (folder/(tag+'.npz')).open('xb') as fp:
                    np.savez_compressed(fp,**proof)
                save(folder/(tag+'.json'),entry)
                print(tag,entry['n'],flush=True)
            except Exception as exc:
                save(out/'initial-panel-incomplete.json',dict(failed=tag,error=repr(exc)))
                raise
    save(out/'initial.json',dict(protocol=protocol,expected=24,reused=2,completed=24,failed=0,
                                 reads=list(access),trained=False,formal=False))


def interval(point,draws):
    return (2*point-np.quantile(draws,[.975,.025])).tolist()


def effects(out):
    """Keep resampling paired across model state, arm and initialization."""
    from cifar10_fm_hilbert_rgb import mmd,kernel,sampled_effect
    baseline=flow.lock(OLD)
    cfg=flow.lock(out)
    for key in ('roster','identities','plan','assets','prior','states','shape_gate'):
        assert baseline[key]==cfg[key],key
    refs={}
    contrasts=[]
    results={}
    for seed,directory in [(DATA,OLD),(INIT,out)]:
        before=read(directory/'initial-score.json')
        after=read(directory/'score.json')
        with np.load(directory/'features.npz') as z:
            data=dict(z)
        with np.load(directory/'initial-features.npz') as z:
            pre=dict(z)
        if not refs:
            refs={key:data[key] for key in ('gw','rw','labels','ref')}
        for key,a in refs.items():
            np.testing.assert_array_equal(data[key],a)
        ref=refs['ref']
        pair=np.arange(12)
        def changes(ids,targets):
            return [float(mmd(data[arm][ids],targets)-mmd(pre[arm][ids],targets)) for arm in ARMS]
        point=changes(pair,ref)
        delta=point[1]-point[0]
        np.testing.assert_allclose(delta,before['change'],atol=2e-12,rtol=0)
        # Keep the same slots for each state. The reference-only component cancels.
        noise=[]
        for arm in ARMS:
            a,b=data[arm],pre[arm]
            noise.append(sampled_effect(kernel(a,a)-kernel(b,b),kernel(a,ref)-kernel(b,ref),
                                        refs['gw'],refs['rw']))
        samples=noise[1]-noise[0]
        np.testing.assert_allclose(samples,pre['interaction'],rtol=0,atol=2e-12)
        drops=[changes(np.delete(pair,i),ref) for i in pair]
        classes=[changes(pair,ref[refs['labels']!=j]) for j in range(10)]
        row=dict(seed=seed,initial=before['scores'],trained=after['scores'],base_gap=before['gap'],
                 gap=after['effect'],base95=before['gap95'],gap95=after['basic95'],
                 coverage={a:[before['coverage'][a]['covered'],after['coverage'][a]['covered']] for a in ARMS},
                 original_gates=after['gates'],raw_change=point[0],rect_change=point[1],
                 raw95=interval(point[0],noise[0]),rect95=interval(point[1],noise[1]),
                 interaction=delta,interaction95=interval(delta,samples),
                 leave_id=[v-u for u,v in drops],leave_class=[v-u for u,v in classes])
        results[str(seed)]=row
        contrasts.append(samples)
    pooled=np.mean(contrasts,axis=0)
    mean=float(np.mean([a['interaction'] for a in results.values()]))
    ci=interval(mean,pooled)
    gates=dict(old=all(all(e['original_gates'].values()) for e in results.values()),
               negative=all(e['interaction']<0 for e in results.values()),
               minimum=mean<=-.1,above_noise=ci[1]<0)
    net.archive(out/'shared-draws.npz',dict(first=contrasts[0],second=contrasts[1],paired_mean=pooled,
                gw=refs['gw'],rw=refs['rw']))
    result=dict(per_seed=results,interaction=mean,basic95=ci,gates=gates,learning=all(gates.values()),
                draws=sha(out/'shared-draws.npz'),formal=False,paired=12,reference=20)
    for key in ('leave_id','leave_class'):
        result[key]=np.mean([v[key] for v in results.values()],axis=0).tolist()
    save(out/'effects.json',result)
    print('paired interaction',mean,ci,gates)


def factor(p,valid,targets):
    """Use the original legal normalization, then condition within the two token groups."""
    assert p.ndim==2 and p.shape==valid.shape and p.shape[1]==1280
    assert valid[:,:256].all() and valid[np.arange(len(p)),targets].all()
    assert np.isfinite(p).all() and (p[valid]>0).all() and not p[~valid].any()
    group=np.column_stack((p[:,:256].sum(1),p[:,256:].sum(1)))
    np.testing.assert_allclose(group.sum(1),1,atol=2e-13,rtol=0)
    assert np.array_equal(group[:,1]>0,valid[:,256:].any(1))
    conditional=np.zeros_like(p)
    for j,start in enumerate((0,256)):
        end=(256,1280)[j]
        mass=group[:,j:j+1]
        np.divide(p[:,start:end],mass,out=conditional[:,start:end],where=mass>0)
    return group,conditional


def combine(group,conditional,valid,targets):
    scores=conditional.copy()
    scores[:,:256]*=group[:,:1]
    scores[:,256:]*=group[:,1:]
    np.testing.assert_allclose(scores.sum(1),1,atol=2e-13,rtol=0)
    np.testing.assert_allclose(scores[:,256:].sum(1),group[:,1],atol=2e-13,rtol=0)
    assert not scores[~valid].any() and (scores[valid]>0).all()
    rows_=np.arange(len(targets))
    return -np.log(scores[rows_,targets])


def group_stats(a):
    cols=('base','new_group','new_inside','final')
    loss={c:float(a[c].sum()) for c in cols}
    loss['group_delta']=loss['new_group']-loss['base']
    loss['inside_delta']=loss['new_inside']-loss['base']
    loss['total_delta']=loss['final']-loss['base']
    assert abs(loss['total_delta']-loss['inside_delta']-loss['group_delta'])<2e-9
    n=len(a['target'])
    return dict(n=n,bytes=int(a['width'].sum()),multi=int((a['target']>=256).sum()),
                p0=float(a['p0'].sum()),p1=float(a['p1'].sum()),**loss)


@torch.no_grad()
def groups(out):
    original=read(OLD/'support.json')['arms']['rect']
    other=read(out/'support.json')['arms']['rect']
    assert any(abs(z['merge_fraction']['trained']-z['observed_fraction'])>=.10 for z in (original,other))
    cfg=flow.lock(out)
    assert cfg['states']==flow.lock(OLD)['states']
    assets=book('rect')
    widths=np.array([len(t[2]) for t in assets[0]],'u1')
    assert np.all(widths[:256]==1) and np.all(widths[256:]>1)
    summary={}
    for seed,directory in ((DATA,OLD),(INIT,out)):
        meta=read(directory/'training.json')['arms']['rect']
        assert sha(directory/'rect.pt')==meta['sha256']
        ckpt=torch.load(directory/'rect.pt',map_location='cpu',weights_only=True)
        assert ckpt['seed']==seed and ckpt['updates']==13 and ckpt['work']==cfg['plan']['rect']['train']
        init=initialized('rect',seed).eval()
        assert shared(init)==ckpt['initial']
        trained=initialized('rect',seed).eval()
        trained.load_state_dict(ckpt['model'])
        evidence=read(directory/'support.json')
        assert evidence['csv']==sha(directory/'support.csv')
        prior={(int(z['i']),int(z['k'])):z for z in rows(directory/'support.csv') if z['arm']=='rect'}
        assert len(prior)==320
        pieces=[]
        cost=0
        for pair in rows(out/'shape.csv'):
            if pair['role']!='dev' or pair['arm']!='rect':
                continue
            ids=[int(pair[q]) for q in ('i','j')]
            orig=flow.materialize(out,pair)
            seeds=[int(z['seed']) for z in orig]
            clean=[flow.source(i,'rect',assets) for i in ids]
            for k in range(16):
                ex=[flow.supervised(g,k,s,assets) for g,s in zip(clean,seeds,strict=True)]
                batch=flow.tensors(ex,1280)
                n=batch[0].size(1)
                flow.safety(n,2,1280)
                prob=[]
                for name,model in [('initial',init),('trained',trained)]:
                    ledger=net.Ledger()
                    with ledger:
                        logits=flow.forward(model,*batch)
                    fee=flow.executed(ledger,2,n,1280,False)
                    cost+=fee['work']
                    selected=[]
                    for b,z in enumerate(ex):
                        q,y,m=z['targets'].T
                        check=prior[ids[b],k]
                        assert net.digest(logits[b].numpy())==check[name+'_hash']
                        assert int(check['padded'])==n and int(check['seed'])==seeds[b]
                        legal=assets[2][m]
                        p=logits[b,q].double().masked_fill(~torch.from_numpy(legal),-torch.inf).log_softmax(1).numpy()
                        selected.append(np.exp(p))
                    prob.append(selected)
                    del ledger,logits
                for b,z in enumerate(ex):
                    q,y,m=z['targets'].T
                    ok=assets[2][m]
                    a0,b0=factor(prob[0][b],ok,y)
                    a1,b1=factor(prob[1][b],ok,y)
                    stats=dict(i=np.full(len(y),ids[b],'u1'),k=np.full(len(y),k,'u1'),
                      anchor=z['pos'][q],target=y,mask=m,width=widths[y],p0=a0[:,1],p1=a1[:,1],
                      base=combine(a0,b0,ok,y),new_group=combine(a1,b0,ok,y),
                      new_inside=combine(a0,b1,ok,y),final=combine(a1,b1,ok,y))
                    label=(y>=256).astype(int)
                    idx=np.arange(len(y))
                    group_diff=np.log(a0[idx,label])-np.log(a1[idx,label])
                    np.testing.assert_allclose(stats['new_group']-stats['base'],group_diff,atol=1e-12,rtol=0)
                    assert np.all(np.abs(stats['new_inside']+stats['new_group']-stats['base']-stats['final'])<1e-12)
                    row=prior[ids[b],k]
                    for c,key in [('base','initial_nll'),('final','trained_nll'),('p0','initial_merge'),('p1','trained_merge')]:
                        assert abs(stats[c].sum()-float(row[key]))<1e-9
                    pieces.append(stats)
            print(seed,ids,'full output and label probabilities matched',flush=True)
        a={j:np.concatenate([p[j] for p in pieces]) for j in pieces[0]}
        assert sum(map(int,a['width']))==20*3072
        assert cost==evidence['arms']['rect']['diagnostic_flop']
        net.archive(out/f'groups-{seed}.npz',a)
        cuts=[]
        for key,x in [('i',a['i']),('mask',a['mask']),('merged',(a['target']>=256).astype(int)),('k',a['k'])]:
            for v in np.unique(x):
                part=group_stats({c:s[x==v] for c,s in a.items()})
                cuts.append(dict(split=key,value=int(v),**part))
                if key=='i':
                    assert part['bytes']==3072
        write_rows(out/f'groups-{seed}.csv',cuts)
        summary[str(seed)]=dict(**group_stats(a),readout_work=cost,
            words=sha(out/f'groups-{seed}.npz'),by_set=sha(out/f'groups-{seed}.csv'))
    save(out/'groups.json',dict(per_seed=summary,formal=False,protocol=cfg['support_protocol']))
    print(summary)


def receipts(out):
    """Reconcile each terminal wire, charges and timing with the audited matrices."""
    from PIL import Image
    review=[]
    training=[]
    totals=[]
    roster=flow.lock(out)['roster']
    html=['<meta charset="utf-8"><title>8×8 分区 · 双初始化</title>',
          '<style>body{font-family:sans-serif;color:#17202a;max-width:1140px;margin:2rem auto}',
          'img{width:112px;image-rendering:pixelated}td,th{text-align:center;padding:4px}',
          'tr:nth-child(even){background:#eef2f6}th{position:sticky;top:0;background:#e2e8f0}',
          'td:nth-child(6){border-left:3px solid white}</style>',
          '<h2>同一 12 对工程身份 · 原始 32×32 RGB8</h2>',
          '<p>两组初始化均保留已有词典与噪声先验。点图查看原件。每列以初始化编号和更新数标识。</p>',
          '<table><tr><th>身份</th>']
    columns=[]
    for seed,root in [(DATA,OLD),(INIT,out)]:
        plan=flow.lock(root)
        assert plan['roster']==roster
        logs=read(root/'training.json')['arms']
        main=read(root/'cost.json')['arms']
        init=read(root/'initial-score.json')
        for arm,v in ARMS.items():
            trained=logs[arm]
            trace=trained['trace']
            assert len(trace)==plan['plan'][arm]['steps'] and trained['steps']==len(trace)
            traincost=sum(x['work'] for x in trace)
            assert traincost==main[arm]['train']==trained['work']
            assert abs(traincost/flow.TARGET-1)<=.05 and abs(traincost-flow.TARGET)<abs(
                    traincost+plan['plan'][arm]['next']-flow.TARGET)
            for i,x in enumerate(trace):
                other=read(OLD/'training.json')['arms'][arm]['trace'][i]
                for key in ('pair','k','proof','state','work','head','targets','queries','active','paid','matrices'):
                    assert other[key]==x[key],key
                assert x['proof']==sha(root/x['state'])
                assert len(x['matrices'])==21 and sum(m['flop'] for m in x['matrices'])==x['work']
            tr={k:sum(x[k] for x in trace) for k in ('work','head','paid','active','queries','targets','fwd')}
            training.append(dict(seed=seed,arm=arm,steps=len(trace),train_s=trained['seconds'],peak=trained['peak'],
                                 rss=max(x['rss'] for x in trace),**tr))
            for phase,folder in [('initial','initial-panel'),('trained','panel')]:
                steps=0 if phase=='initial' else len(trace)
                columns.append((root,folder,arm))
                label='原字节' if arm=='raw' else '矩形词'
                html.append(f'<th>{seed}<br>{label} · {steps} 步</th>')
                rec=[]
                for i,key in enumerate(roster):
                    p=root/folder/f'{i:02d}-{arm}'
                    spec=read(p.with_suffix('.json'))
                    wire=p.with_suffix('.wire').read_bytes()
                    rgb=p.with_suffix('.rgb').read_bytes()
                    calls=spec['calls']
                    assert spec['nfe']==len(calls)==16 and all(spec[k]==v for k,v in key.items())
                    assert len(rgb)==3072 and sha(p.with_suffix('.rgb'))==spec['rgb']
                    assert sha(p.with_suffix('.wire'))==spec['wire']
                    with Image.open(p.with_suffix('.png')) as im:
                        assert im.mode=='RGB' and im.size==(32,32) and im.tobytes()==rgb
                    assert (t.image(wire) if arm=='raw' else t.decode(wire,*book(arm)[:2])[0]).tobytes()==rgb
                    for k,call in enumerate(calls):
                        assert call['k']==k and len(call['matrices'])==7
                        assert sum(m['flop'] for m in call['matrices'])==call['work']
                        assert net.paid(1,call['paid'],v,'global')['total']==call['work']*3
                        assert call['committed']==sum(call['live'])
                    paid={k:sum(q[k] for q in calls) for k in ('work','head','paid','queries','committed',
                                                              'noise_s','network_s','control_s')}
                    assert paid['work']==spec['work'] and paid['head']==spec['head']
                    assert paid['committed']==spec['n'] and sum(calls[-1]['lens'])==spec['n']
                    assert len(wire)==(3072 if arm=='raw' else 14+(11*spec['n']+7)//8)
                    item=dict(seed=seed,arm=arm,phase=phase,identity=key['identity'],rgb_hash=spec['rgb'],
                              wire_hash=spec['wire'],wire_bytes=len(wire),nfe=len(calls),logits=paid['paid']*v,
                              rounds=sum(len(c['live']) for c in calls),aux_draws=16*3072,
                              peak=spec['peak'],rss=max(c['rss'] for c in calls),
                              request_s=spec['request_s'],decode_s=spec['decode_s'],**paid)
                    rec.append(item)
                    review.append(item)
                total={k:sum(z[k] for z in rec) for k in ('wire_bytes','nfe','logits','rounds','aux_draws','work',
                   'head','paid','queries','committed','noise_s','network_s','control_s','request_s','decode_s')}
                assert total['work']==(init['work'][arm] if not steps else main[arm]['generation']['work'])
                totals.append(dict(seed=seed,arm=arm,phase=phase,updates=steps,train=traincost if steps else 0,
                     combined=total['work']+(traincost if steps else 0),peak=max(z['peak'] for z in rec),
                     rss=max(z['rss'] for z in rec),dictionary=4232 if arm=='rect' else 0,**total))
    for i,key in enumerate(roster):
        html.append('<tr><td>'+key['identity']+'</td>')
        for root,folder,arm in columns:
            base=('../../'+OLD.parent.name+'/run-r01/') if root==OLD else ''
            path=base+folder+f'/{i:02d}-{arm}.png'
            assert (out/path).is_file()
            html.append(f'<td><a href="{path}"><img src="{path}" alt="{arm}-{i}"></a></td>')
        html.append('</tr>')
    flow.write(out/'both.html',(''.join(html)+'</table>').encode())
    write_rows(out/'requests.csv',review)
    write_rows(out/'bills.csv',totals)
    write_rows(out/'optimization.csv',training)
    print(len(review),'requests',sum(x['nfe'] for x in review),'forwards')


def exact_variances(a,c,classes):
    """Variance under the registered resampling law, not between-training variability."""
    n,m=c.shape
    assert a.shape==(n,n) and len(classes)==m
    cross=c.mean(1)
    h=(a+a.T)*.5-cross[:,None]-cross[None,:]
    main=h.mean(1)-h.mean()
    residual=h-h.mean()-main[:,None]-main[None,:]
    vg=4*np.mean(main**2)/n+2*np.mean(residual**2)/(n*(n-1))
    vr=vi=0.
    for label in np.unique(classes):
        part=c[:,classes==label]
        d=part-part.mean(1,keepdims=True)
        col=d.mean(0,keepdims=True)
        vr+=4*d.shape[1]*np.mean(col**2)/m**2
        vi+=4*d.shape[1]*np.mean((d-col)**2)/(m*m*n)
    total=vg+vr+vi
    return dict(mean=float(h.mean()),point=float((h.sum()-np.trace(h))/(n*(n-1))),
                generator=float(vg),reference=float(vr),interaction=float(vi),
                total=float(total),sd=float(np.sqrt(total)))


def moment_test():
    from itertools import product
    a=np.array([[3,1,-1],[1,-6,2],[-1,2,5]],float)
    c=np.array([[3,0,-2,6],[1,3,8,4],[-3,1,4,6]],float)
    labels=np.repeat([0,1],2)
    gen=list(product(range(3),repeat=3))
    refs=list(product(range(2),range(2),range(2,4),range(2,4)))
    y=np.zeros((len(gen),len(refs)))
    for i,g in enumerate(gen):
        for j,r in enumerate(refs):
            y[i,j]=np.mean([a[g[u],g[v]] for u,v in ((0,1),(0,2),(1,2))])-2*c[np.ix_(g,r)].mean()
    result=exact_variances(a,c,labels)
    for key,true in [('mean',y.mean()),('total',y.var()),('generator',y.mean(1).var()),
                  ('reference',y.mean(0).var()),
                  ('interaction',(y-y.mean(1,keepdims=True)-y.mean(0,keepdims=True)).var())]:
        np.testing.assert_allclose(true,result[key],rtol=0,atol=1e-13)
    return dict(enumerated=y.size,**result)


def precision(out):
    def gram(a,b):
        return (1+a@b.T/a.shape[1])**3
    contrasts=[]
    for directory in [OLD,out]:
        with np.load(directory/'initial-features.npz') as before,np.load(directory/'features.npz') as after:
            y=after['ref']
            labels=after['labels']
            a,c=0.,0.
            for features,sign in [(after,1),(before,-1)]:
                x,z=features['rect'],features['raw']
                a+=sign*(gram(x,x)-gram(z,z))
                c+=sign*(gram(x,y)-gram(z,y))
            contrasts.append((a,c))
    meta=read(out/'effects.json')
    result={}
    with np.load(out/'shared-draws.npz') as record:
        gw,rw=record['gw'],record['rw']
        for key,(a,c),value in zip(['first','second','paired_mean'],[
             *contrasts,tuple((x+y)/2 for x,y in zip(*contrasts))],
             [meta['per_seed'][str(s)] for s in [DATA,INIT]]+[meta],strict=True):
            q=exact_variances(a,c,labels)
            n=len(a)
            empirical=record[key]
            rebuilt=((gw@a*gw).sum(1)-gw@a.diagonal())/(n*(n-1))-2*(gw@c*rw).sum(1)/(n*len(labels))
            np.testing.assert_allclose(empirical,rebuilt,rtol=0,atol=1e-11)
            assert abs(q['point']-value['interaction'])<1e-11
            result[key]=dict(**q,empirical_sd=float(empirical.std()),empirical_mean=float(empirical.mean()),
                             generator_share=q['generator']/q['total'])
    save(out/'precision.json',dict(fixture=moment_test(),values=result,posthoc=True,primary_unchanged=True))
    print(result)


def strata(out):
    """Descriptive check of the recorded targets at fixed image and legal support."""
    path=read(out/'groups.json')
    summary={}
    bin_rows=[]
    match=[]
    image_rows=[]
    support=np.asarray(read(out/'support.json')['arms']['rect']['labels'])
    assert np.array_equal(support,read(OLD/'support.json')['arms']['rect']['labels'])
    for seed in (DATA,INIT):
        p=out/f'groups-{seed}.npz'
        assert sha(p)==path['per_seed'][str(seed)]['words']
        with np.load(p) as archive:
            a=dict(archive)
        i=a['i']
        y=a['target']
        mask=a['mask']
        multi=y>=256
        observed=support[y]>0
        if seed==DATA:
            baseline={k:a[k] for k in ('i','k','anchor','target','mask','width')}
        else:
            assert all(np.array_equal(v,a[k]) for k,v in baseline.items())
        assert not np.any((mask==1)&multi)
        assert not np.any((mask==1)&((a['p0']!=0)|(a['p1']!=0)))
        diff=a['p1']-a['p0']
        def stats(select):
            assert select.any()
            res=group_stats({k:z[select] for k,z in a.items()})
            return dict(**res,decreased=int(np.sum(diff[select]<0)),
                        increased=int(np.sum(diff[select]>0)),unchanged=int(np.sum(diff[select]==0)))
        for is_multi in (False,True):
            for seen in (False,True):
                sel=(multi==is_multi)&(observed==seen)
                if sel.any():
                    bin_rows.append(dict(seed=seed,multi_label=is_multi,seen_positive=seen,**stats(sel)))
        by_image=[]
        for image in np.unique(i):
            valid=[]
            for code in np.unique(mask):
                sel=(i==image)&(mask==code)
                if not sel.any():
                    continue
                rec=dict(seed=seed,i=int(image),mask=int(code),literal=int(sum(sel&~multi)),
                         multi=int(sum(sel&multi)),eligible=bool((sel&multi).any() and (sel&~multi).any()))
                if rec['eligible']:
                    for key in ('p0','p1'):
                        rec[key]=float(a[key][sel&multi].mean()-a[key][sel&~multi].mean())
                    rec['delta']=rec['p1']-rec['p0']
                    valid.append(rec)
                else:
                    rec.update(p0='',p1='',delta='')
                match.append(rec)
            assert valid
            counts=[q['multi'] for q in valid]
            rec={key:float(np.average([q[key] for q in valid],weights=counts))
                 for key in ('p0','p1','delta')}
            by_image.append(rec)
            for flag in (False,True):
                image_rows.append(dict(seed=seed,i=int(image),multi_label=flag,
                      matched_multi=sum(counts),matched_change=rec['delta'],**stats((i==image)&(multi==flag))))
        eligible=[q for q in match if q['seed']==seed and q['eligible']]
        summary[str(seed)]=dict(
            matched_cells=len(eligible),cells=sum(q['seed']==seed for q in match),
            literal=sum(q['literal'] for q in eligible),multi=sum(q['multi'] for q in eligible),
            per_image_mean={k:float(np.mean([q[k] for q in by_image])) for k in ('p0','p1','delta')},
            contrast_widened=sum(q['delta']>0 for q in by_image),
            by_target=[stats(multi==flag) for flag in (False,True)])
    write_rows(out/'exposure.csv',bin_rows)
    write_rows(out/'mask-pairs.csv',match)
    write_rows(out/'per-image-group.csv',image_rows)
    save(out/'strata.json',dict(values=summary,posthoc=True,protocol=sha(out.parent/'precision.md')))
    print(summary)


def fixed_lengths(out):
    """Separate row-dependent cost, head premium and padding with real observed shapes."""
    d=24
    def parts(n):
        return np.array([12*2*n*d*d,4*n*n*d,2*n*d*256,2*n*d*(1280-256)],dtype=np.int64)
    def account_row(lens,work,raw,case,seed):
        # Each n denotes one billed B1 row span or one B2 member at the pair maximum.
        l=np.array(lens,dtype=np.int64)
        linear,attn,base,premium=map(int,parts(l).sum(1))
        assert linear+attn+base+premium==work
        assert len(l)*sum(parts(3072)[:3])==raw
        return dict(seed=seed,case=case,image_steps=len(l),paid=int(l.sum()),
            linear=linear,attn=attn,head_at_256=base,head_premium=premium,
            gross_row_saving=raw-linear-attn-base,net_saving=raw-work,raw=raw,rect=work,
            net_pct=100*(1-work/raw))
    results=[]
    fixture=[]
    for seed,directory in [(DATA,OLD),(INIT,out)]:
        data=rows(directory/'support.csv')
        reference=[q for q in data if q['arm']=='rect']
        raw=[q for q in data if q['arm']=='raw']
        assert len(reference)==len(raw)==320
        for a,b in zip(reference,raw,strict=True):
            assert all(a[key]==b[key] for key in ('i','k','pair','seed'))
            assert b['n']==b['padded']=='3072'
        for key,amount,case in [('padded','b2_half','observed_reference_B2'),('n','b1_formula','reference_B1_shape')]:
            results.append(account_row([int(z[key]) for z in reference],
                sum(int(z[amount]) for z in reference),sum(int(z[amount]) for z in raw),case,seed))
        for panel in ('initial-panel','panel'):
            rect=[]
            anchor=[]
            for i in range(12):
                a,b=[read(directory/panel/f'{i:02d}-{arm}.json') for arm in ('raw','rect')]
                for k,(raw_call,rect_call) in enumerate(zip(a['calls'],b['calls'],strict=True)):
                    assert raw_call['k']==rect_call['k']==k
                    anchor.append(raw_call)
                    rect.append(rect_call)
                    fixture.append(dict(seed=seed,panel=panel,i=i,k=k,
                                **{p:rect_call[p] for p in ('paid','work','head','committed','queries')}))
            results.append(account_row([z['paid'] for z in rect],sum(z['work'] for z in rect),
                           sum(z['work'] for z in anchor),panel,seed))
    for i in (0,1):
        assert all(results[i][key]==results[i+4][key] for key in results[i] if key!='seed')
    write_rows(out/'length-bills.csv',results)
    write_rows(out/'shape-history.csv',fixture)
    print([(x['seed'],x['case'],x['net_pct']) for x in results])


def gallery(out):
    """Self-contained reader for all RGB8 originals. No image transformations."""
    from base64 import b64encode,b64decode
    from html import escape
    from io import BytesIO
    from PIL import Image
    scores=read(out/'effects.json')
    roster=flow.lock(out)['roster']
    req={(int(x['seed']),x['arm'],x['phase'],x['identity']):x for x in rows(out/'requests.csv')}
    assert len(req)==96
    head="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>分区矩形词｜同一批图在训练前后</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#122939;background:#f6f6f2;margin:0}
main{max-width:1080px;margin:auto;padding:3rem 4vw}h1{font-size:clamp(25px,4vw,38px);margin:.45em 0;line-height:1.25}
h2{font-size:21px;margin:2em 0 .4em}.eyebrow{font-size:13px;font-weight:bold;color:#006858;letter-spacing:.12em}
p{max-width:770px;margin:.65em 0}article{margin:1.2em 0;padding:1em 1.5em;background:white;border:1px solid #ccd6d5}
a{color:#085f7f}a:hover{text-decoration-thickness:2px}small{font-size:13px;color:#435460}
.line{display:grid;grid-template-columns:88px 1fr 245px;gap:12px;padding:.55em 0;align-items:center;font-variant-numeric:tabular-nums}
.band{position:relative;height:26px;background:linear-gradient(to right,#e4f2ec 66.666%,#f8efeb 66.666%)}
.band:after{content:"";position:absolute;left:66.666%;width:1px;height:100%;background:#374b5c}
.ci{height:3px;position:absolute;top:12px;background:#0d6b60}.dot{height:13px;width:13px;background:#0d6b60;position:absolute;top:7px;transform:translateX(-50%);border-radius:50%}
.num{text-align:right;font:14px/1.5 Consolas,monospace}.nav{display:flex;flex-wrap:wrap;gap:.4em}
.nav a{background:#e1ebeb;padding:5px 12px;text-decoration:none;font-size:14px}
.cases{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}
figure{margin:0}figcaption{font-size:14px}img{display:block;width:min(100%,192px);height:auto;image-rendering:pixelated;margin:.5rem 0}
.seed{font-weight:bold;border-top:1px solid #e4e8e9;margin:.8em 0;padding-top:.8em}h3{margin:0 0 .3em}
input{accent-color:#0d6b60}#first:checked~article .second,#second:checked~article .first{display:none}
label{font-size:14px;margin-right:12px}summary{cursor:pointer;color:#074f4e}
@media(max-width:640px){article{padding:1rem}.cases{grid-template-columns:repeat(2,1fr)}
.line{grid-template-columns:72px 1fr;gap:3px}.num{grid-column:2}main{padding:1.5rem 4vw}}
</style><main id="top"><div class="eyebrow">MBPE　/　CIFAR-10　/　已见开发面板</div>
<h1>矩形词的分数优势有多少来自训练？</h1>"""
    parts=[head]
    if not scores['learning']:
        parts.append('<p>两次训练的增量未通过联合判据。初始网络已使用拟合侧词典与噪声先验。原始 RGB8 的最近参考覆盖见下表。</p>')
    parts.append('<article><b>训练后相对分差 − 零更新相对分差</b><p><small>负数表示矩形词相对改善。线为固定身份与共享参考的 95% 配对区间，竖线为零。横轴从 −2 到 +1。</small></p>')
    for name,rec in list(scores['per_seed'].items())+[('等权',scores)]:
        x=rec['interaction']
        lo,hi=rec['basic95'] if name=='等权' else rec['interaction95']
        if -2<=lo<=x<=hi<=1:
            bar=f'<div class="band"><i class="ci" style="left:{(lo+2)*100/3}%;width:{(hi-lo)*100/3}%"></i><i class="dot" style="left:{(x+2)*100/3}%"></i></div>'
        else:
            bar='<span>区间超出绘图区</span>'
        parts.append(f'<div class="line"><b>{name}</b>{bar}<div class="num">{x:+.3f} [{lo:+.3f}, {hi:+.3f}]</div></div>')
    parts.append('<small>两次初始化共用 12 对身份和同一组 20 张已见参考。该区间不表示训练重复的总体波动。</small></article>')
    parts.append('<h2>每列都从噪声生成，按同一身份排列</h2><p>选择初始化后查看整张 32×32 原图。图下注明请求的实际词数与矩阵乘量。四格 MMD² 和覆盖是整组读数。样张没有经过滤波或增强。</p>')
    parts.append('<p class="nav">'+''.join(f'<a href="#ex{i}">{i:02d}</a>' for i in range(12))+'</p>')
    for key,name in [('all','两个初始化'),('first','291203'),('second','291204')]:
        checked='checked' if key=='all' else ''
        parts.append(f'<input type="radio" name="seed" id="{key}" {checked}><label for="{key}">{name}</label>')
    for i,key in enumerate(roster):
        identity=key['identity']
        parts.append(f'<article id="ex{i}"><h3>{escape(identity)}</h3>')
        for seed,directory,tab in [(DATA,OLD,'first'),(INIT,out,'second')]:
            q=scores['per_seed'][str(seed)]
            parts.append(f'<section class="{tab}"><div class="seed">初始化 {seed}</div><div class="cases">')
            for arm in ARMS:
                for j,(phase,folder) in enumerate([('initial','initial-panel'),('trained','panel')]):
                    rec=req[seed,arm,phase,identity]
                    label=('原字节' if arm=='raw' else '矩形词')+(' · 零更新' if not j else ' · 已训练')
                    b64=b64encode((directory/folder/f'{i:02d}-{arm}.png').read_bytes()).decode()
                    with Image.open(BytesIO(b64decode(b64))) as im:
                        assert im.mode=='RGB' and net.digest(np.asarray(im))==rec['rgb_hash']
                    n=rec['committed']
                    work=int(rec['work'])/1.e9
                    score=q[phase][arm]
                    cov=q['coverage'][arm][j]
                    parts.append(f'<figure><figcaption>{label}</figcaption><img src="data:image/png;base64,{b64}" alt="{identity} {seed} {label}"><small>{n} 词 · {work:.2f} G<br>组分 {score:.3f} · 覆盖 {cov}/20</small></figure>')
            parts.append('</div></section>')
        parts.append('<p><a href="#top">回到判据</a></p></article>')
    parts.append('</main></html>')
    flow.write(out/'review.html',''.join(parts).encode('utf8'))
    print('96 RGB8 originals verified',sha(out/'review.html'))

HANDLERS.update(prepare=prepare,qualification=flow.qualification,initial=initial,train=train,sample=flow.sample,replay=flow.replay,score=flow.score,initial_score=flow.initial_score,support=flow.support,composition=flow.composition,account=flow.account,boundaries=flow.boundaries,effects=effects,groups=groups,receipts=receipts,precision=precision,strata=strata,fixed_lengths=fixed_lengths,gallery=gallery)
if __name__=='__main__':
    out,phase=flow.setup()
    guard()
    flow.make_model=make_model
    if phase!='prepare':
        check(out)
    HANDLERS[phase](out)
