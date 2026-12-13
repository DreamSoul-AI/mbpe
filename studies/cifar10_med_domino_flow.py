"""Single CPU pilot: MED vs MED domino on the prequalified ordered reveal path."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import gc
import json
import sys

import numpy as np
from PIL import Image
import torch

import cifar10_med_domino_draw as base
from cifar10_med_domino_draw import flow, net, read, sha, save, rows, write_rows, guard, ARMS

PREVIOUS = Path('tmp/2026-12-13-cifar-med-domino-draw')
OLD = PREVIOUS/'run-r01'
SOURCE_PROOF = 'e5eb68dad298c113a287cda21f101e8fd4c442dac06e71a6c58b0b765a2c450e'
PROTOCOL = 'facccbf3c5eb9fc2087a530f6bb275000436b57a4c44c67bcb4bbe073b57537c'
BUDGET = {'med':(12,71005372416), 'med_hv':(22,69483329280)}
TARGET = 2**36
STAGES = {}


def check_saved(path,expected):
    if sha(path)!=expected:
        raise ValueError(f'changed input {path}')


def locked(out):
    check_saved(out.parent/'protocol.md',PROTOCOL)
    check_saved(PREVIOUS/'manifest.json',SOURCE_PROOF)
    cfg=base.public(OLD)
    assert cfg['seed']==291203 and cfg['band']==192
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    lock=read(out/'lock.json')
    for f,h in lock['inputs'].items():
        check_saved(Path(f),h)
    return cfg


def jobs(arm):
    return [q for q in rows(OLD/'plan_steps.csv') if q['arm']==arm]


def example(q):
    check_saved(OLD/'plan'/q['file'],q['proof'])
    q=dict(q,role='fit',selected=True)
    with np.load(OLD/'plan'/q['file'],allow_pickle=False) as z:
        samples=[{name[1:]:z[name] for name in z.files if name[0]==str(j)} for j in range(2)]
    assert [int(d['k']) for d in samples]==[int(q['k0']),int(q['k1'])]
    assert all(0<=int(q[n])<80 for n in ('i','j'))
    assert sum(len(d['targets']) for d in samples)==int(q['labels'])
    assert sum(len(d['x']) for d in samples)==int(q['active'])
    assert sum(int((d['mark']==1).sum()) for d in samples)==int(q['queries'])
    return samples


def allowed(a):
    valid=np.zeros((8,a.v),bool)
    for code,ids in a.support.items():
        valid[code,ids]=True
    return valid


def prepare(out):
    check_saved(out.parent/'protocol.md',PROTOCOL)
    check_saved(PREVIOUS/'manifest.json',SOURCE_PROOF)
    archive=read(PREVIOUS/'manifest.json')
    cfg=base.public(OLD)
    checks={}
    for k,v in archive['artifacts'].items():
        if k.startswith('run-r01/') or k=='protocol.md':
            check_saved(PREVIOUS/k,v)
    for f,h in read(OLD/'binding.json')['inputs'].items():
        check_saved(Path(f),h)
        checks[f]=h
    check_saved(Path(base.__file__),archive['records'][str(Path('studies/cifar10_med_domino_draw.py'))])
    for path in [OLD/x for x in ('plan.json','plan_steps.csv','plan_inputs.csv','public.json',
             'fit_only.csv','fit_forward.csv','images.csv','bill.json','decision.json','draw/panel.json',
             'med.dict','med.prior','med_hv.prior','med-initial.npz','med_hv-initial.npz')]+[
             Path(base.__file__),Path(flow.__file__),Path(net.__file__),Path(flow.t.__file__),
             Path('studies/cifar10_med_domino_read.py'),Path('studies/cifar10_fm_compute.py'),
             out.parent/'protocol.md']:
        checks[str(path)]=sha(path)
    assert read(OLD/'decision.json')['propose_paired_cpu_pilot']
    assert read(OLD/'qualify.json')['updates']==0
    assert len(cfg['roster'])==12 and cfg['python']==sys.version.split()[0]
    assert cfg['numpy']==np.__version__ and cfg['torch']==torch.__version__
    plan=read(OLD/'plan.json')
    assert plan['matches'] and plan['target']==TARGET and plan['executed_updates']==0
    previous=read(base.HISTORY/'lock.json')
    assert previous['roster']==cfg['roster'] and not previous['formal']
    assert len(set(previous['identities']))==100
    assert cfg['seed']==291203 and cfg['nfe']==16
    for x in rows(OLD/'fit_only.csv'):
        assert previous['identities'][int(x['i'])]==x['rgb'] and int(x['i'])<80
        check_saved(base.OLD/'wire'/(x['i']+'.'+x['arm']),x['frame'])
    preflight={}
    for arm,v in ARMS.items():
        a=base.assets(OLD,arm,cfg)
        n,budget=BUDGET[arm]
        expected=plan['estimated'][arm]
        assert (expected['steps'],expected['estimate'])==(n,budget)
        schedule=flow.batches(cfg['seed'],80)
        tally=flow.CompleteBudget(TARGET)
        schedule_rows=jobs(arm)
        assert len(schedule_rows)==40
        for i,q in enumerate(schedule_rows):
            guard()
            assert [int(q['i']),int(q['j'])]==next(schedule) and i==int(q['step'])
            docs=example(q)
            batch=flow.tensors(docs,v)
            L=max(len(doc['x']) for doc in docs)
            assert int(q['pad'])==2*L-int(batch[1].sum())
            spec=net.paid(2,L,v,'global')
            assert all(int(q[key])==amount for key,amount in spec.items())
            assert (i<n)==(int(q['selected'])==1)
            if i<n:
                assert tally.fits_closer(spec['total'])
                tally.commit(spec['total'])
            if i==n:
                assert not tally.fits_closer(spec['total']) and spec['total']==expected['following']
        tally.check()
        assert (tally.steps,tally.total)==BUDGET[arm] and 20*abs(tally.total-TARGET)<=TARGET
        fit=[x for x in rows(OLD/'fit_forward.csv') if x['arm']==arm]
        assert len(fit)==n
        # Existing qualification already performed these calls. Bind them to the first real update.
        preflight[arm]=dict(steps=n,total=budget,first=fit[0]['logits'],next=expected['following'],
                            allowed={str(m):len(ids) for m,ids in a.support.items()})
        flow.safety(3072,2,v)
        for f in ('med.dict','med.prior','med_hv.prior','public.json'):
            if not (out/f).exists():
                base.write(out/f,(OLD/f).read_bytes())
            check_saved(out/f,sha(OLD/f))
    assert 20*abs(BUDGET['med'][1]-BUDGET['med_hv'][1])<=TARGET
    save(out/'lock.json',dict(inputs=checks,previous=SOURCE_PROOF,preflight=preflight,
         initial=cfg['shared'],roster=cfg['roster'],roles=previous['identities'],
         seed=cfg['seed'],target=TARGET,formal=False,updated=False))
    locked(out)
    print('qualified',preflight)


STAGES['prepare']=prepare


def model_hash(model):
    return sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def dump_checkpoint(out,arm,model,opt,fee,cfg):
    path=out/f'{arm}-{fee.steps}.pt'
    with path.open('xb') as f:
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        initial=cfg['init'][arm],updates=fee.steps,seed=cfg['seed'],work=fee.total,
                        lock=sha(out/'lock.json'),digest=model_hash(model)),f)
    return dict(path=path.name,proof=sha(path),digest=model_hash(model),work=fee.total,steps=fee.steps)


def train_one(out,cfg,arm):
    a=base.assets(OLD,arm,cfg)
    model=a.model.requires_grad_(True).train()
    assert flow.shared(model)==cfg['shared']
    valid=allowed(a)
    header=(a.table,a.kinds,valid)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    budget=flow.CompleteBudget(TARGET)
    check=read(out/'lock.json')['preflight'][arm]
    trace=[]
    checkpoints=[]
    start=perf_counter()
    dest=out/'train'
    for idx,q in enumerate(jobs(arm)):
        if int(q['selected'])!=1:
            assert not budget.fits_closer(int(q['total']))
            break
        assert idx==budget.steps and idx<check['steps'] and budget.fits_closer(int(q['total']))
        samples=example(q)
        coords=np.concatenate([np.column_stack((np.full(len(x['targets']),j),x['targets']))
                               for j,x in enumerate(samples)])
        before=model_hash(model)
        cache={}
        def take_logits(module,args,output):
            # Observation only. Selection is on detached CPU storage; the model never receives labels.
            cache['scores']=output.detach().numpy()[coords[:,0],coords[:,1]].copy()
        hook=model.head.register_forward_hook(take_logits)
        try:
            item=flow.teach(model,samples,header,opt)
        finally:
            hook.remove()
        assert item['work']==int(q['total']) and item['head']==int(q['head'])
        assert item['paid']==int(q['paid']) and item['active']==int(q['active'])
        assert item['queries']==int(q['queries']) and item['targets']==int(q['labels'])
        if idx==0:
            assert item['logits']==check['first']
        assert np.isfinite(cache['scores']).all()
        assert {int(d['step']) for d in opt.state.values()}=={idx+1}
        budget.commit(item['work'])
        snapshot=dict(coords=coords,scores=cache['scores'])
        for name,p in model.named_parameters():
            state=opt.state[p]
            for key,t in [(name,p),('grad.'+name,p.grad),('m.'+name,state['exp_avg']),('v.'+name,state['exp_avg_sq'])]:
                assert t.dtype==torch.float32 and t.isfinite().all()
                snapshot[key]=t.detach().numpy()
        proof=dest/f'{idx:02d}.{arm}.npz'
        net.archive(proof,snapshot)
        after=model_hash(model)
        assert after!=before
        if trace:
            assert before==trace[-1]['after']
        item.update(arm=arm,pair=[int(q['i']),int(q['j'])],k=[int(q['k0']),int(q['k1'])],
                    update=budget.steps,adam_step=budget.steps,state=q['file'],proof=q['proof'],
                    capture=proof.name,capture_hash=sha(proof),before=before,after=after,
                    accumulated=budget.total,pad=int(q['pad']),unused=item['queries']-item['targets'])
        trace.append(item)
        print(arm,budget.steps,item['pair'],item['k'],item['loss'],item['targets'],budget.total,flush=True)
        if budget.steps in {12,check['steps']}:
            checkpoints.append(dump_checkpoint(out,arm,model,opt,budget,cfg))
    budget.check()
    assert (budget.steps,budget.total)==BUDGET[arm]
    return dict(trace=trace,steps=budget.steps,work=budget.total,checkpoints=checkpoints,
                seconds=perf_counter()-start,
                totals=base.totals(trace,('head','paid','active','pad','queries','targets','unused','fwd','seconds')),
                peak=max(x['peak'] for x in trace),min_free=min(x['free'] for x in trace),
                max_rss=max(x['rss'] for x in trace))


def train(out):
    cfg=locked(out)
    (out/'train').mkdir()
    records={}
    for arm in ARMS:
        gc.collect()
        records[arm]=train_one(out,cfg,arm)
        save(out/f'{arm}-trained.json',records[arm])
    trace=[]
    for arm,r in records.items():
        for d in r['trace']:
            trace.append({k:v for k,v in d.items() if k not in ('matrices','peaks')})
    write_rows(out/'train.csv',trace)
    save(out/'training.json',dict(arms=records,trace=sha(out/'train.csv'),seed=cfg['seed'],
                                  lock=sha(out/'lock.json'),formal=False))


STAGES['train']=train


CELLS={'med0':('med',0),'hv0':('med_hv',0),'med12':('med',12),
       'hv22':('med_hv',22),'hv12':('med_hv',12)}


def location(out,cell):
    return OLD/'draw' if cell.endswith('0') else out/('bridge' if cell=='hv12' else 'draw')


def checkpoint(out,cfg,arm,n):
    a=base.assets(OLD,arm,cfg)
    if n==0:
        return a,sha(OLD/(arm+'-initial.npz'))
    trained=read(out/'training.json')
    assert trained['lock']==sha(out/'lock.json')
    rec=trained['arms'][arm]
    info=next(e for e in rec['checkpoints'] if e['steps']==n)
    check_saved(out/info['path'],info['proof'])
    ck=torch.load(out/info['path'],weights_only=True,map_location='cpu')
    assert ck['updates']==n and ck['seed']==291203 and ck['lock']==trained['lock']
    assert ck['initial']==cfg['init'][arm] and ck['work']==rec['trace'][n-1]['accumulated']
    assert {int(x['step']) for x in ck['optimizer']['state'].values()}=={n}
    a.model.load_state_dict(ck['model'],strict=True)
    assert model_hash(a.model)==ck['digest']==rec['trace'][n-1]['after']==info['digest']
    return a,info['proof']


def access_gate(out):
    import os
    state={'enforce':False,'reads':set()}
    def audit(event,args):
        if event!='open' or not state['enforce'] or not isinstance(args[0],(str,bytes)):
            return
        mode=args[1] or ''
        file=Path(os.fsdecode(args[0])).resolve()
        if file==out.resolve()/'med.dict' or file.parent in (out.resolve()/'bridge',out.resolve()/'draw'):
            if 'r' in mode:
                state['reads'].add(file.name)
            return
        raise RuntimeError(f'unexpected file access in draw: {file}')
    sys.addaudithook(audit)
    return state


@torch.no_grad()
def generate(out,bridge):
    cfg=locked(out)
    # Resolve Pillow's lazy codecs outside the request sandbox.
    import encodings.cp437
    Image.preinit()
    folder=out/('bridge' if bridge else 'draw')
    folder.mkdir()
    cells=['hv12'] if bridge else ['med12','hv22']
    finished=[]
    count=12*len(cells)
    checked=access_gate(out)
    for b in range(6):
        for cell in (cells[::-1] if b%2 else cells):
            arm,n=CELLS[cell]
            guard()
            gc.collect()
            tic=perf_counter()
            reader,ck=checkpoint(out,cfg,arm,n)
            setup_s=perf_counter()-tic
            try:
                checked['enforce']=True
                try:
                    d=base.run_pair(out,folder,cfg,reader,arm,b,True)
                finally:
                    checked['enforce']=False
                assert d['keys']==cfg['roster'][2*b:2*b+2] and d['nfe']==16
                assert model_hash(reader.model)==read(out/'training.json')['arms'][arm]['trace'][n-1]['after']
            except Exception as e:
                save(folder/'failure.json',dict(expected=count,done=finished,cell=cell,b=b,reason=repr(e)))
                raise
            d.update(setup_s=setup_s,version=sha(out/'public.json'),updates=n,cell=cell,checkpoint=ck)
            f=folder/f'{b}.{arm}.json'
            save(f,d)
            for z in d['results']:
                finished.append(dict(arm=arm,i=z['i'],proof=sha(f),cell=cell))
            print(b,cell,[x['first_stop'] for x in d['results']],sum(c['work'] for c in d['calls']),flush=True)
            del reader,d
    assert len(finished)==count
    if not bridge and (out/'draw-preinit-error').exists():
        for ext in ('rgb','wire'):
            name='0.med.'+ext
            check_saved(folder/name,sha(out/'draw-preinit-error'/name))
    save(folder/'panel.json',dict(completed=finished,denominator=count,failures=0,
           reads=sorted(checked['reads']),public=sha(out/'public.json'),trained=True,formal=False,
           training=sha(out/'training.json')))


STAGES['draw']=lambda out:generate(out,False)
STAGES['bridge']=lambda out:generate(out,True)


def records(out,cfg,cell):
    arm,n=CELLS[cell]
    folder=location(out,cell)
    panel=read(folder/'panel.json')
    count=12 if cell=='hv12' else 24
    assert panel['public']==sha(OLD/'public.json')
    assert len(panel['completed'])==panel['denominator']==count and not panel['failures']
    proofs={(v['arm'],v['i']):v['proof'] for v in panel['completed']}
    assert len(proofs)==count
    if n:
        assert panel['training']==sha(out/'training.json')
        info=read(out/'training.json')['arms'][arm]['checkpoints']
        weights=next(z['proof'] for z in info if z['steps']==n)
    for b in range(6):
        f=folder/f'{b}.{arm}.json'
        assert proofs[arm,b*2]==proofs[arm,b*2+1]==sha(f)
        d=read(f)
        assert d['keys']==cfg['roster'][b*2:b*2+2] and d['arm']==arm
        assert d['b']==b and d['nfe']==len(d['calls'])==16 and d['tracked']
        if n:
            assert d['updates']==n and d['checkpoint']==weights and d['cell']==cell
        yield d


def fresh_pixels(folder,arm,i):
    from io import BytesIO
    name=f'{i}.{arm}'
    data={ext:(folder/f'{name}.{ext}').read_bytes() for ext in ('wire','rgb','png')}
    dictionary=(OLD/'med.dict').read_bytes() if arm=='med_hv' else b''
    decoded=list(base.read_archive(BytesIO(dictionary+data['wire'])))
    with Image.open(BytesIO(data['png'])) as pic:
        assert pic.mode=='RGB' and pic.size==(32,32)
        assert decoded==[data['rgb']]==[pic.tobytes()]
        return np.asarray(pic).copy()


def account(out):
    cfg=locked(out)
    training=read(out/'training.json')['arms']
    info={}
    steps=[]
    batches=[]
    frames=[]
    for cell,(arm,n) in CELLS.items():
        folder=location(out,cell)
        v=ARMS[arm]
        trace=training[arm]['trace'][:n]
        for d in records(out,cfg,cell):
            guard()
            b=d['b']
            for k,call in enumerate(d['calls']):
                pair=d['steps'][2*k:2*k+2]
                assert [x['i'] for x in pair]==[2*b,2*b+1]
                L=max(x['active'] for x in pair)
                assert call['active_shape']==[2,L,v] and call['k']==k
                charge=base.work(L,v)
                assert 2*charge['total']==call['work'] and len(call['matrices'])==7
                assert sum(m['flop'] for m in call['matrices'])==call['work']
                assert call['peak']==max(h['live'] for h in call['events'])
                assert sum(t['size'] for t in call['peaks']['forward']['tensors'])==call['peak']
                extra=0
                for x in pair:
                    assert x['k']==k and x['paid']==L==x['active']+x['pad']
                    assert x['active']==x['known']+x['query']+x['future']
                    assert x['unused']==x['query']-x['taken'] and x['projected']==v*L
                    assert x['done']==int(k==15)
                    assert x['taken']==x['h']+x['v']+x['literals']
                    assert x['legal']+x['removed']==v*x['taken']
                    assert x['draw_u']==x['draw_unused']+x['taken']==192
                    pad_cost=charge['total']-base.work(x['active'],v)['total']
                    extra+=pad_cost
                    steps.append(dict(cell=cell,**x,**charge,pad_cost=pad_cost))
                batches.append(dict(cell=cell,b=b,k=k,L=L,L0=pair[0]['active'],L1=pair[1]['active'],
                         pad=call['pad'],pad_cost=extra,work=call['work'],head=call['head'],peak=call['peak'],
                         free=call['free'],rss=call['rss'],**{h:call[h] for h in base.TIMES}))
            for item in d['results']:
                i=item['i']
                assert cfg['roster'][i]['identity']==item['identity']
                f=f'{i}.{arm}'
                rgb=fresh_pixels(folder,arm,i)
                assert net.digest(rgb)==item['rgb'] and sha(folder/(f+'.wire'))==item['wire']
                sub=[x for x in steps if x['cell']==cell and x['i']==i]
                assert len(sub)==16 and sub[-1]['written']==sub[-1]['cursor']==3072
                totals=base.totals(sub,base.FIELDS+base.PARTS+('pad_cost',))
                assert totals['taken']==item['first_stop']==3072-totals['h']-totals['v']
                with np.load(folder/(f+'.npz'),allow_pickle=False) as archive:
                    np.testing.assert_array_equal(base.pack.scan(base.med.residual(rgb,'med')),archive['residual'])
                    for k,x in enumerate(sub):
                        actions=archive[f'{k}_chosen']
                        assert len(actions)==x['taken'] and actions[-1,7]==x['written']
                        assert np.all(actions[:-1,7]<3072) and (actions[-1,7]==3072)==(k==15)
                        assert archive[f'{k}_occupied'].sum()==x['written']
                frames.append(dict(cell=cell,**item,**totals,b=b,stop_step=16,
                               max_L=max(x['paid'] for x in sub),max_active=max(x['active'] for x in sub),
                               file=f,archive=sha(folder/(f+'.npz')),png=sha(folder/(f+'.png'))))
        fs=[x for x in frames if x['cell']==cell]
        bs=[x for x in batches if x['cell']==cell]
        assert len(fs)==12 and len(bs)==96
        allrows=base.totals(fs,base.FIELDS+base.PARTS+('pad_cost','frame_bytes'))
        assert sum(z['work'] for z in bs)==allrows['total']
        assert [z['i'] for z in fs]==list(range(12))
        if not n:
            old=read(OLD/'bill.json')['arms'][arm]
            assert all(old[k]==value for k,value in allrows.items() if k!='pad_cost')
        full=base.totals(list(records(out,cfg,cell)),('decode_s','route_s','setup_s','save_verify_s','audit_inclusive_s'))
        tr=base.totals(trace,('work','paid','pad','queries','targets','unused','head','seconds'))
        tr.update(peak=max((q['peak'] for q in trace),default=0),updates=n)
        info[cell]=dict(train=tr,deliver=allrows['total']+tr['work'],draw=allrows,
                        peak=max(x['peak'] for x in bs),rss=max(x['rss'] for x in bs),
                        longest_input=max(x['L'] for x in bs),first_min=min(x['taken'] for x in fs),
                        first_max=max(x['taken'] for x in fs),**full,**base.totals(bs,base.TIMES))
        print(cell,tr,info[cell]['deliver'],allrows['total'],info[cell]['peak'])
    for name,data in [('images',frames),('steps',steps),('calls',batches)]:
        write_rows(out/(name+'.csv'),data)
    gates={}
    for a,b,tag in [('hv0','med0','initial'),('hv22','med12','primary'),('hv12','med12','bridge')]:
        x,y=info[a],info[b]
        gates[tag]=dict(saved=1-x['draw']['total']/y['draw']['total'],peak=x['peak']<=y['peak'],
                        train_peak=x['train']['peak']<=y['train']['peak'],
                        request=x['draw']['total']*100<=95*y['draw']['total'],
                        delivery=x['deliver']<=y['deliver'])
    save(out/'bill.json',dict(cells=info,gates=gates,frames=len(frames),failed=0,requests=len(batches),
         counts={'old':24,'primary':24,'bridge':12},training=sha(out/'training.json'),
         tables={k:sha(out/f'{k}.csv') for k in ('images','steps','calls')},
         incident='First output archive interrupted by delayed PIL import, same frame hash checked',
         formal=False))
    print(gates)


STAGES['account']=account


def paid(out):
    bill=read(out/'bill.json')
    assert bill['frames']==60 and not bill['failed'] and not bill['formal']
    for f,digest in bill['tables'].items():
        check_saved(out/(f+'.csv'),digest)
    return bill


def paired_statistics(h,f,y,labels,rw,gw):
    # Same paired resampling for every contrast, including the two terms of the interaction.
    results={}
    arrays={}
    effects={
        'D0':{'hv0':1,'med0':-1}, 'Dend':{'hv22':1,'med12':-1},
        'D12':{'hv12':1,'med12':-1}, 'med_gain':{'med12':1,'med0':-1},
        'hv_gain':{'hv22':1,'hv0':-1}, 'I':{'hv22':1,'med12':-1,'hv0':-1,'med0':1},
        'I12':{'hv12':1,'med12':-1,'hv0':-1,'med0':1}, 'extra':{'hv22':1,'hv12':-1}}
    for name,weights in effects.items():
        assert sum(weights.values())==0
        def score_at(omit=None,cls=None):
            return sum(w*h.mmd(x if omit is None else np.delete(x,omit,0),
                               y if cls is None else y[labels!=cls])
                       for key,w in weights.items() for x in [f[key]])
        effect=score_at()
        within=sum(w*h.kernel(f[key],f[key]) for key,w in weights.items())
        cross=sum(w*h.kernel(f[key],y) for key,w in weights.items())
        draws=h.sampled_effect(within,cross,gw,rw)
        lim=2*effect-np.quantile(draws,[.975,.025])
        unit=(within.sum()-within.trace())/132 - 2*cross.mean()
        assert abs(unit-effect)<1e-10
        results[name]=dict(contrast=weights,estimate=effect,basic95=lim.tolist(),
                           leave_image=[score_at(i) for i in range(12)],
                           leave_class=[score_at(cls=i) for i in range(10)])
        arrays[name]=draws
    np.testing.assert_allclose(arrays['I'],arrays['I12']+arrays['extra'],atol=2e-12,rtol=0)
    return results,arrays


@torch.inference_mode()
def score(out):
    cfg=locked(out)
    bill=paid(out)
    import cifar10_fm_hilbert_rgb as h
    _,ref,labels,roles=h.bit.truth()
    assert read(out/'lock.json')['roles']==roles['fit']+roles['seen_diagnostic']
    assert ref.shape==(20,32,32,3) and np.array_equal(np.bincount(labels),[2]*10)
    assets=read(h.study.OLD/'inputs-lock.json')['feature_assets']
    for name,digest in assets.items():
        check_saved(h.ASSET/name,digest)
    radius=read(h.bit.QC/'qualification.json')['coverage']['radius']
    guard()
    model,processor=h.meter.model_assets()
    y=h.meter.features(ref,model,processor)
    with np.load(h.bit.QC/'controls.npz') as cache:
        np.testing.assert_array_equal(y,cache['true_ref_cls'])
    features={}
    metric={}
    coverage={}
    hits=[]
    for cell,(arm,n) in CELLS.items():
        guard()
        data=[]
        obs=[x for x in rows(out/'images.csv') if x['cell']==cell]
        for i,(x,key) in enumerate(zip(obs,cfg['roster'],strict=True)):
            assert x['identity']==key['identity'] and int(x['i'])==i
            pixels=fresh_pixels(location(out,cell),arm,i)
            assert net.digest(pixels)==x['rgb']
            data.append(pixels)
        f=h.meter.features(np.stack(data),model,processor)
        assert f.shape==(12,192)
        features[cell]=f
        metric[cell]=float(h.mmd(f,y))
        cover=h.meter.cover(f,y,radius)
        coverage[cell]=cover
        for i,item in enumerate(obs):
            hits.append(dict(cell=cell,i=i,key=item['identity'],hash=item['rgb'],
                             ref=cover['nearest_slots'][i],distance=cover['nearest_distances'][i],
                             accepted=cover['accepted'][i]))
        print(cell,metric[cell],cover['covered'],cover['supported'],flush=True)
    rng=np.random.default_rng(291203047)
    rw=h.frequencies(rng,labels,1999)
    gw=h.frequencies(rng,np.zeros(12),1999)
    stats,dist=paired_statistics(h,features,y,labels,rw,gw)
    net.archive(out/'features.npz',dict(**features,ref=y,labels=labels,rw=rw,gw=gw,**dist))
    write_rows(out/'hits.csv',hits)
    primary=bill['gates']['primary']
    d,i=stats['Dend'],stats['I']
    gates=dict(absolute=d['estimate']<=-.1,absolute_upper=d['basic95'][1]<0,
               coverage=coverage['hv22']['covered']>=coverage['med12']['covered'],
               increment=i['estimate']<=-.1,increment_upper=i['basic95'][1]<0,
               **{k:primary[k] for k in ('peak','train_peak','request','delivery')})
    save(out/'score.json',dict(scores=metric,coverage=coverage,radius=radius,effects=stats,
        seed=291203047,draws=1999,denominator=12,ref=20,train_seed=291203,
        gates=gates,nominate=all(gates.values()),formal=False,assets=assets,
        ref_rgb=roles['seen_diagnostic'],features=sha(out/'features.npz'),bill=sha(out/'bill.json')))
    for k,v in stats.items():
        print(k,v['estimate'],v['basic95'])
    print(gates)


STAGES['score']=score


HV=('hv0','hv12','hv22')


def read_only(model,batch,v):
    b,n=batch[0].shape
    flow.safety(n,b,v)
    op=net.Ledger()
    op.track('weights',list(model.parameters()))
    op.track('batch',batch)
    with op:
        logits=flow.forward(model,*batch)
    check=flow.executed(op,b,n,v,False)
    if not torch.isfinite(logits).all():
        raise ValueError('invalid diagnostic output')
    return logits.numpy(),dict(L=n,V=v,work=check['work'],peak=check['peak'],
                              logits=net.digest(logits.numpy()),rss=check['rss'],free=check['free'])


def spectrum(scores,masks,a):
    """Per anchor P(literal), P(H), P(V), uniform support, legal mass and legal ID probs."""
    code=np.asarray(masks,dtype=np.int64)
    assert np.isin(code,[1,3,5,7]).all() and scores.shape==(len(code),a.v)
    norm=scores.astype(np.float64)
    norm-=norm.max(axis=1,keepdims=True)
    np.exp(norm,out=norm)
    full=norm.sum(axis=1)
    valid=allowed(a)[code]
    norm[~valid]=0.
    good=norm.sum(axis=1)
    assert np.all(good>0)
    norm/=good[:,None]
    kind=np.asarray(a.kinds)
    probabilities=np.column_stack([norm[:,kind==key].sum(axis=1) for key in range(3)])
    counts=np.column_stack([valid[:,kind==key].sum(axis=1) for key in range(3)])
    uniform=counts/counts.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(probabilities.sum(axis=1),1.,rtol=0,atol=2e-13)
    return probabilities,uniform,good/full,norm


def same_draw(z,a,tokens,masks,use_u):
    new=np.empty(len(tokens),dtype=np.int32)
    for mask in (1,3,5,7):
        loc=np.where(masks==mask)[0]
        if len(loc)==0:
            continue
        ids=a.support[mask]
        t=z[np.ix_(loc,ids)].astype(np.float64)
        cdf=np.cumsum(np.exp(t-t.max(axis=1,keepdims=True)),axis=1)
        assert np.all(cdf[:,0]>0) and np.all(np.diff(cdf)>0)
        rank=(cdf<=use_u[loc,None]*cdf[:,[-1]]).sum(axis=1)
        new[loc]=ids[rank]
    return new


def direction_rows(scores,actions,a,state,weight,i,k):
    masks=actions[:,2].astype(np.int64)
    tokens=actions[:,3].astype(np.int64)
    p,u,s,probs=spectrum(scores,masks,a)
    chosen=same_draw(scores,a,tokens,masks,actions[:,4])
    if state==weight:
        assert np.array_equal(chosen,tokens)
    kind=np.asarray(a.kinds)
    assert np.all(kind[chosen]>=0)
    for code in (1,3,5,7):
        keep=masks==code
        if not keep.any():
            continue
        totals={}
        for j,key in enumerate(('s','h','v')):
            totals['u_'+key]=float(u[keep,j].sum())
            totals['p_'+key]=float(p[keep,j].sum())
            totals['a_'+key]=int((kind[tokens[keep]]==j).sum())
            totals['pick_'+key]=int((kind[chosen[keep]]==j).sum())
        yield dict(state=state,weight=weight,i=i,k=k,mask=code,anchors=int(keep.sum()),
                   changed=int((tokens[keep]!=chosen[keep]).sum()),
                   switched=int((kind[tokens[keep]]!=kind[chosen[keep]]).sum()),
                   illegal=float((1-s[keep]).sum()),**totals)


def proportions(data,source):
    n=sum(x['anchors'] for x in data)
    h,v=[sum(x[source+'_'+direction] for x in data) for direction in ('h','v')]
    assert n>0 and h+v>0
    return dict(horizontal=h/(h+v),merge=(h+v)/n)


def summarize_cross(ledger):
    result=[]
    terms=[]
    look={}
    for x in ledger:
        look.setdefault((x['state'],x['weight']),[]).append(x)
    for i in [-1]+list(range(12)):
        for code in (0,7):
            f={}
            for (s,w),obs in look.items():
                use=[x for x in obs if (i==-1 or x['i']==i) and (not code or x['mask']==code)]
                assert len({x['k'] for x in use})==16
                table={j:proportions(use,j) for j in ('a','u','p','pick')}
                f[s,w]=table
                fields={j+'_'+key:value for j,r in table.items() for key,value in r.items()}
                result.append(dict(state=s,weight=w,i=i,mask=code,**fields,
                            **base.totals(use,('anchors','illegal','changed','switched'))))
            for x,y in [('hv0','hv12'),('hv12','hv22'),('hv0','hv22')]:
                for metric in ('horizontal','merge'):
                    def value(s,w,t='p'):
                        return f[s,w][t][metric]
                    direct=(value(x,y)-value(x,x)+value(y,y)-value(y,x))/2
                    path=(value(y,x)-value(x,x)+value(y,y)-value(x,y))/2
                    expected=value(y,y)-value(x,x)
                    net_effect=value(y,y,'a')-value(x,x,'a')
                    residual=net_effect-expected
                    assert abs(expected-direct-path)<1e-12
                    terms.append(dict(i=i,mask=code,metric=metric,earlier=x,later=y,
                        observed=net_effect,expected=expected,same_state_weights=direct,
                        same_weights_states=path,draw_residual=residual,
                        uniform=value(y,y,'u')-value(x,x,'u')))
    return result,terms


@torch.no_grad()
def cross(out):
    cfg=locked(out)
    paid(out)
    entry=out.parent/'mechanism.md'
    a=base.assets(OLD,'med_hv',cfg)
    models={key:checkpoint(out,cfg,*CELLS[key])[0].model for key in HV}
    ledger=[]
    calls=[]
    for state in HV:
        folder=location(out,state)
        manifest={int(x['i']):x for x in rows(out/'images.csv') if x['cell']==state}
        for record in records(out,cfg,state):
            b=record['b']
            pair=[2*b,2*b+1]
            files=[folder/manifest[i]['file'] for i in pair]
            for i,path in zip(pair,files,strict=True):
                check_saved(Path(str(path)+'.npz'),manifest[i]['archive'])
            with np.load(str(files[0])+'.npz') as left,np.load(str(files[1])+'.npz') as right:
                for k,tick in enumerate(record['calls']):
                    items=[]
                    acts=[]
                    seen=[]
                    for q in (left,right):
                        items.append(dict(k=k,**{j:q[f'{k}_{j}'] for j in ('x','pos','mark')}))
                        acts.append(q[f'{k}_chosen'])
                        seen.append(q[f'{k}_scores'])
                    batch=flow.tensors(items,1280)
                    assert batch[0].shape==(2,tick['L'])
                    for weight in HV:
                        if state==weight:
                            scores=seen
                        else:
                            y,c=read_only(models[weight],batch,1280)
                            assert c['work']==tick['work']
                            calls.append(dict(state=state,weight=weight,b=b,k=k,**c))
                            scores=[y[j,data[:,1].astype(int)].copy() for j,data in enumerate(acts)]
                            del y
                        for j,i in enumerate(pair):
                            assert np.all(items[j]['mark'][acts[j][:,1].astype(int)]==1)
                            ledger.extend(direction_rows(scores[j],acts[j],a,state,weight,i,k))
            print('state',state,'batch',b,'calls',len(calls),flush=True)
    assert len(calls)==576
    grid,parts=summarize_cross(ledger)
    for filename,data in [('cross_calls',calls),('cross_grid',grid),('cross_terms',parts),('cross_masks',ledger)]:
        write_rows(out/(filename+'.csv'),data)
    summary=dict(calls=len(calls),work=sum(q['work'] for q in calls),max_peak=max(q['peak'] for q in calls),
                 protocol=sha(entry),new_samples=0,updates=0,
                 overall=[q for q in grid if q['i']==-1],terms=[q for q in parts if q['i']==-1])
    save(out/'cross.json',summary)
    print(summary['work'],[q for q in summary['terms'] if q['later']=='hv22' and q['earlier']=='hv0'])


STAGES['cross']=cross


def decompose(a,scores,coords):
    idx,slot,token,mask=coords.T
    types=np.asarray(a.kinds)[token]
    p,u,legal,pid=spectrum(scores,mask,a)
    r=np.arange(len(token))
    actual=pid[r,token]
    assert np.all(actual>0) and (types>=0).all()
    pair=types>0
    g=p[r,types]
    length=np.where(pair,p[:,1]+p[:,2],p[:,0])
    full=-np.log(actual)
    n_len=-np.log(length)
    n_dir=np.log(length)-np.log(g)
    n_tok=np.log(g)-np.log(actual)
    assert np.allclose(n_len+n_dir+n_tok,full,atol=2e-13,rtol=0)
    assert np.all(n_dir[~pair]==0)
    return dict(index=idx,slot=slot,token=token,mask=mask,kind=types,full=full,
                length=n_len,direction=n_dir,content=n_tok,lost=1.-legal,
                p_lit=p[:,0],p_h=p[:,1],p_v=p[:,2],u_h=u[:,1],u_v=u[:,2])


def fit_summary(data,select):
    keep=lambda k:data[k][select]
    n=int(select.sum())
    assert n>0
    type_id=keep('kind')
    counts=np.bincount(type_id,minlength=3)
    n2=int(counts[1]+counts[2])
    v={'n':n,'literal':int(counts[0]),'h':int(counts[1]),'v':int(counts[2]),
       'bytes':n+n2,'h_ratio':None if not n2 else float(counts[1]/n2)}
    for key in ('full','length','direction','content','lost','p_lit','p_h','p_v'):
        v[key]=float(keep(key).mean())
    m=v['p_h']+v['p_v']
    v['p_h_ratio']=float(v['p_h']/m) if m>0 else None
    v['mean_log_length_per_byte']=float(keep('length').sum()/(n+n2))
    v['per_pair_direction']=float(keep('direction').sum()/n2) if n2 else None
    v['group_loss']=v['length']+v['direction']
    return v


@torch.no_grad()
def fit_probe(out):
    cfg=locked(out)
    paid(out)
    trained=read(out/'training.json')['arms']
    trace=[]
    results=[]
    joint=[]
    subsets={'med':('med0','med12'),'med_hv':HV}
    for arm,cells in subsets.items():
        step_states={}
        a=base.assets(OLD,arm,cfg)
        for q in jobs(arm):
            if int(q['selected'])==0:
                break
            j=int(q['step'])
            link=trained[arm]['trace'][j]
            state=out/'train'/link['capture']
            check_saved(state,link['capture_hash'])
            with np.load(state) as z:
                coords=z['coords']
                batch_info=decompose(a,z['scores'],coords)
            applied=fit_summary(batch_info,np.ones(len(coords),bool))
            assert abs(applied['full']-link['loss'])<3e-6
            trace.append(dict(arm=arm,step=j,loss_actual=link['loss'],**applied))
            step_states[j]=(state,q)
        for cell in cells:
            _,n=CELLS[cell]
            m=checkpoint(out,cfg,arm,n)[0].model
            tensors=[]
            for j,(state,q) in step_states.items():
                guard()
                with np.load(state) as z:
                    coords=z['coords']
                    if j==n:
                        # The saved rows are exactly pre-update on the next batch.
                        scores=z['scores']
                        charge=dict(L=int(q['L']),V=a.v,work=0,peak=0,logits=trained[arm]['trace'][j]['logits'],
                                    rss=0,free=0)
                    else:
                        batch=base.plan_call(OLD,dict(q,role='fit',selected=True))
                        y,charge=read_only(m,batch,a.v)
                        scores=y[coords[:,0],coords[:,1]].copy()
                        del y
                        if n==0:
                            reference=next(x for x in rows(OLD/'fit_forward.csv')
                                           if x['arm']==arm and int(x['step'])==j)
                            assert charge['logits']==reference['logits']
                    d=decompose(a,scores,coords)
                    d.update(batch=np.full(len(coords),j),
                             image=np.array([int(q['i']),int(q['j'])])[coords[:,0]],
                             k=np.array([int(q['k0']),int(q['k1'])])[coords[:,0]])
                    tensors.append(d)
                    results.append(dict(cell=cell,step=j,cached=j==n,**charge))
            allrows={key:np.concatenate([x[key] for x in tensors]) for key in tensors[0]}
            net.archive(out/f'{cell}-fit.npz',allrows)
            gates={'shared12':allrows['batch']<12}
            if arm=='med_hv':
                gates.update(extra10=allrows['batch']>=12,all22=np.ones(len(allrows['k']),bool))
            for name,sel in gates.items():
                groups={'all':sel,'literal':sel&(allrows['kind']==0)}
                if arm=='med_hv':
                    groups.update(pair=sel&(allrows['kind']>0),horizontal=sel&(allrows['kind']==1),
                                  vertical=sel&(allrows['kind']==2),both=sel&(allrows['mask']==7),
                                  both_pair=sel&(allrows['mask']==7)&(allrows['kind']>0))
                for group,ix in groups.items():
                    summary=fit_summary(allrows,ix)
                    joint.append(dict(cell=cell,cohort=name,group=group,**summary))
                    if group=='all':
                        print(cell,name,summary['full'],summary['length'],summary['direction'],summary['content'])
    write_rows(out/'fit_preupdate.csv',trace)
    write_rows(out/'fit_probe_calls.csv',results)
    write_rows(out/'fit_summary.csv',joint)
    save(out/'fit_probe.json',dict(work=sum(v['work'] for v in results),paid=sum(not x['cached'] for x in results),
         cached=sum(x['cached'] for x in results),formal=False,new_updates=0,source=sha(out/'training.json'),
         plan=sha(out.parent/'mechanism.md'),maxerr=max(abs(x['full']-x['loss_actual']) for x in trace)))


STAGES['fit_probe']=fit_probe

# Phase registry end
if __name__=='__main__':
    folder,phase=base.setup()
    guard()
    STAGES[phase](folder)
