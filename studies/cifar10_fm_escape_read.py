"""Read back existing escape CUDA weights on the common CPU development panel."""
from pathlib import Path
from itertools import islice
import csv
import numpy as np
import torch
from PIL import Image

import cifar10_fm_escape_cuda as old
import cifar10_fm_escape_sample as grammar
import cifar10_fm_med_bpe_budget as anchors
from cifar10_fm_bit44 import OLD, QC, truth
from cifar10_fm_common_vae import archive, guard
from cifar10_fm_coverage_layout import cover
from cifar10_fm_hilbert import read, save, setup, sha
from cifar10_fm_crop_budget import metric, frozen, charge

SRC=old.ROOT/'verified'
BOOK=old.SOURCE/'run'/'main'
SEED=291203
TARGET=2**36
ARMS=('raw','escape')
SIDE=('cpu_raw','cpu_med')
RAW_WORDS=[bytes([n]) for n in range(256)]


def tab(path, rows):
    with path.open('x',encoding='utf8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def model_for(arm, digest):
    path=SRC/f'{arm}.pt'
    assert sha(path)==digest
    net=old.pilot.Endpoint(256)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in net.parameters())
    return net.eval()


def verify_training(arm, records, plan, rows):
    trace=read(SRC/f'{arm}-trace.json')
    meta=records[arm]
    old.require_plan(trace,plan,len(trace) and trace[-1]['cumulative_conv_flop'])
    assert len(trace)==meta['updates']==dict(raw=212,escape=271)[arm]
    groups=old.flow.groups(80)
    valid=paid=0
    exposure=np.zeros(80,dtype=int)
    for step in trace:
        pair=next(groups)
        exposure[pair]+=1
        lengths=[len(rows[i]) for i in pair]
        width=max(lengths)
        assert step['fit_indices']==pair.tolist() and step['active_lengths']==lengths
        dims=((24,13,3),(24,24,3),(256,24,1))
        shapes=[[[2,b,width],[2,a,width]] for a,b,k in dims]
        assert shapes==step['conv_shapes'] and step['logit_values']==2*width*256
        terms=old.flow.convolution_terms(shapes,dims)
        assert terms==step['conv_flop_terms'] and np.isfinite(step['loss'])
        assert step['conv_train_flop']=={k:sum(v.values()) for k,v in terms.items()}
        paid+=2*width
        valid+=sum(lengths)
        assert step['cumulative_conv_flop']==charge(paid,256)['total']
    next_cost=charge(2*max(len(rows[i]) for i in next(groups)),256)['total']
    bill=charge(paid,256)
    assert abs(bill['total']-TARGET)<=min(.05*TARGET,abs(bill['total']+next_cost-TARGET))
    assert (paid,valid,bill['total'])==(meta['paid'],meta['active'],meta['work'])
    model_for(arm,meta['model_sha256'])
    return dict(**bill,updates=len(trace),valid=valid,paid=paid,pad=paid-valid,occupancy=valid/paid,
                per_update=paid/len(trace),exposures=exposure.tolist(),next_cost=next_cost,
                weights=meta['model_sha256'],trace=sha(SRC/f'{arm}-trace.json'))


def check_old(proto, report, words, rare, widths):
    records=[]
    for key,rec in zip(proto['identities'],report['generation']['samples'],strict=True):
        i=key['identity']
        assert rec['identity']==i
        for arm in ('raw','escape','free'):
            file=SRC/arm/f'{i:04d}.npz'
            assert sha(file)==rec[arm]['file_sha256']
            n=3072 if arm=='raw' else key['bpe_length']
            expected={**key,'arm':arm,'width':n,'codebook_sha256':proto['codebook_sha256'],
                      'model_sha256':report['train']['raw' if arm=='raw' else 'escape']['model_sha256']}
            meta,ids,free,rgb=old.load(file,expected)
            assert len(ids)==len(free)==n and meta['failure']==rec[arm]['failure']
            if arm=='free':
                np.testing.assert_array_equal(proposal,ids)
                assert old.free_status(ids,widths)[0]==meta['failure'] and not rgb.size
            else:
                assert meta['failure'] is None
                if arm=='raw':
                    np.testing.assert_array_equal(ids,free)
                    restored=old.pilot.pixels(old.pilot.pixel_rows(RAW_WORDS,ids))
                else:
                    proposal=free
                    restored=old.decode(ids,words,rare)
                np.testing.assert_array_equal(restored,rgb,strict=True)
            records.append(dict(arm=arm,index=i,sha=sha(file),failure=meta['failure']))
    return records


def init(out):
    plan,fit,streams,identities,words,rare,book,raw_sha=old.assets()
    proto=read(SRC/'protocol.json')
    report=read(SRC/'report.json')
    proof=read(old.ROOT/'audit'/'report-check.json')
    assert proof['report_sha256']==sha(SRC/'report.json')
    assert proof['protocol_sha256']==sha(SRC/'protocol.json')==report['protocol_sha256']
    assert not proto['reference_loaded'] and not proto['tf32']
    assert (proto['train_seed'],proto['noise_seed'],proto['model_classes'],proto['steps'],
            proto['training_batch'],proto['sample_batch'],proto['target'])==(SEED,SEED+1,256,16,2,1,TARGET)
    assert proto['raw_stream_sha256']==raw_sha and proto['codebook_sha256']==book
    assert proto['escape_stream_sha256']==sha(BOOK/'streams.npz')
    assert identities==proto['identities'] and report['train']==read(SRC/'training.json')['arms']
    torch.manual_seed(SEED)
    shared=old.flow.overlay(old.pilot.Endpoint(256))
    assert all(report['train'][arm]['initial']==shared for arm in ARMS)
    images,ref,labels,roles=truth()
    dev=read(OLD/'inputs-lock.json')
    assert proto['fit']==fit==roles['fit']==dev['fit']
    assert dev['ref']==roles['seen_diagnostic'] and not dev['formal_read']
    assert np.bincount(labels).tolist()==[2]*10
    widths=np.array(list(map(len,words)),np.int16)
    grammar.grammar_check(widths)
    extra=old.read_panel(BOOK,fit)['escape']
    rows=[]
    for i,x in enumerate(images):
        raw=streams['raw'][i]
        ids=streams['escape'][i]
        np.testing.assert_array_equal(x,old.pilot.pixels(old.pilot.pixel_rows(RAW_WORDS,raw)),strict=True)
        np.testing.assert_array_equal(x,old.decode(ids,words,rare),strict=True)
        np.testing.assert_array_equal(x,old.decode(extra[i],words,rare),strict=True)
        rows.append(dict(index=i,rgb=fit[i],raw=len(raw),escape=len(ids),no_merge=len(extra[i]),
                         markers=int((ids==128).sum()),merges=int((ids>128).sum())))
    tab(out/'fit.csv',rows)
    positions={k:sum(2*max(len(seq[a]),len(seq[b])) for a,b in islice(old.flow.groups(80),212))
               for k,seq in dict(streams,no_merge=extra).items()}
    training={arm:verify_training(arm,report['train'],plan['arms'][arm],streams[arm]) for arm in ARMS}
    assert abs(training['escape']['total']-training['raw']['total'])<=.05*TARGET
    history=check_old(proto,report,words,rare,widths)
    lengths=list(map(len,streams['escape']))
    donor=np.random.default_rng(np.random.SeedSequence([SEED,1000,3])).choice(80,size=12)
    panel=[]
    for i,j in enumerate(donor):
        item=dev['identities'][i]
        assert item['identity']==f'med-byte-flow-{i:02}' and item['flow_seed']==386000000+i
        assert item['constraint_seed']==386000100+i
        panel.append(dict(item,fit_index=int(j),bpe_length=lengths[j]))
    assert [v['bpe_length'] for v in panel[:4]]==[v['bpe_length'] for v in identities]
    gate=read(QC/'qualification.json')
    assert 'coverage' in gate['gated_readouts'] and not gate['formal_or_sealed_read']
    assert sha(QC/'controls.npz')==gate['controls_sha256']
    assert all(sha(metric.cover.ASSET/k)==v for k,v in dev['feature_assets'].items())
    save(out/'lock.json',dict(training=training,fit=fit,reference=dev['ref'],labels=labels.tolist(),
         shared=shared,history=history,roster=panel,paid_at_212=positions,book=book,
         codebook_bytes=(BOOK/'codebook.json').stat().st_size,widths=widths.tolist(),
         protocol=sha(out.parent/'protocol.md'),roles=sha(OLD/'inputs-lock.json'),
         previous=sha(SRC/'report.json'),coverage_radius=gate['coverage']['radius'],
         assets=dev['feature_assets'],qualification=sha(QC/'qualification.json'),formal_read=False))
    print('training and source accepted',positions,'fixed lengths',[p['bpe_length'] for p in panel])


def locked(out):
    guard()
    lock=read(out/'lock.json')
    assert not lock['formal_read'] and lock['protocol']==sha(out.parent/'protocol.md')
    assert sha(OLD/'inputs-lock.json')==lock['roles']
    assert sha(SRC/'report.json')==lock['previous'] and sha(BOOK/'codebook.json')==lock['book']
    return lock


def sample(out):
    lock=locked(out)
    panel=lock['roster']
    words,rare=old.codebook_words(**read(BOOK/'codebook.json'))
    widths=np.array(list(map(len,words)),np.int16)
    assert widths.tolist()==lock['widths']
    reach=old.reachable(widths,max(x['bpe_length'] for x in panel),3072)
    models={a:model_for(a,lock['training'][a]['weights']) for a in ARMS}
    summary={}
    for a in ARMS:
        (out/a).mkdir()
        summary[a]=[]
    for i,item in enumerate(panel):
        for arm in ARMS[::1 if i%2==0 else -1]:
            guard()
            raw=arm=='raw'
            n=3072 if raw else item['bpe_length']
            assert raw or reach[0,n,3072]
            path=out/arm/f'{i:02}.npz'
            expected=dict(**item,arm=arm,width=n,model_sha256=lock['training'][arm]['weights'],
                          codebook_sha256=None if raw else lock['book'])
            shapes=[]
            clocks=[]
            payload={}
            def clock(module,args,result):
                x,t,mask=args
                assert mask.all() and x.shape==(1,n) and result.shape==(1,256,n)
                clocks.append(t.item())
                if len(clocks)==16:
                    payload['last_input']=x[0].numpy().copy()
                    payload['logits']=result[0].T.contiguous().numpy().copy()
            def meter(module,args,y):
                shapes.append(int(2*y.numel()*module.weight[0].numel()))
            def finish(logits,free,key,timings):
                np.testing.assert_array_equal(logits,payload['logits'],strict=True)
                ids,info=old.project(logits,widths,reach,key['constraint_seed'])
                return dict(failure=None,**info),ids,free,old.decode(ids,words,rare)
            net=models[arm]
            hooks=[layer.register_forward_hook(meter) for layer in (net.input,net.body,net.head)]
            hooks.append(net.register_forward_hook(clock))
            row=dict(**expected,index=i)
            try:
                answer=old.generate(net,RAW_WORDS if raw else words,None,[item],
                                    endpoint=None if raw else finish,device='cpu')[0]
                old.store_atomic(path,expected,answer)
                meta,ids,free,rgb=old.load(path,expected)
                assert meta['failure'] is None and len(ids)==len(free)==n
                assert min(ids)>=0 and max(ids)<256 and min(free)>=0 and max(free)<256
                assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                assert clocks==[j/16 for j in range(16)]
                bill=charge(16*n,256,2)
                assert len(shapes)==48 and sum(shapes)==bill['total'] and sum(shapes[2::3])==bill['head']
                if raw:
                    np.testing.assert_array_equal(ids,free)
                    np.testing.assert_array_equal(grammar.scan(rgb.transpose(2,0,1)[None])[0],ids)
                    error,expanded=None,3072
                else:
                    error,expanded=old.free_status(free,widths)
                    assert old.free_status(ids,widths)==(None,3072)
                    assert meta['mask_shape']==[n,256]
                    assert meta['escape_markers']==int((ids==128).sum())
                    row.update(markers=meta['escape_markers'],descriptor=meta['descriptor_tokens'],
                               legal_count=meta['allowed_total'],merges=int((ids>128).sum()))
                image=path.with_suffix('.png')
                with image.open('xb') as fp:
                    Image.fromarray(rgb).save(fp,format='PNG')
                with Image.open(image) as f:
                    np.testing.assert_array_equal(np.asarray(f),rgb,strict=True)
                state=path.with_suffix('.state.npz')
                archive(state,dict(**payload,clock=np.array(clocks),layers=np.array(shapes).reshape(16,3)))
                row.update(**bill,paid=16*n,nfe=len(clocks),failure=None,free_failure=error,free_bytes=expanded,
                           changed=int((ids!=free).sum()),rgb_sha=frozen.digest(rgb),archive=sha(path),
                           state=sha(state),png=sha(image))
            except Exception as exc:
                row.update(failure=repr(exc),nfe=len(clocks),partial_work=sum(shapes))
                print('failure',i,arm,row['failure'],flush=True)
            finally:
                for h in hooks:
                    h.remove()
            summary[arm].append(row)
    totals={}
    for arm,rows in summary.items():
        good=[x for x in rows if x['failure'] is None]
        totals[arm]=dict(attempts=len(rows),valid=len(good),free_ok=sum(x['free_failure'] is None for x in good),
                         **{k:sum(x[k] for x in good) for k in ('paid','total','head','trunk','width','changed')})
        print(arm,totals[arm])
    save(out/'samples.json',dict(rows=summary,totals=totals,reach_bytes=reach.nbytes,reach_shape=reach.shape,
                                 lock=sha(out/'lock.json')))
    if any(t['valid']!=12 for t in totals.values()):
        raise RuntimeError('incomplete panel, stop here')
    for arm in ARMS:
        tab(out/f'{arm}.csv',summary[arm])


def panels(out, lock, samples):
    result={}
    for a in ARMS:
        rgb=[]
        for i,record in enumerate(samples['rows'][a]):
            p=out/a/f'{i:02}.npz'
            assert record['failure'] is None and sha(p)==record['archive']
            assert sha(p.with_suffix('.png'))==record['png'] and sha(p.with_suffix('.state.npz'))==record['state']
            assert all(record[k]==v for k,v in lock['roster'][i].items())
            with np.load(p,allow_pickle=False) as z:
                assert frozen.digest(z['rgb'])==record['rgb_sha']
                rgb.append(z['rgb'])
        result[a]=np.stack(rgb)
    return result


def side_pair(lock):
    dev=read(OLD/'inputs-lock.json')
    data,proof={},{}
    for name in ARMS[:1]+('med',):
        item=dev['known'][f'36-{SEED}-{name}']
        ckpt,src=Path(item['path']),Path(item['sample'])
        assert sha(src)==item['sample_sha256'] and sha(ckpt)==item['checkpoint_sha256']
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        assert state['device']=='cpu' and state['seed']==SEED and state['initial']==lock['shared']
        assert state['total']==item['work']==lock['training']['raw']['total']
        assert len(state['trace'])==212
        with np.load(anchors.LOW/'inputs.npz',allow_pickle=False) as z:
            work,rng=anchors.trace_check(state['trace'],SEED,z['raw_fit'],256)
        assert work==state['total'] and torch.equal(rng,state['rng'])
        rec=read(src.with_suffix('.json'))
        assert rec['attempted']==rec['successes']==12 and rec['steps']==16
        assert rec['samples_sha256']==sha(src) and rec['arm']==name and rec['seed']==SEED
        images=[]
        with np.load(src,allow_pickle=False) as z:
            for i,(row,key) in enumerate(zip(rec['rows'],lock['roster'],strict=True)):
                assert row['failure'] is None and all(row[k]==key[k] for k in ('identity','flow_seed'))
                rgb,ids=z[f'rgb_{i:02}'],z[f'ids_{i:02}']
                assert len(ids)==3072 and np.array_equal(ids,z[f'free_{i:02}'])
                assert frozen.digest(rgb)==row['rgb_sha256']
                np.testing.assert_array_equal(anchors.med.scan(anchors.med.residual(rgb,name)),ids)
                # Archived torch class indices must enter the original modulo-256 pixel domain.
                assert ids.dtype.kind in 'iu' and ids.min()>=0 and ids.max()<256
                domain=anchors.med.offset_inverse(ids.astype(np.uint8),32,32)
                np.testing.assert_array_equal(anchors.med.restore(domain,name),rgb,strict=True)
                images.append(rgb)
        data['cpu_'+name]=np.stack(images)
        proof[name]=item
    return data,proof


def scores_pair(pair, features, radius):
    ref=features['reference']
    stats,draws={},{}
    for a in pair:
        x=features[a]
        estimate=metric.cover.mmd(x,ref)
        probe=metric.Decomposition(x,ref,ref)
        assert abs(probe.evaluate(unbiased=True)[0,0]-estimate)<1e-10
        draws[a]=probe.evaluate(features['gp'],features['rp'],unbiased=True)[:,0]
        stats[a]=anchors.base.summarize(estimate,draws[a])
        stats[a]['coverage']=cover(x,ref,radius)
    a,b=pair
    stats['paired']=anchors.base.summarize(stats[b]['estimate']-stats[a]['estimate'],draws[b]-draws[a])
    stats['coverage_difference']=stats[b]['coverage']['covered']-stats[a]['coverage']['covered']
    sensitivity=[]
    for j in range(22):
        g=np.arange(12)!=j
        r=features['labels']!=j-12
        q={k:metric.cover.mmd(features[k][g],ref[r]) for k in pair}
        c={k:cover(features[k][g],ref[r],radius)['covered'] for k in pair}
        sensitivity.append(dict(omit='gen' if j<12 else 'class',index=j if j<12 else j-12,
                                estimates=q,delta=float(q[b]-q[a]),covered=c))
    stats['sensitivity']=sensitivity
    return stats


@torch.inference_mode()
def score(out):
    lock=locked(out)
    sample=read(out/'samples.json')
    assert sample['lock']==sha(out/'lock.json')
    assert all(v['attempts']==v['valid']==12 for v in sample['totals'].values())
    data=panels(out,lock,sample)
    _,ref,labels,roles=truth()
    assert roles['seen_diagnostic']==lock['reference'] and labels.tolist()==lock['labels']
    other,proof=side_pair(lock)
    asset=metric.cover.ASSET
    assert all(sha(asset/k)==v for k,v in lock['assets'].items())
    net=metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    pre=metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    rng=np.random.default_rng(291203263)
    gp=metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)
    rp=metric.frequencies(rng,labels,1999)
    features=dict(labels=labels,gp=gp,rp=rp)
    for k,images in (data|other|dict(reference=ref)).items():
        guard()
        features[k]=metric.cover.features(images,net,pre)
        assert features[k].shape==(len(images),192) and np.isfinite(features[k]).all()
    radius=lock['coverage_radius']
    main=scores_pair(ARMS,features,radius)
    side=scores_pair(SIDE,features,radius)
    totals=sample['totals']
    saved=1-totals['escape']['paid']/totals['raw']['paid']
    gain=lock['training']['escape']['updates']/lock['training']['raw']['updates']-1
    gates=dict(update=gain>=.15,paid=saved>=.10,point=main['paired']['estimate']<=-.1,
               precision=main['paired']['conditional_95_basic'][1]<0,
               coverage=main['coverage_difference']>=0 and main['escape']['coverage']['covered']>0)
    archive(out/'features.npz',features)
    save(out/'report.json',dict(main=main,separate_cpu=side,proof=proof,update_gain=gain,slot_saving=saved,
         radius=radius,gates=gates,nominate=all(gates.values()),formal_read=False,
         features_sha=sha(out/'features.npz'),samples_sha=sha(out/'samples.json')))
    for pair,record in ((ARMS,main),(SIDE,side)):
        print(pair,record['paired'],[record[a]['coverage']['covered'] for a in pair])
    print(gates)


if __name__=='__main__':
    out,phase=setup()
    guard()
    if phase=='init':
        init(out)
    elif phase=='sample':
        sample(out)
    elif phase=='score':
        score(out)
    else:
        raise ValueError(phase)
    guard()
