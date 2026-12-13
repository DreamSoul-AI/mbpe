"""Frozen 768-way pixel tokenizers versus the archived 32x32 attention budget."""
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import cifar10_attention_cross as core
import cifar10_fm_unigram as frozen
import cifar10_paid_parse as parse
from cifar10_fm_visible_mask import (load_inputs, locked, WORDS, archive, guard, write_rows,
                                    sha, save, read, setup, inverse)
from rust_bpe_bytes import decode_rows

PRIOR = Path('tmp/2026-12-13-cifar-attention-cross/run-r01')
SMALL = frozen.PARSE/'small'
OLD = frozen.ROOT/'run-r01/lock.json'
ARMS = {'raw':256,'bpe':1280,'b768':768,'u768':768}
SECTIONS = ('qkv','project','expand','contract','qk','av','head')


def csvrows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def prepare(out):
    old = load_inputs(core.OLD)
    prior,source,lock = read(PRIOR/'lock.json'),read(OLD),read(SMALL/'lock.json')
    assert not (prior['formal'] or source['formal_read'] or lock['formal_or_sealed_read'])
    assert sha(Path(core.__file__))==sha(PRIOR/'report-source.py')
    assert sha(WORDS)==prior['words'] and sha(PRIOR/'inputs.npz')==prior['inputs']
    assert all(sha(Path(p))==v for p,v in lock['assets'].items())
    for path in (SMALL/'lock.json',*(SMALL/name/file for name in frozen.ARMS.values()
                                              for file in ('streams.npz','words.json'))):
        assert sha(path)==source['sources'][str(path)]
    ids,full = locked()
    assert source['fit']==ids['fit'] and source['dev']==ids['ref']
    table = parse.old.table(SMALL/'rank512.json')
    words_b,rank = frozen.source('bpe')
    words_u,uni = frozen.source('uni')
    assert words_b==table[1]==full[1][:768]
    assert [w.hex() for w in words_u]==lock['words_hex']
    lex = parse.old.lexicon(words_u)
    logp = np.array(lock['p'])
    assert np.isfinite(logp).all() and abs(np.exp(logp).sum()-1)<1e-12
    words = dict(raw=words_b[:256],bpe=full[1],b768=words_b,u768=words_u)
    lengths = {a:np.array(list(map(len,w))) for a,w in words.items()}
    streams = {'pairs':old['pairs']}
    images = []
    for key in words:
        assert len(words[key])==len(set(words[key]))==ARMS[key]
    with np.load(PRIOR/'inputs.npz') as z:
        assert np.array_equal(z['pairs'],old['pairs'])
        for i,(row,rgb) in enumerate(zip(old['rows'],old['rgb'],strict=True)):
            if i%10==0:
                guard()
            u,score = parse.parse_path(parse.old.lattice(lex,row.tobytes()),logp,
                                       dict(kind='penalty',**{'lambda':0.}))
            assert np.array_equal(u,uni[i])
            tokens = {'raw':row,'u768':u}
            for arm,book in [('bpe',full),('b768',table)]:
                tok = parse.old.encode(book,row[None])[0]
                assert np.array_equal(tok,z[f'bpe{i}'] if arm=='bpe' else rank[i])
                decoded = decode_rows(book[0],[book[2][tok]],3072,256)[0]
                np.testing.assert_array_equal(decoded,row)
                tokens[arm] = tok
            assert np.array_equal(row,z[f'raw{i}'])
            widths = {a:lengths[a][v] for a,v in tokens.items()}
            starts = {a:v.cumsum()-v for a,v in widths.items()}
            common = np.ones(3072,bool)
            for st in starts.values():
                valid = np.zeros(3072,bool)
                valid[st]=True
                common &= valid
            points=np.flatnonzero(common)
            assert points[0]==0
            keep = np.repeat(np.random.default_rng([131217,i]).random(3072)[points]<.5,
                             np.diff(np.r_[points,3072]))
            streams[f'keep{i}']=keep
            streams[f'prior_same{i}']=np.asarray(np.array_equal(keep,z[f'keep{i}']))
            for arm,v in ARMS.items():
                target = tokens[arm].astype(np.uint16)
                payload = target.astype('<u2').tobytes()
                decoded = np.frombuffer(b''.join(words[arm][t] for t in np.frombuffer(payload,'<u2')),np.uint8)
                np.testing.assert_array_equal(inverse(decoded[None],'row')[0],rgb,strict=True)
                if arm in ('b768','u768'):
                    key = 'bpe' if arm=='b768' else 'uni'
                    expected = source['detail'][key][i]
                    assert expected['id_sha256']==core.digest(target.astype(np.int64))
                    assert expected['rgb']==core.digest(rgb)
                noise = np.random.default_rng([131217,i,v]).integers(v,size=len(target))
                retained = keep[starts[arm]]
                assert np.array_equal(np.repeat(retained,widths[arm]),keep)
                noisy = np.where(retained,target,noise).astype(np.uint16)
                streams[f'{arm}{i}']=target
                streams[f'{arm}_input{i}']=noisy
                if arm in ('raw','bpe') and streams[f'prior_same{i}']:
                    assert np.array_equal(noisy,z[f'{arm}_input{i}'])
                images.append(dict(i=i,role='fit' if i<80 else 'dev',arm=arm,
                    rgb=core.digest(rgb),stream=core.digest(target),noisy=core.digest(noisy),
                    vocab=v,valid=len(target),multi=int((target>=256).sum()),exact=True,
                    keep_bytes=int(keep.sum()),keep_tokens=int(retained.sum()),mask=core.digest(keep),
                    common_segments=len(points),prior_same=bool(streams[f'prior_same{i}'])))
    archive(out/'inputs.npz',streams)
    write_rows(out/'images.csv',images)
    order = old['pairs']
    jobs = []
    for k,pair in enumerate(order):
        role = 'fit' if k<40 else 'dev'
        same = all(bool(streams[f'prior_same{i}']) for i in pair)
        for arm,v in ARMS.items():
            sizes = [len(streams[f'{arm}{i}']) for i in pair]
            jobs.append(dict(name=f'{role}{k}',role=role,left=int(pair[0]),right=int(pair[1]),arm=arm,
                       reused=arm in ('raw','bpe') and same,active=sum(sizes),pad=abs(sizes[0]-sizes[1]),
                       **core.paid(2,max(sizes),v,'global')))
    write_rows(out/'shapes.csv',jobs)
    save(out/'lock.json',dict(protocol=sha(out.parent/'protocol.md'),inputs=sha(out/'inputs.npz'),
        shapes=sha(out/'shapes.csv'),images=sha(out/'images.csv'),source=sha(OLD),small=sha(SMALL/'lock.json'),
        prior=sha(PRIOR/'lock.json'),receipt=sha(PRIOR/'measured.csv'),trunk=sha(Path(core.__file__)),
        dictionary=sha(WORDS),arms=ARMS,torch=torch.__version__,numpy=np.__version__,formal_read=False))
    print(len(images),len(jobs),sum(j['reused'] for j in jobs))


def get_jobs(out):
    lock = read(out/'lock.json')
    assert lock['inputs']==sha(out/'inputs.npz') and lock['shapes']==sha(out/'shapes.csv')
    assert lock['protocol']==sha(out.parent/'protocol.md') and lock['trunk']==sha(Path(core.__file__))
    assert lock['receipt']==sha(PRIOR/'measured.csv')
    return csvrows(out/'shapes.csv')


def measure(out):
    jobs = get_jobs(out)
    earlier = {(j['name'],j['arm']):j for j in csvrows(PRIOR/'measured.csv') if j['mode']=='global'}
    with np.load(out/'inputs.npz') as z:
        data = dict(z)
    with patch.dict(core.ARMS,ARMS):
        for j in jobs:
            guard()
            name,arm = j['name'],j['arm']
            pair = [int(j['left']),int(j['right'])]
            if j['reused']=='True':
                origin = PRIOR/f'{name}-global-{arm}.json'
                assert sha(origin)==earlier[name,arm]['proof']
                record = read(origin)
                assert record['indices']==pair and record['active']==int(j['active'])
                dest=out/origin.name
                with dest.open('xb') as f:
                    f.write(origin.read_bytes())
            else:
                core.gc.collect()
                record = core.experiment(out,data,name,pair,'global',arm)
            assert record['executed'] and all(int(j[k])==v for k,v in record['specs'].items())


def gate_length(v,threshold):
    limit = core.paid(1,3072,256,'global')['total']*(100-threshold)
    return max(n for n in range(1,3073) if core.paid(1,n,v,'global')['total']*100<=limit)


def verify(out,j,sizes):
    name,arm = j['name'],j['arm']
    path = out/f'{name}-global-{arm}.json'
    rec=read(path)
    pair=[int(j['left']),int(j['right'])]
    assert rec['executed'] and rec['indices']==pair and rec['arm']==arm and rec['name']==name
    assert rec['mode']=='global' and np.isfinite(rec['loss'])
    s = rec['specs']
    v=ARMS[arm]
    lengths = [sizes[arm,i] for i in pair]
    assert rec['active']==sum(lengths)==int(j['active'])
    assert all(int(j[k])==v0 for k,v0 in s.items())
    assert s==core.paid(2,max(lengths),v,'global')
    assert len(rec['matmul'])==21
    for k in SECTIONS:
        ops = [o for o in rec['matmul'] if o['section']==k]
        assert [o['phase'] for o in ops]==['forward','backward','backward']
        assert all(o['flop']*3==s[k] for o in ops)
    peaks=rec['peaks']
    for k,p in peaks.items():
        assert p['bytes']==max(o['live'] for o in rec['ops'] if o['phase']==k)
        assert sum(t['size'] for t in p['tensors'])==p['bytes']
    high=max(peaks.values(),key=lambda p:p['bytes'])
    acts={}
    for layer,expected in [('_softmax',s['edges']),('_log_softmax',s['paid']*v),
                           ('gelu',s['paid']*96),('native_layer_norm',s['paid']*24*3)]:
        for phase in ('forward','backward'):
            op = layer+('' if phase=='forward' else '_backward'+('_data' if 'softmax' in layer else ''))
            count=sum(int(np.prod(o['shapes'][0])) for o in rec['ops'] if o['op']=='aten.'+op+'.default')
            assert count==expected,(name,arm,op,expected,count)
            acts[f'{phase}_{layer.lstrip("_")}']=count
    ideal=sum(core.paid(1,n,v,'global')['total'] for n in lengths)
    return dict(name=name,role=j['role'],arm=arm,left=pair[0],right=pair[1],
                reused=j['reused']=='True',active=sum(lengths),pad=int(j['pad']),**s,**acts,
                ideal=ideal,pad_flop=s['total']-ideal,params=rec['params_bytes'],
                fwd=peaks['forward']['bytes'],bwd=peaks['backward']['bytes'],
                peak=high['bytes'],op=high['op'],peak_at=high['event'],
                free=rec['available_min'],rss=rec['rss_sampled_max'],loss=rec['loss'],
                trunk=rec['trunk_hash'],proof=sha(path))


def report(out):
    jobs=get_jobs(out)
    assert sha(out/'images.csv')==read(out/'lock.json')['images']
    sizes={(x['arm'],int(x['i'])):int(x['valid']) for x in csvrows(out/'images.csv')}
    rows=[verify(out,j,sizes) for j in jobs]
    assert len(rows)==200 and len(sizes)==400 and len({x['trunk'] for x in rows})==1
    write_rows(out/'measured.csv',rows)
    sums,changes={},{}
    for role,n in [('fit',40),('dev',10)]:
        sums[role],changes[role]={},{}
        idx=np.random.default_rng(131218).integers(n,size=(4096,n))
        grouped={a:[r for r in rows if r['arm']==a and r['role']==role] for a in ARMS}
        raw=grouped['raw']
        ref=np.array([r['total'] for r in raw])
        assert len(ref)==n and np.ptp(ref)==0
        for arm,v in ARMS.items():
            group=grouped[arm]
            assert [(j['left'],j['right']) for j in group]==[(j['left'],j['right']) for j in raw]
            amount=np.array([j['total'] for j in group])
            saving=1-amount[idx].sum(1)/ref[idx].sum(1)
            worst=max(group,key=lambda j:j['peak'])
            cols=['active','pad','paid','edges','total','pad_flop','ideal',*SECTIONS]
            cols.extend(k for k in group[0] if k.startswith(('forward_','backward_')))
            a={k:sum(r[k] for r in group) for k in cols}
            cap=gate_length(v,5)
            assert int((amount*100<=ref*95).sum())==sum(r['L']<=cap for r in group)
            a.update(role=role,arm=arm,n=n,V=v,peak=worst['peak'],op=worst['op'],batch=worst['name'],
                     fwd=max(j['fwd'] for j in group),bwd=max(j['bwd'] for j in group),
                     params=worst['params'],cap0=gate_length(v,0),cap5=cap,
                     hits5=sum(r['L']<=cap for r in group),maxL=max(r['L'] for r in group),
                     paid_saving=1-a['paid']/(6144*n),ideal_saving=1-a['ideal']/int(ref.sum()),
                     saving=1-a['total']/int(ref.sum()),lo=float(np.quantile(saving,.025)),
                     hi=float(np.quantile(saving,.975)),gate=bool(a['total']*100<=95*int(ref.sum())
                     and worst['peak']<=max(r['peak'] for r in raw)))
            sums[role][arm]=a
        b=sums[role]['bpe']
        for arm in ('b768','u768'):
            a=sums[role][arm]
            reduce=144*512*b['paid']
            pair=(a['edges']-b['edges'])*288
            linear=(a['paid']-b['paid'])*144*(288+768)
            sym=144*256*(a['paid']+b['paid'])
            net=b['total']-a['total']
            assert reduce-pair-linear==net
            changes[role][arm]=dict(fixed_slots_head_saving=reduce,pair_extra=pair,
                linear_extra=linear,net_saving=net,symmetric_head_saving=sym,symmetric_position_extra=sym-net)
    passed=[arm for arm in ('b768','u768') if all(sums[r][arm]['gate'] for r in sums)]
    write_rows(out/'rollup.csv',[a for byarm in sums.values() for a in byarm.values()])
    save(out/'report.json',dict(roles=sums,decomposition=changes,passed=passed,
        operators=sum(21 for _ in rows),reused=sum(j['reused'] for j in rows),
        min_available=min(j['free'] for j in rows),max_sampled_rss=max(j['rss'] for j in rows),
        trunk=rows[0]['trunk'],training_updates=0,formal=False))
    print('passed',passed,'rows',len(rows))


if __name__=='__main__':
    out,phase=setup()
    guard()
    {'prepare':prepare,'measure':measure,'report':report}[phase](out)
