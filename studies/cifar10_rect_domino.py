"""CIFAR RGB8 offline rematching with a frozen two-dimensional dictionary."""
from collections import Counter,defaultdict,deque
from pathlib import Path
from time import perf_counter_ns
import itertools
import numpy as np

import cifar10_rect_attention as rect
from cifar10_rect_attention import (att,pack,guard,setup,save,read,sha,rows,write_rows,N,V,
                                    COORD,ADDR,HEADER)
from cifar10_fm_visible_mask import archive,pack_text

PRIOR=Path('tmp/2026-12-13-cifar-rect-attention/run-r01')
MODES=('hg','hm','hvg','hvm')
BLACK=[(y+x)%2==0 for y,x,c in COORD]
FUN={}


def main():
    out,stage=setup()
    guard()
    FUN[stage](out)


def put(path,data):
    with path.open('xb') as f:f.write(data)
    assert path.read_bytes()==data


def bind(out):
    old=rect.verify(PRIOR)
    ids,book=rect.locked()
    assert old['fit']==ids['fit']
    sources=ids['fit']+ids['ref']
    assert len(set(sources))==len(sources)==100
    finite=[PRIOR/f for f in ('rect.dict','linear.dict','images.csv','shapes.csv','gate.json','directions.csv',
            'directions.json','lock.json','report.json','wire.json')]
    finite.extend([out.parent/'protocol.md',rect.OLD/'inputs.npz',Path(rect.__file__),Path(att.__file__),Path(pack.__file__),rect.WORDS])
    assert sha(PRIOR/'images.csv')==read(PRIOR/'wire.json')['images']
    assert sha(PRIOR/'shapes.csv')==read(PRIOR/'gate.json')['shapes']
    assert sha(PRIOR/'directions.csv')==read(PRIOR/'directions.json')['bound']
    assert sha(rect.OLD/'inputs.npz')==read(rect.OLD/'lock.json')['inputs']
    table,_=rect.dictionary(PRIOR/'rect.dict','rect')
    linear,_=rect.dictionary(PRIOR/'linear.dict','linear')
    assert [b for _,_,b in linear]==book[1]
    counts=Counter(x[:2] for x in table)
    assert counts=={(1,1):256,(1,2):784,(2,1):225,(2,2):15}
    with np.load(rect.OLD/'inputs.npz') as z:pairs=z['pairs']
    assert sorted(pairs[:40].ravel())==list(range(80)) and sorted(pairs[40:].ravel())==list(range(80,100))
    prior=rows(PRIOR/'images.csv')
    raw=[]
    for i,digest in enumerate(sources):
        if i%10==0:guard()
        row=prior[i]
        assert int(row['i'])==i and row['rgb']==digest and row['role']==('fit' if i<80 else 'dev')
        scan=rect.source(i,sources)
        raw.append(scan)
        for name,entries in [('linear',linear),('rect',table)]:
            path=PRIOR/'wire'/f'{i}.{name}'
            assert path.stat().st_size==int(row[name+'_bytes']) and sha(path)==row[name+'_sha']
            rgb,tokens,_=rect.decode(path.read_bytes(),name,entries)
            assert len(tokens)==int(row[name]) and att.digest(rgb)==digest
            np.testing.assert_array_equal(pack.scan(rgb),scan)
            finite.append(path)
    archive(out/'source.npz',dict(scan=np.stack(raw),pairs=pairs))
    save(out/'lock.json',dict(inputs={str(f):sha(f) for f in finite},sources=sources,
        data=sha(out/'source.npz'),formal=False,prior=old['side'],order='block2 RGB'))
    print('100x RGB, 200x prior frames, 50x paired batches',counts)


FUN['bind']=bind


def locked(out):
    q=read(out/'lock.json')
    assert not q['formal'] and sha(out/'source.npz')==q['data']
    assert all(sha(Path(f))==h for f,h in q['inputs'].items())
    return q


def edges_for(scan,lookup):
    edges=[]
    for j,(y,x,c) in enumerate(COORD):
        for axis in (0,1):
            if (y if axis else x)==31:continue
            k=int(ADDR[y+axis,x+1-axis,c])
            assert k>j and BLACK[k]!=BLACK[j]
            t=lookup.get((axis,int(scan[j]),int(scan[k])))
            if t is not None:edges.append((t,j,k))
    return sorted(edges)


def solve(edges,black):
    # Input edges sorted by (class ID, scan anchor, other endpoint).
    adj=defaultdict(list)
    mate={}
    for t,j,k in edges:
        u,v=(j,k) if black[j] else (k,j)
        assert black[u] and not black[v]
        adj[u].append(v)
        if u not in mate and v not in mate:mate[u],mate[v]=v,u
    def chosen():return [(t,j,k) for t,j,k in edges if mate.get(j)==k]
    greedy=chosen()
    work=Counter(phases=0,searches=0,inspected=0,flips=0,hops=0,longest=0)
    roots=sorted(adj)
    while True:
        work['phases']+=1
        changed=False
        for root in roots:
            if root in mate:continue
            work['searches']+=1
            todo=deque([root])
            prev={}
            end=None
            while todo and end is None:
                u=todo.popleft()
                for v in adj[u]:
                    work['inspected']+=1
                    if v in prev or mate.get(u)==v:continue
                    prev[v]=u
                    if v not in mate:
                        end=v
                        break
                    todo.append(mate[v])
            if end is None:continue
            changed=True
            work['flips']+=1
            length=0
            while end is not None:
                u=prev[end]
                old=mate.get(u)
                mate[u],mate[end]=end,u
                length+=1 if old is None else 2
                end=old
            work['hops']+=length
            work['longest']=max(work['longest'],length)
        if not changed:break
    # Alternating reachability gives a dual cover. Isolated vertices are irrelevant.
    left={u for u in roots if u not in mate}
    right=set()
    queue=deque(sorted(left))
    while queue:
        u=queue.popleft()
        for v in adj[u]:
            if v in right or mate.get(u)==v:continue
            right.add(v)
            assert v in mate
            if mate[v] not in left:
                left.add(mate[v])
                queue.append(mate[v])
    cover=(set(roots)-left)|right
    optimum=chosen()
    assert all(j in cover or k in cover for t,j,k in edges)
    assert len(cover)==len(optimum)==len(greedy)+work['flips']==len(mate)//2
    assert all(mate[mate[v]]==v for v in mate)
    return greedy,optimum,sorted(cover),dict(work)


def sequence(scan,matched):
    source=scan.astype('i4')
    for t,j,k in matched:
        assert 0<=source[j]<256 and 0<=source[k]<256 and j<k
        source[j],source[k]=t,-1
    return source[source>=0],np.flatnonzero(source>=0)


def restricted(data,entries,mode):
    result=rect.decode(data,'rect',entries)
    for t in np.unique(result[1]):
        h,w,_=entries[t]
        if (h,w)==(2,2) or (h==2 and 'v' not in mode):raise ValueError('forbidden direction or square')
    return result



def wire(out):
    q=locked(out)
    table,rules=rect.dictionary(PRIOR/'rect.dict','rect')
    lookup={(int(h==2),b[0],b[1]):t for t,(h,w,b) in enumerate(table) if h*w==2}
    assert len(lookup)==1009
    with np.load(out/'source.npz') as d:raw=d['scan']
    horizontal=rows(PRIOR/'directions.csv')
    grids={}
    for scope in ('h','hv'):
        restricted_rules=[r if table[t][0]*table[t][1]==2 and (r[0]==0 or scope=='hv')
                          else (0,-2,-2) for t,r in enumerate(rules,256)]
        grids[scope]=rect.apply_rules(raw,restricted_rules)
    proofs={}
    records=[]
    counts=defaultdict(Counter)
    (out/'wire').mkdir()
    for i,x in enumerate(raw):
        guard()
        role='fit' if i<80 else 'dev'
        t0=perf_counter_ns()
        all_edges=edges_for(x,lookup)
        t1=perf_counter_ns()
        for scope in ('h','hv'):
            edges=[e for e in all_edges if scope=='hv' or table[e[0]][0]==1]
            start=perf_counter_ns()
            g,m,c,work=solve(edges,BLACK)
            elapsed=perf_counter_ns()-start
            assert len(m)>=len(g)
            if scope=='h':assert N-len(m)==int(horizontal[i]['h_min'])
            proofs[f'{i}_{scope}_edges']=np.asarray(edges,dtype='<u2').reshape(-1,3)
            proofs[f'{i}_{scope}_cover']=np.array(c,dtype='<u2')
            for suffix,selected in [('g',g),('m',m)]:
                arm=scope+suffix
                ids,anchors=sequence(x,selected)
                if suffix=='g':
                    grid=grids[scope][i]
                    np.testing.assert_array_equal(grid[grid>=0],ids)
                    np.testing.assert_array_equal(np.flatnonzero(grid>=0),anchors)
                dest=out/'wire'/f'{i}.{arm}'
                put(dest,rect.frame(ids,'rect'))
                buf=dest.read_bytes()
                rgb,tokens,positions=restricted(buf,table,scope)
                assert att.digest(rgb)==q['sources'][i] and rect.frame(tokens,'rect')==buf
                np.testing.assert_array_equal(positions,anchors)
                np.testing.assert_array_equal(tokens,ids)
                np.testing.assert_array_equal(pack.scan(rgb),x)
                n=len(ids)
                assert len(buf)==14+(11*n+7)//8 and n+len(selected)==N
                hist=Counter(map(int,tokens))
                counts[role,arm].update(hist)
                h=sum(table[t][1]==2 for t,_,_ in selected)
                v=len(selected)-h
                records.append(dict(i=i,rgb=q['sources'][i],role=role,arm=arm,available=1040 if scope=='h' else 1265,
                    full_head=V,distinct=len(hist),edges=len(edges),selected=len(selected),h=h,v=v,
                    literals=N-2*len(selected),tokens=n,optimal=N-len(c),avoidable=len(c)-len(selected),
                    byte_count=len(buf),tail_bits=8*(len(buf)-14)-11*n,sha=sha(dest),decoded=True,
                    edge_ns_shared=t1-t0,search_ns_incl_greedy=elapsed if suffix=='m' else 0,
                    **{k:v if suffix=='m' else 0 for k,v in work.items()}))
        if i%20==19:print('paired readbacks',4*(i+1),flush=True)
    archive(out/'dual.npz',proofs)
    write_rows(out/'images.csv',records)
    write_rows(out/'types.csv',[dict(role=r,arm=a,id=t,h=table[t][0],w=table[t][1],uses=cnt[t])
             for (r,a),cnt in counts.items() for t in range(V)])
    save(out/'wire.json',dict(expected=400,decoded=len(records),failed=0,formal=False,
        files={k:sha(out/k) for k in ['images.csv','types.csv','dual.npz']}))


FUN['wire']=wire

def wires(out):
    q=locked(out)
    rec=read(out/'wire.json')
    assert rec['decoded']==rec['expected']==400 and not rec['failed']
    for k,h in rec['files'].items():assert sha(out/k)==h
    return q


def shape_rows(pair,role,idx,name,a,b,classes):
    spec=att.paid(2,max(a,b),classes,'global')
    return dict(name=role+str(idx),role=role,left=int(pair[0]),right=int(pair[1]),arm=name,
        l0=int(a),l1=int(b),active=a+b,pad=abs(a-b),peak=rect.peak(spec),**spec)


def bill(out):
    wires(out)
    images=rows(out/'images.csv')
    counts={(int(x['i']),x['arm']):int(x['tokens']) for x in images}
    for x in rows(PRIOR/'images.csv'):
        for a in rect.ARMS:counts[int(x['i']),a]=int(x[a])
    assert sha(PRIOR/'traces.csv')==read(PRIOR/'report.json')['traces']
    traces={(r['name'],r['arm']):r for r in rows(PRIOR/'traces.csv')}
    with np.load(out/'source.npz') as z:pairs=z['pairs']
    paid=[]
    by_image=[]
    for idx,pair in enumerate(pairs):
        role='fit' if idx<40 else 'dev'
        for arm in (*rect.ARMS,*MODES):
            a,b=[counts[i,arm] for i in pair]
            job=shape_rows(pair,role,idx,arm,a,b,256 if arm=='raw' else V)
            if arm in rect.ARMS:
                prior=traces[job['name'],arm]
                assert all(str(v)==prior[k] for k,v in job.items() if k not in ('l0','l1'))
                assert prior['proof']==sha(PRIOR/f"{job['name']}-global-{arm}.json")
            paid.append(job)
            for i,j in [pair,pair[::-1]]:
                length=counts[i,arm]
                by_image.append(dict(i=int(i),role=role,arm=arm,pair=int(j),active=length,
                    pad=job['L']-length,paid=job['L'],classes=job['V'],projected=job['L']*job['V'],
                    qk_av=(job['qk']+job['av'])//2,head=job['head']//2,total=job['total']//2))
    write_rows(out/'b2.csv',paid)
    write_rows(out/'positions.csv',by_image)
    print('Verified the prior 150 measured shapes and 50 B2 identities.')


FUN['bill']=bill


def probe(out):
    import gc
    from unittest.mock import patch
    wires(out)
    data={}
    table=rect.dictionary(PRIOR/'rect.dict','rect')[0]
    index={(int(x['i']),x['arm']):x for x in rows(out/'images.csv')}
    masks=[]
    for i in range(100):
        owner={}
        for arm in MODES:
            f=out/'wire'/f'{i}.{arm}'
            assert sha(f)==index[i,arm]['sha']
            _,seq,anchors=restricted(f.read_bytes(),table,arm)
            data[arm+str(i)]=seq
            owner[arm]=rect.ownership(seq,table,anchors)
        comp=rect.components(owner)
        keep=np.random.default_rng([131217,i]).random(N)[comp]<.5
        rec=dict(i=i,kept=int(keep.sum()),mask=att.digest(keep))
        for arm in MODES:
            target=data[arm+str(i)]
            active=np.zeros(len(target),bool)
            active[owner[arm]]=keep
            assert np.array_equal(active[owner[arm]],keep)
            noise=np.random.default_rng([131217,i,V]).integers(V,size=len(target))
            data[arm+'_input'+str(i)]=np.where(active,target,noise).astype('u2')
            rec[arm]=att.digest(data[arm+'_input'+str(i)])
        masks.append(rec)
    write_rows(out/'masks.csv',masks)
    archive(out/'tensors.npz',data)
    traces=[]
    # Probe each new dense shape, no optimizer or model update.
    with patch.dict(att.ARMS,{m:V for m in MODES},clear=True):
        for row in rows(out/'b2.csv'):
            arm=row['arm']
            if arm not in MODES:continue
            gc.collect()
            guard()
            name=row['name']
            rec=att.experiment(out,data,name,[int(row['left']),int(row['right'])],'global',arm)
            if not rec['executed']:raise MemoryError('4 GiB reserve')
            assert int(row['active'])==rec['active']
            assert all(int(row[k])==v for k,v in rec['specs'].items())
            peak=max(m['bytes'] for m in rec['peaks'].values())
            assert int(row['peak'])==peak
            traces.append(dict(**row,observed_peak=peak,params=rec['params_bytes'],loss=rec['loss'],
                peak_rss=rec['rss_sampled_max'],free=rec['available_min'],trunk=rec['trunk_hash'],
                proof=sha(out/f'{name}-global-{arm}.json')))
    assert len(traces)==200 and len({x['trunk'] for x in traces})==1
    write_rows(out/'traces.csv',traces)
    save(out/'traces.json',dict(n=len(traces),updates=0,formal=False,
        files={f:sha(out/f) for f in ['b2.csv','positions.csv','tensors.npz','masks.csv','traces.csv']}))


FUN['probe']=probe

def controls(out):
    from types import SimpleNamespace
    from cifar10_rect_draw import grid,Canvas,SHAPES
    wires(out)
    table=rect.dictionary(PRIOR/'rect.dict','rect')[0]
    rejected=rect.bad_cases(table)
    for mode,shape in [('hg',(2,1)),('hm',(2,1)),('hvg',(2,2)),('hvm',(2,2))]:
        t=next(k for k,v in enumerate(table) if v[:2]==shape)
        data=rect.frame([t]+[0]*(N-shape[0]*shape[1]),'rect')
        rect.decode(data,'rect',table)
        try:restricted(data,table,mode)
        except ValueError as e:rejected[mode]=str(e)
        else:raise AssertionError('accepted forbidden shape')
    save(out/'rejections.json',rejected)
    info=grid(32,32,3)
    kinds=[SHAPES.index(t[:2]) for t in table]
    reader=SimpleNamespace(mode='rect',v=V,kinds=kinds,table=table,geom=info)
    bits=1<<np.array(kinds)
    allowed={k:np.flatnonzero(bits&k) for k in range(1,16,2)}
    original=rows(PRIOR/'images.csv')
    files={(int(v['i']),v['arm']):v for v in rows(out/'images.csv')}
    counts=[]
    for i in range(100):
        guard()
        for arm in ('rect',*MODES):
            path=(PRIOR if arm=='rect' else out)/'wire'/f'{i}.{arm}'
            expect=original[i]['rect_sha'] if arm=='rect' else files[i,arm]['sha']
            assert sha(path)==expect
            data=path.read_bytes()
            seq=pack.unpack(data[HEADER.size:],HEADER.unpack_from(data)[-1])
            cap=15 if arm=='rect' else 7 if 'v' in arm else 3
            canvas=Canvas(reader)
            labels=probes=0
            for idx in seq:
                t=int(idx)
                cells=reader.geom[canvas.cursor]
                code=1
                for s in range(1,cap.bit_length()):
                    if not cells[s]:continue
                    for j in cells[s][1:]:
                        probes+=1
                        if canvas.filled[j]:break
                    else:code|=1<<s
                if not code&int(bits[t]):raise ValueError('excluded ID')
                labels+=len(allowed[code])
                canvas.place(t)
            img=canvas.stop()
            assert att.digest(img)==original[i]['rgb'] and canvas.probes==N
            counts.append(dict(i=i,arm=arm,role=original[i]['role'],anchors=len(seq),
                shape_tests=(cap.bit_length()-1)*len(seq),neighbor_reads=probes,
                dense_mask=len(seq)*V,allowed_labels=labels,anchor_steps=canvas.probes,
                occupied_writes=canvas.written,mask_lut=sum(m.nbytes for k,m in allowed.items() if k<=cap),
                occupancy_bytes=len(canvas.filled),canvas_bytes=len(canvas.scan),sha=att.digest(img)))
    write_rows(out/'prefix.csv',counts)
    print(len(rejected),'rejections and',len(counts),'normal legal prefix replays')


FUN['controls']=controls


def tiny(out):
    # Enumerate every horizontal/vertical edge subset of a 2 by 3 grid.
    # Compare with every disjoint matching; include parallel color copies separately.
    from itertools import combinations
    black=[(j//3+j%3)%2==0 for j in range(6)]
    graph=[(u,u+step) for u in range(6) for step in (1,3)
           if (step==1 and u%3!=2) or (step==3 and u<3)]
    log=[]
    for mask in range(1<<len(graph)):
        for flip in (0,1):
            edges=sorted((256+int((v-u==3)^flip),u,v) for k,(u,v) in enumerate(graph) if mask>>k&1)
            feasible=[]
            for n in range(4):
                for choice in combinations(edges,n):
                    if len({i for _,u,v in choice for i in (u,v)})==2*n:feasible.append(choice)
            optimum=max(len(v) for v in feasible)
            g,m,c,w=solve(edges,black)
            assert len(c)==len(m)==optimum and tuple(m) in feasible
            assert (g,m,c,w)==solve(edges,black)
            log.append(dict(mask=mask,priority=flip,greedy=len(g),maximum=optimum,ties=sum(len(v)==optimum for v in feasible),
                cover=' '.join(map(str,c)),chosen=' '.join(f'{u}-{v}' for t,u,v in m)))
    # A costly early central edge is removed by the alternating path.
    g,m,c,w=solve([(256,1,2),(257,0,1),(257,2,3)],[True,False,True,False])
    assert len(g)==1 and len(m)==2 and w['longest']==3
    print('enumerated',len(log),'tied optima',sum(v['ties']>1 for v in log),
          'greedy loss cases',sum(v['greedy']<v['maximum'] for v in log))
    write_rows(out/'tiny.csv',log)


FUN['tiny']=tiny

def shortest(raw,entries,by_len):
    # Shortest path on the entire byte stream, without any protected word cuts.
    n=len(raw)
    dp=[n+1]*(n+1)
    path=[-1]*(n+1)
    dp[0]=0
    for stop in range(1,n+1):
        for length,dictionary in by_len:
            if stop<length:break
            token=dictionary.get(raw[stop-length:stop])
            if token is not None and dp[stop-length]+1<dp[stop]:
                dp[stop]=dp[stop-length]+1
                path[stop]=token
    seq=[]
    j=n
    while j:
        token=path[j]
        assert token>=0
        seq.append(token)
        j-=len(entries[token])
    assert len(seq)==dp[-1]
    return np.array(seq[::-1],dtype='u2')


def linear_frame(seq,row_major):
    return HEADER.pack(b'ROW1' if row_major else b'MBP1',32,32,0,11,len(seq))+pack.pack(seq)


def linear_read(data,words):
    if len(data)<14:raise ValueError('short frame')
    magic,h,w,flag,bits,n=HEADER.unpack_from(data)
    if magic not in (b'MBP1',b'ROW1') or (h,w,flag,bits)!=(32,32,0,11) or not 1<=n<=N:
        raise ValueError('invalid scan metadata')
    codes=pack.unpack(data[14:],n)
    if max(codes)>=V:raise ValueError('unassigned')
    x=b''.join(words[t] for t in codes)
    if len(x)!=N:raise ValueError('wrong total length')
    scan=np.frombuffer(x,dtype='u1')
    rgb=scan.reshape(32,32,3) if magic==b'ROW1' else pack.unscan(scan,32,32)
    return rgb,codes


def linear(out):
    q=wires(out)
    _,(native,words,order,_)=rect.locked()
    reverse=np.empty(len(order),dtype='u2')
    reverse[order]=np.arange(len(order),dtype='u2')
    assert words==[v[2] for v in rect.dictionary(PRIOR/'linear.dict','linear')[0]]
    by_len=defaultdict(dict)
    for t,b in enumerate(words):by_len[len(b)][b]=t
    library=sorted(by_len.items())
    details=[]
    with np.load(out/'source.npz') as z:
        raw,pairs=z['scan'],z['pairs']
    for i,row in enumerate(raw):
        guard()
        rgb=pack.unscan(row,32,32)
        for raster in (False,True):
            x=rgb.ravel() if raster else row
            text,=pack_text(x[None],256)
            original=reverse[native.encode(text,add_special_tokens=False).ids]
            best=shortest(x.tobytes(),words,library)
            assert len(best)<=len(original)
            for suffix,tokens in [('rust',original),('min',best)]:
                label=('row_' if raster else 'block_')+suffix
                data=linear_frame(tokens,raster)
                if label=='block_rust':
                    dest=PRIOR/'wire'/f'{i}.linear'
                    assert data==dest.read_bytes()
                else:
                    dest=out/'wire'/f'{i}.{label}'
                    put(dest,data)
                recovered,ids=linear_read(dest.read_bytes(),words)
                assert att.digest(recovered)==q['sources'][i]
                native_bytes=pack.decode_rows(native,[order[ids]],N,256)[0]
                np.testing.assert_array_equal(native_bytes,x)
                details.append(dict(i=i,role='fit' if i<80 else 'dev',arm=label,tokens=len(tokens),
                    byte_count=len(data),tail_bits=8*(len(data)-14)-11*len(tokens),sha=sha(dest),
                    path=str(dest),rgb=att.digest(recovered)))
    write_rows(out/'linear.csv',details)
    counts={(v['i'],v['arm']):v['tokens'] for v in details}
    jobs=[]
    for idx,pair in enumerate(pairs):
        for arm in ['block_rust','block_min','row_rust','row_min']:
            a,b=[counts[i,arm] for i in pair]
            jobs.append(shape_rows(pair,'fit' if idx<40 else 'dev',idx,arm,a,b,V))
    write_rows(out/'linear_b2.csv',jobs)
    print('RGB8 and Rust readbacks',len(details),'including',len(raw),'reused archived frames')


FUN['linear']=linear

def square_bounds(out):
    wires(out)
    table,rules=rect.dictionary(PRIOR/'rect.dict','rect')
    square={v[2]:i for i,v in enumerate(table) if v[:2]==(2,2)}
    assert len(square)==15
    for t in square.values():
        d,a,b=rules[t-256]
        assert len(table[a][2])==len(table[b][2])==2
        assert rect.combine(table[a],table[b],d)==table[t]
    original=rows(PRIOR/'images.csv')
    info={(int(v['i']),v['arm']):v for v in rows(out/'images.csv')}
    records=[]
    with np.load(out/'source.npz') as z:raw,pairs=z['scan'],z['pairs']
    for i,x in enumerate(raw):
        rgb=pack.unscan(x,32,32)
        slots=np.zeros_like(rgb,dtype=bool)
        possible=0
        for y in range(31):
            for j in range(31):
                for c in range(3):
                    if rgb[y:y+2,j:j+2,c].tobytes() in square:
                        slots[y:y+2,j:j+2,c]=True
                        possible+=1
        cap=int(np.stack([slots[a::2,b::2].sum((0,1)) for a in range(2) for b in range(2)]).min(0).sum())
        actual=int(original[i]['square'])
        assert actual<=cap<=int(slots.sum())//4<=possible
        full=int(original[i]['rect'])
        best=int(info[i,'hvm']['tokens'])
        assert best-cap<=min(full,best) and best<=full+actual
        records.append(dict(i=i,role=original[i]['role'],possible=possible,union=int(slots.sum()),
                 square_cap=cap,actual=actual,lower=best-cap,upper=min(full,best),full=full,hvm=best))
    write_rows(out/'bound.csv',records)
    jobs=[]
    for idx,pair in enumerate(pairs):
        for arm in ['lower','upper']:
            a,b=[records[k][arm] for k in pair]
            jobs.append(shape_rows(pair,'fit' if idx<40 else 'dev',idx,arm,a,b,V))
    write_rows(out/'bound_b2.csv',jobs)
    save(out/'bounds.json',dict(policy=sha(out.parent/'bound.md'),images=sha(out/'bound.csv'),
                               b2=sha(out/'bound_b2.csv')))
    for role in ('fit','dev'):
        print(role,{k:sum(t[k] for t in records if t['role']==role)
                    for k in ('possible','square_cap','actual','lower','upper','full','hvm')})


FUN['bound']=square_bounds

def report(out):
    wires(out)
    trace=read(out/'traces.json')
    assert trace['n']==200 and not trace['updates']
    for name,checksum in trace['files'].items():assert sha(out/name)==checksum
    traces=rows(out/'traces.csv')
    for rec in traces:
        f=out/(rec['name']+'-global-'+rec['arm']+'.json')
        assert rec['proof']==sha(f)
        detail=read(f)
        assert len(detail['matmul'])==21 and sum(o['flop'] for o in detail['matmul'])==int(rec['total'])
    images=rows(out/'images.csv')
    old=rows(PRIOR/'images.csv')
    linear=rows(out/'linear.csv')
    types=rows(out/'types.csv')
    hist=defaultdict(Counter)
    for v in types:hist[v['role'],v['arm']][int(v['id'])]=int(v['uses'])
    prefix=rows(out/'prefix.csv')
    b2=rows(out/'b2.csv')+rows(out/'linear_b2.csv')+rows(out/'bound_b2.csv')
    file_stats={}
    for v in images+linear:
        a,i=v['arm'],int(v['i'])
        path=Path(v['path']) if 'path' in v else out/'wire'/f'{i}.{a}'
        assert path.stat().st_size==int(v['byte_count']) and sha(path)==v['sha']
        file_stats[i,a]=(int(v['tokens']),path.stat().st_size,int(v['tail_bits']))
    for v in old:
        for arm in ['rect','linear']:
            file_stats[int(v['i']),arm]=(int(v[arm]),int(v[arm+'_bytes']),int(v[arm+'_bits_pad']))
        file_stats[int(v['i']),'raw']=(N,N,0)
    stats=[];effects=[];gates={};interactions=[]
    prefix_keys=['anchors','shape_tests','neighbor_reads','dense_mask','allowed_labels','anchor_steps','occupied_writes']
    for role,n in [('fit',40),('dev',10)]:
        group={}
        rng=np.random.default_rng(131218)
        idx=rng.integers(n,size=(4096,n))
        ids=list(range(80)) if role=='fit' else list(range(80,100))
        for a in dict.fromkeys(t['arm'] for t in b2):
            jobs=[t for t in b2 if t['role']==role and t['arm']==a]
            assert len(jobs)==n
            def vec(k):return np.array([int(t[k]) for t in jobs],dtype=np.int64)
            summary=dict(arm=a,role=role,images=len(ids),head_width=int(jobs[0]['V']),
                **{k:int(vec(k).sum()) for k in ['active','pad','paid','total','qkv','project','qk','av','expand','contract','head']},
                peak=int(vec('peak').max()),maxL=int(vec('L').max()),measured=a in (*rect.ARMS,*MODES),
                files=None,tail=None,dict_bytes=None,shared=None,private=None,distinct=None,used_multi=None,
                lut=None,**{k:None for k in prefix_keys})
            if a not in ('lower','upper'):
                toks,files,tail=map(sum,zip(*(file_stats[i,a] for i in ids)))
                assert toks==summary['active']
                if a=='raw':side=0
                else:
                    side=(PRIOR/('rect.dict' if a in (*MODES,'rect') else 'linear.dict')).stat().st_size
                    assert 8*files==len(ids)*112+11*toks+tail
                summary.update(files=files,tail=tail,dict_bytes=side,shared=files+side,private=files+side*len(ids))
            if a in MODES:
                uses=hist[role,a]
                assert sum(uses.values())==summary['active']
                summary['distinct']=sum(c>0 for c in uses.values())
                summary['used_multi']=sum(t>=256 and c>0 for t,c in uses.items())
            if a in (*MODES,'rect'):
                geo=[x for x in prefix if x['role']==role and x['arm']==a]
                assert len(geo)==len(ids)
                summary.update({k:sum(int(x[k]) for x in geo) for k in prefix_keys})
                assert summary['anchors']==summary['active']
                summary['lut']=int(geo[0]['mask_lut'])
            if a in rect.ARMS:
                prev=read(PRIOR/'report.json')['roles'][role][a]
                assert all(summary[k]==v for k,v in prev.items() if k in summary)
            stats.append(summary)
            group[a]={k:vec(k) for k in ['active','paid','total','pad','head']}
            group[a]['summary']=summary
        for base,cand in [('hg','hm'),('hvg','hvm'),('hg','hvg'),('hm','hvm'),('hg','hvm'),
                          ('rect','hvm'),('rect','lower'),('raw','hvm'),('linear','hvm'),
                          ('raw','hm'),('raw','hvg'),('linear','hvg'),('linear','hm'),
                          ('block_min','hvm'),('row_min','hvm'),('block_rust','row_rust'),
                          ('block_rust','block_min'),('row_rust','row_min')]:
            for key in ('active','paid','total','head'):
                x,y=[group[a][key] for a in (base,cand)]
                boot=1-y[idx].sum(1)/x[idx].sum(1)
                lo,hi=np.quantile(boot,[.025,.975])
                effects.append(dict(role=role,base=base,candidate=cand,metric=key,baseline=int(x.sum()),
                    value=int(y.sum()),saved=int((x-y).sum()),saving=1-y.sum()/x.sum(),lo=lo,hi=hi,
                    positive_batches=int((x>y).sum()),ties=int((x==y).sum()),losses=int((x<y).sum())))
        for k in ('active','paid','pad','total','head'):
            hg,hm,hvg,hvm=[group[a][k] for a in MODES]
            delta=(hvg-hvm)-(hg-hm)
            assert np.array_equal(delta,(hm-hvm)-(hg-hvg))
            lo,hi=np.quantile(delta[idx].sum(1),[.025,.975])
            interactions.append(dict(role=role,metric=k,parse_H=int(sum(hg-hm)),vertical_opt=int(sum(hm-hvm)),
                vertical_greedy=int(sum(hg-hvg)),parse_HV=int(sum(hvg-hvm)),interaction=int(delta.sum()),lo=lo,hi=hi))
        m=group['hvm']['summary']
        gate={}
        for a in ('raw','linear','hvg','rect'):
            ref=group[a]['summary']
            baseline=a in ('raw','linear')
            control_ok=baseline or all(m[k]<=ref[k] for k in prefix_keys+['lut','dict_bytes','files'])
            gate[a]=dict(cost=(100*m['total']<=95*ref['total'] if baseline else m['total']<ref['total']),
                         peak=m['peak']<=ref['peak'],paid=m['paid']<=ref['paid'],prefix=control_ok)
        gates[role]=gate
        print(role,gate)
    write_rows(out/'summary.csv',stats)
    write_rows(out/'effects.csv',effects)
    write_rows(out/'interaction.csv',interactions)
    nominate=all(all(d.values()) for g in gates.values() for d in g.values())
    save(out/'decision.json',dict(nominate_offline=nominate,gates=gates,probe_updates=0,formal=False,
        pairs=50,controls=500,files_new=400,images=100,max_rss=max(int(v['peak_rss']) for v in traces),
        min_free=min(int(v['free']) for v in traces),summary=sha(out/'summary.csv'),
        paired=sha(out/'effects.csv'),interaction=sha(out/'interaction.csv')))
    print('eligible offline only',nominate)


FUN['report']=report

def vertical_range(links, black):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching as assign

    left={j:i for i,j in enumerate(np.flatnonzero(black))}
    right={j:i for i,j in enumerate(np.flatnonzero(np.logical_not(black)))}
    n,b=len(left),len(right)
    is_v={}
    for u,v,vertical in links:
        if not black[u]:u,v=v,u
        key=(left[u],right[v])
        assert key not in is_v
        is_v[key]=int(vertical)
    bounds=[]
    for penalty in (1,0):
        cost=[(i,b+i,n+2) for i in range(n)]
        cost.extend((i,j,1+(axis==penalty)) for (i,j),axis in is_v.items())
        x,y,z=zip(*cost)
        row,col=assign(csr_matrix((z,(x,y)),shape=(n,b+n)))
        assert len(row)==n and len(set(col))==n
        real=[is_v[i,j] for i,j in zip(row,col) if j<b]
        bounds.append((len(real),sum(real)))
    assert bounds[0][0]==bounds[1][0] and bounds[0][1]<=bounds[1][1]
    return bounds[0][0],bounds[0][1],bounds[1][1]


def envelope(out):
    import scipy
    wires(out)
    grid=[(i,j,j-i==3) for i in range(6) for j in (i+1,i+3)
          if j<6 and (j-i==3 or i%3!=2)]
    grid_black=[(i//3+i%3)%2==0 for i in range(6)]
    for code in range(1<<len(grid)):
        allowed=[edge for k,edge in enumerate(grid) if code>>k&1]
        best,counts=0,[0]
        for size in (1,2,3):
            valid=[sum(m[2] for m in p) for p in itertools.combinations(allowed,size)
                   if len({x for i,j,_ in p for x in (i,j)})==2*size]
            if valid:best,counts=size,valid
        assert vertical_range(allowed,grid_black)==(best,min(counts),max(counts))
    table=rect.dictionary(PRIOR/'rect.dict','rect')[0]
    frames={(int(v['i']),v['arm']):v for v in rows(out/'images.csv')}
    tie=[]
    with np.load(out/'dual.npz') as d:
        for i in range(100):
            guard()
            links=[(int(u),int(v),table[t][0]==2) for t,u,v in d[f'{i}_hv_edges']]
            opt,lo,hi=vertical_range(links,BLACK)
            hvm=frames[i,'hvm']
            vertical=int(hvm['v'])
            delta=opt-int(frames[i,'hm']['selected'])
            assert opt==len(d[f'{i}_hv_cover'])==int(hvm['selected'])
            assert 0<=delta<=lo<=vertical<=hi
            tie.append(dict(i=i,role=hvm['role'],opt=opt,net_vertical=delta,
                     min_v=lo,used_v=vertical,max_v=hi,displaced_h=vertical-delta,
                     min_displaced_h=lo-delta,tie_spread=hi-lo))
    write_rows(out/'orientation.csv',tie)
    checks=[]
    for role in ('fit','dev'):
        sub=[d for d in tie if d['role']==role]
        print(role,'scipy',scipy.__version__,{k:sum(d[k] for d in sub) for k in list(sub[0])[2:]},
              'net positive',sum(d['net_vertical']>0 for d in sub))
        for f,idcol,keys in [('prefix','i',['anchors','shape_tests','neighbor_reads','dense_mask','allowed_labels']),
                            ('b2','name',['paid','total','peak'])]:
            a={(w[idcol],w['arm']):w for w in rows(out/(f+'.csv')) if w['role']==role}
            for base in ['hvg','rect']:
                for key in keys:
                    changes={i:int(a[i,'hvm'][key])-int(a[i,base][key]) for i,arm in a if arm==base}
                    up={i:v for i,v in changes.items() if v>0}
                    checks.append(dict(role=role,base=base,level=f,metric=key,delta=sum(changes.values()),
                          lower=sum(v<0 for v in changes.values()),equal=sum(v==0 for v in changes.values()),
                          higher=len(up),higher_by=' '.join(f'{i}:+{v}' for i,v in up.items())))
                    if up:print('increase',checks[-1])
    write_rows(out/'exceptions.csv',checks)


FUN['envelope']=envelope

def changed_components(base, after):
    # Symmetric difference of two matchings consists of alternating paths and cycles.
    same=base & after
    graph=defaultdict(list)
    for phase,edges in enumerate((base-same,after-same)):
        for t,u,v in edges:
            graph[u].append((v,t,phase))
            graph[v].append((u,t,phase))
    unseen=set(graph)
    while unseen:
        root=min(unseen)
        stack=[root]
        group=set()
        while stack:
            u=stack.pop()
            if u in group:continue
            group.add(u)
            assert 0<len(graph[u])<=2 and len({p for v,t,p in graph[u]})==len(graph[u])
            stack.extend(v for v,_,_ in graph[u])
        unseen-=group
        ends=sorted(j for j in group if len(graph[j])==1)
        assert len(ends) in (0,2)
        u=ends[0] if ends else root
        first=u
        path=[]
        last=None
        while True:
            step=sorted(edge for edge in graph[u] if edge[0]!=last)
            if not step:break
            v,t,phase=step[0]
            path.append((phase,t,u,v))
            last,u=u,v
            if u==first:break
        assert len(path)==len(group)-bool(ends)
        yield path,not ends


def witness(out):
    wires(out)
    table=rect.dictionary(PRIOR/'rect.dict','rect')[0]
    count=rows(out/'images.csv')
    pos={(int(x['i']),x['arm']):x for x in rows(out/'positions.csv')}
    groups=[]
    sheets=[]
    for i in range(100):
        guard()
        role='fit' if i<80 else 'dev'
        used={}
        for a in MODES:
            buf=(out/'wire'/f'{i}.{a}').read_bytes()
            rgb,ids,anchors=restricted(buf,table,a)
            pairs=set()
            for t,j in zip(ids,anchors):
                if t<256:continue
                y,x,c=COORD[j]
                h,w,b=table[t]
                k=int(ADDR[y+h-1,x+w-1,c])
                assert bytes([rgb[y,x,c],rgb[y+h-1,x+w-1,c]])==b
                pairs.add((int(t),int(j),k))
            assert len(pairs)==N-len(ids)
            used[a]=pairs
        for base in ['hvg','hm']:
            differences=list(changed_components(used[base],used['hvm']))
            assert len(used[base]^used['hvm'])==sum(len(p) for p,_ in differences)
            net=0
            for j,(p,cycle) in enumerate(differences):
                delta=sum(2*f-1 for f,t,u,v in p)
                vs=sum(f for f,t,u,v in p if table[t][0]==2)
                assert delta in (0,1)
                if base=='hm' and delta:assert vs
                net+=delta
                groups.append(dict(i=i,role=role,base=base,part=j,edges=len(p),axis_changes=vs,
                    cycle=int(cycle),saved=delta,path=' '.join(f'{f}.{t}.{u}.{v}' for f,t,u,v in p)))
            assert len(used[base])+net==len(used['hvm'])
            if i>=80 and base=='hvg':
                pair=pos[i,base]['pair']
                pp=pos[i,'hvm']
                assert pair==pp['pair']
                items=[]
                for j,(p,cycle) in enumerate(differences):
                    nodes=sorted({u for f,t,s,d in p for u in (s,d)})
                    assert len({COORD[u][2] for u in nodes})==1
                    c=COORD[nodes[0]][2]
                    ys,xs,_=zip(*(COORD[u] for u in nodes))
                    x0,y0=min(xs),min(ys)
                    def xy(u):
                        y,x,_=COORD[u]
                        return 48+96*(x-x0),48+96*(y-y0)
                    width=96*(max(xs)-x0+1)
                    height=96*(max(ys)-y0+1)
                    def panel(phase):
                        parts=[f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
                        color=('#b3540a','#12634f')[phase]
                        for f,t,u,v in p:
                            if f!=phase:continue
                            x,y=xy(u)
                            a,b=xy(v)
                            parts.append(f'<path stroke="{color}" stroke-width="6" d="M{x} {y}L{a} {b}"><title>词 {t}</title></path>')
                        for n in nodes:
                            y,x,_=COORD[n]
                            a,b=xy(n)
                            parts.append(f'<circle cx="{a}" cy="{b}" r="19" fill="white" stroke="#456"/>'
                              f'<text x="{a}" y="{b+5}" text-anchor="middle">{rgb[y,x,c]}</text>'
                              f'<text x="{a}" y="{b+36}" text-anchor="middle" font-size="11">({y}, {x})</text>')
                        parts.append('</svg>')
                        return ''.join(parts)
                    labels=['、'.join(str(t) for f,t,u,v in p if f==phase) or '全字面' for phase in (0,1)]
                    items.append(f'<details{" open" if not j and i==80 else ""}><summary>改配 {j+1}　{"RGB"[c]} 通道　{len(p)} 条交替边</summary>'
                          f'<div><section>原贪心　{labels[0]}<br>{panel(0)}</section>'
                          f'<section>最大匹配　{labels[1]}<br>{panel(1)}</section></div></details>')
                sheets.append(f'<article id="i{i}"><h2>图 {i}　与图 {pair} 同批</h2>'
                    f'<p>词数 {pos[i,base]["active"]} → {pp["active"]}　每图实付 {pos[i,base]["paid"]} → {pp["paid"]}</p>'
                    +''.join(items)+'</article>')
    write_rows(out/'paths.csv',groups)
    toc=' '.join(f'<a href="#i{i}">{i}</a>' for i in range(80,100))
    put(out/'paths.html',('''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>横纵双元词的实际改配</title>
<style>body{max-width:1000px;margin:auto;padding:2em;color:#183249;background:#f6f7f8;font:16px/1.6 system-ui}
article{background:white;padding:1em 2em;margin:1em 0;border-radius:16px}
summary{cursor:pointer;padding:6px 0;border-top:1px solid #dae1e6}div{display:flex;gap:32px;overflow:auto}
section{padding:12px;color:#91460e}section+section{color:#12634f}svg{font:14px monospace}
nav{position:sticky;top:0;background:#f6f7f8;padding:8px}a{color:#12634f;margin-right:8px}</style>
<h1>同一张图，哪些边能换出更短的词流？</h1>
<p>已见开发集，横纵双元词。仅显示两条真实码流之间改动的部分。圆内为通道值，圆下为从零起的行、列。彩线连接配对的两个值，孤点按字面支付。每个小图保留原有相对坐标。实付按同批两张较长的长度确定。</p>'''
         +'<nav>'+toc+'</nav>'+''.join(sheets)+'</html>').encode())
    for role in ('fit','dev'):
        for base in ('hvg','hm'):
            picks=[d for d in groups if d['base']==base and d['role']==role]
            print(role,base,'paths',len(picks),'positive lengths',Counter(d['edges'] for d in picks if d['saved']),
                  'same length',sum(1-d['saved'] for d in picks))
    print('example',next(d for d in groups if d['i']==80))


FUN['witness']=witness

def stability(out):
    wires(out)
    assert sha(out/'b2.csv')==read(out/'traces.json')['files']['b2.csv']
    obs=rows(out/'b2.csv')
    routes=[]
    leave=[]
    for role in ('fit','dev'):
        idx={(x['name'],x['arm']):x for x in obs if x['role']==role}
        batches=[i for i,a in idx if a=='raw']
        for name in batches:
            for base in ['hm','hvg','hg','rect']:
                old=idx[name,base]
                new=idx[name,'hvm']
                u,v=sorted(('l0','l1'),key=lambda k:-int(old[k]))
                gap=int(old[u])-int(old[v])
                longer=int(old[u])-int(new[u])
                shorter=int(old[v])-int(new[v])
                switch=max(0,longer-shorter-gap)
                saved=2*(longer-switch)
                assert int(old['paid'])-int(new['paid'])==saved
                assert int(new['pad'])-int(old['pad'])==shorter+longer-saved
                routes.append(dict(role=role,name=name,base=base,old_long=old['left' if u=='l0' else 'right'],
                    gap=gap,old_long_saved=longer,old_short_saved=shorter,switched_by=switch,
                    active_saved=longer+shorter,paid_saved=saved,pad_added=shorter+longer-saved,
                    flop_saved=int(old['total'])-int(new['total'])))
        for drop in batches:
            cost={}
            peak={}
            for arm in ('raw','linear','rect',*MODES):
                remain=[idx[j,arm] for j in batches if j!=drop]
                cost[arm]=sum(int(x['total']) for x in remain)
                peak[arm]=max(int(x['peak']) for x in remain)
            vertical_g=cost['hg']-cost['hvg']
            rematch_hv=cost['hvg']-cost['hvm']
            vertical_m=cost['hm']-cost['hvm']
            rematch_h=cost['hg']-cost['hm']
            assert vertical_g+rematch_hv==vertical_m+rematch_h
            gate=all(100*cost['hvm']<=95*cost[a] for a in ('raw','linear'))
            peak_ok=all(peak['hvm']<=peak[a] for a in ('raw','linear','rect','hvg'))
            leave.append(dict(role=role,omitted=drop,raw=1-cost['hvm']/cost['raw'],rust=1-cost['hvm']/cost['linear'],
                      costs_ok=int(gate),peak_ok=int(peak_ok),vertical_g=vertical_g,rematch_hv=rematch_hv,
                      vertical_m=vertical_m,rematch_h=rematch_h,interaction=rematch_hv-rematch_h))
        cur=[x for x in leave if x['role']==role]
        print(role,'leave out',len(cur),'cost failures',[x['omitted'] for x in cur if not x['costs_ok']],
             'peak failures',[x['omitted'] for x in cur if not x['peak_ok']])
        print({k:(min(d[k] for d in cur),max(d[k] for d in cur)) for k in ['raw','rust','vertical_g','vertical_m','rematch_hv','rematch_h']})
        for base in ['hm','hvg']:
            act=[x for x in routes if x['role']==role and x['base']==base]
            print(base,{k:sum(d[k] for d in act) for k in ['old_long_saved','old_short_saved','switched_by','paid_saved','pad_added']})
    write_rows(out/'leave_one.csv',leave)
    write_rows(out/'padding.csv',routes)


FUN['stability']=stability
if __name__=='__main__':main()
