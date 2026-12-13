"""Measure the sensitivity to B2 partners, holding the tokenizer fixed."""
from fractions import Fraction
from functools import lru_cache
from math import prod, sqrt
import numpy as np

from cifar10_b2_select import net, ARMS, price, pairs, read, save, table, write, sha, check
from cifar10_b2_eval import load


def peak(n,v):
    return 24*n*n + (1588+8*v)*n + 50888+296*v


def extrema(b,c,direction):
    # Min or max over common partitions. No ordering is fed back to the trials.
    m=len(b)
    def solve(num,den):
        @lru_cache(None)
        def rec(mask):
            if not mask:
                return 0,0,0
            i=(mask&-mask).bit_length()-1
            sub=mask^(1<<i)
            q=sub
            best=None
            while q:
                bit=q&-q
                j=bit.bit_length()-1
                q-=bit
                _,base,cost=rec(sub^bit)
                base+=b[i][j]
                cost+=c[i][j]
                key=direction*((base-cost)*den-num*base)
                if best is None or key>best[0]:
                    best=(key,base,cost)
            return best
        value=rec((1<<m)-1)
        rec.cache_clear()
        return value
    _,base,cost=solve(0,1)
    diff=base-cost
    ratio=Fraction(diff,base)
    for it in range(20):
        score,base,cost=solve(ratio.numerator,ratio.denominator)
        if score==0:
            return dict(absolute=diff,relative=str(ratio),relative_float=float(ratio),iterations=it+1)
        assert score>0
        ratio=Fraction(base-cost,base)
    raise ArithmeticError('ratio bound did not close')


def moment(b,c):
    # Each edge has probability 1/(n-1). Two disjoint edges have joint probability
    # 1/((n-1)(n-3)); overlapping distinct edges cannot coexist.
    m=len(b)
    deg=[0]*m
    sq=total=baseline=0
    for i in range(m):
        for j in range(i+1,m):
            v=b[i][j]-c[i][j]
            total+=v
            sq+=v*v
            baseline+=b[i][j]
            deg[i]+=v
            deg[j]+=v
    mean=Fraction(total,m-1)
    second=Fraction(sq,m-1)+Fraction(total*total+sq-sum(d*d for d in deg),(m-1)*(m-3))
    return dict(mean=str(mean),sd=sqrt(second-mean**2),relative=total/baseline)


def compare(role,lengths,arm,boot):
    b,c=lengths[arm],lengths['cost']
    n=len(c)
    f,g=price(np.maximum.outer(b,b),ARMS[arm])*2,price(np.maximum.outer(c,c))*2
    p=pairs(n)
    j,k=p.T
    base,selected=f[j,k],g[j,k]
    changes=base-selected
    rb=base[boot].sum(1)
    rc=selected[boot].sum(1)
    res=dict(role=role,arm=arm,benefit=int(changes.sum()),
             save=float(1-selected.sum()/base.sum()),
             ci=np.quantile(1-rc/rb,[.025,.975]).tolist(),
             better=int((changes>0).sum()),equal=int((changes==0).sum()),worse=int((changes<0).sum()))
    ideal=int(price(b,ARMS[arm]).sum()-price(c).sum())
    res.update(ideal=ideal,padding=res['benefit']-ideal)
    for name,pp in [('normal',p),('rotate',pairs(n,True))]:
        x,y=pp.T
        res[name]=dict(base=int(f[x,y].sum()),selected=int(g[x,y].sum()),
                       relative=float(1-g[x,y].sum()/f[x,y].sum()))
    res['all']=moment(f.tolist(),g.tolist())
    if role=='dev':
        for label,d in [('min',-1),('max',1)]:
            res[label]=extrema(f.tolist(),g.tolist(),d)
    return res


def details(role,arm,batches,sizes,raw,kind):
    f=sizes[arm]
    p=pairs(len(f),kind=='rotate')
    v=ARMS.get(arm,768)
    offset=80 if role=='dev' else 0
    output=[]
    for j,(l,r) in enumerate(p.tolist()):
        x,y=int(f[l]),int(f[r])
        n=max(x,y)
        name=role+str(j+offset//2)
        q=net.paid(2,n,v,'global')
        expected=peak(n,v)
        actual=arm!='floor' and kind=='normal'
        if actual:
            m=batches[name,arm]
            assert [int(m['left']),int(m['right'])]==[offset+l,offset+r]
            assert all(int(m[t])==val for t,val in q.items())
            assert int(m['peak'])==expected and int(m['pad'])==abs(x-y)
        ideal=price(x,v)+price(y,v)
        output.append(dict(role=role,order=kind,batch=name,arm=arm,measured=actual,
            left=l+offset,right=r+offset,nleft=x,nright=y,valid=x+y,pad=abs(x-y),
            long_id=offset+(l if x>=y else r),ties=x==y,
            ideal=ideal,padding_fee=q['total']-ideal,peak=expected,**q))
    return output


def verify_ops(out,bills):
    rows=[]
    for idx,row in bills.items():
        name,a=idx
        path=out/'ops'/f'{name}-global-{a}.json'
        check(path,row['proof'])
        ticket=read(path)
        assert ticket['available_min']>4*1024**3
        assert ticket['executed']
        for op in ticket['matmul']:
            x,y,z=op['x'],op['y'],op['z']
            assert x[-1]==y[-2] and z==x[:-1]+[y[-1]]
            assert prod(z)*x[-1]*2==op['flop']
            assert op['flop']*3==int(row[op['section']])
        acts={}
        for ph in ('forward','backward'):
            high=ticket['peaks'][ph]
            assert high['bytes']==sum(g['size'] for g in high['tensors'])
            assert high['bytes']==max(g['live'] for g in ticket['ops'] if g['phase']==ph)
            for op,scale in [('_softmax',int(row['edges'])),('_log_softmax',int(row['paid'])*ARMS[a]),
                            ('native_layer_norm',int(row['paid'])*72),('gelu',int(row['paid'])*96)]:
                key='aten.'+op+('' if ph=='forward' else '_backward'+('_data' if 'softmax' in op else ''))+'.default'
                actual=sum(prod(g['shapes'][0]) for g in ticket['ops'] if g['op']==key)
                assert actual==scale
                acts[ph+'_'+op.lstrip('_')]=actual
        rows.append(dict(name=name,arm=a,**acts))
    write(out/'activation.csv',rows)


def run(out):
    data=load(out)
    net.guard()
    images=table(out/'images.csv')
    bills={(t['name'],t['arm']):t for t in table(out/'measured.csv')}
    assert len(images)==600 and len(bills)==300
    verify_ops(out,bills)
    stats=[]
    charges=[]
    tests={}
    roles={}
    occupancy=[]
    gates={}
    rng=np.random.default_rng(131218)
    for role,num in [('fit',80),('dev',20)]:
        offset=80 if role=='dev' else 0
        lengths={a:np.array([len(data[f'{a}{i}']) for i in range(offset,offset+num)]) for a in ARMS}
        lengths['floor']=np.array([int(x['floor']) for x in images if x['role']==role and x['arm']=='raw'])
        boot=rng.integers(num//2,size=(4096,num//2))
        tests[role]={}
        roles[role]={}
        for a,f in lengths.items():
            rows=[x for x in images if x['role']==role and x['arm']==a]
            v=ARMS.get(a,768)
            d={}
            for label in ('normal','rotate'):
                sub=details(role,a,bills,lengths,lengths['raw'],label)
                charges.extend(sub)
                sums={k:sum(x[k] for x in sub) for k in ('valid','pad','paid','ideal','padding_fee','total',
                       'qkv','project','expand','contract','qk','av','head','matrix_bytes','logit_bytes')}
                longest=max(sub,key=lambda x:x['L'])
                sums.update(peak=longest['peak'],worst=longest['batch'],longest=longest['L'],
                            high_image=longest['long_id'])
                assert sums['valid']==int(f.sum()) and sums['paid']==sums['valid']+sums['pad']
                assert sums['total']==sums['ideal']+sums['padding_fee']
                # Head penalty at actual paid lengths, then same-head length contrast.
                sums['extra_head']=sums['paid']*6*24*(v-256)
                sums['gain_at_256']=num*price(3072,256)-sums['total']+sums['extra_head']
                d[label]=sums
                stats.append(dict(role=role,arm=a,order=label,**sums))
            assert d['normal']['peak']==d['rotate']['peak']
            roles[role][a]=d
            if a=='floor':
                continue
            ids=np.concatenate([data[f'{a}{i}'] for i in range(offset,offset+num)])
            used=np.bincount(ids,minlength=v)
            side=int(rows[0]['book'])
            frame=sum(int(x['frame']) for x in rows)
            d['file']=dict(frame=frame,side=side,shared=frame+side,private=frame+num*side,
                       bits=sum(int(x['bits']) for x in rows),fill=sum(int(x['fill']) for x in rows),
                       unique=int((used>0).sum()),unique_multi=int((used[256:]>0).sum()),
                       n_single=int(used[:256].sum()),n_multi=int(used[256:].sum()),
                       unseen=sum(int(x['unseen']) for x in rows))
            for j,n in enumerate(used):
                occupancy.append(dict(role=role,arm=a,id=j,count=int(n)))
            if a=='cost':
                continue
            tests[role][a]=compare(role,lengths,a,boot)
            print(role,a,tests[role][a]['save'],tests[role][a]['all'],flush=True)
        gates[role]={}
        for a in tests[role]:
            b=roles[role][a]['normal']
            c=roles[role]['cost']['normal']
            gates[role][a]=dict(total=20*c['total']<=19*b['total'],
                                  peak=c['peak']<=b['peak'],rotation=tests[role][a]['rotate']['relative']>0)
    write(out/'pairs.csv',charges)
    write(out/'summary.csv',stats)
    write(out/'occupancy.csv',occupancy)
    ok=all(flag for g in gates.values() for x in g.values() for flag in x.values())
    save(out/'decision.json',dict(roles=roles,tests=tests,gate=gates,propose=ok,
         all_dev_pairings=prod(range(1,20,2)),bootstrap=4096,seed=131218,
         score='matrix operations only',training=False,formal=False))
    print('cost and peak gate',ok)
