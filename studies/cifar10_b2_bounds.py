"""Post-lock evidence. Allocate a pair's cost change between its two images."""
from collections import defaultdict
from math import prod
from fractions import Fraction

from cifar10_b2_select import ARMS,net,price,table,read,save,write,check,sha


def decompose(out):
    q={(x['order'],x['batch'],x['arm']):x for x in table(out/'pairs.csv')}
    decision=read(out/'decision.json')
    report=[]
    detail=[]
    steps=[]
    for row in table(out/'elimination.csv'):
        k=int(row['step'])
        steps.append(dict(step=k,zero=int(row['change'])==0,
                       valid=int(row['extra_tokens']),matrix=int(row['change']),
                       ideal=int(row['ideal_change']),singleton=int(row['tied'])==1))
    history={}
    for name,entries in [('all',steps),('no_price_change',[d for d in steps if d['zero']])]:
        history[name]=dict(count=len(entries),**{key:sum(d[key] for d in entries)
                                 for key in ('valid','matrix','ideal','singleton')})
    assert len(steps)==1089
    for key,stat in [('valid','valid'),('matrix','total'),('ideal','ideal')]:
        roles=decision['roles']['fit']
        assert history['all'][key]==roles['cost']['normal'][stat]-roles['floor']['normal'][stat]
    save(out/'deletions.json',history)
    for (order,batch,arm),baseline in q.items():
        if arm in ('raw','floor','cost'):
            continue
        role=baseline['role']
        treatment=q[order,batch,'cost']
        base=list(map(int,(baseline['nleft'],baseline['nright'])))
        fixed=list(map(int,(treatment['nleft'],treatment['nright'])))
        # Change the left length first or second, average. Do not run a mixed-book network.
        a,d=int(baseline['total']),int(treatment['total'])
        b=2*price(max(fixed[0],base[1]))
        c=2*price(max(base[0],fixed[1]))
        for i,(side,contrib) in enumerate([('left',(a-b+c-d)//2),('right',(a-c+b-d)//2)]):
            which='tie' if base[0]==base[1] else ('long' if base[i]==max(base) else 'short')
            saved=base[i]-fixed[i]
            detail.append(dict(order=order,role=role,arm=arm,batch=batch,image=baseline[side],
                  other=baseline['right' if not i else 'left'],group=which,before=base[i],after=fixed[i],
                  before_gap=abs(base[0]-base[1]),after_gap=abs(fixed[0]-fixed[1]),saved=saved,
                  cost_saved=contrib,no_pad=price(base[i])-price(fixed[i])))
    write(out/'by_image.csv',detail)
    for role in ('fit','dev'):
        for order in ('normal','rotate'):
            for arm in ('rank','uni','freq','em'):
                subset=[j for j in detail if (j['role'],j['order'],j['arm'])==(role,order,arm)]
                assert len(subset)==(80 if role=='fit' else 20)
                check_sum=decision['tests'][role][arm][order]
                assert sum(x['cost_saved'] for x in subset)==check_sum['base']-check_sum['selected']
                assert sum(x['no_pad'] for x in subset)==decision['tests'][role][arm]['ideal']
                for group in ('long','short','tie'):
                    a=[x for x in subset if x['group']==group]
                    report.append(dict(role=role,order=order,arm=arm,group=group,n=len(a),
                        shorter=sum(x['saved']>0 for x in a),same=sum(x['saved']==0 for x in a),
                        longer=sum(x['saved']<0 for x in a),positions=sum(x['saved'] for x in a),
                        benefit=sum(x['cost_saved'] for x in a),no_pad=sum(x['no_pad'] for x in a)))
    write(out/'by_side.csv',report)
    print(history)
    for j in report:
        if j['group']!='tie' and j['arm']=='freq':
            print(j)


def crosscheck(out):
    audit=out.parent/'audit'
    checks={}
    audit_pairs=table(audit/'bills.csv')
    frames={(d['arm'],int(d['i'])):d for d in table(audit/'images.csv')}
    for row in table(out/'images.csv'):
        d=frames[row['arm'],int(row['i'])]
        for a,b in [('rgb','rgb'),('wire','file'),('frame','bytes'),('n','length')]:
            assert row[a]==d[b]
    assert len(frames)==600
    ops=read(audit/'ops.json')
    check(out/'measured.csv',ops['ledger'])
    decision=read(out/'decision.json')
    proof=read(out/'certificate.json')
    match=read(audit/'matching.json')['results']
    moments=read(audit/'moments.json')['summary']
    bills={(d['role'],d['arm'],d['schedule'],d['left'],d['right']):d for d in audit_pairs}
    for j in table(out/'pairs.csv'):
        key=(j['role'],'pool' if j['arm']=='floor' else j['arm'],
             'primary' if j['order']=='normal' else 'swap',j['left'],j['right'])
        d=bills[key]
        for a,b in [('L','L'),('peak','peak'),('valid','n'),('total','cost'),('paid','paid'),('pad','pad')]:
            assert j[a]==d[b],(key,a)
    for role,tests in decision['tests'].items():
        checks[role]={}
        for k,v in read(audit/f'price-{role}.json')['checks'].items():
            assert proof[role][k]==v
        for arm,j in tests.items():
            m=moments[role][arm]
            assert Fraction(j['all']['mean'])==Fraction(m['mean'])
            assert abs(j['all']['sd']-m['sd'])<1e-4
            if role=='dev':
                for op in ('min','max'):
                    q=match[arm][op]
                    assert j[op]['absolute']==q['absolute']['benefit']
                    assert Fraction(j[op]['relative'])==Fraction(q['relative']['benefit'],q['relative']['baseline'])
            checks[role][arm]=True
    assert decision['all_dev_pairings']==prod(range(1,20,2))
    save(out/'verified.json',dict(checked=checks,bills=len(bills),frames=len(frames),ops=ops['ops'],
         pairs=sha(out/'pairs.csv'),audit_pairs=sha(audit/'bills.csv'),prices=sha(out/'certificate.json'),
         decision=sha(out/'decision.json')))
    print('agree',len(bills),len(frames),ops['ops'])


def run(out,phase):
    if phase=='certificate':
        import cifar10_b2_certificate
        cifar10_b2_certificate.run(out)
    elif phase=='account':
        import cifar10_b2_account
        cifar10_b2_account.run(out)
    elif phase=='split':
        decompose(out)
    elif phase=='verify':
        crosscheck(out)
    elif phase=='review':
        import cifar10_b2_review
        cifar10_b2_review.run(out)
    else:
        raise ValueError(phase)
