"""Algebra, full support of within-class reference resampling, and matched historical controls."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

from cifar10_fm_common_vae import guard, read, save, setup, sha
from cifar10_fm_common_vae_stats import kernel, off, summary, two


LOW = Path('tmp/2026-12-08-cifar-common-lowpass/run-r01')


def effects(f,group,control,g,r):
    out,by_ref = {},{}
    for i,j in product('01',repeat=2):
        a,b,y = [f[k+'_'+n] for k,n in [(group,i),(control,i),('reference',j)]]
        aa,bb = kernel(a,a),kernel(b,b)
        diff = kernel(a,y)-kernel(b,y)
        by_ref[i+j] = off(aa-bb,g[:1])[0]-2*diff.mean(0)
        out[i+j] = off(aa-bb,g)-2*(g@diff*r).sum(1)/(g.sum(1)*r.sum(1))
    dx = lambda a: (kernel(f[a+'_1'],f['reference_1'])-kernel(f[a+'_0'],f['reference_1'])
                    -kernel(f[a+'_1'],f['reference_0'])+kernel(f[a+'_0'],f['reference_0']))
    mixed = -2*(g@(dx(group)-dx(control))*r).sum(1)/(g.sum(1)*r.sum(1))
    np.testing.assert_allclose(mixed,out['11']-out['10']-out['01']+out['00'],rtol=0,atol=1e-11)
    return out,by_ref


def check_low(f,g,r,lock,out):
    report = read(LOW/'report.json')
    contract = read(LOW/'pixel-contract.json')
    assert sha(LOW/'pixel-contract.json')==report['pixel_contract_sha256']
    assert sha(LOW/'features.npz')==report['features_sha256']
    assert sha(LOW/'common-rgb8.npz')==contract['pixel_sha256']
    assert not contract['formal_data_read'] and not report['formal_data_read']
    assert contract['identities']==[row['identity'] for row in lock['identities']]
    assert contract['reference_ids']==lock['references']
    low = {}
    with (np.load(LOW/'common-rgb8.npz') as rgb, np.load(LOW/'features.npz') as old,
          np.load(out/'pixels.npz') as new):
        for name in ['reference']+[p+'_'+arm for p in ('38','40') for arm in ('raw','exact','pixel','vae','vq')]:
            np.testing.assert_array_equal(new[name+'_0'],rgb['original_'+name],strict=True)
            np.testing.assert_allclose(f[name+'_0'],old['original_'+name],atol=1e-6,rtol=0)
            low[name] = old['lowpass_'+name]
    result = {}
    for p,a in product(('38','40'),('vae','vq')):
        key = p+'_'+a
        other = p+'_exact'
        filt = two(low[key],low['reference'],g,r)-two(low[other],low['reference'],g,r)
        assert abs(filt[0]-(report['cases'][p]['scores']['lowpass'][a]['image']['estimate']-
                            report['cases'][p]['scores']['lowpass']['exact']['image']['estimate']))<1e-9
        delta,_ = effects(f,key,other,g,r)
        result[key] = dict(original=summary(delta['00']),common_filter=summary(filt),
                           common_vae=summary(delta['11']),vae_minus_filter=summary(delta['11']-filt))
    return result


def check(out):
    guard()
    primary = read(out/'score.json')
    lock = read(out/'binding.json')
    assert sha(out/'features.npz')==primary['feature_sha256']
    assert sha(out/'resample.npz')==primary['weights_sha256']
    assert np.array_equal(lock['labels'],np.arange(10).repeat(2))
    with np.load(out/'features.npz') as mat, np.load(out/'resample.npz') as weights:
        f = {k:mat[k] for k in mat.files}
        g,r = weights['g'],weights['r']
    # Each row encodes a reachable bootstrap reference multiset. These are NOT equally probable.
    index = np.array(list(product(range(3),repeat=10)),dtype=np.int8)
    support = np.stack([index,2-index],axis=2).reshape(-1,20)
    assert len(support)==59049
    checks = {}
    for name,base in primary['effects'].items():
        p,a,b = name.split('_')
        arm = ('38' if p=='delivery' else p)+'_'+a
        v,c = effects(f,arm,p+'_'+b,g,r)
        refs = {}
        for k in ('00','11','11-00'):
            vec = c[k] if k in c else c['11']-c['00']
            sample = v[k] if k in v else v['11']-v['00']
            for stat,data in summary(sample).items():
                np.testing.assert_allclose(data,base[k][stat],atol=1e-10,rtol=0)
            assert abs(vec.mean()-base[k]['estimate'])<1e-10
            values = support@vec/20
            bounds = [float(values.min()),float(values.max())]
            np.testing.assert_allclose(bounds,[vec.reshape(10,2).min(1).mean(),
                                               vec.reshape(10,2).max(1).mean()],rtol=0,atol=1e-11)
            refs[k] = dict(range=bounds,contribution=vec.tolist())
        checks[name] = dict(reference=refs,half=summary(v['11']-.5*v['00']))
    result = dict(contrast=checks,matched_lowpass=check_low(f,g,r,lock,out),reference_count=len(support),
                  checks_sha256=sha(out.parent/'checks.md'),source=sha(out/'score.json'),
                  lowpass_source=sha(LOW/'report.json'))
    save(out/'cross-check.json',result)
    print('Verified all joint interactions and reference ranges',len(checks),len(support))
    print('Matched historical input pixels',2*5*12+20)


def tables(out):
    guard()
    primary = read(out/'score.json')
    d = read(out/'projection.json')
    l2 = read(out/'drift.json')['feature_l2']
    with (out/'individual.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['arm_pass','index','identity','input_sha256','rgb_sha256','mae','rmse','psnr','max_abs',
                         'changed_values','changed_pixels','bias_r','bias_g','bias_b','cls_l2','output'])
        for key,rows in d['rows'].items():
            for i,row in enumerate(rows):
                path = f'png/{key}-{i:02}.png'
                assert (out/path).exists()
                writer.writerow([key,i,row['identity'],row['source'],row['result'],row['mae'],row['rmse'],
                                 row['psnr'],row['max_abs'],row['changed_values'],row['changed_pixels'],
                                 *row['bias_rgb'],l2[key][i],path])
    with (out/'paired.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['family','key','contrast','estimate','basic95_l','basic95_h',
                         'delete_id_low','delete_id_high','delete_class_low','delete_class_high'])
        for family in ('scores','effects'):
            for key,values in primary[family].items():
                for name,x in values.items():
                    writer.writerow([family,key,name,x['estimate'],*x['basic95'],min(x['delete_id']),
                                     max(x['delete_id']),min(x['delete_class']),max(x['delete_class'])])
    print('Wrote individual and paired evidence')


if __name__=='__main__':
    folder,phase = setup()
    if phase!='checks':
        raise ValueError(phase)
    check(folder)
    tables(folder)
