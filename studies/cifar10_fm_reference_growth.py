"""Extend the frozen CIFAR-10 reference-coverage panel with CPU engineering identities."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_bpe_fit_exposure as bpe_codec
from cifar10_bpe80_dense_terminal import load_model, tail
from cifar10_fm_endpoint24 import StatesCapture, vocab_and_lengths
import cifar10_fm_endpoint_conditional as conditional
from cifar10_fm_five_budget_quality import ASSET, ATTRIBUTION, FIT80, FROZEN, ROOT, SEED, features, mmd, rgb8
from cifar10_fm_five_exclusive38 import FIVE, OUT as EXCLUSIVE, decoded
from cifar10_fm_length_template import save
from cifar10_fm_reference_coverage import OUT as PREVIOUS, array_hash, proximity
from cifar10_fm_sample_shards import generate, pilot, read, sha
from transformers import ViTForImageClassification, ViTImageProcessor

OUT = ROOT/'2026-12-08-cifar-reference-growth'
COVER = PREVIOUS/'run-r01'
BASE = EXCLUSIVE/'run-r01'
FORMAL = ROOT/'2026-12-03-cifar-bpe80-shard-ready/run/manifest.json'
LEGACY = ROOT/'2026-12-02-cifar-shards/run/manifest.json'
DOMAIN = 'mbpe-ref-growth-dev-v1'
N = 24
ROUTES = ('vae','vq','bpe','exact')
NODES = (12,18,24,36)


def hashed(slot,purpose):
    return int.from_bytes(sha256(f'{DOMAIN}/{SEED}/{slot}/{purpose}'.encode()).digest()[:8],'little')


def lock(out):
    words, lengths, dictionary, streams = vocab_and_lengths()
    frozen = read(ATTRIBUTION/'manifest.json')
    old = read(COVER/'binding.json')
    old_rows = frozen['identities']
    assert len(old_rows)==12 and [r['identity'] for r in old_rows]==old['all_identities'] and not old['formal_data']
    assert old['references']==read(FROZEN)['roles']['seen_diagnostic'] and sha(COVER/'pixels.npz')==old['pixels_sha256']
    roster = read(FORMAL)['identities_by_seed']
    assert set(roster)=={'291203','291204','291205'} and all(len(v)==1000 for v in roster.values())
    legacy = read(LEGACY)['samples']
    assert len(legacy)==1000
    excluded = {value for rows in roster.values() for item in rows for value in item[1:3]}
    excluded.update(value for row in (*old_rows,*legacy) for value in (row['flow_seed'],row['constraint_seed']))
    # Also verify the seed domains of the historical low and high development panels.
    legacy_identities = {str(row['identity']) for row in (*old_rows,*legacy)}
    legacy_identities.update(str(item[0]) for rows in roster.values() for item in rows)
    binding = read(FIVE/'cpu/frozen.json')
    model = {'bpe':binding['discrete']['bpe_reference']}
    for arm in ('vae','vq'):
        path = BASE/arm/'flow.pt'
        train = read(BASE/arm/'train.json')
        audit = read(EXCLUSIVE/'audit/independent.json')['arms'][arm]
        assert sha(path)==train['flow_sha256']==audit['weight_sha256']
        model[arm] = {'path':str(path),'sha256':sha(path),'work':train['exclusive_flop'],
                       'architecture':binding['packages'][f'{arm}_latent']}
        assert abs(model[arm]['work']-2**38)<=.05*2**38
    bp = Path(model['bpe']['path'])
    assert sha(bp)==model['bpe']['sha256'] and paths_match_vocab(bp,dictionary)
    identities = []
    for slot in range(N):
        label = f'{DOMAIN}-{SEED}-{slot:02d}'
        flow_seed = 0xF0000000 | (hashed(slot,'flow') & 0x0FFFFFFF)
        constraint_seed = hashed(slot,'terminal')
        assert flow_seed not in excluded and constraint_seed not in excluded and flow_seed!=constraint_seed
        assert label not in legacy_identities
        excluded.update((flow_seed,constraint_seed))
        identity = {'identity':label,'training_seed':SEED,'flow_seed':flow_seed,'constraint_seed':constraint_seed,
                    'bpe_length':int(np.random.default_rng(hashed(slot,'length')).choice(lengths))}
        identities.append(identity)
    files = {str(p):sha(p) for p in (OUT/'protocol.md',FIVE/'cpu/frozen.json',FORMAL,LEGACY,COVER/'binding.json',
                                     COVER/'pixels.npz',COVER/'features.npz',ATTRIBUTION/'manifest.json',Path(__file__))}
    save(out/'manifest.json',{'identities':identities,'old_ids':old['all_identities'],'files':files,'models':model,
        'vocab_sha256':dictionary,'fit_length_sha256':streams,'batch':1,'steps':16,'reference_ids':old['references'],
        'official_metadata_rows':[len(legacy),sum(len(v) for v in roster.values())], 'formal_pixel_data':False,
        'word_count':len(words)})
    print('Frozen old 12 and 24 new identities, disjoint from checked official seed domains.',flush=True)


def paths_match_vocab(checkpoint,dictionary):
    return read(checkpoint.parent/'protocol.json')['vocabulary_sha256']==dictionary


def contract(out):
    obj=read(out/'manifest.json')
    assert len(obj['identities'])==N and not obj['formal_pixel_data']
    assert all(sha(Path(p))==h for p,h in obj['files'].items())
    return obj


def bpe_paths(model,words,widths,reach,row):
    captured=StatesCapture(model)
    status, native, free, rgb = generate(captured,words,reach,[row])[0]
    assert status['failure'] is None and captured.calls==16
    logp, grouped, lens,_ = conditional.prepare(captured.last,widths,len(native))
    remaining = pilot.SIZE-len(native)*lens[0]
    dp = conditional.suffix(grouped,lens-lens[0],remaining)
    exact = conditional.exact_sample(logp,widths-lens[0],dp,remaining,row['constraint_seed'])
    exact_rgb = conditional.decode(words,exact)
    assert rgb.shape==exact_rgb.shape==(32,32,3) and rgb.dtype==exact_rgb.dtype==np.uint8
    np.testing.assert_array_equal(conditional.decode(words,native),rgb)
    assert len(exact)==len(native)==row['bpe_length'] and all(int(widths[ids].sum())==3072 for ids in (native,exact))
    return {'bpe_rgb':rgb,'exact_rgb':exact_rgb,'bpe_ids':native,'exact_ids':exact,'free_ids':free}, {
             'free_length':status['free_bytes'],'preterminal_length':int(widths[captured.before_end].sum()),
             'log_exact_length_mass':float(dp[0,remaining]),'bpe_tail':tail.tail(words,native),
             'exact_tail':tail.tail(words,exact),'tokens':len(native),'bytes':3072}


@torch.inference_mode()
def produce(out):
    manifest=contract(out)
    words, _, digest, streams = vocab_and_lengths()
    assert manifest['vocab_sha256']==digest and manifest['fit_length_sha256']==streams
    widths=np.array(list(map(len,words)))
    reach=pilot.reachability(widths,max(x['bpe_length'] for x in manifest['identities']))
    bpe=load_model(manifest['models']['bpe'],SEED,38,digest)
    measure=runpy.run_path(str(FIVE/'measure.py'))
    source=read(FIVE/'cpu/frozen.json')
    cpu=torch.device('cpu')
    latent={}
    for arm in ('vae','vq'):
        p=Path(manifest['models'][arm]['path'])
        assert sha(p)==manifest['models'][arm]['sha256']
        name=f'{arm}_latent'
        source['packages'][name]['root']=str(p.parent)
        info=source['packages'][name]
        assert sha(Path(info['codec']))==info['codec_sha256']
        if arm=='vae':
            assert sha(Path(info['codec']).parent/'codec-endpoint.npz')==info['norm_sha256']
        latent[arm]=measure['Package'](name,source)
        latent[arm].move(cpu)
    objects=out/'objects'
    objects.mkdir()
    receipts=[]
    for row in manifest['identities']:
        started=perf_counter()
        packet, failures, result = {}, {}, {}
        for arm, package in latent.items():
            try:
                output,_=measure['request'](package,row,None,None,cpu)
                attribute='normalized' if arm=='vae' else 'codes'
                rgba=rgb8(output['rgb'],1)
                np.testing.assert_array_equal(decoded(arm,output[attribute],package.codec),rgba)
                packet[f'{arm}_rgb']=rgba[0]
                packet[f'{arm}_{attribute}']=output[attribute]
            except (ValueError,RuntimeError,AssertionError) as error:
                failures[arm]=type(error).__name__+': '+str(error)
        try:
            result, facts=bpe_paths(bpe,words,widths,reach,row)
            packet.update(result)
        except (ValueError,RuntimeError,AssertionError) as error:
            facts={}
            failures['bpe_or_exact']=type(error).__name__+': '+str(error)
        path=objects/(row['identity']+'.npz')
        with path.open('xb') as fp:
            np.savez_compressed(fp,**packet)
        receipts.append({**row,'path':str(path),'sha256':sha(path),'failures':failures,'elapsed_s':perf_counter()-started,
                         'rgb_sha256':{arm:array_hash(packet[arm+'_rgb']) for arm in ROUTES if arm+'_rgb' in packet},'codec':facts})
        print(row['identity'], failures or 'all four RGB8 endpoints legal',flush=True)
    save(out/'generation.json',{'manifest_sha256':sha(out/'manifest.json'),'rows':receipts,'attempted':len(receipts),
        'complete':len(receipts)==N and not any(row['failures'] for row in receipts),'device':'cpu','formal_pixel_data':False})


def profile(distances,radii,hashes):
    nearest=distances.argmin(1)
    counts=np.bincount(nearest,minlength=distances.shape[1])
    shares=counts/len(distances)
    before=distances.min(0)
    return {'identities':len(distances),'unique_nearest_reference':int((counts>0).sum()),
        'top_share':float(shares.max()),'hhi':float(shares@shares),'reference_assignment_counts':counts.tolist(),
        'median_g_to_r':float(np.median(distances.min(1))),'median_r_to_g':float(np.median(before)),
        'radius_hits':int((before<=radii+1e-12).sum()),'pixel_repeats':len(hashes)-len(set(hashes)),
        'reference_nearest_distances':before.tolist(),'generated_nearest_distances':distances.min(1).tolist()}


def reference_controls(ref,rgb,model,processor):
    proto=features(np.rint(rgb.astype(np.float64).mean(0)).astype(np.uint8)[None],model,processor)[0]
    rg=np.random.default_rng(291203315)
    result={}
    for metric in ('rms','kernel'):
        d=proximity(ref,ref,metric)
        np.fill_diagonal(d,np.inf)
        radius=d.min(0)
        means=proximity(proto[None],ref,metric).repeat(36,axis=0)
        m=profile(means,radius,['mean']*36)
        duplicate=profile(proximity(ref[:1],ref,metric).repeat(36,axis=0),radius,['repeated']*36)
        assert duplicate['unique_nearest_reference']==m['unique_nearest_reference']==1
        assert duplicate['top_share']==m['hhi']==1 and duplicate['pixel_repeats']==35
        near={}
        for n in NODES:
            remade=[]
            for take in rg.integers(len(ref),size=(200,n)):
                remade.append(profile(proximity(ref[take],ref,metric),radius,take.tolist()))
            near[str(n)]=band(remade)
        assert near['36']['unique_nearest_reference'][1]>1 and near['36']['top_share'][1]<1
        result[metric]={'reference_resample':near,'repeat_one':duplicate,'rgb8_mean_repeat':m}
    return result


def band(values):
    keys=('unique_nearest_reference','top_share','hhi','median_r_to_g','median_g_to_r','radius_hits','pixel_repeats')
    return {k:np.quantile([v[k] for v in values],[.025,.5,.975]).tolist() for k in keys}


def curves(features,at,ref,hashes):
    rnd=np.random.default_rng(291203319)
    permutations=[rnd.permutation(36) for _ in range(200)]
    draws=rnd.integers(N,size=(999,N))+12
    report={}
    for mode in ('rms','kernel'):
        m=proximity(ref,ref,mode)
        np.fill_diagonal(m,np.inf)
        radii=m.min(0)
        report[mode]={'orders':{},'new_only_top_share_vs_native':{}}
        differences={}
        for arm in ROUTES:
            matrix=proximity(features[arm],ref,mode)
            h=np.array(hashes[arm])
            ordered={str(n):profile(matrix[:n],radii,h[:n]) for n in NODES}
            chunks={name:profile(matrix[s],radii,h[s]) for name,s in (
                  ('first_new_12',slice(12,24)),('last_new_12',slice(24,36)),('new_24',slice(12,36)))}
            bands={str(n):band([profile(matrix[o[:n]],radii,h[o[:n]]) for o in permutations]) for n in NODES}
            tops=np.array([profile(matrix[p],radii,h[p])['top_share'] for p in draws])
            differences[arm]=tops
            full=ordered['36']
            added=full['unique_nearest_reference']-ordered['24']['unique_nearest_reference']
            response=('rapid_spread' if full['top_share']<=.5 and full['hhi']<=.35 and added>=2 else
                      'persistently_concentrated' if full['top_share']>=.75 and added<=1 else 'partial_or_unresolved')
            report[mode]['orders'][arm]={'fixed':ordered,'paired_reference_clusters':chunks,
                  'random_identity_order_bands':bands,'response':response}
        for arm in ('vae','vq','exact'):
            q=report[mode]['orders']
            effect=q[arm]['paired_reference_clusters']['new_24']['top_share']-q['bpe']['paired_reference_clusters']['new_24']['top_share']
            ci=(2*effect-np.quantile(differences[arm]-differences['bpe'],[.975,.025])).tolist()
            report[mode]['new_only_top_share_vs_native'][arm]={'effect':effect,'basic95':ci,
                'clearly_more_concentrated':effect>=.15 and ci[0]>0}
    return report


def plot(out,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'vae':'Continuous VAE','vq':'VQ-VAE','bpe':'BPE-80','exact':'BPE-80 exact endpoint'}
    fig, axes=plt.subplots(2,2,figsize=(8,5.2),layout='constrained',sharex=True)
    for ax,metric,label in zip(axes.ravel(),('unique_nearest_reference','top_share','hhi','median_r_to_g'),
            ('Unique nearest references (out of 20)','Largest assignment share','Assignment HHI','Ref→gen median RMS'),strict=True):
        for arm, row in report['rms']['orders'].items():
            ax.plot(NODES,[row['fixed'][str(n)][metric] for n in NODES],label=names[arm],marker='o',
                    linestyle='--' if arm=='exact' else '-')
        ax.set_ylabel(label)
        ax.set_xticks(NODES)
        ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=7)
    for ax in axes[1]: ax.set_xlabel('Paired generation identities')
    fig.suptitle('CIFAR-10 development gallery · same 20 references · 2^38 total budget')
    fig.savefig(out/'coverage-curves.png',dpi=150)
    plt.close(fig)


@torch.inference_mode()
def score(out):
    lock=contract(out)
    receipt=read(out/'generation.json')
    assert receipt['manifest_sha256']==sha(out/'manifest.json') and receipt['complete'] and receipt['attempted']==N
    with np.load(COVER/'pixels.npz',allow_pickle=False) as z:
        old_rgb={arm:z[f'38_{arm}'] for arm in ROUTES}
        truth, labels=z['reference'],z['labels']
    with np.load(COVER/'features.npz',allow_pickle=False) as z:
        old_features={arm:z[f'38_{arm}'] for arm in ROUTES}
        known_ref=z['reference']
    assert np.bincount(labels).tolist()==[2]*10 and [array_hash(im) for im in truth]==lock['reference_ids']
    pictures={arm:[] for arm in ROUTES}
    table=bpe_codec.table(FIT80/'fit80-bpe.json')
    assert sha(FIT80/'fit80-bpe.json')==lock['vocab_sha256']
    stream_rows=[]
    for row,identity in zip(receipt['rows'],lock['identities'],strict=True):
        assert all(row[k]==v for k,v in identity.items()) and not row['failures']
        path=Path(row['path'])
        assert sha(path)==row['sha256']
        data=[]
        with np.load(path,allow_pickle=False) as z:
            for arm in ROUTES:
                rgb=rgb8(z[arm+'_rgb'][None],1)[0]
                assert array_hash(rgb)==row['rgb_sha256'][arm]
                pictures[arm].append(rgb)
                if arm in ('bpe','exact'):
                    ids=z[arm+'_ids']
                    assert ids.min()>=0 and ids.max()<len(table[1]) and len(ids)==identity['bpe_length']
                    flat=np.frombuffer(b''.join(table[1][i] for i in ids),np.uint8)
                    assert len(flat)==3072
                    np.testing.assert_array_equal(bpe_codec.pilot.pixels(flat),rgb)
                    data.append(flat)
        fitted=bpe_codec.encode(table,np.stack(data))
        stream_rows.append({'identity':row['identity'],**row['codec'],
            'canonical_tokens_native':len(fitted[0]),'canonical_tokens_exact':len(fitted[1])})
    processor=ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    mdl=ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    ref=features(truth,mdl,processor)
    np.testing.assert_array_equal(ref,known_ref)
    checks=reference_controls(ref,truth,mdl,processor)
    new={arm:features(np.stack(rgb),mdl,processor) for arm,rgb in pictures.items()}
    joint={arm:np.concatenate((old_features[arm],new[arm])) for arm in ROUTES}
    hashes={arm:list(map(array_hash,old_rgb[arm]))+list(map(array_hash,pictures[arm])) for arm in ROUTES}
    report=curves(joint,contract,ref,hashes)
    panel={arm:{'fixed':{str(n):float(mmd(joint[arm][:n],ref)) for n in NODES},'new_24':float(mmd(new[arm],ref))} for arm in ROUTES}
    with (out/'features.npz').open('xb') as fp:
        np.savez_compressed(fp,reference=ref,labels=labels,**{f'old_{arm}':old_features[arm] for arm in ROUTES},
                            **{f'new_{arm}':new[arm] for arm in ROUTES})
    save(out/'growth.json',{'report':report,'mmd2':panel,'controls':checks,'streams':stream_rows,
        'features_sha256':sha(out/'features.npz'),'manifest_sha256':sha(out/'manifest.json'),
        'new_rgb8':4*N,'prior_rgb8':4*12,'training_seed':SEED,'reference_images':20,'formal_pixel_data':False})
    plot(out, report)
    print('Real growth curves, reference controls and exact BPE byte readback complete.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('lock','produce','score'))
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    torch.set_num_threads(1)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    {'lock':lock,'produce':produce,'score':score}[args.phase](args.out)


if __name__=='__main__':
    main()
