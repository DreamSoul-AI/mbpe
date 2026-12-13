"""Calibrate the frozen image endpoint metric on paired engineering controls."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import psutil

import cifar10_discrete_fm_smoke as endpoint
from cifar10_fm_cost_ledger import sha


ROOT = Path('tmp')
GROUP = 4
SEEDS = (291203,291204,291205)


def gallery():
    files, pixels, records = [],[],[]
    # The four conditions are only pooled. The statistic never receives their names.
    folders = ('raw-36','raw-38','bpe-36','bpe-38')
    for seed in SEEDS:
        if seed==SEEDS[0]:
            base=ROOT/'2026-12-02-cifar-shards'/'run'
            groups=range(4)
        else:
            base=ROOT/'2026-12-02-cifar-fm-seed3'/f'length-{seed}'
            groups=range(4,8)
        for identity in groups:
            for condition in folders:
                path = base/condition/f'{identity}.npz'
                if seed==SEEDS[0]:
                    path = base/condition/'singles'/f'{identity}.npz'
                with np.load(path,allow_pickle=False) as archived:
                    image = np.asarray(archived['rgb'])
                if image.shape!=(32,32,3) or image.dtype!=np.uint8:
                    raise ValueError('Expected an already generated RGB8 image')
                files.append({'anonymous_id':len(pixels),'path':str(path),'sha256':sha(path)})
                pixels.append(image)
                records.append((seed,identity))
    if len(pixels)!=48 or len({image.tobytes() for image in pixels})!=48:
        raise ValueError('Duplicated or missing engineering image')
    return np.stack(pixels),np.asarray(records),files


def stat(matrix, n):
    a,b,c = matrix[:n,:n],matrix[n:,n:],matrix[:n,n:]
    return (a.sum()-np.trace(a)+b.sum()-np.trace(b))/(n*(n-1))-2*c.mean()


def tail(distribution, observed):
    # Complementary assignments have the same symmetric statistic.
    return float(np.mean(distribution>=observed-1e-12))


def validate_pairing(actual, expected):
    if not np.array_equal(actual,expected):
        raise ValueError('Paired gallery order or seed group changed')


def choose_block(kernel, picked):
    indices = np.concatenate([np.arange(i*GROUP,(i+1)*GROUP) for i in picked])
    n = len(indices)
    variants = indices+len(kernel)//2
    output = []
    for choice in product((False,True),repeat=len(picked)):
        swap = np.repeat(choice,GROUP)
        order = np.r_[np.where(swap,variants,indices),np.where(swap,indices,variants)]
        output.append(stat(kernel[np.ix_(order,order)],n))
    return np.asarray(output)


def calibrate(kernel):
    result = {}
    rng = np.random.default_rng(291206)
    for size in (1,2,4):
        selections = [list(combinations(range(i*4,(i+1)*4),size)) for i in range(3)]
        lookup = [{picked:choose_block(kernel,picked) for picked in block} for block in selections]
        observed, pvals, critical, spans, false_positive, randomized = [],[],[],[],[],[]
        for subsets in product(*selections):
            a,b,c = (table[key] for table,key in zip(lookup,subsets))
            values = ((a[:,None,None]+b[None,:,None]+c[None,None,:])/3).ravel()
            measured = values[0]
            observed.append(measured)
            pvals.append(tail(values,measured))
            critical.append(np.quantile(values,.95,method='higher'))
            spans.append(np.quantile(values,.975)-np.quantile(values,.025))
            random_scores = rng.choice(values,size=128)
            randomized.extend(tail(values,x) for x in random_scores)
            sorted_values = np.sort(values)
            fp = (len(values)-np.searchsorted(sorted_values,values-1e-12))/len(values)
            false_positive.append(float((fp<=.05).mean()))
        result[str(size)] = {'groups_per_seed':size,'images_per_label':size*GROUP*3,'subsets':len(observed),
            'permutation_count':2**(3*size),'minimum_p_by_symmetry':2**(3-3*size),
            'observed_range':[min(observed),max(observed)],
            'positive_median':float(np.median(observed)),'positive_p_range':[min(pvals),max(pvals)],
            'detected_fraction':float((np.asarray(pvals)<=.05).mean()),'exact_null_reject':float(np.mean(false_positive)),
            'random_label_reject':float((np.asarray(randomized)<=.05).mean()),
            'critical_95_median':float(np.median(critical)),'null_95_width_median':float(np.median(spans)),
            'subset_positive_p':pvals}
    return result


def run(output):
    write = endpoint.roles.source.write_result
    images, blocks, files = gallery()
    transformed = images.copy()
    transformed[...,0] = np.minimum(images[...,0].astype(np.uint16)+32,255).astype(np.uint8)
    weight = sha(endpoint.ASSET/'pytorch_model.bin')
    if weight!=endpoint.WEIGHT_SHA:
        raise ValueError('Stored DeiT weight differs')
    assets = {name:sha(endpoint.ASSET/name) for name in ('pytorch_model.bin','config.json','preprocessor_config.json')}
    write(output/'protocol.json',{'rows':files,'blocks':blocks.tolist(),'alteration':'R+32 clipped on RGB8',
          'weights':assets,'seed':291206,'reference_loaded':False,'group_sizes_per_seed':[1,2,4],
          'formal_kernel':'(1+x dot y / 192)^3','rbf_role':'diagnostic only'})
    model = endpoint.ViTForImageClassification.from_pretrained(str(endpoint.ASSET),local_files_only=True).eval()
    processor = endpoint.ViTImageProcessor.from_pretrained(str(endpoint.ASSET),local_files_only=True)
    x,y = (endpoint.features(img,model,processor) for img in (images,transformed))
    joined=np.vstack((x,y))
    gram=joined@joined.T
    poly=(1+gram/joined.shape[1])**3
    for i in range(len(SEEDS)):
        sel=np.arange(16*i,16*(i+1))
        idx=np.r_[sel,sel+len(x)]
        np.testing.assert_allclose(stat(poly[np.ix_(idx,idx)],16),endpoint.mmd(x[sel],y[sel]),atol=1e-11)
    squared=(gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram).clip(min=0)
    bandwidth=np.median(squared[:len(x),:len(x)][np.triu_indices(len(x),1)])**.5
    if not np.isfinite(bandwidth) or bandwidth<=0:
        raise ValueError('Invalid diagnostic bandwidth')
    kernels={'locked_poly3':poly}
    for factor in (.5,1,2):
        kernels[f'rbf_{factor:g}']=np.exp(-squared/(2*(bandwidth*factor)**2))
    result={key:calibrate(matrix) for key,matrix in kernels.items()}
    np.savez_compressed(output/'features.npz',original=x,perturbed=y,seed_and_group=blocks)
    write(output/'report.json',{'kernels':result,'rbf_bandwidth':float(bandwidth),'group_count':12,
          'source_images':len(x),'reference_loaded':False,
          'rms_rgb8_shift':float(np.square(images.astype(np.float64)-transformed).mean()**.5)})
    for name,by_size in result.items():
        print(name,[(k,v['detected_fraction'],v['positive_p_range'],v['exact_null_reject']) for k,v in by_size.items()],flush=True)


def weak_controls(output, original):
    read = endpoint.roles.source.history.read_json
    write = endpoint.roles.source.write_result
    images, blocks, files = gallery()
    protocol = read(original/'protocol.json')
    validate_pairing(blocks,np.asarray(protocol['blocks']))
    if files!=protocol['rows'] or protocol['reference_loaded']:
        raise ValueError('Frozen gallery archive differs')
    with np.load(original/'features.npz',allow_pickle=False) as archive:
        validate_pairing(archive['seed_and_group'],blocks)
        reference = archive['original']
    wrong = np.roll(blocks,1,axis=0)
    try:
        validate_pairing(wrong,blocks)
    except ValueError:
        pass
    else:
        raise AssertionError('Mispaired feature rows were accepted')
    assets = {name:sha(endpoint.ASSET/name) for name in protocol['weights']}
    if assets!=protocol['weights'] or assets['pytorch_model.bin']!=endpoint.WEIGHT_SHA:
        raise ValueError('Frozen feature reader differs')
    write(output/'protocol.json',{'source_protocol_sha256':sha(original/'protocol.json'),
          'source_features_sha256':sha(original/'features.npz'),'perturbations':[4,8,16],
          'type':'R channel saturated offset','reference_loaded':False,'row_mismatch_rejected':True})
    model = endpoint.ViTForImageClassification.from_pretrained(str(endpoint.ASSET),local_files_only=True).eval()
    processor = endpoint.ViTImageProcessor.from_pretrained(str(endpoint.ASSET),local_files_only=True)
    results = {}
    feature_arrays = {'original':reference,'seed_and_group':blocks}
    for amount in (4,8,16):
        transformed = images.copy()
        transformed[...,0] = np.minimum(images[...,0].astype(np.uint16)+amount,255).astype(np.uint8)
        x = endpoint.features(transformed,model,processor)
        feature_arrays[f'plus_{amount}'] = x
        joined = np.vstack((reference,x))
        kernel = (1+joined@joined.T/reference.shape[1])**3
        results[str(amount)] = {'locked_poly3':calibrate(kernel),
              'rms_rgb8_shift':float(np.square(images.astype(np.float64)-transformed).mean()**.5)}
        print(amount,[(k,v['positive_median'],v['positive_p_range']) for k,v in results[str(amount)]['locked_poly3'].items()],flush=True)
    np.savez_compressed(output/'features.npz',**feature_arrays)
    write(output/'report.json',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--weak-from',type=Path)
    args=parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    endpoint.roles.source.history.configure_cpu()
    if args.weak_from:
        weak_controls(args.run,args.weak_from)
    else:
        run(args.run)
