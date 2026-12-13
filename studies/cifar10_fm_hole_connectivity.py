"""Check whether clamped symbols can reach hole logits without changing the scoring protocol."""
from pathlib import Path
import numpy as np
import torch
from cifar10_fm_hole_conditional import (BOX, PILOT, guard, old, public_mask, read,
                                         request, row, rust, save, setup, sha, verify_assets)


def cone(mutable, refresh):
    # With fixed boundaries, only drawn sites can transmit information between steps.
    assert refresh.shape==(16,len(mutable)) and (refresh[-1]==mutable).all()
    reach = ~mutable
    record = []
    for updated in refresh:
        within = np.convolve(reach.astype(np.int16),np.ones(5,np.int16),mode='same')>0
        reach = np.where(updated,within,reach)
        record.append(int(reach[mutable].sum()))
    # Reverse algorithm: for every target, find paths into a frozen site at the preceding times.
    slots = np.flatnonzero(mutable)
    alive = np.zeros((len(slots),len(mutable)),bool)
    alive[np.arange(len(slots)),slots] = True
    for updated in refresh[::-1]:
        sources = alive & updated[None]
        for k in (1,2):
            alive[:,k:] |= sources[:,:-k]
            alive[:,:-k] |= sources[:,k:]
    np.testing.assert_array_equal(alive[:,~mutable].any(axis=1),reach[mutable])
    return record,reach[mutable]


def compare(ref,test):
    for k in ('rng','dp_seed','seed','t'):
        np.testing.assert_array_equal(ref[k],test[k])
    x,y = ref['mutable'],test['mutable']
    np.testing.assert_array_equal(ref['refresh'][:,x],test['refresh'][:,y])
    np.testing.assert_array_equal(ref['states'][0,x],test['states'][0,y])
    assert ref['scores_sha'][0]!=test['scores_sha'][0]
    observed = np.flatnonzero(ref['visible']!=test['visible'])
    assert len(observed)==1
    a = torch.from_numpy(ref['last']).double().softmax(dim=1)
    b = torch.from_numpy(test['last']).double().softmax(dim=1)
    tv = (.5*(a-b).abs().sum(1)).numpy()
    changed = (ref['last']!=test['last']).any(1)
    u,v = (row(d['rgb'])[d['mask']] for d in (ref,test))
    equal = np.array_equal(ref['parts'],test['parts'])
    if equal:
        active = ref['states'][0]!=test['states'][0]
        for updated in ref['refresh']:
            nearby = np.convolve(active*1,np.ones(5,int),mode='same')>0
            active = np.where(updated,nearby,active)
        assert not np.any(changed & ~active[x])
    return dict(visible_offset=int(observed[0]),same_shape=equal,
                changed_pre_dp=np.flatnonzero(changed).tolist(),max_tv=float(tv.max()),
                changed_tokens=(ref['states'][:,x]!=test['states'][:,y]).sum(1).tolist(),
                different_hole_bytes=int((u!=v).sum()))


def main(root):
    guard()
    out = root/'connectivity'
    out.mkdir(exist_ok=False)
    lock,book = verify_assets()
    plan = read(root/'fit.json')['plan']
    protocol = root.parent/'connectivity.md'
    assert protocol.is_file()
    stats,examples = {},{}
    for phase in ('gate','square','matched','wide'):
        assert read(root/phase/'results.json')['source']==sha(root/(phase+'-source.py'))
        for file in sorted((root/phase).glob('*.npz')):
            meta = read(file.with_suffix('.json'))
            assert sha(file)==meta['npz_sha']
            with np.load(file) as data:
                reach,final = cone(data['mutable'],data['refresh'])
                assert final.size==meta['unknown']
                stats[phase+'/'+file.stem] = dict(total=len(final),potential=reach,
                                                   possible=np.flatnonzero(final).tolist())
    assert len(stats)==58
    dispatch = rust.Dispatch()
    mask = public_mask('square')
    edge = int(np.flatnonzero(mask)[0])-1
    assert edge==1223
    coordinate = np.unravel_index(np.argmax(PILOT.pixels((np.arange(3072)==edge).astype(np.uint8))),(32,32,3))
    for arm in ('raw','bpe'):
        model,meta = old.load_arm(arm,lock)
        assert model.input.kernel_size==model.body.kernel_size==(3,)
        assert model.input.dilation==model.body.dilation==(1,)
        assert model.head.kernel_size==(1,)
        for i in (0,2):
            stem = f'{arm}-{i}'
            with np.load(root/'gate'/(stem+'-original.npz')) as z:
                ref = dict(z)
            with np.load(root/'gate'/(stem+'-flip.npz')) as z:
                far = compare(ref,z)
            visible = ref['visible'].copy()
            visible[edge] ^= 128
            new,cost = request(out,stem+'-adjacent',visible,mask,book,arm,plan,
                               model,dispatch,lock['identities'][i//2])
            examples[stem] = dict(far=far,near=compare(ref,new),cost=cost)
    save(out/'evidence.json',dict(protocol=sha(protocol),source=sha(Path(__file__)),
         model_program=sha(Path(old.__file__).with_name('cifar10_fm_hole_conditional.py')),
         edge=[int(v) for v in coordinate],checks=examples,traces=stats))


if __name__=='__main__':
    with torch.inference_mode():
        root,phase = setup()
        assert phase=='connectivity'
        main(root)
