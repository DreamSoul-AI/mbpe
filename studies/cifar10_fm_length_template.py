"""Verify a fit-only width prior and the conditionally supported BPE flow."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_bpe_discrete_fm as pilot
from cifar10_bpe_fit_exposure import table
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_spatial_sample import decode
from rust_bpe_bytes import pack_text


ARCHIVE = Path("tmp/2026-12-04-cifar-noise-length/run")
VOCAB = Path("tmp/2026-12-02-cifar-bpe80-prefix/run/prefix-512.json")
PLAN = Path("docs/计划 Plan/研究专题 Research Topics/CIFAR-10 生成 Scaling Law.md")
WEIGHT_SEED, BANK_SEED, FLOW_SEED = 291203710, 291203720, 291203730
DRAWS, SAMPLES, SIZE = 256, 8, 3072


def save(path, data):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)


def digest(array):
    return sha256(array.tobytes()).hexdigest()


class WidthSupport:
    def __init__(self, widths):
        self.widths = np.asarray(widths)
        self.tensor = torch.as_tensor(self.widths)
        self.groups = {int(w):torch.from_numpy(np.flatnonzero(self.widths==w)) for w in np.unique(self.widths)}

    def template(self, widths):
        widths = np.asarray(widths)
        if (widths.ndim!=1 or not len(widths) or widths.dtype.kind not in "iu" or
                widths.sum() != SIZE or not set(widths.tolist()) <= self.groups.keys()):
            raise ValueError("Invalid complete image width template")
        return torch.as_tensor(widths,dtype=torch.long)

    def verify(self, ids, template):
        if ids.shape != template.shape or ids.min().item()<0 or ids.max().item()>=len(self.widths):
            raise ValueError("Token shape or ID outside support")
        if not torch.equal(self.tensor[ids],template):
            raise ValueError("Token width does not match the public template")

    def initial(self, widths, rng):
        ids = torch.empty_like(widths)
        for width in widths.unique().tolist():
            allowed = self.groups[width]
            locations = widths==width
            ids[locations] = allowed[torch.randint(len(allowed),(int(locations.sum()),),generator=rng)]
        return ids

    def refresh(self, scores, widths, rng):
        ids = torch.empty_like(widths)
        log_probability = 0.
        for width in widths.unique().tolist():
            allowed = self.groups[width]
            positions = widths==width
            selected = scores[positions][:,allowed]
            if torch.isnan(selected).any() or torch.isposinf(selected).any():
                raise ValueError("Invalid logits in the supported class")
            if not torch.isfinite(selected).any(dim=1).all():
                raise ValueError("Zero probability mass in the supported class")
            logp = selected.log_softmax(1)
            positions_drawn = torch.multinomial(logp.exp(),1,generator=rng)
            ids[positions] = allowed[positions_drawn.ravel()]
            log_probability += float(logp.gather(1,positions_drawn).sum())
        return ids,log_probability


def group_arrays(source, role, kind):
    base = f"{role}_bpe512"
    lens = source[f"{base}_lengths"]
    return np.split(source[f"{base}_{kind}"],np.cumsum(lens)[:-1])


def sample(model, support, template, seed):
    rng = torch.Generator().manual_seed(seed)
    widths = support.template(template)
    state = support.initial(widths,rng)
    active = torch.ones((1,len(state)),dtype=torch.bool)
    states, outputs = [state.numpy().astype("<u2")], []
    support.verify(state,widths)
    start = perf_counter()
    with torch.inference_mode():
        for step in range(pilot.STEPS):
            t = torch.full((1,),step/pilot.STEPS)
            scores = model(state[None],t,active)[0].T
            assert tuple(scores.shape)==(len(state),len(support.widths))
            locations = torch.rand(len(state),generator=rng) < 1/(pilot.STEPS-step)
            words, log_mass = support.refresh(scores[locations],widths[locations],rng)
            state[locations] = words
            support.verify(state,widths)
            states.append(state.numpy().astype("<u2"))
            outputs.append({"step":step+1,"refreshed":int(locations.sum()),"sampled_conditional_log_probability":log_mass,
                            "width_byte_sum":int(support.tensor[state].sum())})
    return np.asarray(states),outputs,perf_counter()-start


def verify_candidate_loss(model, support, rows, previous_noisy, previous_oracle, previous_keep):
    target = torch.full((2,max(map(len,rows))),-100,dtype=torch.long)
    for slot,row in enumerate(rows):
        target[slot,:len(row)] = torch.as_tensor(row,dtype=torch.long)
    t = torch.full((2,),.5)
    historical = pilot.transition(target,t,len(support.widths),torch.Generator().manual_seed(291203600))
    for i,row in enumerate(rows):
        np.testing.assert_array_equal(historical[i,:len(row)].numpy(),previous_noisy[i])
    active = target!=-100
    observed = target.clone()
    lengths = torch.zeros_like(target)
    for i,row in enumerate(rows):
        widths = support.template(support.widths[row])
        lengths[i,:len(row)] = widths
        proposal = torch.as_tensor(previous_oracle[i],dtype=torch.long)
        support.verify(proposal,widths)
        np.testing.assert_array_equal(previous_oracle[i][previous_keep[i]],row[previous_keep[i]])
        observed[i,:len(row)] = proposal
    logits = model(observed,t,active).transpose(1,2)[active]
    logits.retain_grad()
    legal = lengths[active][:,None] == support.tensor[None,:]
    nll = F.cross_entropy(logits.masked_fill(~legal,-torch.inf),target[active])
    assert torch.isfinite(nll)
    direct = torch.logsumexp(logits.masked_fill(~legal,-torch.inf),1)-logits.gather(1,target[active][:,None]).ravel()
    torch.testing.assert_close(nll,direct.mean())
    nll.backward()
    assert torch.all(logits.grad[~legal]==0) and torch.isfinite(logits.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    return {"active_slots":int(active.sum()),"paid_slots":active.numel(),"support_conditioned_loss":float(nll.detach()),
            "non_support_logit_gradient_zero":True,"optimizer_updates":0,"uniform_actual_transition_exact":True}


def invalid_controls(support, template):
    l = support.template(template)
    test = support.initial(l,torch.Generator().manual_seed(3))
    different = next(w for w in support.groups if w!=int(l[0]))
    wrong = test.clone()
    wrong[0] = support.groups[different][0]
    miss = template.copy()
    miss[0] = 0
    bad_n = template[:-1]
    unsupported = np.tile([5,1],SIZE//6)
    low = torch.full((1,len(support.widths)),-torch.inf)
    tests = (("zero_width",lambda:support.template(miss)),
             ("bad_total",lambda:support.template(bad_n)),
             ("unsupported_width",lambda:support.template(unsupported)),
             ("wrong_width_id",lambda:support.verify(wrong,l)),
             ("zero_supported_mass",lambda:support.refresh(low,l[:1],torch.Generator().manual_seed(4))))
    failures = {}
    for name,run in tests:
        try:
            run()
        except ValueError as error:
            failures[name] = str(error)
        else:
            raise AssertionError(f"Accepted {name}")
    single = next(w for w,g in support.groups.items() if len(g)==1)
    symbols,_ = support.refresh(torch.zeros_like(low),torch.tensor([single]),torch.Generator().manual_seed(5))
    assert symbols.item()==support.groups[single][0].item()
    return {"rejections":failures,"singleton_width":single,"singleton_id":symbols.item()}


def edges(template):
    interior = np.ones(SIZE-1,dtype=bool)
    interior[np.cumsum(template)[:-1]-1] = False
    return interior


def jaccard(a,b):
    union = np.count_nonzero(a|b)
    return np.count_nonzero(a&b)/union if union else 1.


def scenarios(lengths, labels, bank, draws, widths):
    bank_keys = Counter(digest(row) for row in bank)
    bank_counts = np.asarray(list(map(len,bank)))
    rare_bounds = np.quantile(bank_counts,[.1,.9]).tolist()
    dev = [widths[r].astype(np.uint8) for r in lengths]
    assert all(row.sum()==SIZE for row in dev)
    masks = np.stack([edges(row) for row in bank])
    trigram_counts = Counter(
        triple for row in bank for triple in zip(row[:-2].tolist(),row[1:-1].tolist(),row[2:].tolist()))
    draw_trigrams = {triple for key in set(draws.tolist()) for row in [bank[key]]
                     for triple in zip(row[:-2].tolist(),row[1:-1].tolist(),row[2:].tolist())}
    measures, dev_rare, dev_outside = [], Counter(), Counter()
    rng = np.random.default_rng(BANK_SEED+1)
    for label,row in zip(labels,dev,strict=True):
        n = len(row)
        groups = np.flatnonzero(bank_counts==n)
        anchor = edges(row)
        distance = [jaccard(anchor,base) for base in masks]
        same = [distance[int(i)] for i in groups]
        permuted = []
        if len(groups):
            donor = bank[int(groups[0])]
            permuted = [jaccard(anchor,edges(rng.permutation(donor))) for _ in range(32)]
        triples = zip(row[:-2].tolist(),row[1:-1].tolist(),row[2:].tolist())
        for tri in triples:
            frequency = trigram_counts[tri]
            if frequency==0:
                dev_outside[tri] += 1
            elif frequency<=4:
                dev_rare[tri] += 1
        measures.append({"role_identity":label,"slots":n,"exact_template_hits":bank_keys[digest(row)],
                         "same_slot_donors":len(groups),"nearest_edge_jaccard":max(distance),
                         "same_slot_nearest":max(same) if same else None,
                         "same_slot_fixed_donor":same[0] if same else None,
                         "same_slot_shuffle_mean":float(np.mean(permuted)) if permuted else None,
                         "tail_slots":bool(n<rare_bounds[0] or n>rare_bounds[1])})
    sampled = bank_counts[draws]
    support = Counter(len(bank[i]) for i in draws)
    return {"development":measures,"exact_template_images":sum(row["exact_template_hits"]>0 for row in measures),
            "slot_count_images":sum(row["same_slot_donors"]>0 for row in measures),
            "rare_slot_bounds":rare_bounds,"dev_tail_count":sum(row["tail_slots"] for row in measures),
            "dev_tail_slot_hits":sum(row["tail_slots"] and row["same_slot_donors"]>0 for row in measures),
            "fit_unique_templates":len(bank_keys),"fit_unique_slot_counts":len(set(bank_counts.tolist())),
            "drawn_unique_templates":len({digest(bank[i]) for i in draws}),"drawn_unique_slot_counts":len(support),
            "drawn_slot_range":[int(sampled.min()),int(sampled.max())],
            "drawn_tail_count":int(((sampled<rare_bounds[0])|(sampled>rare_bounds[1])).sum()),
            "dev_distinct_absent_trigrams":len(dev_outside),"dev_absent_trigram_occurrences":sum(dev_outside.values()),
            "dev_distinct_fit_rare_trigrams":len(dev_rare),
            "dev_fit_rare_trigrams_in_sampled_bank":len(set(dev_rare)&draw_trigrams)}


def compare_noise(r, role):
    panel = r["panels"][role]["bpe512"]
    return {arm:{name:source[name]["mean"] for name in ("expanded_bytes","mean_abs_start_byte",
               "retained_same_byte","exact_3072","replaced","replacement_same_id")}
            for arm,source in (("uniform",panel["by_time"]["0.5"]),("true_width_oracle",panel["oracle_05"]))}


def sampled_copy(ids, donor, widths, support):
    groups = np.asarray([len(support.groups[int(w)]) for w in widths])
    return {"forced_singleton_slots":int((groups==1).sum()),
            "forced_singleton_bytes":int(widths[groups==1].sum()),
            "group_at_most_four_slots":int((groups<=4).sum()),
            "group_at_most_four_bytes":int(widths[groups<=4].sum()),
            "expected_uniform_donor_id_hits":float(np.sum(1./groups)),
            "initial_donor_id_hits":int(np.count_nonzero(ids[0]==donor)),
            "final_donor_id_hits":int(np.count_nonzero(ids[-1]==donor)),
            "uniform_full_donor_log10_probability":float(-np.log10(groups).sum())}


def run(out):
    previous,report = read(ARCHIVE/"protocol.json"),read(ARCHIVE/"report.json")
    trace = ARCHIVE/"trajectory.npz"
    assert sha(ARCHIVE/"protocol.json")==report["protocol_sha256"] and sha(trace)==report["trajectory_sha256"]
    assert previous["assets"][str(VOCAB)]==sha(VOCAB) and not previous["formal_or_sealed_read"]
    assert len(previous["fit"])==80 and len(previous["dev"])==20 and len(set(previous["fit"]+previous["dev"]))==100
    book = table(VOCAB)
    widths = np.asarray(list(map(len,book[1])))
    support = WidthSupport(widths)
    assert len(widths)==768 and pilot.STEPS==16
    with np.load(trace,allow_pickle=False) as data:
        np.testing.assert_array_equal(widths,data["bpe512_widths"])
        fit_ids = group_arrays(data,"fit","clean")
        bank = [widths[row].astype(np.uint8) for row in fit_ids]
        noisy = group_arrays(data,"fit","noisy")[:2]
        oracle = group_arrays(data,"fit","oracle")[:2]
        keep = group_arrays(data,"fit","keep")[:2]
    for template in bank:
        support.template(template)
    draws = np.random.default_rng(BANK_SEED).integers(0,len(bank),size=DRAWS)
    (out/"frozen-plan.md").write_bytes(PLAN.read_bytes())
    np.savez_compressed(out/"bank.npz",widths=np.concatenate(bank),
                        lengths=np.asarray(list(map(len,bank))),prior_draw_indices=draws)
    torch.manual_seed(WEIGHT_SEED)
    model = pilot.Endpoint(len(widths)).eval()
    torch.save(model.state_dict(),out/"test-weights.pt")
    protocol = {"vocab_sha256":sha(VOCAB),"source_sha256":sha(Path(__file__)),"bank_sha256":sha(out/"bank.npz"),
                "frozen_plan_sha256":sha(out/"frozen-plan.md"),"weights_sha256":sha(out/"test-weights.pt"),
                "prior_role":"80 fit templates, equally weighted per image", "fit":previous["fit"],
                "expected_dev":previous["dev"],"weights_seed":WEIGHT_SEED,"bank_seed":BANK_SEED,
                "trajectory_sha256":sha(trace),"optimizer_updates":0,"formal_or_sealed_read":False,
                "candidate_sampling":"uniform within each width, refresh logits normalized within width",
                "development_access_before_prior_sample":False,"device":"cpu","steps":pilot.STEPS,
                "identities":[{"identity":f"length-dev-{i:02d}","seed":FLOW_SEED+i} for i in range(SAMPLES)]}
    save(out/"protocol.json",protocol)
    loss = verify_candidate_loss(model,support,fit_ids[:2],noisy,oracle,keep)
    rejection = invalid_controls(support,bank[int(draws[0])])
    same_length = (np.tile([1,2],1024),np.tile([2,1],1024))
    assert all(t.sum()==SIZE and len(t)==2048 for t in same_length)
    assert jaccard(*map(edges,same_length))==0.
    samples = []
    bank_keys = Counter(digest(row) for row in bank)
    for i,identity in enumerate(protocol["identities"]):
        owner = int(draws[i])
        template = bank[owner]
        states,steps,elapsed = sample(model,support,template,identity["seed"])
        assert states.shape==(17,len(template))
        assert np.all(widths[states]==template[None,:])
        result = decode(book,states[-1])
        canonical = book[0].encode(pack_text(pilot.pixel_rows(book[1],states[-1])[None],256)[0],
                                   add_special_tokens=False).ids
        shared = np.argsort(book[2])[canonical]
        canonical_rgb = decode(book,shared)
        np.testing.assert_array_equal(canonical_rgb,result)
        copy = sampled_copy(states,fit_ids[owner],template,support)
        if i==0:
            original = fit_ids[owner]
            alternative = np.asarray([next((int(value) for value in support.groups[int(w)].tolist() if value!=k),int(k))
                                      for k,w in zip(original,template,strict=True)])
            reassigned = widths[alternative].astype(np.uint8)
            assert np.any(alternative!=original) and np.array_equal(reassigned,template)
            verify,_,_ = sample(model,support,reassigned,identity["seed"])
            np.testing.assert_array_equal(verify,states)
        name = f"{identity['identity']}.npz"
        np.savez_compressed(out/name,template=template,states=states,rgb=result)
        signature = digest(template)
        samples.append({**identity,"bank_index":owner,"template_sha256":signature,"word_slots":len(template),
            "prior_probability":bank_keys[signature]/len(bank),"wall_s":elapsed,"steps":steps,"rgb_sha256":digest(result),
            "artifact":name,"artifact_sha256":sha(out/name),"canonical_slots":len(shared),
            "canonical_identity":bool(np.array_equal(shared,states[-1])),"donor_copy":copy})
    save(out/"engineering.json",{"samples":samples,"loss":loss,"negative_controls":rejection,
                                "alternate_same_width_donor_result_exact":True,"final_projection_used":False})

    with np.load(trace,allow_pickle=False) as data:
        held_out = group_arrays(data,"dev","clean")
    coverage = scenarios(held_out,previous["dev"],bank,draws,widths)
    result = {"engineering_gate":len(samples)==SAMPLES,"source_sha256":sha(Path(__file__)),
              "protocol_sha256":sha(out/"protocol.json"),"coverage":coverage,
              "previous_noise":{role:compare_noise(report,role) for role in ("fit","dev")},
              "development_images":len(held_out),"count_distribution":{str(k):len(v) for k,v in support.groups.items()},
              "same_slot_same_histogram_jaccard_counterexample":0.,
              "prior_retained":coverage["exact_template_images"]>0 and len(samples)==SAMPLES}
    save(out/"report.json",result)
    print("Template prior",len(samples),"RGB8; dev exact",coverage["exact_template_images"],
          "same slots",coverage["slot_count_images"],"retained",result["prior_retained"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
