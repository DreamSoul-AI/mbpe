"""CPU study of fixed fit-only prefix frequencies on the 257-score BPE-80 trie."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_fm_byte_trie_head as base
from cifar10_bpe80_lowrank_opt import roundtrip
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-byte-trie-bias")
OLD = base.ROOT / "run-r01"
ACTIONS = base.N_SCORE
EPOCHS = base.EPOCHS
WIDTH = base.WIDTH


class PrefixBias:
    def __init__(self,trie,counts,dtype=torch.float32):
        self.trie = trie
        self.counts = np.asarray(counts)
        assert self.counts.shape==(len(trie.words),) and (self.counts>=0).all()
        smooth = self.counts+1
        mass = np.zeros((len(trie.actions),ACTIONS),dtype=np.int64)
        for route,count in zip(trie.routes,smooth,strict=True):
            for node,action in route:
                mass[node,action] += count
        for node,allowed in enumerate(trie.actions):
            assert tuple(np.flatnonzero(mass[node]))==allowed
            for symbol,child in trie.children[node].items():
                assert mass[node,symbol]==mass[child].sum()
        self.mass = mass
        self.offset = torch.zeros(ACTIONS,dtype=dtype)
        self.offset[trie.root_actions] = torch.log(torch.as_tensor(mass[0,trie.root_actions],dtype=dtype))
        bias = torch.as_tensor(np.log(mass.clip(min=1)),dtype=dtype)-self.offset
        self.path_bias = bias[trie.branch_nodes,trie.branch_labels]
        self.groups = []
        for nodes,choices,valid,target_groups,chosen in trie.groups:
            matches = (choices[target_groups.clamp_min(0)]==chosen[...,None]) & valid[target_groups.clamp_min(0)]
            assert matches[target_groups>=0].sum(dim=1).eq(1).all()
            slots=matches.to(torch.int64).argmax(dim=-1)
            residual = bias[nodes[:,None],choices]
            self.groups.append((nodes,choices,valid,target_groups,slots,residual))
        self.prior_logp = torch.as_tensor(np.log(smooth)-np.log(smooth.sum()),dtype=dtype)

    def projection(self,head,h):
        return F.linear(h,head.weight,head.bias+self.offset)

    def target_logp(self,fused,ids):
        hot_root = self.trie.root_log(fused)
        first = torch.searchsorted(self.trie.root_actions,self.trie.first[ids])
        result = hot_root[torch.arange(len(ids)),first]
        for _,choices,valid,target_groups,slots,residual in self.groups:
            groups = target_groups[ids]
            rows,steps = groups.ge(0).nonzero(as_tuple=True)
            if rows.numel():
                group = groups[rows,steps]
                local = fused[rows[:,None],choices[group]] + residual[group]
                local = local.masked_fill(~valid[group],-torch.inf)
                selected = local[torch.arange(len(group)),slots[ids[rows],steps]]
                result = result.index_add(0,rows,selected-local.logsumexp(dim=-1))
        return result

    def all_logp(self,fused):
        trie=self.trie
        norms=fused.new_zeros((len(fused),len(trie.actions)))
        for nodes,choices,valid,_,_,residual in self.groups:
            adjusted=(fused[:,choices]+residual).masked_fill(~valid,-torch.inf)
            norms[:,nodes]=adjusted.logsumexp(dim=-1)
        local=fused[:,trie.branch_labels]+self.path_bias-norms[:,trie.branch_nodes]
        root = trie.root_log(fused)[:,torch.searchsorted(trie.root_actions,trie.first)]
        return root+local.masked_fill(~trie.path_mask,0.).sum(dim=-1)

    def direct_logp(self,unfused,token):
        logp=unfused.new_zeros(())
        for node,action in self.trie.routes[token]:
            labels=list(self.trie.actions[node])
            local=unfused[labels]+torch.as_tensor(np.log(self.mass[node,labels]),dtype=unfused.dtype)
            logp=logp+local[labels.index(action)]-local.logsumexp(dim=0)
        return logp

    def persistent_bytes(self):
        tables=[self.offset,self.path_bias]
        for *_,residual in self.groups:
            tables.append(residual)
        return sum(t.numel()*t.element_size() for t in tables)

    def storage_bytes(self):
        # Kept in both read endpoints. Excludes base trie tables and the audit-only counts.
        return self.persistent_bytes()+sum(slots.numel()*slots.element_size()
                                           for _,_,_,_,slots,_ in self.groups)


def assets():
    previous=read(base.prior.PREVIOUS/"protocol.json")
    old_gate=read(OLD/"precheck.json")
    old_report=read(OLD/"fit-report.json")
    assert not old_gate["formal_reference_read"] and not old_report["formal_reference_read"]
    assert all(sha(Path(p))==h for p,h in old_gate["binding"].items())
    assert sha(OLD/"fit-heads.pt")==old_report["fit_weights_sha256"]
    codec=read(base.prior.CODEC/"report.json")
    words=[bytes.fromhex(w) for w in codec["fit80_words"]]
    assert len(words)==base.VOCABULARY and len(set(words))==len(words)
    fit,dev=[base.prior.inputs(role,previous) for role in ("fit","dev")]
    model,ckpt,meta=base.prior.load_model(previous,words)
    assert ckpt==old_report["checkpoint_sha256"]
    data=np.concatenate(fit).astype("<u2")
    assert sha256(data.tobytes()).hexdigest()==meta["fit_id_payload_sha256"]
    return base.ByteTrie(words), fit, dev, model, previous,old_gate,old_report


def cost_gate(old_budget):
    results={}
    for name,row in old_budget.items():
        steps={"fit38":243,"fit40":972}[name]
        # Full prior cost plus each extra lookup, addition, and selected adjusted-edge read.
        increment=2*row["nonroot_padded_elements"]+row["nonroot_branch_visits"]+ACTIONS*steps
        root_unfused=2*row["root_elements"]
        total=row["conv_plus_proxy"]+increment
        results[name]={"steps":steps,"raw_conv":row["raw_conv"],"projection_and_backbone_conv":row["trie_conv"],
            "old_trie_total_proxy":row["conv_plus_proxy"],"extra_add":row["nonroot_padded_elements"],
            "extra_gathers":row["nonroot_padded_elements"]+row["nonroot_branch_visits"],
            "root_merge_scalar_ops":ACTIONS*steps,"extra_proxy":increment,"candidate_proxy":total,
            "candidate_unfused_proxy":total+root_unfused,"nonroot_width_elements":row["nonroot_padded_elements"],
            "full_inference_padded_choice_elements_per_position":row["full_inference_padded_choice_elements_per_word_position"],
            "fused_headroom_fraction":(row["raw_conv"]-total)/row["raw_conv"],"passed":total<=row["raw_conv"]}
    return results


def validate_probability(trie,counts,hidden,targets):
    fixed=PrefixBias(trie,counts,dtype=torch.float64)
    torch.manual_seed(base.SEED)
    probe=hidden[:16].double().requires_grad_()
    head=nn.Linear(WIDTH,ACTIONS).double()
    scores=head(probe)
    target=targets[:16].clone()
    target[-1]=max(range(len(trie.words)),key=lambda t:len(trie.words[t]))
    target[-2]=next(t for t,children in zip(trie.accept,trie.children,strict=True) if t>=0 and children)
    fast=fixed.target_logp(fixed.projection(head,probe),target)
    slow=torch.stack([fixed.direct_logp(z,int(t)) for z,t in zip(scores,target,strict=True)])
    full=fixed.all_logp(scores+fixed.offset)
    torch.testing.assert_close(full[torch.arange(len(target)),target],slow,atol=1e-12,rtol=0)
    torch.testing.assert_close(fast,slow,atol=1e-12,rtol=0)
    z=torch.zeros(1,ACTIONS,dtype=torch.float64)
    zero=fixed.all_logp(z+fixed.offset)[0]
    torch.testing.assert_close(zero,fixed.prior_logp,atol=1e-12,rtol=0)
    torch.testing.assert_close(full.logsumexp(dim=-1),torch.zeros(len(target),dtype=torch.float64),atol=1e-12,rtol=0)
    assert torch.isfinite(full).all()
    # Neutral edge offsets must recreate the original trie exactly.
    neutral=PrefixBias(trie,counts,dtype=torch.float64)
    neutral.offset.zero_()
    neutral.path_bias.zero_()
    for *_,residual in neutral.groups:
        residual.zero_()
    torch.testing.assert_close(neutral.all_logp(scores),trie.all_log_probs(scores),atol=1e-12,rtol=0)
    torch.testing.assert_close(neutral.target_logp(scores,target),trie.path_log_prob(scores,target),atol=1e-12,rtol=0)
    inputs=(probe,head.weight,head.bias)
    a=torch.autograd.grad(-fast.mean(),inputs)
    b=torch.autograd.grad(-slow.mean(),inputs)
    for x,y in zip(a,b,strict=True):
        torch.testing.assert_close(x,y,atol=1e-12,rtol=0)
    return {"words":len(trie.words),"zero_count_words":int((counts==0).sum()),
            "prior_equality_max_error":float((zero-fixed.prior_logp).abs().max()),
            "normalization_max_log_error":float(full.logsumexp(dim=-1).detach().abs().max()),
            "target_path_max_error":float((fast-slow).detach().abs().max()),
            "hidden_weight_bias_grad_max_error":max(float((x-y).abs().max()) for x,y in zip(a,b,strict=True)),
            "unfused_and_fused":True,"neutral_matches_old":True}


def run_precheck(out):
    trie,fit,dev,model,previous,old_gate,old_report=assets()
    words=list(trie.words)
    roundtrip(fit,words,previous["fit_identities"])
    roundtrip(dev,words,previous["dev_identities"])
    counts=np.bincount(np.concatenate(fit),minlength=len(trie.words))
    weights=PrefixBias(trie,counts)
    _,x,t,target,mask=next(base.prior.noisy_pairs(dev,1,0))
    head=nn.Linear(WIDTH,ACTIONS)
    h=model.hidden(x,t,mask).transpose(1,2)
    probability=validate_probability(trie,counts,h.detach()[mask],target[mask])
    with FlopCounterMode(display=False) as counter:
        hidden=model.hidden(x,t,mask)
        full=F.conv1d(hidden,head.weight[:,:,None],head.bias+weights.offset)
        scores=full.transpose(1,2)[mask]
        (-weights.target_logp(scores,target[mask]).mean()).backward()
    actual=sum(n for op,n in counter.get_flop_counts()["Global"].items() if "convolution" in str(op))
    assert actual==old_gate["probe"]["actual_conv_flop"]
    cost=cost_gate(old_gate["budget"])
    with (out/"frequency-bias.npz").open("xb") as stream:
        np.savez_compressed(stream,counts=counts,mass=weights.mass,root_offset=weights.offset.numpy())
    inputs=(Path(__file__),ROOT/"protocol.md",OLD/"precheck.json",OLD/"fit-report.json",OLD/"fit-heads.pt",
            OLD/"train-order.npz",OLD/"dev-per-image.npz",base.HIDDEN/"dev-inputs.npz")
    save(out/"precheck.json",{"cost":cost,"probability":probability,"fit_rgb8_recovers":len(fit),
         "observed_dev_rgb8_recovers":len(dev),"fit_active_words":int(counts.sum()),
         "fit_only_frequency_payload_sha256":sha(out/"frequency-bias.npz"),
         "actual_end_to_end_conv_flop":actual,"root_and_nonroot_bias_bytes":weights.persistent_bytes(),
         "resident_with_additional_target_slots_bytes":weights.storage_bytes(),
         "checkpoint_sha256":old_report["checkpoint_sha256"],
         "files":{str(p):sha(p) for p in inputs},"passes":all(row["passed"] for row in cost.values()),
         "formal_reference_read":False})
    print("Probability and RGB8 contracts passed. Cost gate:",[r["passed"] for r in cost.values()],flush=True)


def head_budget(fixed,targets,schedule):
    visits=np.zeros(len(fixed.trie.words),dtype=np.int64)
    padded=visits.copy()
    for _,choices,_,groups,_,_ in fixed.groups:
        n=(groups>=0).sum(dim=1).numpy()
        visits+=n
        padded+=n*choices.shape[1]
    projection=4*WIDTH*ACTIONS
    cost=projection+16*(base.STOP+1+padded+visits)
    incremental=2*padded+visits
    baseline,new=[],[]
    for shuffled in schedule:
        for offset in range(0,len(shuffled),base.BATCH):
            y=targets[shuffled[offset:offset+base.BATCH]]
            charge=int(cost[y].sum())
            baseline.append(charge)
            new.append(charge+int(incremental[y].sum())+ACTIONS)
    room=sum(baseline)
    cumulative=np.cumsum(new,dtype=np.int64)
    bridge=int(np.searchsorted(cumulative,room,side="right"))
    assert 0<bridge<=len(new)
    return {"freeze_projection_flop_per_word":projection,"old_proxy_cap":room,
            "new_full_proxy":int(cumulative[-1]),"same_cap_steps":bridge,
            "same_cap_proxy":int(cumulative[bridge-1]),"absolute_extra_proxy":sum(new)-room,
            "base_proxy_by_step":baseline,"new_proxy_by_step":new}


def fit_head(fixed,fit_hidden,rows,schedule,out):
    start=perf_counter()
    h=torch.from_numpy(fit_hidden.reshape(-1,WIDTH))
    flat=np.tile(np.concatenate(rows).astype(np.int64),len(base.prior.PHASES))
    labels=torch.from_numpy(flat)
    assert schedule.shape==(EPOCHS,len(labels))
    for order in schedule:
        np.testing.assert_array_equal(np.sort(order),np.arange(len(labels)))
    fixed_cost=head_budget(fixed,flat,schedule)
    head=nn.Linear(WIDTH,ACTIONS)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.005)
    curve,step=[],0
    for epoch,order in enumerate(schedule):
        stats=np.zeros((len(base.prior.PHASES),2))
        for start_index in range(0,len(order),base.BATCH):
            chosen=order[start_index:start_index+base.BATCH]
            target=labels[chosen]
            optimizer.zero_grad(set_to_none=True)
            losses=-fixed.target_logp(fixed.projection(head,h[chosen]),target)
            loss=losses.mean()
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            phase=chosen//fit_hidden.shape[1]
            stats[:,0]+=np.bincount(phase,weights=losses.detach().numpy(),minlength=len(base.prior.PHASES))
            stats[:,1]+=np.bincount(phase,minlength=len(base.prior.PHASES))
            step+=1
            if step==fixed_cost["same_cap_steps"]:
                torch.save(head.state_dict(),out/"same-cap-head.pt")
        assert (stats[:,1]==fit_hidden.shape[1]).all()
        summary={"epoch":epoch+1,"steps":step,"online_ce":(stats[:,0]/stats[:,1]).tolist(),
                 "elapsed_s":perf_counter()-start}
        save(out/f"epoch-{epoch+1}.json",summary)
        print(summary,flush=True)
        curve.append(summary)
    torch.save(head.state_dict(),out/"fit-head.pt")
    bridge=nn.Linear(WIDTH,ACTIONS)
    bridge.load_state_dict(torch.load(out/"same-cap-head.pt",map_location="cpu",weights_only=True))
    return head,bridge,fixed_cost,curve


@torch.inference_mode()
def evaluate(fixed,heads,hidden,rows):
    candidate,old,dense,bridge=heads
    widths=torch.tensor(list(map(len,fixed.trie.words)))
    panel=np.zeros((len(hidden),len(rows),5,2,3))
    denom=np.zeros((len(rows),2),dtype=np.int64)
    offset=0
    for image,row in enumerate(rows):
        ids=torch.from_numpy(row.astype(np.int64))
        more=widths[ids]>1
        denom[image]=len(ids),int(more.sum())
        for phase in range(len(hidden)):
            for start in range(0,len(ids),512):
                stop=min(start+512,len(ids))
                x=torch.from_numpy(hidden[phase,offset+start:offset+stop])
                target=ids[start:stop]
                long=more[start:stop]
                distributions=(
                    fixed.all_logp(fixed.projection(candidate,x)),
                    fixed.trie.all_log_probs(old(x)),
                    dense(x).log_softmax(dim=1),
                    fixed.prior_logp.expand(len(x),-1),
                    fixed.all_logp(fixed.projection(bridge,x)),
                )
                for j,logp in enumerate(distributions):
                    losses=base.per_target_losses(logp,target,widths)
                    panel[phase,image,j,0]+=losses.double().sum(dim=0).numpy()
                    panel[phase,image,j,1]+=losses[long].double().sum(dim=0).numpy()
        offset+=len(ids)
    assert offset==hidden.shape[1]
    return panel,denom


def estimates(panel,counts):
    total=panel.sum(axis=1)/counts.sum(axis=0)[None,None,:,None]
    ix=np.random.default_rng(base.SEED+1).integers(len(counts),size=(1999,len(counts)))
    denominator=counts[ix].sum(axis=1)
    bootstrap=panel[:,ix].sum(axis=2)/denominator[None,:,None,:,None]
    baseline_gap=total[-1,1,1,2]-total[-1,2,1,2]
    draws_gap=bootstrap[-1,:,1,1,2]-bootstrap[-1,:,2,1,2]
    assert baseline_gap>0 and (draws_gap>0).all()
    decisions={}
    for j,name in ((0,"bias"),(4,"bias_same_cap")):
        repaired=(total[-1,1,1,2]-total[-1,j,1,2])/baseline_gap
        draws_repair=(bootstrap[-1,:,1,1,2]-bootstrap[-1,:,j,1,2])/draws_gap
        global_upper=np.quantile(bootstrap[:,:,j,0,0]-bootstrap[:,:,2,0,0],.95,axis=1)
        lower=float(np.quantile(draws_repair,.05))
        decisions[name]={"old_late_content_gap":float(baseline_gap),"fraction_repaired":float(repaired),
                         "fraction_repaired_lower95":lower,"vs_dense_all_ce_upper95":global_upper.tolist(),
                         "passed":lower>=.75 and bool((global_upper<=.05).all())}
    return {"means":total.tolist(),"counts":counts.sum(axis=0).tolist(),"decisions":decisions,
            "axis":("phase","head","all_or_multi","total_length_content"),
            "phases":base.prior.PHASES,"heads":("bias","old_trie","dense","frequency","bias_same_cap")}


@torch.inference_mode()
def endpoint_check(fixed,head,hidden,dev,out):
    words=fixed.trie.words
    widths=np.array(list(map(len,words)))
    reach=base.prior.pilot.reachability(widths,max(map(len,dev[:2])))
    samples=[]
    offset=0
    for image,row in enumerate(dev[:2]):
        source=torch.from_numpy(hidden[-1,offset:offset+len(row)])
        probs=torch.cat([fixed.all_logp(fixed.projection(head,h)) for h in source.split(512)])
        torch.testing.assert_close(probs.logsumexp(dim=1),torch.zeros(len(row)),atol=3e-6,rtol=0)
        seed=base.SEED+90+image
        ids=base.prior.pilot.feasible_sample(probs.numpy(),widths,reach,seed)
        raw=base.prior.pilot.pixel_rows(words,ids)
        rgb=base.prior.pilot.pixels(raw)
        y,x,c=np.indices((32,32,3))
        coord=12*(16*(y//2)+x//2)+6*(y%2)+3*(x%2)+c
        np.testing.assert_array_equal(raw[coord],rgb)
        assert int(widths[ids].sum())==3072 and rgb.dtype==np.uint8
        dest=out/f"endpoint-{image}.npz"
        with dest.open("xb") as f:
            np.savez_compressed(f,ids=ids,pixels=rgb)
        samples.append({"dev_index":image,"slots":len(row),"bytes":len(raw),"seed":seed,
                        "sha256":sha(dest),"rgb_sha256":sha256(rgb.tobytes()).hexdigest()})
        offset+=len(row)
    return samples


def run_fit(out):
    start=perf_counter()
    gate=read(out/"precheck.json")
    assert gate["passes"] and all(sha(Path(path))==h for path,h in gate["files"].items())
    assert sha(out/"frequency-bias.npz")==gate["fit_only_frequency_payload_sha256"]
    trie,fit,dev,model,previous,_,old_report=assets()
    with np.load(out/"frequency-bias.npz",allow_pickle=False) as f:
        fixed=PrefixBias(trie,f["counts"])
        np.testing.assert_array_equal(f["mass"],fixed.mass)
        np.testing.assert_array_equal(f["counts"],np.bincount(np.concatenate(fit),minlength=base.VOCABULARY))
    fit_hidden,noise,dev_hidden=base.build_fit_panel(fit,model,dev)
    assert sha256(fit_hidden.tobytes()).hexdigest()==old_report["fit_hidden_sha256"]
    assert sha256(noise.tobytes()).hexdigest()==old_report["fit_noise_sha256"]
    with np.load(OLD/"train-order.npz",allow_pickle=False) as archived:
        order=archived["indices"]
    biased,bridge,costs,curve=fit_head(fixed,fit_hidden,fit,order,out)
    assert curve[-1]["steps"]==old_report["dense_and_trie_same_updates"]==634
    flat=nn.Linear(WIDTH,base.VOCABULARY)
    shared=nn.Linear(WIDTH,ACTIONS)
    states=torch.load(OLD/"fit-heads.pt",map_location="cpu",weights_only=True)
    flat.load_state_dict(states["dense"])
    shared.load_state_dict(states["shared"])
    panel,counts=evaluate(fixed,(biased,shared,flat,bridge),dev_hidden,dev)
    with np.load(OLD/"dev-per-image.npz",allow_pickle=False) as archive:
        prev=archive["sums"][:,:,:2]
        np.testing.assert_allclose(panel[:,:,1:3],prev,atol=.004,rtol=0)
        np.testing.assert_array_equal(counts,archive["counts"])
    with (out/"dev-per-image.npz").open("xb") as fp:
        np.savez_compressed(fp,sums=panel,counts=counts)
    dev_results=estimates(panel,counts)
    outputs=endpoint_check(fixed,biased,dev_hidden,dev,out)
    for found in outputs:
        found["parent_dev_original_sha256"]=previous["dev_identities"][found["dev_index"]]
    save(out/"report.json",{"cost_frozen_refit":costs,"curve":curve,"development_scores":dev_results,
         "matched_old_mean_max_error":float((np.abs(panel[:,:,1:3]-prev).sum(axis=1)/counts.sum(axis=0)[None,None,:,None]).max()),
         "endpoint_logits_only":outputs,"candidate_weights_sha256":sha(out/"fit-head.pt"),
         "same_cap_weights_sha256":sha(out/"same-cap-head.pt"),"dev_scores_sha256":sha(out/"dev-per-image.npz"),
         "supports_all_words":gate["probability"]["words"]==base.VOCABULARY,
         "promoted":all(x["passed"] for x in dev_results["decisions"].values()),
         "elapsed_s":perf_counter()-start,"formal_reference_read":False})
    print("Prediction gate:",dev_results["decisions"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("precheck","fit"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if args.phase=="precheck":
        run_precheck(args.out)
    else:
        run_fit(args.out)
