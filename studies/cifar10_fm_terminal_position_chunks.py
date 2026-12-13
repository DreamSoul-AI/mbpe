"""Actual CPU flow handoff and two-pass exact terminal projection accounting."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_fm_endpoint24 as source
import cifar10_fm_endpoint_conditional as original
import cifar10_fm_terminal_chunk_readout as tiled
from cifar10_fm_cost_ledger import HIGH, read, sha
from cifar10_fm_sample_shards import generate


ROOT=Path("tmp/2026-12-08-cifar-terminal-position-chunks")
ARCHIVE=Path("tmp/2026-12-04-cifar-endpoint24/run")
SEEDS=(291203,291204)
SEED_SLOTS=(0,1,3,5)


class TerminalStop(Exception):
    pass


class Prefix(nn.Module):
    """Run the real first fifteen rounds and yield before the final dense head."""
    def __init__(self,model):
        super().__init__()
        self.model=model
        self.shapes=[]

    def forward(self,state,time,active):
        if len(self.shapes)==15:
            assert float(time[0])==15/16 and active.all()
            self.x,self.t,self.active=state.clone(),time.clone(),active.clone()
            raise TerminalStop
        assert float(time[0])==len(self.shapes)/16
        logits=self.model(state,time,active)
        self.shapes.append(list(logits.shape))
        return logits


def handoff(model,words,item):
    prefix=Prefix(model)
    started=perf_counter()
    try:
        # A callback selects the existing BPE length contract; it cannot be
        # reached because the terminal state is intercepted before projection.
        planned_endpoint=(lambda *args: None) if len(words)>256 else None
        generate(prefix,words,None,[item],endpoint=planned_endpoint,device="cpu")
    except TerminalStop:
        pass
    else:
        raise AssertionError("The original flow did not reach its terminal input")
    flow_s=perf_counter()-started
    assert len(prefix.shapes)==15 and all(s==[1,len(words),item["bpe_length"]] for s in prefix.shapes)
    started=perf_counter()
    h=model.hidden(prefix.x,prefix.t,prefix.active)
    return prefix.x[0].numpy(),h,prefix.shapes,flow_s,perf_counter()-started


@torch.inference_mode()
def full_projection(head,hidden):
    return head(hidden)[0].T.contiguous().numpy()


class Projection:
    def __init__(self,head,hidden,reference):
        self.head,self.hidden,self.reference=head,hidden,reference
        self.calls=[]
        self.max_logit_error=0.

    def __call__(self,start,end):
        tick=perf_counter()
        block=self.head(self.hidden[...,start:end].contiguous())[0].T.contiguous().numpy()
        elapsed=perf_counter()-tick
        self.calls.append({"start":start,"end":end,"rows":end-start,"elements":block.size,
                           "bytes":block.nbytes,"projection_and_read_s":elapsed})
        self.max_logit_error=max(self.max_logit_error,float(np.max(np.abs(block-self.reference[start:end]))))
        return block


def exact_dense(logits,widths,target,seeds):
    p,g,lens,_=original.prepare(logits,widths,len(logits))
    extra=widths-lens[0]
    wanted=target-len(logits)*lens[0]
    dp=original.suffix(g,lens-lens[0],wanted)
    ids=np.stack([original.exact_sample(p,extra,dp,wanted,seed) for seed in seeds])
    logz=float(dp[0,wanted])
    nll=[float(-p[np.arange(len(p)),row].sum()+logz) for row in ids]
    return p,g,dp,ids,logz,nll


def verify_rng(result,seeds,n):
    for seed,end,count in zip(seeds,result.rng_after,result.uniform_counts,strict=True):
        independent=np.random.default_rng(seed)
        independent.random(n)
        assert count==n and independent.bit_generator.state==end


def diagnose(p,dp,baseline,extra,target):
    """Witness local conditional probabilities along the original same-seed path."""
    left=target-np.r_[0,np.cumsum(extra[baseline][:-1])]
    maximum=0.
    def check(start,current,other,ew):
        nonlocal maximum
        assert np.array_equal(ew,extra)
        for i,tile_row in enumerate(current,start):
            a=tiled.conditional_weights(p[i],extra,dp[i+1],int(left[i]))
            b=tiled.conditional_weights(tile_row,extra,other[i+1],int(left[i]))
            an=a-np.logaddexp.reduce(a)
            bn=b-np.logaddexp.reduce(b)
            maximum=max(maximum,float(np.max(np.abs(np.exp(an)-np.exp(bn)))))
    def error():
        return maximum
    return check,error


def independent_rgb(words,ids):
    y,x,c=np.indices((32,32,3))
    address=12*(16*(y//2)+x//2)+6*(y%2)+3*(x%2)+c
    pictures=[]
    for indices in ids:
        stream=np.frombuffer(b"".join(words[int(k)] for k in indices),dtype=np.uint8)
        assert stream.size==original.TARGET
        rgb=original.decode(words,indices)
        np.testing.assert_array_equal(stream[address],rgb)
        pictures.append(rgb)
    return np.stack(pictures)


def first_differences(expected,actual,widths,margins):
    earliest=[]
    for j,(a,b) in enumerate(zip(expected,actual,strict=True)):
        changes=np.flatnonzero(a!=b)
        if len(changes):
            i=int(changes[0])
            earliest.append({"draw":SEED_SLOTS[j],"position":i,"expected":int(a[i]),"actual":int(b[i]),
                             "remaining_bytes_before":original.TARGET-int(widths[a[:i]].sum()),
                             "minimum_cdf_margin_for_draw":margins[j]})
    return earliest


def memory_account(n,classes,h,stages,original_calls,tile_output,width_count):
    dense_bytes=n*classes*np.dtype(np.float32).itemsize
    # The existing prefix assigns new full logits before releasing its
    # previous logits view. This bound excludes refresh intermediates.
    shared_prefix=2*dense_bytes
    maximum_position_piece=max(s["bytes"] for s in stages)
    calls=len(stages)
    projected_rows=sum(s["rows"] for s in stages)
    transferred=sum(s["bytes"] for s in stages)
    return {"prefix_calls":15,"prefix_output_assignment_lower_bound_bytes":shared_prefix,
            "dense_terminal_single_logits_bytes":dense_bytes,"chunk_terminal_max_single_logits_bytes":maximum_position_piece,
            "shared_hidden_bytes":h.numel()*h.element_size(),
            "host_fp64_grouped_bytes":tile_output.grouped.nbytes,"host_fp64_suffix_dp_bytes":tile_output.dp.nbytes,
            "largest_fp64_host_normalized_tile_bytes":2*maximum_position_piece,
            "diagnostic_legacy_last_refresh_logits_scores_probs_bytes":3*dense_bytes,
            "dense_exact_only_chain_tensor_lower_bound_bytes":max(shared_prefix,dense_bytes),
            "chunk_exact_only_chain_tensor_lower_bound_bytes":max(shared_prefix,maximum_position_piece),
            "dense_terminal_calls":original_calls,"chunk_terminal_calls":calls,
            "dense_terminal_paid_rows":n,"chunk_terminal_paid_rows":projected_rows,
            "dense_whole_head_forward_flop":2*h.size(1)*classes*n*16,
            "chunk_whole_head_forward_flop":2*h.size(1)*classes*(15*n+projected_rows),
            "cpu_actual_device_transfer_bytes":0,
            "if_cpu_grouping_after_gpu_dense_d2h_bytes":dense_bytes,
            "if_cpu_grouping_after_gpu_tiled_d2h_bytes":transferred,
            "proposed_gpu_grouping_then_d2h_bytes":dense_bytes+(n*width_count*8 if width_count>1 else 0)}


def sample_bpe(out,item,case,model,words):
    widths=np.array(list(map(len,words)),dtype=np.int64)
    seeds=[case["endpoint_seeds"][k] for k in SEED_SLOTS]
    n=case["bpe_length"]
    path=ARCHIVE/"objects"/f"{item['identity']}.npz"
    assert sha(path)==item["old_sha256"]
    with np.load(path,allow_pickle=False) as f:
        cached_logits=f["logits"]
        cached_state=f["before_end"]
        cached_tokens=f["ids"][1,list(SEED_SLOTS)]
        cached_rgb=f["rgb"][1,list(SEED_SLOTS)]
    p,group,dp,ref_ids,z,ref_nll=exact_dense(cached_logits,widths,original.TARGET,seeds)
    np.testing.assert_array_equal(ref_ids,cached_tokens)
    stored=tiled.exact_tiles(lambda a,b:cached_logits[a:b],n,widths,original.TARGET,seeds)
    np.testing.assert_array_equal(stored.grouped,group)
    np.testing.assert_array_equal(stored.dp,dp)
    np.testing.assert_array_equal(stored.ids,cached_tokens)
    np.testing.assert_array_equal(independent_rgb(words,stored.ids),cached_rgb)
    verify_rng(stored,seeds,n)
    terminal,h,shapes,early_s,hidden_s=handoff(model,words,item)
    np.testing.assert_array_equal(terminal,cached_state)
    projected=full_projection(model.head,h)
    np.testing.assert_array_equal(projected,cached_logits)
    del projected
    support=np.unique(widths)
    watcher,error=diagnose(p,dp,ref_ids[0],widths-support[0],original.TARGET-n*int(support[0]))
    provider=Projection(model.head,h,cached_logits)
    start=perf_counter()
    live=tiled.exact_tiles(provider,n,widths,original.TARGET,seeds,observer=watcher)
    elapsed=perf_counter()-start
    verify_rng(live,seeds,n)
    rgb=independent_rgb(words,live.ids)
    detail=first_differences(cached_tokens,live.ids,widths,live.min_margin)
    proof={"archived_logz":z,"reprojected_logz":live.log_z,"max_logit_error":provider.max_logit_error,
           "guide_conditional_probability_max_abs":error(),
           "log_z_abs_error":abs(live.log_z-z),"archived_nll":ref_nll,"live_nll":live.path_nll,
           "stored_reference_pass":True,"live_ids_exact":int(np.all(live.ids==cached_tokens,axis=1).sum()),
           "live_pixels_exact":int(np.all(rgb==cached_rgb,axis=(1,2,3)).sum()),"live_first_changes":detail,
           "rng_counts":live.uniform_counts,"rng_after":live.rng_after,"min_cdf_margin":live.min_margin,
           "prefix_sha256":tiled.array_digest(terminal),"early_head_shapes":shapes,
           "early_s":early_s,"terminal_hidden_s":hidden_s,"instrumented_terminal_s":elapsed,"calls":provider.calls,
           "pass1_rows":live.pass1,"pass2_rows":live.pass2,
           "account":memory_account(n,len(words),h,provider.calls,1,live,len(support))}
    dst=out/"objects"/f"{item['identity']}.npz"
    with dst.open("xb") as fd:
        np.savez_compressed(fd,ids=live.ids,rgb=rgb,archived_ids=cached_tokens,archived_rgb=cached_rgb,
                           grouped=live.grouped,archived_group=group,terminal=terminal,widths=widths)
    return {**proof,"object":str(dst),"object_sha256":sha(dst)}


def sample_raw(out,item,model,words):
    n=original.TARGET
    seeds=[item["constraint_seed"]]
    terminal,h,shapes,early_s,hidden_s=handoff(model,words,{**item,"bpe_length":n})
    full=full_projection(model.head,h)
    widths=np.ones(len(words),dtype=np.int64)
    p,_g,dp,reference,z,_=exact_dense(full,widths,n,seeds)
    watcher,error=diagnose(p,dp,reference[0],widths-1,0)
    provider=Projection(model.head,h,full)
    live=tiled.exact_tiles(provider,n,widths,n,seeds,observer=watcher)
    verify_rng(live,seeds,n)
    actual,expected=independent_rgb(words,live.ids),independent_rgb(words,reference)
    dst=out/"objects"/f"raw-{item['identity']}.npz"
    with dst.open("xb") as f:
        np.savez_compressed(f,ids=live.ids,rgb=actual,dense_ids=reference,dense_rgb=expected,terminal=terminal)
    return {"identity":item["identity"],"comparison":"shared CDF; production uses Torch draws",
            "max_logit_error":provider.max_logit_error,"guide_conditional_probability_max_abs":error(),
            "log_z_abs_error":abs(live.log_z-z),"ids_equal":bool(np.array_equal(live.ids,reference)),
            "pixels_equal":bool(np.array_equal(actual,expected)), "prefix_sha256":tiled.array_digest(terminal),
            "prefix_shapes":shapes,"early_s":early_s,"terminal_hidden_s":hidden_s,
            "pass1_rows":live.pass1,"pass2_rows":live.pass2,"rng_counts":live.uniform_counts,
            "account":memory_account(n,len(words),h,provider.calls,1,live,1),
            "object":str(dst),"object_sha256":sha(dst)}


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    (out/"objects").mkdir()
    fixed=read(ARCHIVE/"manifest.json")
    assert not fixed["reference_loaded"] and not fixed["official_manifest_accessed"]
    words,_,vocab_sha,length_sha=source.vocab_and_lengths()
    assert vocab_sha==fixed["vocabulary_sha256"] and length_sha==fixed["fitting_lengths_sha256"]
    models={seed:source.load_fixed(fixed["checkpoints"][str(seed)],fixed,seed) for seed in SEEDS}
    metadata=read(Path(fixed["checkpoints"][str(SEEDS[0])]["path"]).parent/"protocol.json")
    raw_path=HIGH/"raw.pt"
    assert sha(raw_path)==metadata["comparators"]["raw"]["weight_sha256"]
    raw=original.pilot.Endpoint(1280)
    raw.head=nn.Conv1d(24,256,1)
    raw.load_state_dict(torch.load(raw_path,map_location="cpu",weights_only=True))
    raw.eval()
    plans=[]
    for seed in SEEDS:
        shard=read(ARCHIVE/f"shard-{seed}.json")
        assert shard["manifest_sha256"]==sha(ARCHIVE/"manifest.json")
        cases=[(k,v) for k,v in fixed["rows"].items() if v["training_seed"]==seed]
        assert [v["slot"] for _,v in cases]==list(range(6))
        for name,case in cases:
            receipt=shard["records"][name]
            assert receipt["status"] in ("complete","reused")
            plans.append(({"identity":name,"constraint_seed":case["endpoint_seeds"][0],"flow_seed":case["flow_seed"],
                           "bpe_length":case["bpe_length"],"old_sha256":receipt["sha256"],"seed":seed},case))
    files=(Path(__file__),Path(tiled.__file__),Path(generate.__code__.co_filename),Path(original.__file__),
           ROOT/"protocol.md",ARCHIVE/"manifest.json",raw_path,*[Path(fixed["checkpoints"][str(k)]["path"]) for k in SEEDS])
    source.save_json(out/"manifest.json",{"rows":[r for r,_ in plans],"draw_slots":SEED_SLOTS,"block":tiled.BLOCK,
                     "sources":{str(p):sha(p) for p in files},"fixtures":tiled.fixtures(),"formal_reference_read":False})
    bpe=[]
    raw_rows=[]
    for item,case in plans:
        try:
            row={"identity":item["identity"],"seed":item["seed"],"failure":None,
                 **sample_bpe(out,item,case,models[item["seed"]],words)}
        except (ValueError,RuntimeError,AssertionError) as exc:
            row={"identity":item["identity"],"seed":item["seed"],"failure":f"{type(exc).__name__}: {exc}"}
        print("BPE",item["identity"],row.get("max_logit_error"),row.get("live_ids_exact"),row["failure"],flush=True)
        bpe.append(row)
        if item["seed"]==SEEDS[0]:
            try:
                raw_row={"failure":None,**sample_raw(out,item,raw,words[:256])}
            except (ValueError,RuntimeError,AssertionError) as exc:
                raw_row={"identity":item["identity"],"failure":f"{type(exc).__name__}: {exc}"}
            print("RAW",item["identity"],raw_row.get("max_logit_error"),raw_row.get("ids_equal"),raw_row["failure"],flush=True)
            raw_rows.append(raw_row)
    valid=[r for r in bpe if not r["failure"]]
    terminal_pass=(len(valid)==len(plans) and all(r["live_ids_exact"]==r["live_pixels_exact"]==len(SEED_SLOTS)
        and r["log_z_abs_error"]<=5e-5 and r["account"]["chunk_terminal_max_single_logits_bytes"]
        <=.5*r["account"]["dense_terminal_single_logits_bytes"] for r in valid)
        and all(r["failure"] is None and r["ids_equal"] and r["pixels_equal"] for r in raw_rows))
    chain_bound=bool(terminal_pass and any(r["account"]["chunk_exact_only_chain_tensor_lower_bound_bytes"]<
                                           r["account"]["dense_exact_only_chain_tensor_lower_bound_bytes"] for r in valid))
    report={"bpe":bpe,"raw":raw_rows,"bpe_attempts":len(plans),"bpe_stored_draw_denominator":len(plans)*len(SEED_SLOTS),
            "raw_attempts":len(raw_rows),"terminal_candidate":bool(terminal_pass),"full_chain_bound_improves":chain_bound,
            "nominate_cuda_full_chain":chain_bound,"formal_reference_read":False,"device":"cpu"}
    source.save_json(out/"report.json",report)
    print("Terminal",terminal_pass,"chain bound improved",chain_bound,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(a.out)
