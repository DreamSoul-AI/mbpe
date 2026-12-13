"""Replay pixel-domain noise, then measure a reversible compressed trunk input."""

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

import cifar10_bpe_discrete_fm as pilot
from cifar10_bpe_fit_exposure import table
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import ARCHIVE, PLAN, VOCAB, save
from cifar10_fm_noise_length import draw, make_batch
from cifar10_lossless_vq_bpe import scan, unscan
from rust_bpe_bytes import decode_rows, pack_text


SIZE, CLASSES = 3072, 768
TRUNK, BYTE_HEAD, WORD_HEAD = 15984, 36864, 110592
TIMES, REPEATS, SEED = (0., .25, .5, .75, 1.), 12, 291207500
ORDER = ("bpe_effective","bpe_paid","bpe_padding","raw_paid","token_effective","token_paid",
         "token_expanded_a","token_expanded_b","input_only_flop","raw_flop",
         "token_flop","pack_s","encode_s","decode_s","actual_time_a","actual_time_b")
FIELDS = {name:i for i,name in enumerate(ORDER)}


class Reader:
    def __init__(self):
        self.native,self.words,self.remap,_ = table(VOCAB)
        self.widths = np.asarray(list(map(len,self.words)))
        self.byte_lookup = np.empty((CLASSES,int(self.widths.max())),dtype=np.uint8)
        for i,w in enumerate(self.words):
            self.byte_lookup[i,:len(w)] = np.frombuffer(w,dtype=np.uint8)
        self.inverse_order = np.argsort(self.remap)
        self.coords = scan(np.indices((32,32,3)).transpose(0,3,1,2))
        assert len(self.widths)==CLASSES and np.unique(self.coords.T,axis=0).shape==(SIZE,3)

    def parse(self, rows):
        start = perf_counter()
        texts = pack_text(rows,256)
        pack_s = perf_counter()-start
        start = perf_counter()
        outputs = self.native.encode_batch(texts,add_special_tokens=False)
        encode_s = perf_counter()-start
        start = perf_counter()
        native_ids = [out.ids for out in outputs]
        np.testing.assert_array_equal(decode_rows(self.native,native_ids,SIZE,256),rows)
        decode_s = perf_counter()-start
        answers = []
        for row,out in zip(rows,outputs,strict=True):
            ids = self.inverse_order[out.ids]
            widths = self.widths[ids]
            ends = np.cumsum(widths)
            starts = ends-widths
            span = np.column_stack((starts,ends))
            np.testing.assert_array_equal(out.offsets,span)
            assert ends[-1]==SIZE
            owner = np.repeat(np.arange(len(ids)),widths)
            offset = np.arange(SIZE)-starts[owner]
            np.testing.assert_array_equal(self.byte_lookup[ids[owner],offset],row)
            np.testing.assert_array_equal(starts[owner]+offset,np.arange(SIZE))
            answers.append((ids,starts,ends,owner,offset))
        return answers,(pack_s,encode_s,decode_s)


def raw_hash(row):
    rgb8 = unscan(np.asarray(row,dtype=np.uint8)).transpose(1,2,0)
    return sha256(rgb8.tobytes()).hexdigest()


def read_rows(data, role, arm, kind):
    prefix = f"{role}_{arm}"
    lens = data[f"{prefix}_lengths"]
    return np.split(data[f"{prefix}_{kind}"],np.cumsum(lens,dtype=np.int64)[:-1])


def measure(parsed, old_noisy, old_lens, reader, times, clock):
    bpe_lens = [len(r[0]) for r in parsed]
    bpe_effective, bpe_paid = sum(bpe_lens),2*max(bpe_lens)
    old_paid = 2*max(old_lens)
    old_expanded = [int(reader.widths[x[:n]].sum()) for x,n in zip(old_noisy,old_lens,strict=True)]
    return [bpe_effective,bpe_paid,bpe_paid-bpe_effective,2*SIZE,sum(old_lens),old_paid,*old_expanded,
            TRUNK*bpe_paid+BYTE_HEAD*2*SIZE,(TRUNK+BYTE_HEAD)*2*SIZE,(TRUNK+WORD_HEAD)*old_paid,
            *clock,*times]


def record(trace, tag, raw, parsed, old_noisy, old_n, group):
    for key,value in (("shape_group",group),("raw",raw),("lengths",[len(x[0]) for x in parsed]),
                      ("ids",np.concatenate([x[0] for x in parsed])),
                      ("starts",np.concatenate([x[1] for x in parsed])),
                      ("ends",np.concatenate([x[2] for x in parsed])),
                      ("word_noise",np.concatenate([v[:n] for v,n in zip(old_noisy,old_n,strict=True)])),
                      ("word_lengths",old_n)):
        trace[f"{tag}_{key}"] = np.asarray(value,dtype=np.uint16)


def sweep(panels, groups, reader, trace, roles):
    values, probe = {},None
    for role_id,role in enumerate(("fit","dev")):
        raw,words = panels[role]
        batches = groups[role]
        result = np.empty((len(TIMES),REPEATS,len(batches),len(ORDER)))
        for ib,ij in enumerate(batches):
            r,w = make_batch(raw,ij),make_batch(words,ij)
            lens = [len(words[i]) for i in ij]
            for rep in range(REPEATS):
                seed = SEED+role_id*10000+ib*REPEATS+rep
                for j,t in enumerate(TIMES):
                    times = torch.full((2,),t)
                    raw_state,_ = draw(r,times,256,torch.Generator().manual_seed(seed))
                    old_state,_ = draw(w,times,CLASSES,torch.Generator().manual_seed(seed))
                    parsed,clock = reader.parse(raw_state)
                    result[j,rep,ib] = measure(parsed,old_state,lens,reader,times.tolist(),clock)
                    if t==1.:
                        assert [raw_hash(row) for row in raw_state]==[roles[role][i] for i in ij]
                        assert all(np.array_equal(x[0],y[:n]) for x,y,n in zip(parsed,old_state,lens,strict=True))
                    if rep==0:
                        record(trace,f"{role}_{j}_{ib}",raw_state,parsed,old_state,lens,ij)
                    if role=="fit" and ib==0 and rep==0 and t==.5:
                        probe=(r,raw_state,parsed)
        values[role] = result
    return values,probe


def actual_epoch(raw, words, expected, groups, reader, trace):
    r_rng,w_rng=[torch.Generator().manual_seed(291204) for _ in range(2)]
    records = []
    for i,ij in enumerate(groups):
        r,w = make_batch(raw,ij),make_batch(words,ij)
        rtime,wtime = torch.rand(2,generator=r_rng),torch.rand(2,generator=w_rng)
        rstate,_ = draw(r,rtime,256,r_rng)
        wstate,_ = draw(w,wtime,CLASSES,w_rng)
        lens = [len(words[j]) for j in ij]
        for pos,index in enumerate(ij):
            np.testing.assert_array_equal(rstate[pos],expected["raw"][index])
            np.testing.assert_array_equal(wstate[pos,:lens[pos]],expected["word"][index])
            assert rtime[pos].item()==expected["raw_time"][index]
            assert wtime[pos].item()==expected["word_time"][index]
        parsed,clock = reader.parse(rstate)
        records.append(measure(parsed,wstate,lens,reader,rtime.tolist(),clock))
        record(trace,f"actual_{i}",rstate,parsed,wstate,lens,ij)
    return np.asarray(records)


def changed_spans(old,new):
    a,b=old[3],new[3]
    return (old[0][a]!=new[0][b])|(old[1][a]!=new[1][b])|(old[2][a]!=new[2][b])


def path_probe(raw, reader):
    samples, trace = [],{}
    for pair in range(4):
        group = [pair*2,pair*2+1]
        clean = make_batch(raw,group)
        before_raw,before=None,None
        for i in range(17):
            state,_ = draw(clean,torch.full((2,),i/16),256,torch.Generator().manual_seed(SEED+30000+pair))
            now,clock = reader.parse(state)
            if before is not None:
                for j,(prior,current) in enumerate(zip(before,now,strict=True)):
                    changed = before_raw[j]!=state[j]
                    affected = changed_spans(prior,current)
                    samples.append({"row":group[j],"step":i,"changed_source_bytes":int(changed.sum()),
                                    "stable_source_bytes_with_changed_span":int((affected&~changed).sum()),
                                    "old_slots":len(prior[0]),"new_slots":len(current[0]),
                                    "paired_cpu_pack_s":clock[0],"paired_cpu_encode_s":clock[1]})
            trace[f"path_{i}_{pair}_raw"] = state.astype(np.uint8)
            trace[f"path_{i}_{pair}_ids"] = np.concatenate([row[0] for row in now]).astype(np.uint16)
            trace[f"path_{i}_{pair}_lengths"] = np.asarray([len(row[0]) for row in now],dtype=np.uint16)
            before_raw,before=state,now
    return samples,trace


def model_probe(clean, state, parsed, reader):
    torch.manual_seed(SEED+40000)
    image = torch.as_tensor(state,dtype=torch.long)
    time = torch.full((2,),.5)
    raw = pilot.Endpoint(256)
    with FlopCounterMode(display=False) as stats:
        raw_logits = raw(image,time,torch.ones_like(image,dtype=torch.bool))
        F.cross_entropy(raw_logits,clean).backward()
    base = {str(op):num for op,num in stats.get_flop_counts()["Global"].items()}
    model = pilot.Endpoint(CLASSES)
    model.head = nn.Conv1d(pilot.WIDTH,256,1)
    within = nn.Embedding(int(reader.widths.max()),pilot.WIDTH)
    encoded = make_batch([row[0] for row in parsed],[0,1])
    active = encoded!=-100
    owner = torch.as_tensor(np.stack([row[3] for row in parsed]),dtype=torch.long)
    offset = torch.as_tensor(np.stack([row[4] for row in parsed]),dtype=torch.long)
    with FlopCounterMode(display=False) as stats:
        small = model.hidden(encoded,time,active)
        gathered = torch.gather(small,2,owner[:,None,:].expand(-1,pilot.WIDTH,-1))
        logits = model.head(gathered+within(offset).transpose(1,2))
        loss = F.cross_entropy(logits,clean)
        loss.backward()
    packed = {str(op):num for op,num in stats.get_flop_counts()["Global"].items()}
    charge = {a:sum(num for op,num in counts.items() if "convolution" in op)
              for a,counts in (("raw",base),("compressed",packed))}
    assert charge == {"raw":2*SIZE*(TRUNK+BYTE_HEAD),"compressed":encoded.numel()*TRUNK+2*SIZE*BYTE_HEAD}
    assert logits.shape==raw_logits.shape==(2,256,SIZE)
    assert torch.isfinite(loss) and torch.isfinite(within.weight.grad).all()
    assert model.embedding.weight.grad[CLASSES].eq(0).all()
    batch,column = torch.nonzero(offset==1,as_tuple=False)[0].tolist()
    pixel = [reader.coords[:,k].tolist() for k in (column-1,column)]
    assert pixel[0]!=pixel[1]
    with torch.no_grad():
        naive = model.head(gathered)
        assert torch.equal(naive[batch,:,column-1],naive[batch,:,column])
        assert not torch.equal(logits[batch,:,column-1],logits[batch,:,column])
    return {"layers_macs_x2_forward_backward":charge,"loss":float(loss.detach()),"optimizer_updates":0,
            "input_shape":list(encoded.shape),"trunk_shape":list(small.shape),"output_shape":list(logits.shape),
            "routing_bytes_int64":(owner.numel()+offset.numel())*8,"expanded_hidden_bytes":gathered.numel()*gathered.element_size(),
            "same_word_byte_positions":[column-1,column],"original_coordinates_y_x_c":pixel,
            "outputs_equal_without_offset":True,"outputs_different_with_offset":True}


def summary(data):
    values = data.reshape(-1,len(ORDER))
    means = dict(zip(ORDER,values.mean(0).tolist(),strict=True))
    ratios = {"compressed_slot_saved":1-means["bpe_paid"]/means["raw_paid"],
              "maximum_conv_saved":1-means["input_only_flop"]/means["raw_flop"],
              "token_domain_conv_to_raw":means["token_flop"]/means["raw_flop"]}
    return {**means,**ratios,"batches":len(values),
            "median_pack_encode_s":float(np.median(values[:,FIELDS["pack_s"]]+values[:,FIELDS["encode_s"]])),
            "b2_compressed_width_p95":float(np.quantile(values[:,FIELDS["bpe_paid"]]/2,.95))}


def run(out):
    prior = read(ARCHIVE/"protocol.json")
    chain_archive = ARCHIVE/"trajectory.npz"
    assert sha(chain_archive)==read(ARCHIVE/"report.json")["trajectory_sha256"]
    assert prior["assets"][str(VOCAB)]==sha(VOCAB) and not prior["formal_or_sealed_read"]
    roles = {name:prior[name] for name in ("fit","dev")}
    assert len(set(roles["fit"]+roles["dev"]))==100
    with np.load(chain_archive,allow_pickle=False) as data:
        panels = {role:(read_rows(data,role,"raw","clean"),read_rows(data,role,"bpe512","clean"))
                  for role in ("fit","dev")}
        groups = {"fit":data["actual_batches"],"dev":np.arange(20).reshape(-1,2)}
        expected = {"raw":read_rows(data,"actual","raw","noisy"),"word":read_rows(data,"actual","bpe512","noisy"),
                    "raw_time":data["actual_raw_time"],"word_time":data["actual_bpe512_time"]}
    assert groups["fit"].shape==(40,2) and sorted(groups["fit"].ravel().tolist())==list(range(80))
    for role,(raw,_) in panels.items():
        assert [raw_hash(row.astype(np.uint8)) for row in raw]==roles[role]
    reader = Reader()
    frozen = out/"frozen-plan.md"
    frozen.write_bytes(PLAN.read_bytes())
    save(out/"protocol.json",{"source":sha(Path(__file__)),"vocab":sha(VOCAB),"archive":sha(chain_archive),
        "frozen_plan":sha(frozen),"roles":roles,"times":TIMES,"repeats":REPEATS,"seed":SEED,"columns":ORDER,
        "fit_groups":groups["fit"].tolist(),"dev_groups":groups["dev"].tolist(),"formal_or_sealed_read":False})
    trace = {}
    curves,probe = sweep(panels,groups,reader,trace,roles)
    actual = actual_epoch(*panels["fit"],expected,groups["fit"],reader,trace)
    increments,extra = path_probe(panels["dev"][0],reader)
    assert probe is not None
    probe_result = model_probe(*probe,reader)
    np.savez_compressed(out/"width-metrics.npz",actual=actual,**curves)
    np.savez_compressed(out/"trajectory.npz",**trace,**extra)
    curves_out = {role:{str(t):summary(matrix[j]) for j,t in enumerate(TIMES)}
                  for role,matrix in curves.items()}
    training = summary(actual)
    gates = {"dev_half":curves_out["dev"]["0.5"]["maximum_conv_saved"]>=.05,
             "actual_first_epoch":training["maximum_conv_saved"]>=.05}
    save(out/"report.json",{"curves":curves_out,"actual_first_epoch":training,"incremental_path":increments,
        "probe":probe_result,"gates":gates,"promotion":all(gates.values()),
        "maximum_conv_without_positions":TRUNK/(TRUNK+BYTE_HEAD),"formal_or_sealed_read":False})
    print("Input-only BPE",gates,"half/epoch maximum savings",
          curves_out["dev"]["0.5"]["maximum_conv_saved"],training["maximum_conv_saved"],flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    run(args.out)
