"""Run the two frozen checkpoints on public identities. No fit examples in the draw."""
import encodings.cp437
import gc
from time import perf_counter
import torch
from PIL import Image
import cifar10_med_triplet_draw as td
from cifar10_med_triplet_flow import (P, base, natural, guard, initial, locked, folder, sha, read, save)


def restored(out,cfg,n):
    a,m=initial(cfg)
    if n==0:
        return a,m.eval().requires_grad_(False),natural.model_hash(m)
    assert n in (12,75)
    train=read(out/"training.json")
    assert train["lock"]==sha(out/"lock.json")
    hist=train["arms"]["trip"]
    spec=next(d for d in hist["checkpoints"] if d["steps"]==n)
    path=out/spec["path"]
    assert sha(path)==spec["proof"]
    ck=torch.load(path,weights_only=True,map_location="cpu")
    assert ck["lock"]==train["lock"] and ck["initial"]==cfg["init"]["trip"]
    assert ck["updates"]==n and ck["seed"]==291203 and ck["work"]==hist["trace"][n-1]["accumulated"]
    assert {int(s["step"]) for s in ck["optimizer"]["state"].values()}=={n}
    assert torch.equal(ck["rng"],torch.get_rng_state())
    m.load_state_dict(ck["model"],strict=True)
    assert natural.model_hash(m)==ck["digest"]==hist["trace"][n-1]["after"]==spec["digest"]
    return a,m.eval().requires_grad_(False),spec["proof"]


def run(out):
    cfg,_=locked(out)
    Image.preinit()
    for target in ("bridge","draw"):
        (out/target).mkdir()
    monitor=natural.access_gate(out)
    done=[]
    for b in range(6):
        keys=cfg["roster"][2*b:2*b+2]
        for n in ((12,75) if b%2==0 else (75,12)):
            cell=f"trip{n}"
            root,arm=folder(out,cell)
            guard()
            gc.collect()
            start=perf_counter()
            a,m,proof=restored(out,cfg,n)
            setup_s=perf_counter()-start
            before=natural.model_hash(m)
            try:
                tick=perf_counter()
                monitor["enforce"]=True
                try:
                    d,frames,raw=td.pair(keys,a,m,b)
                finally:
                    monitor["enforce"]=False
                assert not monitor["reads"] and d["nfe"]==16 and d["keys"]==keys
                save_start=perf_counter()
                for j,(wire,rgb) in enumerate(frames):
                    base.output_files(root,out,2*b+j,arm,wire,rgb,raw[j])
                d.update(save_verify_s=perf_counter()-save_start,audit_inclusive_s=perf_counter()-tick,
                         setup_s=setup_s,tracked=True,updates=n,cell=cell,checkpoint=proof,model=before)
                assert before==natural.model_hash(m)
                file=root/f"{b}.trip.json"
                save(file,d)
                for x in d["results"]:
                    assert x["written"]==x["first_stop"]==3072
                    done.append(dict(i=x["i"],cell=cell,proof=sha(file)))
                print(b,cell,[q["rgb"][:12] for q in d["results"]],sum(q["work"] for q in d["calls"]),flush=True)
                del m,a,frames,raw,d
            except Exception as error:
                save(out/"failure.json",dict(expected=24,completed=done,b=b,cell=cell,error=repr(error)))
                raise
    assert len(done)==24
    save(out/"panel.json",dict(denominator=24,completed=done,failures=[],public=sha(P/"public.json"),
         training=sha(out/"training.json"),reader=sha(td.Path(td.__file__)),file_reads_inside=list(monitor["reads"])))
