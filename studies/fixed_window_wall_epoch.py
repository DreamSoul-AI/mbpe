"""Read the first complete training pass from the already measured trajectories."""

import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

import fixed_window_wall_data as data
import fixed_window_wall_score as score
import fixed_window_wall_train as train


def first_pass(run, name, seed, arm, image, meta):
    work = train.case_path(run, name, seed, arm)
    timing, tape = train.trace_at(work)
    path = run/"first-pass"/work.name
    path.mkdir(parents=True)
    model, kernel, optimizer, _ = train.model_and_kernel(run,name,seed,arm)
    fit = np.load(run/name/"fit-images.npy", allow_pickle=False)
    order = data.fields(run/name/f"train-{seed}.npz", data.KEYS)
    count = len(order["rows"])//data.BATCH
    measured = np.empty(count,dtype=np.float64)
    expected = np.empty((count,2),dtype=np.int64)
    step = 0
    for begin in range(0,len(order["rows"]),data.CHUNK):
        n = min(data.CHUNK,len(order["rows"])-begin)
        block,taps,_ = train.block_for(name,fit,order,kernel,begin,n)
        for offset in range(0,n,data.BATCH):
            ids,lengths,cut,label = train.tensor_input(model,block,taps,offset)
            measured[step] = train.BENCH.step_for(model,ids,cut,label,optimizer)
            expected[step] = ids.numel(),int(lengths.sum())
            step += 1
        if taps is not None:
            model.block_taps = None
    np.testing.assert_array_equal(measured,tape["loss"][:count])
    np.testing.assert_array_equal(expected,tape["steps"][:count,2:4])
    torch.save(model.state_dict(),path/"first-epoch.pt")
    model.eval()
    targets = len(meta["rows"])
    encoded = [train.block_for(name,image,meta,kernel,i,min(data.CHUNK,targets-i))[:2]
               for i in range(0,targets,data.CHUNK)]
    nll,width = score.score_encoded(model,encoded,targets)
    data.write_arrays(path/"first-epoch-scores.npz",nll=nll,width=width,**{key:meta[key] for key in data.KEYS})
    data.files.save(path/"proof.json",dict(verified_steps=count,trace_sha256=timing["trace_sha256"],
                    model_sha256=data.digest(path/"first-epoch.pt"), score_sha256=data.digest(path/"first-epoch-scores.npz"),
                    exact_loss_and_positions=True, original_finish_ns=int(tape["steps"][count-1,1]),
                    original_positions=int(expected[:,0].sum()), scoring_positions=int(width.sum())*data.BATCH,
                    fit_epoch_nll=float(measured.mean())))
    return nll


def main(run, affinity):
    process = psutil.Process()
    process.cpu_affinity([affinity])
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = data.files.utc()
    report = {}
    for name in data.DATASETS:
        image, _, meta = score.scoring_data(run,name)
        roles = data.files.read(run/name/"identities.json")
        strata = np.array([r.get("label",0) for r in roles["dev"]])
        by_seed, arms = {}, {arm:[] for arm in train.ARMS}
        for seed in data.SEEDS:
            for arm in train.ARMS:
                arms[arm].append(first_pass(run,name,seed,arm,image,meta))
            by_seed[str(seed)] = score.compare_scopes(arms["raw"][-1],arms["native"][-1],meta,strata,seed)
            print(name, seed, "first epoch", by_seed[str(seed)]["all"], flush=True)
        a,b = (np.stack(arms[arm]).mean(axis=0,dtype=np.float64) for arm in train.ARMS)
        report[name] = dict(by_seed=by_seed,seed_mean=score.compare_scopes(a,b,meta,strata,781437))
    data.files.save(run/"first-pass"/"report.json",dict(affinity=[affinity],start_utc=start,end_utc=data.files.utc(),results=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=data.RUN)
    parser.add_argument("--cpu",type=int,default=28)
    args = parser.parse_args()
    main(args.run,args.cpu)
