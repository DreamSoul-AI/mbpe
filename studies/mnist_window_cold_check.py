"""Require byte, causality, and model parity before timing the native cold path."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

import mnist_window_cold_codec as cold


bench = cold.bench
base, codecs, history, window = bench.base, bench.codecs, bench.history, bench.window
ATOL = 1e-5


@torch.no_grad()
def check_block(images, packet, start, end, expected, candidate, kernel, dictionary, layout):
    rows,cuts,labels = (packet[key][start:end] for key in ("rows","cuts","labels"))
    originals = images[rows]
    n = len(rows)
    local = np.arange(n)
    visible = base.visible(originals,local,cuts)
    np.testing.assert_array_equal(originals[local,cuts],labels)
    ids,lengths,taps = kernel.block(visible,cuts)
    np.testing.assert_array_equal(lengths,packet["lengths"][start:end])
    np.testing.assert_array_equal(ids,packet["ids"][start:end,:ids.shape[1]])
    old_stream = [row[:int(length)-cold.OLD] for row,length in zip(ids,lengths,strict=True)]
    restored = codecs.restore(codecs.expand_all(old_stream,dictionary.words,cold.OLD),cuts,*layout[-1])
    np.testing.assert_array_equal(restored,visible[:,:cold.OLD])
    tail_at = lengths[:,None] - cold.OLD + np.arange(cold.OLD)
    np.testing.assert_array_equal(np.take_along_axis(ids,tail_at,axis=1),visible[:,cold.OLD:])

    public = layout[4][cuts]
    positions = public - (cuts[:,None]-cold.WINDOW)
    original_taps = np.take_along_axis(visible,positions.clip(0,cold.WINDOW-1),axis=1).astype(np.uint16)
    original_taps[(positions<0)|(positions>=cold.WINDOW)] = 256
    np.testing.assert_array_equal(taps,original_taps)
    axis = np.arange(cold.PIXELS)[None,:]
    for unknown in (axis>=cuts[:,None],axis<(cuts[:,None]-cold.WINDOW)):
        changed = originals ^ (unknown.astype(np.uint8)*255)
        flip_seen = base.visible(changed,local,cuts)
        for a,b in zip(kernel.block(flip_seen,cuts),(ids,lengths,taps),strict=True):
            np.testing.assert_array_equal(a,b)

    batch = {"ids":ids,"lengths":lengths,"cuts":cuts,"labels":labels}
    error = 0.
    bitwise = 0
    for offset in range(0,n,bench.BATCH):
        model_ids,_,at,_ = window.tensor_batch(batch,offset)
        candidate.block_taps = torch.from_numpy(taps[offset:offset+bench.BATCH]).long()
        torch.testing.assert_close(expected.tap_values(model_ids,at),candidate.block_taps,rtol=0,atol=0)
        scores = expected(model_ids,at)
        new = candidate(model_ids,at)
        torch.testing.assert_close(scores,new,rtol=0,atol=ATOL)
        error = max(error,float((scores-new).abs().max()))
        bitwise += int((scores==new).sum())
    return error,bitwise,int(lengths.reshape(-1,bench.BATCH).max(1).sum()*bench.BATCH),


def check_updates(images, packet, expected, candidate, kernel, state):
    expected.load_state_dict(state)
    candidate.load_state_dict(state)
    expected.train()
    candidate.train()
    optimizers = [torch.optim.AdamW(model.parameters(),lr=.001) for model in (expected,candidate)]
    maximum = 0.
    starts = np.linspace(0, len(packet["rows"])//bench.BATCH-1,64,dtype=int)*bench.BATCH
    for start in starts:
        end = start+bench.BATCH
        rows,cuts,labels = (packet[key][start:end] for key in ("rows","cuts","labels"))
        ids,lengths,taps = kernel.block(base.visible(images,rows,cuts),cuts)
        batch = {"ids":ids,"lengths":lengths,"cuts":cuts,"labels":labels}
        model_ids,_,at,targets = window.tensor_batch(batch,0)
        candidate.block_taps = torch.from_numpy(taps).long()
        first = bench.step_for(expected,model_ids,at,targets,optimizers[0])
        second = bench.step_for(candidate,model_ids,at,targets,optimizers[1])
        maximum = max(maximum,abs(first-second))
        if maximum > ATOL:
            raise ValueError("Cold path changed an actual update loss")
        for a,b in zip(expected.parameters(),candidate.parameters(),strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=ATOL)
            torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=ATOL)
        torch.testing.assert_close(optimizers[0].state_dict(),optimizers[1].state_dict(),rtol=0,atol=ATOL)
    return {"batches":len(starts),"largest_loss_delta":maximum,"tolerance":ATOL}


def check(run):
    images = bench.load_images()
    original = bench.load_arm("mnist")
    expected, packet = original["model"],original["packet"]
    dictionary = original["dictionary"]
    library = run/cold.LIBRARY
    kernel = cold.Kernel.create(library,dictionary)
    candidate = cold.ColdReadout(dictionary)
    candidate.load_state_dict(original["state"])
    for name in ("width","representative"):
        torch.testing.assert_close(getattr(expected,name),getattr(candidate,name),rtol=0,atol=0)
    expected.eval()
    candidate.eval()
    layout = base.tiled(bench.study.TILE)
    n = len(packet["rows"])
    unique = np.unique(packet["rows"]*cold.PIXELS+packet["cuts"]).size
    if n != 110592 or n != unique:
        raise ValueError("The comparison must cover all distinct registered image-cut keys")
    started = time.perf_counter()
    error,bits,paid = 0.,0,0
    for begin in range(0,n,bench.CHUNK):
        end = min(begin+bench.CHUNK,n)
        stats = check_block(images,packet,begin,end,expected,candidate,kernel,dictionary,layout)
        error = max(error,stats[0])
        bits += stats[1]
        paid += stats[2]
        if end % (16*bench.CHUNK) == 0 or end == n:
            history.event("mnist_cold.gate_progress", targets=end)
    if paid != 13_626_816:
        raise ValueError("Candidate changed the actual padded input")
    updates = check_updates(images,packet,expected,candidate,kernel,original["state"])
    receipt = {
        "targets":n,"padded":paid,"decoded_prefixes":n,"future_flips":n,"before_window_flips":n,
        "logits":n*256,"logits_exact":bits,"logits_max_abs_difference":error,
        "update_check":updates,"tables":kernel.shared_bytes,"checkpoint":original["checkpoint_path"],
        "library_sha256":history.digest_file(library),
        "codec_code_sha256":history.digest_file(Path(cold.__file__)),
        "kernel_source_sha256":history.digest_file(Path(cold.__file__).with_name("mnist_window_cold_kernel.c")),
        "metadata_sha256":sha256(b"".join(packet[key].tobytes() for key in ("rows","cuts","labels"))).hexdigest(),
        "elapsed_seconds":time.perf_counter()-started,
    }
    history.save_json(run/"gate.json",receipt)
    history.event("mnist_cold.gate_pass",**receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=cold.RUN)
    args = parser.parse_args()
    history.configure_cpu()
    check(args.run)
