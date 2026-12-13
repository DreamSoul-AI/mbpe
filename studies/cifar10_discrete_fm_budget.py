"""Run the dynamic-width CIFAR discrete-flow pair to a shared convolution budget."""

import argparse
from collections import defaultdict
import hashlib
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_bpe_discrete_fm as pilot
from cifar10_fm_compute import CompleteBudget, convolution_terms


RUN = Path("tmp/2026-12-01-cifar-fm-budget")
BUDGET = 2**36
SIZE, BATCH, SEED = pilot.SIZE, pilot.BATCH, pilot.SEED
baseline = pilot.baseline
roles = baseline.roles


def cost(model, slots):
    # Each convolution has trainable inputs and weights. This counts dense
    # multiply-adds for forward, input gradient, and weight gradient separately.
    return {name: 6 * slots * layer.weight.numel() for name, layer in
            (("input",model.input),("body",model.body),("head",model.head))}


def groups(count):
    rng = np.random.default_rng(SEED)
    assert count % BATCH == 0
    while True:
        yield from rng.permutation(count).reshape(-1,BATCH)


def overlay(model):
    tensors = [model.embedding.weight[:256], *model.input.parameters(), *model.body.parameters(),
               model.head.weight[:256], model.head.bias[:256]]
    return hashlib.sha256(b"".join(t.detach().numpy().tobytes() for t in tensors)).hexdigest()


class ForwardTiming:
    """Measure convolution dispatch on the CUDA stream without per-layer synchronization."""
    def __init__(self, model, device):
        self.handles, self.events = [], defaultdict(list)
        self.device = device
        if device.type != 'cuda':
            return
        for name in ('input','body','head'):
            layer = getattr(model,name)
            self.handles.append(layer.register_forward_pre_hook(lambda _, args, key=name: self.record(key)))
            self.handles.append(layer.register_forward_hook(lambda _, args, out, key=name: self.record(key)))

    def record(self, key):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[key].append(event)

    def finish(self):
        for handle in self.handles:
            handle.remove()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return {key:sum(begin.elapsed_time(end) for begin,end in zip(events[::2],events[1::2]))
                for key,events in self.events.items()}


def train(rows, vocabulary, classes, device, target_flop=None, *, seed=SEED,
          resume=None, capture=None, step_limit=None, schedule=None, step_noise=None):
    torch.manual_seed(seed)
    model = pilot.Endpoint(vocabulary)
    if classes != vocabulary:
        shared = model.head
        model.head = nn.Conv1d(pilot.WIDTH,classes,1)
        with torch.no_grad():
            model.head.weight.copy_(shared.weight[:classes])
            model.head.bias.copy_(shared.bias[:classes])
    initial = overlay(model)
    model.to(device)
    physical = []
    hooks = [layer.register_forward_hook(lambda _, ins, out: physical.append((list(ins[0].shape),list(out.shape))))
             for layer in (model.input,model.body,model.head)]
    optim = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = torch.Generator(device=device).manual_seed(seed+1)
    timing = ForwardTiming(model,device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    ledger = CompleteBudget(BUDGET if target_flop is None else target_flop)
    weights = [tuple(layer.weight.shape) for layer in (model.input,model.body,model.head)]
    trace = []
    if resume is not None:
        if resume['initial']!=initial or resume['device']!=str(device) or resume['seed']!=seed:
            raise ValueError('Resume changed initialization, device, or seed')
        trace = list(resume['trace'])
        ledger.steps = len(trace)
        ledger.total = sum(sum(row['conv_train_flop'].values()) for row in trace)
        if not trace or ledger.total!=resume['total'] or ledger.total>ledger.target:
            raise ValueError('Invalid resume cursor or work')
        model.load_state_dict(resume['model'])
        optim.load_state_dict(resume['optimizer'])
        rng.set_state(resume['rng'].cpu())
    started = perf_counter()
    selected_batches = groups(len(rows)) if schedule is None else iter(schedule)
    for indices in islice(selected_batches,ledger.steps,None):
        if step_limit is not None and ledger.steps>=step_limit:
            break
        count = [len(rows[i]) for i in indices]
        width = max(count)
        expected = cost(model,BATCH*width)
        next_work = sum(expected.values())
        if not ledger.fits_closer(next_work):
            break
        target = torch.full((BATCH,width),-100)
        for i,row in enumerate(indices):
            target[i,:count[i]] = torch.as_tensor(rows[row],dtype=torch.long)
        target = target.to(device)
        if step_noise is not None:
            noise_seed = step_noise(ledger.steps)
            rng.manual_seed(noise_seed)
        time = torch.rand(BATCH,generator=rng,device=device)
        physical.clear()
        logits = model(pilot.transition(target,time,classes,rng),time,target!=-100)
        assert physical == [([BATCH,pilot.EMBED+1,width],[BATCH,pilot.WIDTH,width]),
                            ([BATCH,pilot.WIDTH,width],[BATCH,pilot.WIDTH,width]),
                            ([BATCH,pilot.WIDTH,width],[BATCH,classes,width])]
        measured_shapes = convolution_terms(physical,weights)
        if {name:sum(parts.values()) for name,parts in measured_shapes.items()} != expected:
            raise ValueError('Executed convolution shapes differ from planned work')
        loss = F.cross_entropy(logits,target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite endpoint loss")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        ledger.commit(next_work)
        trace.append({"fit_indices":indices.tolist(),"active_lengths":count,"conv_shapes":list(physical),
                      "logit_values":logits.numel(),"conv_train_flop":expected,"loss":loss.item(),
                      "cumulative_conv_flop":ledger.total,"conv_flop_terms":measured_shapes})
        if step_noise is not None:
            trace[-1].update(noise_seed=noise_seed,noise_times=time.tolist())
    for hook in hooks:
        hook.remove()
    if step_limit is None:
        ledger.check()
    if capture is not None:
        capture.update(initial=initial,device=str(device),seed=seed,trace=trace,total=ledger.total,
                       model=model.state_dict(),optimizer=optim.state_dict(),rng=rng.get_state())
    timing_ms = timing.finish()
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return model.eval(), initial, trace, ledger.total, perf_counter()-started, timing_ms, peak


class DynamicSampler(nn.Module):
    """Adapt the previous sampler's public static canvas to the actual active batch."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.widths = []

    def forward(self, state, time, active):
        width = int(active.sum(1).max())
        self.widths.append(width)
        logits = self.model(state[:,:width],time,active[:,:width])
        # The sampler indexes refreshed positions on the fixed public canvas.
        return F.pad(logits,(0,state.shape[1]-width))


def generate(model, stream, order, words, lengths, out, device):
    widths = np.asarray([len(word) for word in words])
    wrapped = DynamicSampler(model)
    timing = ForwardTiming(model,device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    tick = perf_counter()
    reach = None if stream is None else pilot.reachability(widths,int(max(lengths)))
    setup = perf_counter()-tick
    endpoints, unconstrained, rgb, samples = [], [], [], []
    for first in range(0,len(lengths),BATCH):
        tick = perf_counter()
        group = lengths[first:first+BATCH]
        costs = {}
        taken, free, counts, errors, constraint = pilot.sample(wrapped,group,len(words),widths,reach,first,device,costs)
        sampled = perf_counter()-tick
        endpoints.extend(taken)
        unconstrained.extend(free)
        failed = {error['identity']:error['cause'] for error in errors}
        tick = perf_counter()
        for i,n in enumerate(group):
            row = {"identity":first+i,"tokens":int(n),"free_bytes":counts[i],"failure":failed.get(first+i)}
            if row['failure'] is None:
                try:
                    raw = pilot.pixel_rows(words,taken[i,:n])
                    if stream is not None:
                        np.testing.assert_array_equal(stream.decode_reference(order[taken[i,:n]]),raw)
                        row['canonical'] = bool(np.array_equal(stream.encode(raw).ravel(),order[taken[i,:n]]))
                    image = pilot.pixels(raw)
                    np.testing.assert_array_equal(roles.vq.scan(image.transpose(2,0,1)[None])[0],raw)
                    rgb.append(image)
                except (ValueError,AssertionError) as exc:
                    row['failure'] = str(exc)
            samples.append(row)
        out.append({"first_identity":first,"sample_s":sampled,"constraint_s":constraint,
                    "decode_s":perf_counter()-tick,"model_widths":wrapped.widths[-pilot.STEPS:],**costs})
    images = np.stack(rgb) if rgb else np.empty((0,32,32,3),dtype=np.uint8)
    stage_ms = timing.finish()
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return images, samples, endpoints, unconstrained, setup, stage_ms, peak


def run(folder, device, target_flop=BUDGET, structure_only=False):
    frozen = roles.source.history.read_json(pilot.RUN/"verified"/"protocol.json")
    fit, dev, identity = roles.image_roles(load_diagnostic=not structure_only)
    checkpoint_receipt = 'checkpoint_sha256_checked_without_loading'
    identity[checkpoint_receipt] = {str(seed):digest for seed,digest in identity[checkpoint_receipt].items()}
    assert identity == frozen['roles']
    stream = roles.Stream('bpe')
    order = np.asarray(frozen['shared_to_native'])
    words = [stream.words[i] for i in order]
    assert [word.hex() for word in words] == frozen['words_hex']
    to_shared = np.argsort(order)
    compressed = [to_shared[stream.encode(row).ravel()] for row in fit]
    assert list(map(len,compressed)) == frozen['fit_bpe_lengths']
    for row, ids in zip(fit,compressed):
        np.testing.assert_array_equal(pilot.pixel_rows(words,ids),row)
    frozen_paths = ("pytorch_model.bin","config.json","preprocessor_config.json")
    assets = None
    if not structure_only:
        assets = {name:roles.source.history.digest_file(baseline.ASSET/name) for name in frozen_paths}
        assert assets == frozen['feature_assets']
    sample_lengths = np.asarray(frozen['generation_bpe_lengths'])
    sample_count = len(sample_lengths)
    write = roles.source.write_result
    write(folder/'protocol.json', {"training_flop_target":target_flop,"deviation":.05,"device":str(device),"batch":BATCH,
          "precision":"FP32, TF32 off", "pid":psutil.Process().pid,
          "seed":SEED,"steps":pilot.STEPS,"reading":"dense convolution only; real input/output shapes",
          "identity":identity,"words_hex":frozen['words_hex'],"generation_bpe_lengths":frozen['generation_bpe_lengths'],
          "sample_identities":list(range(sample_count)),"feature_assets":assets,
          "reference_loaded":not structure_only,"official_evaluation":False})
    if not structure_only:
        metric = baseline.ViTForImageClassification.from_pretrained(str(baseline.ASSET),local_files_only=True).eval()
        processor = baseline.ViTImageProcessor.from_pretrained(str(baseline.ASSET),local_files_only=True)
        reference = baseline.features(np.stack([pilot.pixels(row) for row in dev]),metric,processor)
    result = {}
    for name, rows, classes, lengths in (("raw",fit,256,np.full(sample_count,SIZE)),
            ("bpe",compressed,len(words),sample_lengths)):
        model, fingerprint, trace, billed, train_s, train_ms, train_peak = train(rows,len(words),classes,device,target_flop)
        torch.save({name:tensor.cpu() for name,tensor in model.state_dict().items()},folder/f'{name}.pt')
        timings = []
        images, samples, endpoints, free, setup, sample_ms, sample_peak = generate(model,stream if name=='bpe' else None,
                order,words[:classes],lengths,timings,device)
        evaluation = {}
        if not structure_only:
            output_features = baseline.features(images,metric,processor) if len(images)==sample_count else np.empty((0,192))
            evaluation = {"reference":reference,"features":output_features}
        np.savez_compressed(folder/f'{name}-endpoint.npz',rgb=images,ids=endpoints,free=free,lengths=lengths,**evaluation)
        result[name] = {"shared_initial_sha256":fingerprint,"training_flop":billed,"train_s":train_s,
                        "steps":len(trace),"updates":trace,"sampling":timings,"samples":samples,"constraint_setup_s":setup,
                        "train_cuda_conv_forward_ms":train_ms,"sample_cuda_conv_forward_ms":sample_ms,
                        "train_cuda_peak_allocated_bytes":train_peak,"sample_cuda_peak_allocated_bytes":sample_peak,
                        "generated_count":len(images),
                        "mmd":baseline.mmd(output_features,reference) if evaluation and len(images)==sample_count else None}
        print(name,len(trace),billed,train_s,len(images),result[name]['mmd'],flush=True)
        del model
    left,right = result['raw'],result['bpe']
    assert left['shared_initial_sha256']==right['shared_initial_sha256']
    assert abs(left['training_flop']-right['training_flop'])<=.05*target_flop
    write(folder/'report.json',result)
    if any(item['generated_count']!=sample_count for item in result.values()):
        raise RuntimeError('Incomplete RGB8 evaluation set; inspect failure identities')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--budget-power',type=int,choices=(36,38,40,42),default=36)
    parser.add_argument('--structure-only',action='store_true',help='Skip development pixels and scoring')
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    roles.source.history.configure_cpu()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.run,torch.device(args.device),2**args.budget_power,args.structure_only)
