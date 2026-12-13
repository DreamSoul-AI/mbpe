"""CPU study of a byte-score trie over the complete BPE-80 output alphabet."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_bpe80_lowrank_head as prior
from cifar10_bpe80_lowrank_opt import fitting_panel, roundtrip
from cifar10_fm_cost_ledger import batches, geometry, read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-byte-trie")
HIDDEN = Path("tmp/2026-12-07-cifar-bpe-lowrank/run")
STOP, VOCABULARY, WIDTH = 256, 1280, 24
N_SCORE = STOP + 1
EPOCHS, BATCH, SEED = 2, 2048, 291208079


class ByteTrie:
    def __init__(self, words):
        if not words or any(not isinstance(word, bytes) or not word for word in words):
            raise ValueError("Every token must expand to nonempty bytes")
        self.words = tuple(words)
        self.children = [{}]
        self.accept = [-1]
        routes = []
        for token, word in enumerate(words):
            node = 0
            route = []
            for action in word:
                route.append((node, action))
                if action not in self.children[node]:
                    self.children[node][action] = len(self.children)
                    self.children.append({})
                    self.accept.append(-1)
                node = self.children[node][action]
            if self.accept[node] >= 0:
                raise ValueError("Two token IDs expand to identical bytes")
            self.accept[node] = token
            routes.append(route + [(node, STOP)])
        self.actions = [tuple(sorted(children)) + ((STOP,) if token >= 0 else ())
                        for children, token in zip(self.children, self.accept, strict=True)]
        self.routes = routes
        self.first = torch.tensor([w[0] for w in words])
        self.root_actions = torch.tensor(self.actions[0])
        assert self.accept[0] < 0 and all(self.actions)
        branch_paths = [[(i, a) for i, a in route if i and len(self.actions[i]) > 1] for route in routes]
        self.branch_nodes, self.branch_labels = self.path_arrays(branch_paths)
        self.path_mask = self.branch_nodes.ne(0)
        self.groups = self.make_groups(branch_paths)

    @staticmethod
    def path_arrays(paths):
        width = max(map(len, paths))
        nodes = torch.zeros(len(paths), width, dtype=torch.long)
        labels = torch.zeros_like(nodes)
        for token, path in enumerate(paths):
            for step, (node, action) in enumerate(path):
                nodes[token, step], labels[token, step] = node, action
        return nodes, labels

    def make_groups(self, paths):
        by_capacity = {}
        for node, legal in enumerate(self.actions):
            if node and len(legal) > 1:
                capacity = 1 << (len(legal)-1).bit_length()
                by_capacity.setdefault(capacity, []).append(node)
        result = []
        for capacity, nodes in sorted(by_capacity.items()):
            node_index = {node: i for i, node in enumerate(nodes)}
            choices = torch.zeros(len(nodes), capacity, dtype=torch.long)
            valid = torch.zeros_like(choices, dtype=torch.bool)
            for i, node in enumerate(nodes):
                actions = self.actions[node]
                choices[i, :len(actions)] = torch.tensor(actions)
                valid[i, :len(actions)] = True
            paths_in_group = [[(node, action) for node, action in path if node in node_index] for path in paths]
            index, selected = self.path_arrays(paths_in_group)
            target_groups = torch.full_like(index, -1)
            for node, ix in node_index.items():
                target_groups[index == node] = ix
            result.append((torch.tensor(nodes), choices, valid, target_groups, selected))
        return result

    def token_from_path(self, actions):
        if not actions or actions[-1] != STOP or STOP in actions[:-1]:
            raise ValueError("A path must contain a single terminal symbol at its end")
        node = 0
        for action in actions[:-1]:
            if action not in self.children[node]:
                raise ValueError("Illegal byte edge")
            node = self.children[node][action]
        if self.accept[node] < 0:
            raise ValueError("STOP at a nonterminal prefix")
        return self.accept[node]

    def root_log(self, scores):
        return F.log_softmax(scores[:, self.root_actions], dim=1)

    def path_log_prob(self, scores, ids):
        result = self.root_log(scores)[torch.arange(len(ids)), torch.searchsorted(self.root_actions, self.first[ids])]
        for _, choices, valid, target_groups, selected in self.groups:
            pairs = target_groups[ids]
            rows, steps = pairs.ge(0).nonzero(as_tuple=True)
            if rows.numel():
                group = pairs[rows, steps]
                local = scores[rows[:, None], choices[group]].masked_fill(~valid[group], -torch.inf)
                increment = scores[rows, selected[ids[rows], steps]] - local.logsumexp(dim=-1)
                result = result.index_add(0, rows, increment)
        return result

    def all_log_probs(self, scores):
        """Get all word probabilities for evaluation or a word-level constraint."""
        root = self.root_log(scores)
        norms = scores.new_zeros((len(scores), len(self.actions)))
        for nodes, choices, valid, _, _ in self.groups:
            local = scores[:, choices].masked_fill(~valid, -torch.inf)
            norms[:, nodes] = local.logsumexp(dim=-1)
        residual = (scores[:, self.branch_labels] - norms[:, self.branch_nodes]).masked_fill(~self.path_mask, 0.)
        return root[:, torch.searchsorted(self.root_actions, self.first)] + residual.sum(dim=-1)

    def path_counts(self, ids):
        hits = torch.bincount(torch.as_tensor(ids, dtype=torch.long), minlength=len(self.words))
        paid, logical, extra_nodes, gather_slots = 0, 0, 0, 0
        for _, choices, valid, indices, _ in self.groups:
            positions = indices >= 0
            counts = hits[:, None] * positions
            extra_nodes += int(counts.sum())
            gather_slots += len(ids) * indices.shape[1]
            paid += int(counts.sum()) * choices.shape[1]
            logical += int((counts * valid.sum(dim=1)[indices.clamp_min(0)]).sum())
        return {"active":len(ids), "root_elements":len(ids)*len(self.root_actions),
                "nonroot_padded_elements":paid,"nonroot_logical_elements":logical,
                "nonroot_branch_visits":extra_nodes,"path_lookup_slots":gather_slots}


def direct_probability(trie, scores, token):
    probs = []
    for node, symbol in trie.routes[token]:
        local = torch.stack([scores[s] for s in trie.actions[node]])
        probs.append(scores[symbol] - local.logsumexp(dim=0))
    return torch.stack(probs).sum()


def expect_rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid trie form or path was accepted")


def probability_checks(trie, hidden, labels):
    assert [trie.token_from_path([*word, STOP]) for word in trie.words] == list(range(len(trie.words)))
    expect_rejected(lambda: ByteTrie((b"a",b"a")))
    expect_rejected(lambda: ByteTrie((b"",)))
    expect_rejected(lambda: trie.token_from_path([STOP]))
    expect_rejected(lambda: trie.token_from_path([1,STOP,STOP]))
    expect_rejected(lambda: trie.token_from_path([258,STOP]))
    expect_rejected(lambda: ByteTrie((b"ab",)).token_from_path([97,STOP]))
    prefix_count = sum(token>=0 and bool(children) for token,children in zip(trie.accept,trie.children,strict=True))
    longest = max(range(len(trie.words)),key=lambda i:len(trie.words[i]))
    prefix = next(token for token,children in zip(trie.accept,trie.children,strict=True) if token>=0 and children)
    targets = torch.cat((labels[:14], torch.tensor([prefix,longest])))
    probe = hidden[:len(targets)].double().requires_grad_()
    layer = nn.Linear(WIDTH,N_SCORE).double()
    scores = layer(probe)
    fast = trie.path_log_prob(scores,targets)
    slow = torch.stack([direct_probability(trie,score,int(t)) for score,t in zip(scores,targets,strict=True)])
    complete = trie.all_log_probs(scores)
    torch.testing.assert_close(fast, slow,atol=1e-12,rtol=0)
    torch.testing.assert_close(fast, complete[torch.arange(len(targets)),targets],atol=1e-12,rtol=0)
    torch.testing.assert_close(complete.logsumexp(dim=1), torch.zeros(len(targets),dtype=torch.float64),atol=1e-12,rtol=0)
    inputs = (probe,layer.weight,layer.bias)
    a = torch.autograd.grad(-fast.mean(),inputs,retain_graph=True)
    b = torch.autograd.grad(-slow.mean(),inputs)
    for x,y in zip(a,b,strict=True):
        torch.testing.assert_close(x,y,atol=1e-12,rtol=0)
    extreme = trie.all_log_probs(torch.linspace(-7000,7000,N_SCORE,dtype=torch.float64)[None,:])
    assert torch.isfinite(extreme).all()
    torch.testing.assert_close(extreme.logsumexp(dim=1),torch.zeros(1,dtype=torch.float64),atol=1e-12,rtol=0)
    return {"root_choices":len(trie.root_actions),"nodes":len(trie.actions),"words":len(trie.words),
            "longest":len(trie.words[longest]),"prefix_stop_words":prefix_count,"longest_id":longest,
            "target_nll_max_delta":float((fast-slow).detach().abs().max()),
            "hidden_and_head_gradient_max_delta":max(float((x-y).abs().max()) for x,y in zip(a,b,strict=True)),
            "normalization_max_log_error":float(complete.logsumexp(dim=1).detach().abs().max()),
            "rejects":6,"probe_targets":targets.tolist()}


def shape_budget(trie, fit):
    old = read(prior.PREVIOUS/"report.json")["summaries"]
    pair_plan = batches(291203,len(fit))
    kernels,_ = geometry("bpe")
    base_unit = sum(6*out*inc*k for out,inc,k in kernels[:2])
    head_unit = 6*WIDTH*N_SCORE
    full_nodes = sum(len(a)>1 for a in trie.actions)
    full_elements = sum(len(a) for a in trie.actions if len(a)>1)
    results = {}
    schedule = [pair for _,pair in zip(range(old["fit40"]["steps"]),pair_plan)]
    per_image = [trie.path_counts(stream) for stream in fit]
    for name in ("fit38","fit40"):
        index = schedule[:old[name]["steps"]]
        arm = old[name]["arms"]
        paid = 2*sum(max(len(fit[i]),len(fit[j])) for i,j in index)
        assert paid==arm["bpe"]["current"]["paid"]
        repeat = np.bincount(np.asarray(index).ravel(),minlength=len(fit))
        counts = {key:sum(int(n)*row[key] for n,row in zip(repeat,per_image,strict=True)) for key in per_image[0]}
        assert counts["active"]==arm["bpe"]["current"]["active"]
        convolution = (base_unit+head_unit)*paid
        branching = counts["active"] + counts["nonroot_branch_visits"]
        elements = counts["root_elements"] + counts["nonroot_padded_elements"]
        scalar_proxy = 16*(elements+branching)
        raw = arm["raw"]["current"]["work"]
        results[name] = {"raw_conv":raw,"dense_bpe_conv":arm["bpe"]["current"]["work"],"paid":paid,**counts,
                         "shared_projection_conv":paid*head_unit,"trie_conv":convolution,
                         "normalization_and_reduction_proxy":scalar_proxy,"conv_plus_proxy":convolution+scalar_proxy,
                         "full_inference_branch_nodes_per_word_position":full_nodes,
                         "full_inference_choice_elements_per_word_position":full_elements,
                         "full_inference_padded_choice_elements_per_word_position":
                             len(trie.root_actions)+sum(c.numel() for _,c,_,_,_ in trie.groups),
                         "full_inference_word_scores_per_position":len(trie.words),
                         "max_scalar_ops_per_norm_element_and_branch_to_tie":(raw-convolution)/(elements+branching),
                         "passed":convolution+scalar_proxy<=raw}
    return results


def run_precheck(out):
    torch.manual_seed(SEED)
    previous = read(prior.PREVIOUS/"protocol.json")
    assert not previous["formal_data_read"]
    audit = read(prior.PREVIOUS.parent/"audit/main-readback.json")
    assert audit["sha256"]["run/position-ledger.npz"] == sha(prior.PREVIOUS/"position-ledger.npz")
    codec = read(prior.CODEC/"report.json")
    words = [bytes.fromhex(w) for w in codec["fit80_words"]]
    assert len(words)==VOCABULARY and words[:STOP] == [bytes([i]) for i in range(STOP)]
    trie = ByteTrie(words)
    fit,dev = [prior.inputs(role,previous) for role in ("fit","dev")]
    for role,rows in (("fit",fit),("dev",dev)):
        roundtrip(rows,words,previous[f"{role}_identities"])
    model,ckpt,meta = prior.load_model(previous,words)
    widths = np.asarray([len(w) for w in words])
    raw_ids = np.concatenate(fit).astype("<u2")
    from hashlib import sha256
    assert sha256(raw_ids.tobytes()).hexdigest()==meta["fit_id_payload_sha256"]
    _,x,t,target,mask = next(prior.noisy_pairs(dev,1,0))
    head = nn.Conv1d(WIDTH,N_SCORE,1)
    with FlopCounterMode(display=False) as counter:
        h = model.hidden(x,t,mask)
        scores = head(h)
        valid_scores = scores.transpose(1,2)[mask]
        (-trie.path_log_prob(valid_scores,target[mask]).mean()).backward()
    counts = counter.get_flop_counts()["Global"]
    observed = sum(n for op,n in counts.items() if "convolution" in str(op))
    kernels,_ = geometry("bpe")
    expected = (sum(6*out*inc*k for out,inc,k in kernels[:2])+6*WIDTH*N_SCORE)*x.numel()
    assert observed == expected, (observed,expected)
    probabilities = probability_checks(trie,h.detach().transpose(1,2)[mask],target[mask])
    reach = prior.pilot.reachability(widths,max(map(len,dev)))
    labels = target[0,mask[0]].numpy()
    allowed = prior.legal_support(labels,widths,reach)
    with torch.no_grad():
        logq = trie.all_log_probs(valid_scores[:len(labels)])
        masked = logq.masked_fill(~allowed,-torch.inf)
        conditional = masked - masked.logsumexp(dim=1,keepdim=True)
        torch.testing.assert_close(conditional.logsumexp(dim=1),torch.zeros(len(labels)),atol=3e-6,rtol=0)
        constrained_legal = int(allowed.sum())
    costs = shape_budget(trie,fit)
    inputs = (ROOT/"protocol.md",Path(__file__),prior.PREVIOUS/"position-ledger.npz",prior.CODEC/"report.json",
              prior.PREVIOUS/"report.json",HIDDEN/"dev-inputs.npz")
    save(out/"precheck.json",{"budget":costs,"probability":probabilities,
         "probe":{"input_shape":list(x.shape),"head_shape":list(scores.shape),"actual_conv_flop":observed,
                  "constrained_target_rows":len(labels),"legal_word_cells":constrained_legal},
         "byte_exact_fit":len(fit),"byte_exact_dev":len(dev),"checkpoint_sha256":ckpt,
         "binding":{str(p):sha(p) for p in inputs},"promote_to_frozen_fit":all(x["passed"] for x in costs.values()),
         "formal_reference_read":False})
    print("Trie checks passed. Work gate:",[x["passed"] for x in costs.values()],flush=True)


def build_fit_panel(rows, model, dev):
    fit_hidden, noise = fitting_panel(model,rows)
    with np.load(HIDDEN/"dev-inputs.npz",allow_pickle=False) as archived:
        dev_hidden, dev_targets, lengths, dev_noise = (archived[k] for k in ("hidden","targets","lengths","noise"))
    np.testing.assert_array_equal(dev_targets,np.concatenate(dev))
    np.testing.assert_array_equal(lengths,np.asarray(list(map(len,dev))))
    live_h,live_x = [],[]
    with torch.inference_mode():
        for phase in range(len(prior.PHASES)):
            phase_h,phase_x = [],[]
            for _,x,t,_,active in prior.noisy_pairs(dev,1,phase):
                phase_h.append(model.hidden(x,t,active).transpose(1,2)[active].numpy())
                phase_x.append(x[active].numpy())
            live_h.append(np.concatenate(phase_h))
            live_x.append(np.concatenate(phase_x))
    np.testing.assert_array_equal(live_h,dev_hidden)
    np.testing.assert_array_equal(live_x,dev_noise)
    assert fit_hidden.shape==(len(prior.PHASES),sum(map(len,rows)),WIDTH)
    return fit_hidden,noise,dev_hidden


def fit_heads(trie,model,fit_hidden,rows,out):
    start = perf_counter()
    h = torch.from_numpy(fit_hidden.reshape(-1,WIDTH))
    y = torch.from_numpy(np.tile(np.concatenate(rows).astype("int64"),len(prior.PHASES)))
    shared,dense = nn.Linear(WIDTH,N_SCORE),nn.Linear(WIDTH,VOCABULARY)
    for p in (*shared.parameters(),*dense.parameters()):
        nn.init.zeros_(p)
    opt_s = torch.optim.AdamW(shared.parameters(),lr=.005)
    opt_d = torch.optim.AdamW(dense.parameters(),lr=.005)
    rng = np.random.default_rng(SEED)
    curve,schedule,steps = [],[],0
    for epoch in range(EPOCHS):
        per_epoch = np.zeros((len(prior.PHASES),3),dtype=np.float64)
        order = rng.permutation(len(y))
        schedule.append(order.astype(np.int32))
        for offset in range(0,len(order),BATCH):
            index = order[offset:offset+BATCH]
            x,target = h[index],y[index]
            phase = index//fit_hidden.shape[1]
            opt_s.zero_grad(set_to_none=True)
            path = -trie.path_log_prob(shared(x),target)
            loss = path.mean()
            assert torch.isfinite(loss)
            loss.backward()
            opt_s.step()
            opt_d.zero_grad(set_to_none=True)
            flat = F.cross_entropy(dense(x),target,reduction="none")
            loss = flat.mean()
            assert torch.isfinite(loss)
            loss.backward()
            opt_d.step()
            steps += 1
            per_epoch[:,0] += np.bincount(phase,weights=path.detach().numpy(),minlength=len(prior.PHASES))
            per_epoch[:,1] += np.bincount(phase,weights=flat.detach().numpy(),minlength=len(prior.PHASES))
            per_epoch[:,2] += np.bincount(phase,minlength=len(prior.PHASES))
        assert (per_epoch[:,2] == fit_hidden.shape[1]).all()
        row = {"epoch":epoch+1,"steps":steps,"fit_online_ce":(per_epoch[:,:2]/per_epoch[:,2:3]).tolist(),
               "elapsed_s":perf_counter()-start}
        curve.append(row)
        print(row,flush=True)
        save(out/f"epoch-{epoch+1}.json",row)
    with (out/"train-order.npz").open("xb") as f:
        np.savez_compressed(f,indices=np.stack(schedule))
    torch.save({"shared":shared.state_dict(),"dense":dense.state_dict()},out/"fit-heads.pt")
    teacher = nn.Linear(WIDTH,VOCABULARY)
    with torch.no_grad():
        teacher.weight.copy_(model.head.weight[:,:,0])
        teacher.bias.copy_(model.head.bias)
    return shared,dense,teacher,curve


def per_target_losses(logp,ids,widths):
    ce = -logp[torch.arange(len(ids)),ids]
    target_widths = widths[ids]
    length_loss = torch.empty_like(ce)
    for amount in torch.unique(target_widths):
        same = target_widths==amount
        length_loss[same] = -logp[same][:,widths==amount].logsumexp(dim=1)
    content_loss = ce-length_loss
    assert torch.isfinite(length_loss).all()
    assert float(content_loss.min())>-2e-6
    return torch.stack([ce,length_loss,content_loss],dim=1)


@torch.inference_mode()
def evaluate(heads,trie,hidden,rows):
    widths = torch.tensor([len(w) for w in trie.words])
    panel = np.zeros((len(hidden),len(rows),len(heads),2,3))
    denom = np.zeros((len(rows),2),dtype=np.int64)
    offset = 0
    for image,stream in enumerate(rows):
        ids = torch.from_numpy(stream.astype("int64"))
        more = widths[ids]>1
        denom[image] = len(ids), int(more.sum())
        for phase in range(len(hidden)):
            for start in range(0,len(ids),512):
                tail = min(start+512,len(ids))
                x = torch.from_numpy(hidden[phase,offset+start:offset+tail])
                target = ids[start:tail]
                long = more[start:tail]
                for method,head in enumerate(heads):
                    values = head(x)
                    logp = trie.all_log_probs(values) if method==0 else values.log_softmax(dim=1)
                    losses = per_target_losses(logp,target,widths)
                    panel[phase,image,method,0] += losses.double().sum(dim=0).numpy()
                    panel[phase,image,method,1] += losses[long].double().sum(dim=0).numpy()
        offset += len(ids)
    assert offset==hidden.shape[1]
    return panel,denom


def results_panel(panel,denom):
    totals = panel.sum(axis=1)/denom.sum(axis=0)[None,None,:,None]
    draws = np.random.default_rng(SEED+1).integers(len(denom), size=(1999,len(denom)))
    den = denom[draws].sum(axis=1)
    detail = {}
    for label,j in (("dense_refit",1),("frozen_dense",2)):
        delta = panel[:,:,0]-panel[:,:,j]
        samples = delta[:,draws].sum(axis=2)/den[None,:,:,None]
        detail[label] = {"delta":(totals[:,0]-totals[:,j]).tolist(),
                         "upper95":np.quantile(samples,.95,axis=1).tolist(),
                         "lower95":np.quantile(samples,.05,axis=1).tolist()}
    return {"means":totals.tolist(),"by":("stage","head","all_or_multi","total_length_content"),
            "contrasts":detail,"targets":denom.sum(axis=0).tolist()}


@torch.inference_mode()
def shared_odds_bound(trie,teacher,hidden,rows):
    choices = Counter(action for node,legal in enumerate(trie.actions) if trie.accept[node]>=0
                      for action in legal if action!=STOP)
    symbol = min(choices, key=lambda x:(-choices[x],x))
    eligible = [(node,trie.accept[node]) for node,legal in enumerate(trie.actions)
                if trie.accept[node]>=0 and symbol in legal]
    terminal,continuations = [],np.zeros((len(eligible),VOCABULARY))
    for j,(node,token) in enumerate(eligible):
        terminal.append(token)
        prefix=trie.words[token]+bytes([symbol])
        for i,w in enumerate(trie.words):
            if w.startswith(prefix):
                continuations[j,i]=1.
    assert continuations.sum(axis=1).min()>0 and len(terminal)==choices[symbol]
    offsets = np.cumsum([0]+list(map(len,rows))[:-1])
    # Sixteen evenly spaced positions per chosen image, fixed by row length alone.
    locations = np.concatenate([p+np.linspace(0,len(row)-1,16,dtype=int) for p,row in zip(offsets,rows,strict=True)])
    evidence = []
    for h in hidden:
        log_p = teacher(torch.from_numpy(h[locations])).double().log_softmax(dim=1)
        p = log_p.exp().numpy()
        terminate,continue_mass = p[:,terminal],p@continuations.T
        weight = terminate+continue_mass
        tied = continue_mass.sum(axis=1)/weight.sum(axis=1)
        local = continue_mass/weight
        assert (0<tied).all() and (tied<1).all()
        delta = continue_mass*(np.log(local)-np.log(tied[:,None]))
        delta += terminate*(np.log1p(-local)-np.log1p(-tied[:,None]))
        bound=delta.sum(axis=1)
        assert bound.min()>-1e-12
        evidence.append({"mean_nats":float(bound.mean()),"p95_nats":float(np.quantile(bound,.95)),
                         "max_nats":float(bound.max()),"sites":len(locations)})
    return {"shared_next_byte":symbol,"eligible_prefixes":len(eligible),
            "method":"one shared stop-vs-byte conditional across true prefixes; weighted Bernoulli KL lower bound",
            "by_phase":evidence}


def run_fit(out):
    start = perf_counter()
    gate = read(out/"precheck.json")
    assert gate["promote_to_frozen_fit"]
    assert all(sha(Path(p))==value for p,value in gate["binding"].items())
    codec = read(prior.CODEC/"report.json")
    trie = ByteTrie([bytes.fromhex(w) for w in codec["fit80_words"]])
    previous = read(prior.PREVIOUS/"protocol.json")
    fit,dev = [prior.inputs(role,previous) for role in ("fit","dev")]
    model,ckpt,_ = prior.load_model(previous,trie.words)
    assert ckpt==gate["checkpoint_sha256"]
    Torch_fit,noise,dev_hidden = build_fit_panel(fit,model,dev)
    shared,dense,teacher,curve = fit_heads(trie,model,Torch_fit,fit,out)
    heads = (shared,dense,teacher)
    panel,denom = evaluate(heads,trie,dev_hidden,dev)
    summary = results_panel(panel,denom)
    with (out/"dev-per-image.npz").open("xb") as f:
        np.savez_compressed(f,sums=panel,counts=denom,phases=prior.PHASES)
    contrasts=summary["contrasts"]
    upper=np.asarray(contrasts["dense_refit"]["upper95"])
    passes=bool((upper[:,0,0]<=.05).all() and (upper[:,1,2]<=.05).all() and
                contrasts["frozen_dense"]["upper95"][-1][0][0]<=.05)
    from hashlib import sha256
    save(out/"fit-report.json",{"dev":summary,"paired_phases":prior.PHASES,"heads":("trie","dense_refit","frozen_dense"),
         "fit_curve":curve,"fit_token_count_per_phase":Torch_fit.shape[1],"fit_noise_sha256":sha256(noise.tobytes()).hexdigest(),
         "fit_hidden_sha256":sha256(Torch_fit.tobytes()).hexdigest(),"checkpoint_sha256":ckpt,
         "dense_and_trie_same_updates":curve[-1]["steps"],"teacher_shared_odds_bound":shared_odds_bound(trie,teacher,dev_hidden,dev),
         "fit_weights_sha256":sha(out/"fit-heads.pt"),"fit_seconds_including_all_readback":perf_counter()-start,
         "promotion":passes,"formal_reference_read":False})
    print("Frozen head qualification:",passes,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("precheck","fit"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if args.phase=="precheck":
        run_precheck(args.out)
    else:
        run_fit(args.out)
