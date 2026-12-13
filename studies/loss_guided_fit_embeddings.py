"""Fit only the new BPE embedding on a common, fixed calibration bank."""
import torch
from torch.nn import functional as F


FIT_STEPS = 2
FIT_LR = 0.005


def fit_embeddings(forward, base_table, candidates, bank, topology, model_inputs, steps=FIT_STEPS):
    if steps < 1:
        raise ValueError("Calibration requires a positive step count")
    vectors, traces = {}, []
    device = base_table.device
    for entry in candidates:
        pair = tuple(entry["pair"])
        initial = base_table[list(pair)].mean(dim=0)
        vector = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.Adam([vector], lr=FIT_LR)
        examples = []
        for raw, index in bank:
            ids, endpoints = model_inputs(raw, index, pair)
            if 256 in ids:
                examples.append((ids, torch.tensor([endpoints], device=device),
                                 torch.tensor([raw[index]], device=device)))
        if len(examples) < 4:
            raise ValueError(f"Insufficient affected calibration targets for {pair}")
        losses = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for ids, endpoints, target in examples:
                table = torch.cat((base_table[:256], vector[None], base_table[257:]))
                logits = forward(table[ids][None], endpoints, topology)
                loss = F.cross_entropy(logits[:, -1], target)
                (loss / len(bank)).backward()
                total += float(loss.detach())
            if not torch.isfinite(vector.grad).all():
                raise ValueError(f"Non-finite calibration gradient for {pair}")
            optimizer.step()
            losses.append(total / len(examples))
        vector = vector.detach()
        if not torch.isfinite(vector).all():
            raise ValueError(f"Non-finite calibration embedding for {pair}")
        traces.append({"pair": pair, "affected_targets_in_bank": len(examples),
                       "affected_nll_before_each_step": losses,
                       "embedding_delta_l2": float((vector - initial).norm())})
        vectors[pair] = vector
    return vectors, traces
