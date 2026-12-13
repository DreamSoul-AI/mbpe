"""Qualify a model-local byte tap against archived words and independent pixel identities."""

import argparse
from pathlib import Path

import numpy as np
import torch

import generic_window_data as generic
import paid_anchor_data as paid
import raw_bpe_factor_data as direct
import raw_bpe_factor_eval as archive
import span_hint_data as span
import span_hint_fit as previous_fit
import word_tap_head as model


DATA, ARMS = paid.DATA, paid.ARMS
RUN = Path("tmp/2026-12-01-word-tap")
REFERENCES = (direct.RUN, span.RUN, paid.RUN)


def archive_manifests():
    entries = {root: DATA.files.read(root / "artifact-sha256.json") for root in REFERENCES}
    for root, manifest in entries.items():
        archive.owned(root / "inputs.json", manifest)
    return entries


def frozen(run):
    registration = DATA.files.read(run / "inputs.json")
    for root, expected in registration["manifest_sha256"].items():
        DATA.check_path(Path(root) / "artifact-sha256.json", expected)
    source, _, ancestor = direct.checked(direct.RUN)
    return registration, source, ancestor, archive_manifests()


def availability(side):
    valid = side["above"] != direct.PAD
    same_word = side["above_owner"] == side["foil_owner"]
    same_byte = side["above"] == side["foil"]
    return {"supported": int(valid.sum()), "same_word_same_value": int((valid & same_word & same_byte).sum()),
            "same_word_different_value": int((valid & same_word & ~same_byte).sum()),
            "distinct_injection": int((valid & ~(same_word & same_byte)).sum()), "absent": int((~valid).sum())}


@torch.no_grad()
def tensor_read(head, ids, cuts):
    tokens, cut = (torch.as_tensor(x.astype(np.int64)) for x in (ids, cuts))
    widths = head.span[tokens]
    after = widths.sum(1, keepdim=True) - widths.cumsum(1)
    endpoint = (cut[:, None] - after - 1).clamp_min(0)
    _, owner, offset, value, live = head.read_byte(head.lookup[tokens], widths, endpoint, tokens != direct.PAD, cut)
    return tuple(x.numpy() for x in (owner.masked_fill(~live, -1), offset.masked_fill(~live, -1),
                                       value.masked_fill(~live, direct.PAD)))


def check_read(heads, packet, side):
    for start in range(0, len(packet["rows"]), DATA.CHUNK):
        batch = slice(start, start + DATA.CHUNK)
        for arm, head in heads.items():
            actual = tensor_read(head, packet["ids"][batch], packet["cuts"][batch])
            wanted = (side[f"{arm}_owner"], side[f"{arm}_offset"], side[arm])
            for output, reference in zip(actual, wanted, strict=True):
                np.testing.assert_array_equal(output, reference[batch])


def check_hidden(ctx, heads, packet, side, images):
    widths = packet["lengths"].reshape(-1, direct.BATCH).max(1)
    starts = np.unique(widths, return_index=True)[1] * direct.BATCH
    chosen = (starts[:, None] + np.arange(direct.BATCH)).flatten()
    rows, cuts = packet["rows"][chosen], packet["cuts"][chosen]
    samples = images[rows].copy()
    x = np.arange(samples.shape[1])[None, :]
    samples[(x < (cuts - direct.WINDOW)[:, None]) | (x >= cuts[:, None])] ^= np.uint8(255)
    seen = direct.CODECS.windows(samples, np.arange(len(samples)), cuts)
    ids, lengths = direct.pack(ctx.dictionary, seen)
    np.testing.assert_array_equal(ids, packet["ids"][chosen])
    np.testing.assert_array_equal(lengths, packet["lengths"][chosen])
    check_read(heads, {"rows": rows, "ids": ids, "cuts": cuts}, {key: value[chosen] for key, value in side.items()})
    return len(chosen)


def check_mutation(ctx, heads, packet, side, proof):
    words = direct.exact_words(ctx.dictionary)
    inverse = {word: code for code, word in words.items()}
    for arm, case in proof.items():
        index = case["witness_row"]
        ids = packet["ids"][index:index + 1].copy()
        cut = packet["cuts"][index:index + 1]
        owner, offset, value = (int(side[key][index]) for key in (f"{arm}_owner", f"{arm}_offset", arm))
        old_word, new_word = bytes.fromhex(case["original_word"]), bytes.fromhex(case["replacement"])
        assert words[int(ids[0, owner])] == old_word and len(old_word) == len(new_word)
        ids[0, owner] = inverse[new_word]
        got = tuple(int(x[0]) for x in tensor_read(heads[arm], ids, cut))
        assert got == (owner, offset, new_word[offset]) and got[2] != value


@torch.no_grad()
def qualify_head(ctx, name, packet, side, seed, source_manifest):
    original = model.base.initialized(ctx, seed).eval()
    disabled = model.make(ctx, "above", seed, inject=False).eval()
    heads = {arm: model.make(ctx, arm, seed).eval() for arm in ARMS}
    initial = previous_fit.initial(direct.RUN, source_manifest, name, seed)
    state = torch.load(initial, weights_only=True)
    for head in (original, disabled, *heads.values()):
        head.load_state_dict(state)
        assert list(head.state_dict()) == list(state) and sum(p.numel() for p in head.parameters()) == 124096
    equal = (side["above_owner"] == side["foil_owner"]) & (side["above"] == side["foil"])
    absent = side["above"] == direct.PAD
    changed_in_word = (side["above_owner"] == side["foil_owner"]) & (side["above"] != side["foil"])
    widths = packet["lengths"].reshape(-1, direct.BATCH).max(1)
    samples = np.unique(np.concatenate((np.unique(widths, return_index=True)[1],
                                       np.flatnonzero(changed_in_word) // direct.BATCH)))
    equal_tested = changed_tested = 0
    for i in samples:
        start = int(i) * direct.BATCH
        ids, cut, _, charge = model.base.batch(packet["ids"], packet["cuts"], packet["labels"], start)
        sl = slice(start, start + direct.BATCH)
        old, off = original(ids, cut), disabled(ids, cut)
        above, foil = (heads[arm](ids, cut) for arm in ARMS)
        torch.testing.assert_close(old, off, rtol=0, atol=0)
        torch.testing.assert_close(above[equal[sl]], foil[equal[sl]], rtol=0, atol=0)
        torch.testing.assert_close(above[absent[sl]], old[absent[sl]], rtol=0, atol=0)
        if changed_in_word[sl].any():
            assert torch.all((above[changed_in_word[sl]] != foil[changed_in_word[sl]]).any(1))
        assert charge == ids.numel() + cut.numel()
        equal_tested += int(equal[sl].sum())
        changed_tested += int(changed_in_word[sl].sum())
    h = heads["above"]
    return dict(initial_sha256=DATA.digest(initial), batches=len(samples), identical_compared=equal_tested,
                same_word_different_logit=changed_tested, address_bytes=h.read_address.numel() * h.read_address.element_size(),
                expansion_bytes=h.expansion.numel() * h.expansion.element_size(), expansion_shape=list(h.expansion.shape))


def prepare(run):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "inputs.json").exists():
        raise FileExistsError(run / "inputs.json")
    manifests = archive_manifests()
    old, _, legacy = direct.checked(direct.RUN)
    paid_gate = DATA.files.read(paid.RUN / "inputs.json")
    span_gate = DATA.files.read(span.RUN / "inputs.json")
    ancestor, protocol, _ = generic.source(legacy)
    boards, widths = {}, {}
    for name in DATA.DATASETS:
        ctx = direct.context(direct.RUN, name, old)
        heads = {arm: model.make(ctx, arm, DATA.SEEDS[0]) for arm in ARMS}
        coordinates = paid.public_addresses(ctx)
        for role in direct.ROLES:
            key = f"{name}-{role}"
            archive.owned(paid.RUN / f"{key}.npz", manifests[paid.RUN])
            archive.owned(span.RUN / f"{key}-marks.npz", manifests[span.RUN])
            packet, side = paid.read_case(paid.RUN, name, role, paid_gate, direct.RUN, old)
            _, marks = span.read_case(span.RUN, name, role, span_gate, direct.RUN, old)
            images, labels = generic.prior.frozen_inputs(name, role, ancestor, protocol)
            for field in labels:
                np.testing.assert_array_equal(labels[field], packet[field])
            for arm in ARMS:
                live = side[arm] != direct.PAD
                np.testing.assert_array_equal(side[f"{arm}_owner"], marks[arm])
                np.testing.assert_array_equal(side[arm][live], images[packet["rows"][live], coordinates[arm][packet["cuts"][live]]])
            check_read(heads, packet, side)
            hidden = check_hidden(ctx, heads, packet, side, images)
            check_mutation(ctx, heads, packet, side, paid_gate["boards"][key]["token_mutation"])
            cost = generic.positions(packet["ids"])
            assert cost == span_gate["boards"][key]["positions"]
            boards[key] = dict(packet_sha256=old["boards"][key]["sha256"], positions=cost,
                               tap_checks=availability(side), hidden_targets=hidden, content_mutations=len(ARMS))
            print(key, boards[key], flush=True)
            if role == "dev":
                widths[name] = {str(seed): qualify_head(ctx, name, packet, side, seed, manifests[direct.RUN]) for seed in DATA.SEEDS}
    DATA.files.save(run / "inputs.json", dict(boards=boards, head_qualification=widths,
                    manifest_sha256={root.as_posix(): DATA.digest(root / "artifact-sha256.json") for root in REFERENCES},
                    utc=DATA.files.utc()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    generic.prior.HISTORY.configure_cpu()
    torch.use_deterministic_algorithms(True)
    prepare(args.run)
