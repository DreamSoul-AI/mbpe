"""Run frozen RGB BPE and both learned decoders on fixed CIFAR-10 mosaics."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import struct

import numpy as np
import psutil
import tokenizers
import torch

import cifar10_bpe_fit_exposure as bpe
import cifar10_fm_five_exclusive38 as prior
from cifar10_fm_five_budget_quality import FIT80
from cifar10_fm_cost_ledger import FROZEN, read, sha
from cifar10_fm_endpoint24 import save_json
from rust_bpe_bytes import decode_rows, pack_text


ROOT = Path("tmp/2026-12-08-cifar-mosaic-codecs")
SIDES = (32, 64, 128, 256)
TILE = 32
LAYOUT_SEED = 291233
MODES = ("frame", "tile-joined", "tile-reset")
HEADER = struct.Struct("<4sHHBB")
COUNT = struct.Struct("<I")
BITS = 11


def hash_array(a):
    return sha256(a.tobytes()).hexdigest()


def scan(image):
    h, w, channels = image.shape
    assert h % 2 == w % 2 == 0 and channels == 3
    return image.reshape(h//2, 2, w//2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(-1)


def unscan(stream, h, w):
    return stream.reshape(h//2, w//2, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 3)


def offset_inverse(stream, h, w):
    y, x, c = np.ogrid[:h, :w, :3]
    address = 12*((y//2)*(w//2)+x//2) + 6*(y%2) + 3*(x%2) + c
    return stream[address]


def coords(side):
    return [(y,x) for y in range(0, side, TILE) for x in range(0, side, TILE)]


def pack(ids):
    data = bytearray((len(ids)*BITS+7)//8)
    buffer = bits = offset = 0
    for token in ids:
        buffer |= int(token) << bits
        bits += BITS
        while bits >= 8:
            data[offset] = buffer & 255
            offset += 1
            buffer >>= 8
            bits -= 8
    if bits:
        data[offset] = buffer
    return data


def unpack(data, count):
    if len(data) != (count*BITS+7)//8:
        raise ValueError("Truncated token payload")
    out = np.empty(count, dtype=np.uint16)
    buffer = bits = written = 0
    for value in data:
        buffer |= value << bits
        bits += 8
        if bits >= BITS and written < count:
            out[written] = buffer & ((1<<BITS)-1)
            buffer >>= BITS
            bits -= BITS
            written += 1
    if written != count or buffer:
        raise ValueError("Invalid token count or nonzero padding")
    return out


def input_rows(image, mode):
    if mode == "frame":
        yield scan(image)
    elif mode == "tile-joined":
        yield np.concatenate([scan(image[y:y+TILE, x:x+TILE]) for y,x in coords(len(image))])
    else:
        for y,x in coords(len(image)):
            yield scan(image[y:y+TILE, x:x+TILE])


def write_stream(path, image, loaded, mode):
    tokenizer, _, order, _ = loaded
    # Remap directly to the frozen shared uint16 ID space.
    remap = np.empty(len(order), dtype=np.uint16)
    remap[order] = np.arange(len(order), dtype=np.uint16)
    chunks = []
    with path.open("xb") as file:
        file.write(HEADER.pack(b"MBP1", len(image), image.shape[1], MODES.index(mode), BITS))
        for raw in input_rows(image, mode):
            text, = pack_text(raw[None], 256)
            encoding = tokenizer.encode(text, add_special_tokens=False)
            ids = np.fromiter((remap[i] for i in encoding.ids), dtype=np.uint16)
            payload = pack(ids)
            file.write(COUNT.pack(len(ids)))
            file.write(payload)
            chunks.append({"input_values": len(raw), "token_count": len(ids), "payload_bytes": len(payload),
                           "packed_alphabet_u16_bytes": len(text)*2,
                           "native_id_values_logical_u32_bytes": len(ids)*4,
                           "shared_ids_u16_bytes": ids.nbytes})
            del text, encoding, ids, payload
    return chunks


def read_stream(path, expected, loaded, mode):
    tokenizer, table, shared_to_native, _ = loaded
    side = len(expected)
    out = np.empty_like(expected)
    independent = np.empty_like(expected)
    places = coords(side)
    if mode != "tile-reset":
        pieces = [(0,0)]
        raw_count = side*side*3
    else:
        pieces = places
        raw_count = TILE*TILE*3
    with path.open("rb") as file:
        assert HEADER.unpack(file.read(HEADER.size)) == (b"MBP1", side, side, MODES.index(mode), BITS)
        for y,x in pieces:
            count, = COUNT.unpack(file.read(COUNT.size))
            assert 0 < count <= raw_count
            ids = unpack(file.read((count*BITS+7)//8), count)
            assert ids.max() < len(table)
            native = decode_rows(tokenizer, [shared_to_native[ids]], raw_count, 256)[0]
            reference = np.frombuffer(b"".join(table[int(k)] for k in ids), dtype=np.uint8)
            np.testing.assert_array_equal(native, reference)
            if mode == "tile-joined":
                for i,(v,u) in enumerate(places):
                    piece = slice(i*TILE*TILE*3, (i+1)*TILE*TILE*3)
                    out[v:v+TILE,u:u+TILE] = unscan(native[piece], TILE, TILE)
                    independent[v:v+TILE,u:u+TILE] = offset_inverse(reference[piece], TILE, TILE)
            else:
                edge = TILE if mode == "tile-reset" else side
                out[y:y+edge,x:x+edge] = unscan(native, edge, edge)
                independent[y:y+edge,x:x+edge] = offset_inverse(reference, edge, edge)
        assert file.read(1) == b""
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(independent, expected)
    return hash_array(out)


def bpe_panel(out, image, loaded):
    arms = {}
    for mode in MODES:
        path = out/f"{len(image)}-{mode}.mbp"
        chunks = write_stream(path, image, loaded, mode)
        rgb_sha = read_stream(path, image, loaded, mode)
        count = sum(c["token_count"] for c in chunks)
        meta = HEADER.size + COUNT.size*len(chunks)
        assert path.stat().st_size == meta + sum(c["payload_bytes"] for c in chunks)
        arms[mode] = {"token_count": count, "actual_bytes": path.stat().st_size, "metadata_bytes": meta,
                      "token_reduction_fraction": 1 - count/image.size,
                      "visible_peak_bytes_by_buffer": {name: max(c[name] for c in chunks) for name in
                          ("packed_alphabet_u16_bytes", "native_id_values_logical_u32_bytes",
                           "shared_ids_u16_bytes", "payload_bytes")},
                      "chunks": chunks, "stream_sha256": sha(path), "rgb_sha256": rgb_sha}
    return {"arms": arms,
            "tile_reset_boundary_delta_tokens": arms["tile-reset"]["token_count"]-arms["tile-joined"]["token_count"],
            "tile_scan_reorder_delta_tokens": arms["tile-joined"]["token_count"]-arms["frame"]["token_count"]}


def storage_bytes(t):
    return t.untyped_storage().nbytes()


def unique_bytes(*tensors):
    return sum({t.untyped_storage().data_ptr(): storage_bytes(t) for t in tensors}.values())


def cast_image(image):
    return torch.from_numpy(image.transpose(2,0,1).copy())[None].float().div_(255)


def encode_latent(model, arm, image):
    pixels = cast_image(image)
    # Materialize the mean alone so the decoder does not retain the packed
    # mean/log-variance storage owned by the encoder output.
    return model.posterior(pixels)[0].clone() if arm == "vae" else model.quantize(model.features(pixels))


def decode(model, arm, codes):
    return model.decoder(codes) if arm == "vae" else model.decode(codes)


def traced_decode(model, arm, codes, *, profile=False):
    rows = []

    def capture(name):
        def hook(layer, inputs, output):
            inp, = inputs
            rows.append({"layer": name, "kind": type(layer).__name__, "input": list(inp.shape),
                         "output": list(output.shape), "input_storage_bytes": storage_bytes(inp),
                         "output_storage_bytes": storage_bytes(output),
                         "local_live_bytes": unique_bytes(inp,output),
                         "live_with_retained_codes_bytes": unique_bytes(codes,inp,output)})
        return hook

    hooks = [layer.register_forward_hook(capture(str(i))) for i,layer in enumerate(model.decoder)]
    allocations = []
    try:
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        profile_memory=True, record_shapes=True) as stats:
                pixels = decode(model, arm, codes)
            names = ("aten::relu", "aten::clamp_min", "aten::conv2d", "aten::conv_transpose2d",
                     "aten::slow_conv_transpose2d", "aten::empty", "aten::resize_")
            allocations = sorted(
                [{"name": e.name, "net_bytes": e.cpu_memory_usage, "input_shapes": e.input_shapes}
                 for e in stats.events() if e.name in names and e.cpu_memory_usage > 0],
                key=lambda r: -r["net_bytes"],
            )[:16]
        else:
            pixels = decode(model, arm, codes)
    finally:
        for hook in hooks:
            hook.remove()
    assert pixels.shape[-2:] == (4*codes.shape[-2], 4*codes.shape[-1])
    rgb = prior.vq.codec.rgb8(pixels)[0].numpy()
    return rgb, rows, allocations


def tiled_decode(model, arm, codes, side, halo):
    output = np.empty((side,side,3), dtype=np.uint8)
    audit = []
    for y,x in coords(side):
        a,b = y//4,x//4
        top,left = max(a-halo,0),max(b-halo,0)
        bottom,right = min(a+8+halo,side//4),min(b+8+halo,side//4)
        cut = codes[...,top:bottom,left:right].contiguous()
        rgb, local, _ = traced_decode(model, arm, cut)
        v,u = (a-top)*4,(b-left)*4
        output[y:y+TILE,x:x+TILE] = rgb[v:v+TILE,u:u+TILE]
        audit.append({"tile_yx": [y,x], "code_shape": list(cut.shape), "max_local_live_bytes":
                      max(row["local_live_bytes"] for row in local),
                      "max_live_with_local_codes_bytes": max(row["live_with_retained_codes_bytes"] for row in local)})
    return output, audit


def differences(actual, expected):
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    return {"changed_rgb_pixels": int(np.any(diff,axis=2).sum()), "changed_channels": int((diff>0).sum()),
            "max_byte_error": int(diff.max()), "total_pixels": diff.shape[0]*diff.shape[1]}


def learned_panel(out, model, arm, image):
    side = len(image)
    codes = encode_latent(model, arm, image)
    full, layers, allocations = traced_decode(model, arm, codes, profile=True)
    assert full.shape == image.shape and len(layers) == 6
    result = {"code_shape": list(codes.shape), "code_bytes": storage_bytes(codes),
              "decoder_layers": layers, "observed_operator_allocations": allocations,
              "largest_activation": max(layers, key=lambda r:r["output_storage_bytes"]),
              "peak_local_layers": max(layers, key=lambda r:r["local_live_bytes"]),
              "rgb8_output_bytes": full.nbytes, "rgb_sha256": hash_array(full)}
    arrays = {"whole_rgb": full, "codes": codes.numpy()}
    for halo in (0,2):
        tiled, probes = tiled_decode(model, arm, codes, side, halo)
        result[f"tile_halo{halo}"] = {"diff": differences(tiled, full),
                                    "max_local_live_bytes": max(p["max_local_live_bytes"] for p in probes),
                                    "max_live_with_local_codes_bytes": max(p["max_live_with_local_codes_bytes"] for p in probes),
                                    "tiles": probes}
        arrays[f"halo{halo}_rgb"] = tiled
    if side == 64:
        normal = codes.numpy()
        if arm == "vae":
            location, scale = prior.norms()
            normal = ((codes-location)/scale).numpy()
        fixed = prior.decoded(arm,normal,model)
        result["historical_fixed_grid_on_same_latent"] = list(fixed.shape)
        assert fixed.shape == (4,32,32,3)
    path = out/f"{side}-{arm}.npz"
    np.savez_compressed(path, **arrays)
    result["object_sha256"] = sha(path)
    return result


def odd_boundary(models, image):
    crop = image[:65,:65]
    out = {}
    for arm,model in models.items():
        codes = encode_latent(model,arm,crop)
        decoded = decode(model,arm,codes)
        observed = tuple(decoded.shape[-2:])
        try:
            if observed != crop.shape[:2]:
                raise ValueError("Decoded spatial extent does not match the requested canvas")
        except ValueError as exc:
            error = str(exc)
        else:
            raise AssertionError("65×65 rejection fixture did not exercise a boundary")
        out[arm] = {"requested": [65,65], "decoded": list(observed), "same_size_contract_rejection": error}
    return out


def run(out):
    (out/"objects").mkdir(parents=True, exist_ok=False)
    objects = out/"objects"
    raw, _, role = prior.vae.roles.image_roles(load_diagnostic=False)
    frozen = read(FROZEN)["roles"]
    assert role["fit"] == frozen["fit"] and raw.shape == (80,3072)
    table_path = FIT80/"fit80-bpe.json"
    trained = read(FIT80/"report.json")
    assert trained["fit80_sha256"] == sha(table_path) and trained["fit_identity"] == role["fit"]
    assert trained["tokenizers_version"] == tokenizers.__version__
    loaded = bpe.table(table_path)
    assert len(loaded[1]) == 1280
    lut = np.random.default_rng(LAYOUT_SEED).permutation(80)[:64].reshape(8,8)
    tiles = np.stack([prior.vae.roles.vq.unscan(raw[i]).transpose(1,2,0) for i in lut.ravel()])
    for i,img in zip(lut.ravel(),tiles,strict=True):
        assert hash_array(img) == role["fit"][i]
        np.testing.assert_array_equal(scan(img),raw[i])
    mosaic = tiles.reshape(8,8,32,32,3).transpose(0,2,1,3,4).reshape(256,256,3)
    models = {}
    sources = [Path(__file__), ROOT/"protocol.md", table_path, FIT80/"report.json", FROZEN,
               Path(prior.vae.__file__), Path(prior.vq.codec.__file__)]
    for arm in prior.CODECS:
        path = prior.CODECS[arm]
        assert read(path.parent/"codec-protocol.json")["fit"] == role["fit"]
        assert read(path.parent/"codec-report.json")["gate"]
        assert read(prior.PRIOR[arm]/"protocol.json")["codec_sha256"] == sha(path)
        models[arm] = prior.codec_model(arm)
        sources += [path, path.parent/"codec-protocol.json", prior.PRIOR[arm]/"protocol.json"]
    save_json(out/"manifest.json", {"layout_seed": LAYOUT_SEED, "layout": lut.tolist(),
        "fit_hashes": [[role["fit"][i] for i in row] for row in lut], "sources": {str(p): sha(p) for p in sources},
        "dictionary_bytes_shared": table_path.stat().st_size, "tokenizers": tokenizers.__version__,
        "torch": torch.__version__, "operator_device": "cpu", "formal_data_read": False})
    np.save(objects/"input-256.npy", mosaic, allow_pickle=False)
    result = {}
    for side in SIDES:
        image = mosaic[:side,:side].copy()
        result[str(side)] = {"original_rgb_bytes": image.size, "original_sha256": hash_array(image),
                            "bpe": bpe_panel(objects,image,loaded),
                            **{arm: learned_panel(objects,model,arm,image) for arm,model in models.items()}}
        print(side, "tokens", {k:v["token_count"] for k,v in result[str(side)]["bpe"]["arms"].items()},
              "halo differing pixels", {arm: result[str(side)][arm]["tile_halo2"]["diff"]["changed_rgb_pixels"]
                                           for arm in models}, flush=True)
    save_json(out/"report.json", {"sizes": result, "odd_boundary": odd_boundary(models,mosaic),
        "original_object_sha256": sha(objects/"input-256.npy"), "formal_data_read": False, "device": "cpu"})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(args.out)
