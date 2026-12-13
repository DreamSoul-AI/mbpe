"""Benchmark the available native BPE binding using registered CIFAR streams."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import tokenizers
from tokenizers import Tokenizer
import torch

import cifar10_generation_controls as generation
import cifar10_rgb_cold_codec as cold
import cifar10_vqvae_endpoint as vq
from rust_bpe_bytes import native_text, pack_text, prepare_ids, unpack_text


RUN = Path("tmp/2026-12-01-cifar-rust-bpe")


def loaded(path):
    return Tokenizer.from_file(str(path))


def calc_case(path, rows, alphabet, reference_input, ref_words):
    tokenizer = loaded(path)
    dim = rows.shape[1]
    prepared = prepare_ids([token.ids for token in tokenizer.encode_batch(pack_text(rows,alphabet),
                                                                         add_special_tokens=False)],
                           tokenizer.get_vocab_size())
    native_text(tokenizer,prepared)
    metrics = {"reference":[], "native":[],"entry":[],"reload":[], "fresh_pipe":[]}

    def exercise(pipe, mode):
        start = perf_counter()
        use_reference = mode=="reference" or (mode=="entry" and alphabet==vq.CODES and len(rows)==1)
        fused_decode = mode=="native" or (mode=="entry" and alphabet==vq.CODES and len(rows)>1)
        texts = reference_input(rows) if use_reference else pack_text(rows,alphabet)
        packed = perf_counter()
        entries = pipe.encode_batch(texts,add_special_tokens=False)
        encoded = perf_counter()
        tokens = [entry.ids for entry in entries]
        ids = prepare_ids(tokens,pipe.get_vocab_size()) if fused_decode else tokens
        exported = perf_counter()
        if fused_decode:
            restored = native_text(pipe,ids)
            decoded = perf_counter()
            value = unpack_text(restored,dim,alphabet)
        elif alphabet==256:
            raw = [b"".join(ref_words[i] for i in row) for row in ids]
            decoded = perf_counter()
            value = np.frombuffer(b"".join(raw),dtype=np.uint8).reshape(len(rows),dim)
        else:
            raw = ["".join(pipe.id_to_token(i) for i in row) for row in ids]
            decoded = perf_counter()
            value = np.asarray([[ord(c)-256 for c in row] for row in raw],dtype=np.uint8)
        end = perf_counter()
        assert tokens==prepared
        np.testing.assert_array_equal(rows,value)
        return {"pack_input_s":packed-start,"encode_call_s":encoded-packed,"export_ids_s":exported-encoded,
                "expand_call_s":decoded-exported,"convert_output_s":end-decoded,"total_s":end-start}

    for iteration in range(10):
        for mode in (("reference","native","entry") if iteration%2 else ("entry","native","reference")):
            result = exercise(tokenizer,mode)
            if iteration>=2:
                metrics[mode].append(result)
    for _ in range(3):
        start = perf_counter()
        fresh = loaded(path)
        metrics["reload"].append(perf_counter()-start)
        metrics["fresh_pipe"].append(exercise(fresh,"native")["total_s"])
    return {"tokens":sum(map(len,prepared)),"warm_medians":{
                mode:{key:median([record[key] for record in metrics[mode]]) for key in metrics[mode][0]}
                for mode in ("native","reference","entry")},"trials":metrics}


@torch.inference_mode()
def evaluate(run):
    fit,_,_,_ = vq.source.source_roles()
    origin = vq.source.history.frozen(vq.source.codecs.SOURCE,"fit-bytes.npy")
    photos = np.load(origin,mmap_mode="r",allow_pickle=False)[:16]
    vq.source.check_image_hashes(photos,fit[:16])
    with np.load(vq.RUN/"endpoint.npz",allow_pickle=False) as record:
        codes = record["fit_codes"][:16].reshape(-1,64)
        seen = record["codes"]
        stored_rgb = record["plain_pixels"]
    model = vq.VQVAE().eval()
    model.load_state_dict(torch.load(vq.RUN/"vqvae.pt",weights_only=True))
    vocab_path = vq.RUN/"latent-bpe.json"
    tokenizer = loaded(vocab_path)
    actual = vq.tokenize(tokenizer,torch.from_numpy(seen))
    reference = vq.tokenize_reference(tokenizer,torch.from_numpy(seen))
    assert actual==reference
    recovered = vq.unbpe(tokenizer,actual)
    np.testing.assert_array_equal(recovered.numpy(),seen)
    torch.testing.assert_close(recovered,vq.unbpe_reference(tokenizer,reference),atol=0,rtol=0)
    pixels = torch.cat([vq.rgb8(model.decode(ids)) for ids in recovered.split(16)]).numpy()
    np.testing.assert_array_equal(pixels,stored_rgb)
    stream = generation.Stream("bpe")
    for image in photos:
        ids = stream.encode(image)
        np.testing.assert_array_equal(stream.decode(ids),stream.decode_reference(ids))
    records = {}
    for key,rows,alphabet,path,prepare,mult in (
        ("latent",codes,vq.CODES,vocab_path,lambda rows:[vq.latent_text(x) for x in rows],(1,4,16)),
        ("pixel",photos,256,generation.vocab_source.DIRECT,lambda rows:[generation.vq.text_for(x) for x in rows],(1,2,4))):
        for scale in mult:
            longer = np.concatenate([np.roll(rows,offset,axis=0) for offset in range(scale)],axis=1)
            for batch in ((1,2,8,16) if key=="latent" and scale==1 else (1,16)):
                name = f"{key}.{longer.shape[1]}.B{batch}"
                records[name] = calc_case(path,longer[:batch],alphabet,prepare,stream.words)
    # The existing C kernel keeps its original color/difference and fixed-window contract.
    library = cold.RUN/cold.LIBRARY
    digest = sha256(library.read_bytes()).hexdigest()
    assert vq.source.history.read_json(cold.RUN/"artifact-sha256.json")[library.as_posix()]==digest
    codec = cold.codecs.fixed_codec("diff")
    kernel = cold.RGBKernel.create(library,codec)
    cuts = np.arange(384,384+16*23,23)
    windows = cold.codecs.windows(photos,np.arange(16),cuts)
    geometry = cold.codecs.geometry()
    python = lambda: cold.codecs.pack(cold.codecs.encode(windows,cuts,"diff",codec,geometry))
    native = lambda: kernel.block(windows,cuts,emit_taps=False)
    a,b = python()
    c,d,_ = native()
    np.testing.assert_array_equal(a,c)
    np.testing.assert_array_equal(b,d)
    clocks = {"existing_python_rust":[], "existing_c": []}
    for i in range(12):
        for label, fn in (("existing_python_rust",python),("existing_c",native))[::(-1 if i%2 else 1)]:
            t = perf_counter()
            fn()
            clocks[label].append(perf_counter()-t)
    vq.source.write_result(run/"report.json",{
        "tokenizers":tokenizers.__version__,"binding":tokenizers.tokenizers.__file__,
        "latent_real_rows_verified":len(seen),"pixel_real_rows_verified":len(photos),
        "load_cases":records,
        "fixed_192_c_control":{"library_sha":digest,"medians_s":{key:median(values) for key,values in clocks.items()},
                              "trials_s":clocks,"batch":len(cuts),"tap_extraction":False},
    })
    for name,value in records.items():
        print(name,{kind:round(row["total_s"]*1000,4) for kind,row in value["warm_medians"].items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--cpu",type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    vq.source.history.configure_cpu()
    evaluate(args.run)
