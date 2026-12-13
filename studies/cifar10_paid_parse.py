"""Price canonical pixel tokenizations against actual B2 convolution work."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
import zlib

import numpy as np
import psutil
import torch

import cifar10_pixel_tokenizer_options as old
from cifar10_bpe80_prefix_cost import prefix_rows
from cifar10_fm_compute import CompleteBudget


ROOT = Path("tmp/2026-12-12-cifar-paid-parse")
PRIOR = old.ROOT/"run-r01"
AC = old.wire.ac
SUFFIX = ("rank","rematch","unigram")
FIXED = 243


def train_only():
    metadata = old.read(old.DATA/"protocol.json")
    path = old.DATA/"inputs.npz"
    assert not metadata["formal_data_read"] and metadata["sources"][str(path)]==old.sha(path)
    with np.load(path,allow_pickle=False) as z:
        fit = z["raw_fit"]
    assert fit.shape == (80,3072) and fit.dtype==np.uint8
    assert [old.hash_array(old.offset_inverse(row,32,32)) for row in fit] == metadata["fit"]
    lock = old.read(PRIOR/"lock.json")
    assert lock["fit"]==metadata["fit"] and lock["dev"]==metadata["reference"]
    assert not lock["formal_or_sealed_read"]
    return fit,lock


def vocab(arm):
    d = old.read(PRIOR/arm/"vocab.json")
    words = [bytes.fromhex(x) for x in d["words_hex"]]
    old.validate_words(words)
    logp = np.asarray(d["logp"])
    assert np.isfinite(logp).all() and abs(np.exp(logp).sum()-1)<1e-12
    return words,logp


def streams(f,role):
    with np.load(f,allow_pickle=False) as z:
        sizes = z[role+"_lengths"].astype(np.int64)
        return list(np.split(z[role+"_ids"].astype(np.int64),np.cumsum(sizes)[:-1]))


def token_count_bounds(edges):
    n = len(edges)
    least = np.zeros(n+1,dtype=np.int32)
    for i in range(n-1,-1,-1):
        least[i] = 1+min(least[j] for j,_ in edges[i])
    return least


def exact_curve(edges,logp):
    """Maximum log likelihood for each feasible saving vs all byte literals."""
    n = len(edges)
    lower = token_count_bounds(edges)
    # All substrings can be entered through the byte alphabet.  A saving on
    # any suffix is therefore bounded by the maximum saving of the whole row.
    cap = n-int(lower[0])
    dp = np.full((n+1,cap+1),-np.inf)
    dp[n,0] = 0
    for i in range(n-1,-1,-1):
        for j,token in edges[i]:
            offset = j-i-1
            width = min(n-j-int(lower[j])+1, cap-offset+1)
            if width>0:
                choice = dp[i,offset:offset+width]
                np.maximum(choice,dp[j,:width]+logp[token],out=choice)
    assert np.isfinite(dp[0,-1])
    return dp[0,::-1].copy(),int(lower[0])


def parse_path(edges,logp,policy):
    n = len(edges)
    value = np.zeros(n+1)
    count = np.zeros(n+1,dtype=np.int32)
    nxt = np.empty((n,2),dtype=np.int32)
    shortest = policy["kind"] == "shortest_then_likelihood"
    penalty = policy.get("lambda",0.)
    for i in range(n-1,-1,-1):
        best_key = None
        for j,t in edges[i]:
            c = int(count[j])+1
            likelihood = float(logp[t])+value[j]
            if shortest:
                key = (-c,likelihood,-t)
            else:
                key = (likelihood-penalty*c,-c,-t)
            if best_key is None or key>best_key:
                best_key = key
                nxt[i] = (j,t)
                value[i],count[i] = likelihood,c
    result = np.empty(count[0],dtype=np.int64)
    i = 0
    for k in range(len(result)):
        i,result[k] = nxt[i]
    assert i == n
    return result,float(value[0])


def curves(rows,words,logp):
    lex = old.lexicon(words)
    result = []
    for row in rows:
        edges = old.lattice(lex,row.tobytes())
        v,first = exact_curve(edges,logp)
        result.append((np.arange(first,len(row)+1),v))
    return result


def save_curves(path,values):
    lengths = np.asarray([len(x) for x,_ in values],dtype=np.int64)
    np.savez_compressed(path,first=np.asarray([ks[0] for ks,_ in values]),sizes=lengths,
                        logp=np.concatenate([v for _,v in values]))


def read_curves(path):
    with np.load(path,allow_pickle=False) as z:
        enumerated = np.split(z["logp"],np.cumsum(z["sizes"])[:-1])
        return [(np.arange(i,i+len(value)),value) for i,value in zip(z["first"],enumerated,strict=True)]


def b2(lengths,pairs):
    return (2*np.asarray(lengths)[np.asarray(pairs)].max(1)).astype(np.int64)


def paid_policy(value,reference_lengths):
    frozen_pairs = list(islice(old.batches(old.SEED,len(value)),FIXED))
    rank = int(b2(reference_lengths,frozen_pairs).sum())
    floors = [int(k[0]) for k,_ in value]
    floor = int(b2(floors,frozen_pairs).sum())
    policy = {"rank_243_paid":rank,"shortest_243_paid":floor}
    if floor>rank:
        return policy | {"kind":"shortest_then_likelihood","fitted_paid":floor,"lambda":None}

    def cost(lam):
        lengths = []
        for k,likelihood in value:
            score = likelihood-lam*k
            lengths.append(int(k[np.argmax(score)]))
        return int(b2(lengths,frozen_pairs).sum())

    if cost(0.)<=rank:
        return policy | {"kind":"penalty","lambda":0.,"fitted_paid":cost(0.)}
    hi,lo = 1+max(float(v[np.isfinite(v)].max()-v[np.isfinite(v)].min()) for _,v in value),0.
    assert cost(hi)<=rank
    for _ in range(50):
        mid = (hi+lo)/2
        if cost(mid)<=rank:
            hi = mid
        else:
            lo = mid
    lam = hi+1e-8
    return policy | {"kind":"penalty","lambda":lam,"fitted_paid":cost(lam),"breakpoint_bracket":[lo,hi]}


def choose(rows,words,logp,policy,all_lengths):
    lex = old.lexicon(words)
    answer = []
    for raw,(counts,scores) in zip(rows,all_lengths,strict=True):
        ids,value = parse_path(old.lattice(lex,raw.tobytes()),logp,policy)
        idx = len(ids)-int(counts[0])
        np.testing.assert_allclose(value,scores[idx],atol=1e-8,rtol=0)
        if policy["kind"] == "shortest_then_likelihood":
            assert idx==0
        else:
            penalized = scores-policy["lambda"]*counts
            assert abs(penalized.max()-penalized[idx])<1e-7
        answer.append(ids)
    return answer


def historical():
    signs = old.read(PRIOR/"report.json")
    assert not signs["official_model_or_reference_read"]
    return signs["arms"],signs["same_B2_development_indices"]


def verify_historical():
    measures,_ = historical()
    files = [PRIOR/"report.json",PRIOR/"lock.json",old.DATA/"inputs.npz",old.DATA/"protocol.json",
             old.BPE,old.BPE.with_name("report.json"),ROOT/"protocol.md",Path(__file__),Path(old.__file__)]
    for a in SUFFIX:
        here = PRIOR/a
        stream,side = here/"streams.npz",here/"predictor.side"
        history = measures[a]
        assert old.sha(stream) == history["stream_sha256"] and old.sha(side) == history["side_cost"]["side_sha256"]
        files.extend([stream,side,here/"vocab.json"])
        for i,r in enumerate(history["images"]):
            frame = here/f"dev-{i:02}.ac"
            assert old.sha(frame)==r["frame_sha256"] and frame.stat().st_size==r["container_bytes"]
            files.append(frame)
    return {str(p):old.sha(p) for p in files}


def fixture():
    w = [b"A",b"B",b"AB",b"ABA"]
    e = [[(1,0),(2,2),(3,3)],[(2,1)],[(3,0)]]
    p = np.log([.45,.4,.13,.02])
    value,least = exact_curve(e,p)
    np.testing.assert_allclose(value,np.log([.02,.13*.45,.45*.4*.45]),atol=1e-12,rtol=0)
    assert least==1
    for lam,expected in ((0.,[0,1,0]),(.5,[2,0]),(10.,[3])):
        assert parse_path(e,p,{"kind":"penalty","lambda":lam})[0].tolist()==expected
    for i,path in enumerate(((3,),(2,0),(0,1,0))):
        assert b"".join(w[j] for j in path)==b"ABA"
        np.testing.assert_allclose(p[list(path)].sum(),value[i],atol=1e-12,rtol=0)


def freeze(out):
    if psutil.virtual_memory().available < 4*1024**3:
        raise RuntimeError("Host memory below 4 GiB")
    fit,role = train_only()
    hashes = verify_historical()
    fixture()
    words,p = vocab("unigram")
    lst = curves(fit,words,p)
    rank = streams(PRIOR/"rank/streams.npz","fit")
    policy = paid_policy(lst,list(map(len,rank)))
    out.mkdir(exist_ok=False)
    save_curves(out/"fit-curve.npz",lst)
    hashes[str(out/"fit-curve.npz")] = old.sha(out/"fit-curve.npz")
    old.save_json(out/"fit-lock.json",{"assets":hashes,"policy":policy,"fit":role["fit"],"dev":role["dev"],
                 "exact_shortest_by_fit_image":[int(k[0]) for k,_ in lst],"width":1280,"formal_or_sealed_read":False})
    print(policy,flush=True)


def load_lock(out):
    lock = old.read(out/"fit-lock.json")
    assert not lock["formal_or_sealed_read"] and all(old.sha(Path(p)) == h for p,h in lock["assets"].items())
    return lock


def open_side(side,words):
    magic,n,w = old.SIDE.unpack_from(side)
    assert magic==b"MTS1" and len(side)==old.SIDE.size+n+w
    archive = side[old.SIDE.size+n:]
    expected = b"".join(bytes([len(token)])+token for token in words[256:])
    assert archive==expected
    replay = old.PhysicalModel.load(side[old.SIDE.size:old.SIDE.size+n],words)
    return replay,{"table_bytes":n,"dictionary_bytes":w,"header_bytes":old.SIDE.size,"total_side_bytes":len(side)}


def packet(path,rows,words):
    data = old.PhysicalModel.fit(rows,words).packet()
    dictionary = b"".join(bytes([len(w)])+w for w in words[256:])
    side = old.SIDE.pack(b"MTS1",len(data),len(dictionary))+data+dictionary
    path.write_bytes(side)
    return side


def read_frame(blob,side,words,model):
    disk = BytesIO(blob)
    magic,x,y,mode,_,reserved,digest = old.wire.HEADER.unpack(old.wire.read_exact(disk,old.wire.HEADER.size))
    n,bits,crc = old.wire.RECORD.unpack(old.wire.read_exact(disk,old.wire.RECORD.size))
    data = old.wire.read_exact(disk,n)
    assert (magic,x,y,mode,reserved,digest) == (b"MTP1",32,32,0,0,sha256(side).digest())
    assert (bits+7)//8==n and not disk.read(1)
    raw,decoded = AC.arithmetic_decode(data,model,words,3072)
    assert zlib.crc32(raw)==crc and AC.arithmetic_encode(decoded,model)==(data,bits)
    return raw,decoded,n,bits


def frame(path,source,ids,side,words,model):
    payload,bits = AC.arithmetic_encode(ids,model)
    header = old.wire.HEADER.pack(b"MTP1",32,32,0,2,0,sha256(side).digest())
    path.write_bytes(header+old.wire.RECORD.pack(len(payload),bits,zlib.crc32(source))+payload)
    raw,decoded,n,bits = read_frame(path.read_bytes(),side,words,model)
    assert raw == source.tobytes()
    np.testing.assert_array_equal(decoded,ids)
    assert old.hash_array(old.offset_inverse(np.frombuffer(raw,dtype=np.uint8),32,32)) == old.hash_array(
        old.offset_inverse(source,32,32))
    return {"physical_payload_bytes":n,"arithmetic_bits":bits,"container_bytes":path.stat().st_size,
            "frame_sha256":old.sha(path),"path":str(path)}


def stop(rows,classes,budget):
    per_slot = 6*(3*24*(13+24)+24*classes)
    t = CompleteBudget(budget)
    paid = 0
    for a,b in old.batches(old.SEED,len(rows)):
        slots = 2*max(len(rows[a]),len(rows[b]))
        work = slots*per_slot
        if not t.fits_closer(work):
            break
        t.commit(work)
        paid += slots
    t.check()
    return {"updates":t.steps,"flop":t.total,"paid":paid,"next_work":work}


def count_bytes(words,ids):
    widths = np.asarray(list(map(len,words)))[ids]
    return np.repeat(widths==1,widths)


def cost_report(rows,words,dev_pairs):
    return {"fitted":old.account(rows["fit"],len(words)-256),
            "2^36":stop(rows["fit"],len(words),2**36),"2^38":stop(rows["fit"],len(words),2**38),
            "development_B2_by_pair":b2(list(map(len,rows["dev"])),dev_pairs).tolist(),
            "development_B2_paid":int(b2(list(map(len,rows["dev"])),dev_pairs).sum())}


def measure(folder,words,rows,raw,role,dev_pairs,*,frozen_side=None,archive=None,parent_rows=None):
    folder.mkdir(parents=True,exist_ok=False)
    digest = old.write_streams(folder,words,rows,raw,role)
    old.save_json(folder/"words.json",{"words_hex":[w.hex() for w in words]})
    side_file = folder/"predictor.side"
    if frozen_side is not None:
        side = frozen_side.read_bytes()
        side_file.write_bytes(side)
    else:
        side = packet(side_file,rows["fit"],words)
    model,overhead = open_side(side,words)
    overhead["side_sha256"] = old.sha(side_file)
    evidence = []
    for i,(ids,image) in enumerate(zip(rows["dev"],raw["dev"],strict=True)):
        ctx = old.verify_positions(model,ids,words,image.tobytes())
        nll = model.score(ids,ctx)
        same = parent_rows is not None and np.array_equal(ids,parent_rows[i])
        if archive is not None and same:
            f = archive/f"dev-{i:02}.ac"
            decoded,walk,n,nbits = read_frame(f.read_bytes(),side,words,model)
            assert decoded==image.tobytes()
            np.testing.assert_array_equal(walk,ids)
            stats = {"physical_payload_bytes":n,"arithmetic_bits":nbits,"container_bytes":f.stat().st_size,
                     "frame_sha256":old.sha(f),"path":str(f),"reused_physical_file":True}
        else:
            stats = frame(folder/f"dev-{i:02}.ac",image,ids,side,words,model) | {"reused_physical_file":False}
        assert abs(nll["nll_bits"]-stats["arithmetic_bits"])<=3
        literal = count_bytes(words,ids)
        evidence.append(nll | stats | {"nll_bits_per_source_byte":nll["nll_bits"]/3072,
                        "rgb8_sha256":role["dev"][i],"literal_count":int(literal.sum()),
                        "new_literal_bytes":int((literal&~count_bytes(words,parent_rows[i])).sum()) if parent_rows is not None else None})
    return cost_report(rows,words,dev_pairs) | {"images":evidence,"stream_sha256":digest,"side":overhead,
            "dev_payload_bytes":sum(s["physical_payload_bytes"] for s in evidence),
            "dev_container_bytes":sum(s["container_bytes"] for s in evidence)}


def all_roles():
    return old.read_inputs()


def main(out):
    lock = load_lock(out)
    raw,role = all_roles()
    assert lock["fit"]==role["fit"] and lock["dev"]==role["dev"]
    orig,p = vocab("unigram")
    fit_v = read_curves(out/"fit-curve.npz")
    dev_v = curves(raw["dev"],orig,p)
    save_curves(out/"main-dev-curve.npz",dev_v)
    rows = {r:choose(raw[r],orig,p,lock["policy"],v) for r,v in (("fit",fit_v),("dev",dev_v))}
    previous = {r:streams(PRIOR/"unigram/streams.npz",r) for r in raw}
    controls,pairs = historical()
    for name in SUFFIX:
        old_words,_ = vocab(name)
        q = streams(PRIOR/name/"streams.npz","dev")
        for row,ids in zip(raw["dev"],q,strict=True):
            assert b"".join(old_words[i] for i in ids)==row.tobytes()
        controls[name]["2^36"] = stop(streams(PRIOR/name/"streams.npz","fit"),1280,2**36)
        controls[name]["dev_literals"] = [int((x<256).sum()) for x in q]
    side = PRIOR/"unigram/predictor.side"
    fixed = measure(out/"main/paid",orig,rows,raw,role,pairs,frozen_side=side,
                    archive=side.parent,parent_rows=previous["dev"])
    same_fit = all(np.array_equal(a,b) for a,b in zip(rows["fit"],previous["fit"],strict=True))
    if same_fit:
        fit_refit = {"reused":True,"reason":"identical fit path and deterministic archived causal model"}
    else:
        fit_refit = measure(out/"main/paid-refit",orig,rows,raw,role,pairs,parent_rows=previous["dev"])
    effects = {a:old.paired(fixed,controls[a]) for a in SUFFIX}
    gates = {"fit_cost":fixed["fitted"]["paid"]<=controls["rank"]["fit_endpoint"]["paid"]
                         and fixed["2^38"]["updates"]>=controls["rank"]["fit_endpoint"]["equal_updates"],
             "development_paid":effects["rank"]["b2_relative"]["mean"]<=0.
                                and effects["rank"]["b2_relative"]["interval95"][1]<=.01,
             "physical_rate":all(fixed["dev_payload_bytes"]<=.99*controls[a]["dev_payload_bytes"]
                                 and effects[a]["physical_payload_bytes"]["interval95"][1]<0.
                                 for a in ("rank","rematch"))}
    bpe_words,_ = vocab("rematch")
    bpe_lex = old.lexicon(bpe_words)
    bpe_min_dev = [int(token_count_bounds(old.lattice(bpe_lex,raw_i.tobytes()))[0]) for raw_i in raw["dev"]]
    floor = [int(k[0]) for k,_ in dev_v]
    old.save_json(out/"main.json",{"fixed":fixed,"fit_refit_causal":fit_refit,"controls":controls,"effects":effects,
                 "policy":lock["policy"],"gates":gates,"candidate":all(gates.values()),"next":"generation" if all(gates.values()) else "small",
                 "same_fit_as_old":same_fit,"same_dev_as_old":sum(np.array_equal(a,b) for a,b in zip(rows["dev"],previous["dev"],strict=True)),
                 "dev_B2_pairs":pairs,"BPE_dev_minimum":bpe_min_dev,"Unigram_dev_minimum":floor,
                 "physical_heldout_floor_paid":int(b2(floor,pairs).sum()),"formal_or_sealed_read":False})
    print("main",gates,"paid",fixed["development_B2_paid"],"payload",fixed["dev_payload_bytes"],flush=True)


def small_freeze(out):
    a = old.read(out/"main.json")
    assert a["next"]=="small" and not a["candidate"]
    parent = load_lock(out)
    raw,role = train_only()
    words,full = vocab("unigram")
    kept = np.lexsort((np.arange(256,1280),-full[256:]))[:512]+256
    kept = np.r_[np.arange(256),np.sort(kept)]
    trimmed = [words[i] for i in kept]
    logp = full[kept]-np.log(np.exp(full[kept]).sum())
    here = out/"small"
    here.mkdir(exist_ok=False)
    doc = old.read(old.BPE)
    rank = prefix_rows(doc,512,raw,here/"rank512.json")
    v = curves(raw,trimmed,logp)
    save_curves(here/"fit-curve.npz",v)
    policy = paid_policy(v,list(map(len,rank)))
    assert parent["fit"] == role["fit"]
    files = (out/"main.json",here/"rank512.json",here/"fit-curve.npz",PRIOR/"unigram/vocab.json")
    old.save_json(here/"lock.json",{"assets":{str(p):old.sha(p) for p in files},"policy":policy,
                  "selected_original_ids":kept.tolist(),"words_hex":[w.hex() for w in trimmed],
                  "p":logp.tolist(),"rank_fit_lengths":list(map(len,rank)),"formal_or_sealed_read":False})
    print("768 lock",policy,flush=True)


def front(points,kind):
    size_name = "dev_payload_bytes" if kind=="payload" else "dev_container_bytes"
    axes = {a:(x["fitted"]["conv_flop"],x[size_name]+(x["side"]["total_side_bytes"] if kind=="standalone" else 0))
            for a,x in points.items()}
    return [a for a,ab in axes.items() if not any(c != a and xy != ab and xy[0]<=ab[0] and xy[1]<=ab[1]
                                                 for c,xy in axes.items())]


def small(out):
    load_lock(out)
    here = out/"small"
    lock = old.read(here/"lock.json")
    assert all(old.sha(Path(p))==h for p,h in lock["assets"].items())
    raw,role = all_roles()
    _,dev_pairs = historical()
    table = old.table(here/"rank512.json")
    bpe = {r:old.encode(table,p) for r,p in raw.items()}
    assert list(map(len,bpe["fit"])) == lock["rank_fit_lengths"]
    words = [bytes.fromhex(v) for v in lock["words_hex"]]
    p = np.asarray(lock["p"])
    assert len(words)==len(set(words))==768 and abs(np.exp(p).sum()-1)<1e-12
    v = {"fit":read_curves(here/"fit-curve.npz"),"dev":curves(raw["dev"],words,p)}
    save_curves(here/"dev-curve.npz",v["dev"])
    baseline = {r:choose(rows,words,p,{"kind":"penalty","lambda":0.},v[r]) for r,rows in raw.items()}
    matched = {r:choose(rows,words,p,lock["policy"],v[r]) for r,rows in raw.items()}
    states = {"rank512":measure(here/"rank512",table[1],bpe,raw,role,dev_pairs),
              "unigram768":measure(here/"unigram768",words,baseline,raw,role,dev_pairs)}
    if all(np.array_equal(x,y) for r in raw for x,y in zip(matched[r],baseline[r],strict=True)):
        states["unigram768_paid"] = states["unigram768"] | {"identical_to":"unigram768"}
    else:
        states["unigram768_paid"] = measure(here/"unigram768-paid",words,matched,raw,role,dev_pairs,parent_rows=baseline["dev"])
    diff = {a:old.paired(states[a],states["rank512"]) for a in ("unigram768","unigram768_paid")}
    previous = old.read(out/"main.json")
    original = {a:previous["controls"][a] | {"fitted":previous["controls"][a]["fit_endpoint"],
                    "side":previous["controls"][a]["side_cost"]} for a in SUFFIX}
    points = states | original | {"unigram1280_paid":previous["fixed"]}
    old.save_json(out/"small.json",{"states":states,"policy":lock["policy"],"effects":diff,
              "non_dominated_payload_without_side":front(points,"payload"),"non_dominated_framed_shared":front(points,"shared"),
              "non_dominated_standalone":front(points,"standalone"),
              "full_and_small_costs":{a:{"train_conv_243":q["fitted"]["conv_flop"],"file_bytes":q["dev_container_bytes"],
                                          "side_bytes":q["side"]["total_side_bytes"]} for a,q in points.items()},
              "unigram_small_dev_minimum":[int(k[0]) for k,_ in v["dev"]],"formal_or_sealed_read":False})
    print("small",[(a,s["development_B2_paid"],s["dev_payload_bytes"],s["2^38"]["updates"]) for a,s in states.items()],flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","main","small-freeze","small"))
    parser.add_argument("--out",required=True,type=Path)
    job = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    {"freeze":freeze,"main":main,"small-freeze":small_freeze,"small":small}[job.phase](job.out)
