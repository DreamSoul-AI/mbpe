"""Prototype native suffix dispatch using the same NumPy loops as the exact sampler."""

from argparse import ArgumentParser
import ctypes as C
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import psutil
import torch
from PIL import Image

import cifar10_fm_endpoint24 as archive
import cifar10_fm_endpoint_conditional as exact
import cifar10_fm_lifting as lifting
from cifar10_fm_sample_shards import generate
from rust_bpe_bytes import decode_rows


ROOT = Path("tmp/2026-12-11-cifar-exact-range")
RAW = Path("tmp/2026-12-04-cifar-endpoint24/run")
BAND = Path("tmp/2026-12-11-cifar-lifting-fm/run-r03")
DLL = ROOT/"exact_dispatch.dll"
SEED = 291203
N = 3072
ERR = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
POINTER = C.c_void_p


class LoopPrefix(C.Structure):
    _fields_ = [("function", POINTER), ("context", POINTER), ("auxiliary", POINTER),
                ("requires_pyapi", C.c_ubyte), ("no_fp_errors", C.c_ubyte)]


def loop_capsule(ufunc, strides):
    dtype = np.dtype(np.float64)
    resolved, capsule = ufunc._resolve_dtypes_and_context((dtype,)*3)
    if resolved != (dtype,)*3:
        raise RuntimeError("Unexpected NumPy operand format")
    ufunc._get_strided_loop(capsule, fixed_strides=strides)
    get_pointer = C.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [C.py_object, C.c_char_p]
    get_pointer.restype = POINTER
    data = get_pointer(capsule, b"numpy_1.24_ufunc_call_info")
    loop = LoopPrefix.from_address(data)
    if not loop.function or loop.requires_pyapi:
        raise RuntimeError("Numeric loop is unavailable without the Python GIL")
    return capsule, data


class Dispatch:
    def __init__(self):
        if (sys.platform != "win32" or C.sizeof(POINTER) != 8 or sys.byteorder != "little"
                or np.__version__ != "2.4.4"):
            raise RuntimeError("Unverified NumPy/Windows experimental ABI")
        self.add, self.logadd = loop_capsule(np.add, (0,8,8)), loop_capsule(np.logaddexp, (8,8,8))
        self.library = C.CDLL(str(DLL.resolve()))
        self.entry = self.library.suffix_dispatch
        self.entry.argtypes = [POINTER, POINTER, C.c_size_t, C.c_size_t, C.c_size_t,
                               POINTER, POINTER, POINTER, POINTER]
        self.entry.restype = C.c_int

    def suffix(self, groups, widths, extra):
        rows, columns = groups.shape
        # Inputs outside the audited float/FPE domain use the original routine.
        if (np.geterr() != ERR or groups.dtype != np.float64 or not rows or not columns
                or groups.ndim != 2 or widths.shape != (columns,) or widths.dtype.kind not in "iu"
                or (widths < 0).any() or (np.diff(widths.astype(np.int64)) <= 0).any()
                or np.isnan(groups).any() or (groups > 1).any()
                or np.any(np.isfinite(groups) & (groups < -1e100))):
            return exact.suffix(groups, widths, extra), False
        if not 0 <= extra <= rows*int(widths[-1]):
            raise ValueError("Requested length has zero mass")
        values = np.require(groups, dtype=np.float64, requirements=("A", "C"))
        shifts = np.require(widths, dtype=np.uintp, requirements=("A", "C"))
        dp = np.full((rows+1, extra+1), -np.inf, dtype=np.float64)
        dp[-1,0] = 0.0
        scratch = np.empty(extra+1, dtype=np.float64)
        code = self.entry(values.ctypes.data, shifts.ctypes.data, rows, columns, extra,
                          dp.ctypes.data, scratch.ctypes.data, self.add[1], self.logadd[1])
        if code:
            raise RuntimeError(f"Native DP loop failed with status {code}")
        if not np.isfinite(dp[0,extra]):
            raise ValueError("Requested length has zero mass")
        return dp, True


def digest(value):
    return sha256(value.tobytes()).hexdigest()


def bitwise(first, second):
    assert first.shape == second.shape and first.dtype == second.dtype
    np.testing.assert_array_equal(first.view(np.uint8), second.view(np.uint8))


def boundaries(logp, widths, ref, new, total, ids):
    probes = 0
    # The original sampler uses right-sided search over the same ID order.
    # Probe neighboring floats around draws that land on CDF jumps.
    for i, selected in enumerate(ids):
        left = total-widths
        first, second = (logp[i]+np.where(left >= 0, dp[i+1,left.clip(min=0)], -np.inf) for dp in (ref,new))
        bitwise(first, second)
        if i in (0, len(ids)//2, len(ids)-1):
            cdf, other = (np.exp(row-row.max()).cumsum() for row in (first,second))
            for edge in cdf[::max(1,len(cdf)//5)]/cdf[-1]:
                for u in (np.nextafter(edge,0),edge,np.nextafter(edge,1)):
                    if 0 <= u < 1:
                        assert cdf.searchsorted(u*cdf[-1],side="right") == other.searchsorted(u*other[-1],side="right")
                        probes += 1
        total -= widths[selected]
    assert total == 0
    return probes


def preflight(out, native):
    out.mkdir(exist_ok=False)
    case = np.array([[0,-2,-1000,-5], [0,-np.inf,-1002,-2], [0,-1,-np.inf,-9]], dtype=np.float64)
    widths = np.asarray([1, 1, 3, 6])
    logp, groups, support, _ = exact.prepare(case,widths,len(case))
    tests = {}
    count = 0
    for goal in range(0, 16):
        paths = [(sum(logp[i,c] for i,c in enumerate(path)),path)
                 for path in product(range(4),repeat=3) if sum(widths[c]-1 for c in path) == goal]
        mass = float(np.logaddexp.reduce([value for value,_ in paths], initial=-np.inf))
        if not np.isfinite(mass):
            for backend in (exact.suffix, native.suffix):
                try:
                    backend(groups,support-1,goal)
                except ValueError:
                    continue
                raise AssertionError("Zero mass event was accepted")
            tests[str(goal)] = {"rejected": True}
            continue
        ref = exact.suffix(groups,support-1,goal)
        result, used = native.suffix(groups,support-1,goal)
        assert used and abs(mass-result[0,goal]) < 1e-11
        bitwise(ref,result)
        for seed in (0,1,5,9234):
            standard, proposed = (exact.exact_sample(logp,widths-1,dp,goal,seed) for dp in (ref,result))
            bitwise(standard,proposed)
            assert any(tuple(proposed) == path and np.isfinite(value) for value,path in paths)
            count += boundaries(logp,widths-1,ref,result,goal,standard)
        tests[str(goal)] = {"log_mass": mass, "bitwise":True}
    for value in (np.nan,np.inf,-np.inf):
        wrong = case.copy()
        wrong[0] = value
        try:
            exact.prepare(wrong,widths,len(wrong))
        except ValueError:
            continue
        raise AssertionError("Invalid logits passed upstream")
    with np.errstate(over="raise"):
        fallback, used = native.suffix(groups,support-1,0)
        assert not used
        bitwise(fallback,exact.suffix(groups,support-1,0))
    lifting.save(out/"preflight.json", {"cases":tests,"boundary_draw_checks":count,
                 "float_policy_fallback_bitwise":True,"nan_positive_inf_all_negative_inf_rejected":3,
                 "numpy":np.__version__,"native_dll_sha256":lifting.sha(DLL),
                 "source_sha256":lifting.sha(Path(__file__))})


def locks(out):
    source = RAW/"manifest.json"
    manifest = lifting.read(source)
    assert not manifest["official_manifest_accessed"] and not manifest["reference_loaded"]
    assert manifest["identity_namespace"] == archive.DOMAIN
    saved_raw = lifting.read(RAW/f"shard-{SEED}.json")["records"]
    panel = sorted([item for item in manifest["rows"].values() if item["training_seed"] == SEED],key=lambda x:x["slot"])[:4]
    assert [p["slot"] for p in panel] == list(range(4))
    prior = lifting.read(BAND/"lock.json")
    band_note = lifting.read(BAND/"samples/band-bpe.json")
    ckpt = BAND/"train/band-bpe.pt"
    assert lifting.sha(ckpt) == band_note["checkpoint_sha256"]
    assert lifting.sha(BAND/"samples/band-bpe.npz") == band_note["sha256"]
    arms = {"bpe80":[], "band-bpe":[]}
    for i, (row, band) in enumerate(zip(panel,band_note["rows"][:4],strict=True)):
        a = row["id"]
        packet = RAW/"objects"/f"{a}.npz"
        assert lifting.sha(packet) == saved_raw[a]["sha256"]
        arms["bpe80"].append({"slot":i,"key":{"identity":a,"bpe_length":row["bpe_length"],"flow_seed":row["flow_seed"],
                             "constraint_seed":row["endpoint_seeds"][0]},"archive":str(packet),"archive_sha256":lifting.sha(packet)})
        key = {k:band[k] for k in ("identity","bpe_length","flow_seed","constraint_seed")}
        assert key["bpe_length"] == prior["roster"][i]["band_bpe_length"]
        assert all(v == prior["roster"][i][k] for k,v in key.items() if k != "bpe_length")
        arms["band-bpe"].append({"slot":i,"key":key,"archive":str(BAND/"samples/band-bpe.npz"),"archive_sha256":band_note["sha256"]})
    armed = {"bpe80":manifest["checkpoints"][str(SEED)],"band-bpe":{"path":str(ckpt),"sha256":lifting.sha(ckpt)}}
    source_files = (Path(__file__),Path(__file__).with_suffix(".rs"),Path(exact.__file__), ROOT/"protocol.md", DLL, source,
                    BAND/"lock.json",BAND/"samples/band-bpe.json",lifting.SOURCE/"band-bpe.json",archive.FIT80/"fit80-bpe.json")
    identity = {"assets": {str(p):lifting.sha(p) for p in source_files}, "checkpoints":armed, "arms":arms,
                "seed":SEED,"bytes":N,"steps":16,"B1":True,"reference_or_sealed_read":False}
    lifting.save(out/"frozen.json",identity)
    return identity


def context(arm, freeze):
    info = freeze["checkpoints"][arm]
    assert lifting.sha(Path(info["path"])) == info["sha256"]
    if arm == "bpe80":
        model = archive.load_fixed(info,lifting.read(RAW/"manifest.json"),SEED)
        tok,words,mapping,_ = exact.table(archive.FIT80/"fit80-bpe.json")
    else:
        model = lifting.prior.NATIVE_ENDPOINT(1280)
        model.load_state_dict(torch.load(info["path"],map_location="cpu",weights_only=True)["model"],strict=True)
        tok,words,mapping,_ = lifting.tables(arm)
    return model.eval(),words,tok,mapping


def pixels(arm, words, tok, mapping, ids):
    source = exact.pilot.pixel_rows(words,ids)
    via_rust = decode_rows(tok,[mapping[ids]],N,256)[0]
    np.testing.assert_array_equal(via_rust,source)
    if arm == "bpe80":
        rgb = exact.pilot.pixels(source)
        np.testing.assert_array_equal(exact.pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0],source)
    else:
        rgb = lifting.lifting.decode_layout(source,"band")
        np.testing.assert_array_equal(lifting.lifting.lifted(rgb),source)
    return rgb


def request(arm, bundle, key, dispatch=None, capture=False):
    model, words, tok, mapping = bundle
    widths = np.asarray(list(map(len,words)))
    trace, times = {}, {}

    def callback(scores, free, item, timing):
        started = perf_counter()
        logp, groups, lens, _ = exact.prepare(scores,widths,len(free))
        extra = N-len(free)*int(lens[0])
        now = perf_counter()
        trace["group_s"] = now-started
        if dispatch is None:
            dp, used = exact.suffix(groups,lens-lens[0],extra), False
        else:
            dp, used = dispatch.suffix(groups,lens-lens[0],extra)
        mid = perf_counter()
        trace["build_s"] = mid-now
        ids = exact.exact_sample(logp,widths-lens[0],dp,extra,item["constraint_seed"])
        timing["constraint_s"] = perf_counter()-started
        trace["draw_s"] = perf_counter()-mid
        trace.update(log_mass=float(dp[0,extra]),dp_shape=list(dp.shape),table_bytes=dp.nbytes,used_native=used,
                     dispatch_scratch_bytes=8*(extra+1) if used else 0)
        assert widths[ids].sum() == N
        if capture:
            trace["scores"] = scores.copy()
            trace["dp"] = dp
        tick = perf_counter()
        rgb = pixels(arm,words,tok,mapping,ids)
        timing["decode_s"] = perf_counter()-tick
        return {"failure":None,"free_bytes":int(widths[free].sum())},ids,free,rgb

    started, cpu = perf_counter(),process_time()
    status, ids, free, rgb = generate(model,words,None,[key],timings=times,endpoint=callback)[0]
    if status["failure"] is not None:
        raise ValueError(status["failure"])
    tick = perf_counter()
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer,format="PNG")
    png = buffer.getvalue()
    with Image.open(BytesIO(png)) as image:
        np.testing.assert_array_equal(rgb,np.asarray(image))
    total = perf_counter()-started
    cpu_s = process_time()-cpu
    result = trace | times | {"wall_s":total,"cpu_s":cpu_s,"png_roundtrip_s":perf_counter()-tick,
                             "ids_sha256":digest(ids),"free_sha256":digest(free),"rgb_sha256":digest(rgb),
                             "free_bytes":status["free_bytes"],"steps":16}
    return result, ids, free, rgb, png


def archive_replay(arm, record, first):
    trace, ids, free, rgb, _ = first
    i = record["slot"]
    with np.load(record["archive"],allow_pickle=False) as saved:
        if arm == "bpe80":
            bitwise(trace["scores"],saved["logits"])
            bitwise(ids,saved["ids"][1,0])
            bitwise(rgb,saved["rgb"][1,0])
        else:
            for name,value in (("ids",ids),("free",free),("rgb",rgb)):
                bitwise(value,saved[f"{name}_{i:02d}"])


def replay(out, native):
    freeze = locks(out)
    objects = out/"objects"
    objects.mkdir()
    results = {}
    for arm, entries in freeze["arms"].items():
        bundle = context(arm,freeze)
        widths = np.asarray(list(map(len,bundle[1])))
        for record in entries:
            slot, key = record["slot"],record["key"]
            label = f"{arm}-{slot}"
            try:
                first = request(arm,bundle,key,capture=True)
                archive_replay(arm,record,first)
                second = request(arm,bundle,key,native,capture=True)
                a, b = first[0],second[0]
                assert b["used_native"]
                for x,y in zip(first[1:-1],second[1:-1],strict=True):
                    bitwise(x,y)
                assert first[-1] == second[-1]
                logits, original_dp = a.pop("scores"),a.pop("dp")
                bitwise(logits,b.pop("scores"))
                candidate_dp = b.pop("dp")
                bitwise(original_dp,candidate_dp)
                logp, _, _, _ = exact.prepare(logits,widths,len(logits))
                probes = boundaries(logp,widths-widths.min(),original_dp,candidate_dp,N-len(logits)*widths.min(),first[1])
                path = objects/f"{label}.npz"
                np.savez(path,logits=logits,ids=first[1],free=first[2],rgb=first[3])
                (objects/f"{label}.png").write_bytes(first[-1])
                results[label] = {"key":key,"logits_sha256":digest(logits),"table_sha256":digest(original_dp),
                                  "boundary_checks":probes,"baseline":a,"candidate":b,"archive_match":True,
                                  "physical_sha256":lifting.sha(path),"failure":None}
                print(label,"bitwise",a["log_mass"],a["dp_shape"],flush=True)
            except (AssertionError,ValueError,RuntimeError) as exc:
                results[label] = {"key":key,"failure":f"{type(exc).__name__}: {exc}"}
                print(label,results[label]["failure"],flush=True)
    failed = sum(row["failure"] is not None for row in results.values())
    lifting.save(out/"replay.json",{"objects":results,"attempted":8,"failed":failed,
                 "protocol":lifting.sha(out/"frozen.json"),"reference_or_sealed_read":False})
    if failed:
        raise SystemExit(1)


def timing(out,native):
    freeze = lifting.read(out/"frozen.json")
    sanity = lifting.read(out/"replay.json")
    assert all(lifting.sha(Path(p))==h for p,h in freeze["assets"].items())
    assert sanity["attempted"] == 8 and sanity["failed"] == 0 and sanity["protocol"] == lifting.sha(out/"frozen.json")
    arm_times = {}
    for arm, entries in freeze["arms"].items():
        started = perf_counter()
        bundle = context(arm,freeze)
        load_s = perf_counter()-started
        warmup = [request(arm,bundle,entries[0]["key"],engine)[0] for engine in (None,native)]
        paired = []
        for record in entries:
            slot = record["slot"]
            base = sanity["objects"][f"{arm}-{slot}"]["baseline"]
            order = ("python","rust","rust","python") if slot%2 == 0 else ("rust","python","python","rust")
            runs = {"python":[], "rust":[]}
            for mode in order:
                trace = request(arm,bundle,record["key"],native if mode == "rust" else None)[0]
                for key in ("ids_sha256","free_sha256","rgb_sha256","log_mass","steps"):
                    assert trace[key] == base[key]
                assert trace["used_native"] == (mode == "rust")
                runs[mode].append(trace)
            numeric = {}
            for key in ("wall_s","flow_s","group_s","build_s","draw_s","decode_s","png_roundtrip_s"):
                a,b = (float(np.median([t[key] for t in runs[mode]])) for mode in ("python","rust"))
                numeric[key] = {"python":a,"rust":b,"saving":1-b/a}
            paired.append({"slot":slot,"order":order,"runs":runs,"paired":numeric})
        effects = {key:float(np.median([p["paired"][key]["saving"] for p in paired]))
                   for key in paired[0]["paired"]}
        positive = sum(p["paired"]["wall_s"]["saving"] > 0 for p in paired)
        passed = effects["wall_s"] >= .05 and positive >= 3
        arm_times[arm] = {"load_s":load_s,"warmup":warmup,"identities":paired,
                         "median_paired_savings":effects,"positive_full_chain":positive,"passed":passed}
        print(arm, effects, positive, flush=True)
    lifting.save(out/"timing.json",{"arms":arm_times,"timed_requests":32,"attempted":32,"failed":0,
                 "decision":"keep_prototype" if all(a["passed"] for a in arm_times.values()) else "stop",
                 "reference_or_sealed_read":False,"replay_sha256":lifting.sha(out/"replay.json")})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("preflight","replay","time"))
    cli.add_argument("--out",required=True,type=Path)
    args = cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    lifting.memory()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"preflight":preflight,"replay":replay,"time":timing}[args.phase](args.out,Dispatch())
