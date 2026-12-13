"""Read the shared-GPU release and supervise a bounded CIFAR-10 experiment."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep

import psutil

from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_length_template import save


ROOT = Path("tmp/2026-12-08-cifar-bf16-dense")
UUID = "GPU-40be417d-2769-60b4-8709-697c7b825272"
SD = Path("D:/GitHub/DreamSoul/denoising-speculative-decoding/.tmp/static-k-native-shared-last-20261208/gpu-r01")
MBPE = Path("tmp/2026-12-07-cifar-bpe80-seed40/release.json")
FLOOR = 4*1024**3
TIMEOUT = 180


def now():
    return datetime.now(timezone.utc).isoformat()


def nvidia(*arguments):
    return subprocess.check_output(["nvidia-smi",*arguments],text=True,timeout=8,
                                   creationflags=subprocess.CREATE_NO_WINDOW).strip().splitlines()


def snapshot(with_pmon):
    gpu=nvidia("--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits")
    if len(gpu)!=1:
        raise ValueError("The shared-GPU device query changed")
    uuid,free,load=(token.strip() for token in gpu[0].split(","))
    contexts=nvidia("--query-compute-apps=pid","--format=csv,noheader,nounits")
    if any(not v.strip().isdigit() for v in contexts if v.strip()):
        raise ValueError("Unable to read Windows GPU context ownership")
    pmon=nvidia("pmon","-c","1") if with_pmon else []
    active=[]
    listed=[]
    for line in pmon:
        if not (m:=re.match(r"^\s*\d+\s+(\d+)\s",line)):
            continue
        pid=int(m[1])
        listed.append(pid)
        cols=line.split(maxsplit=9)
        desktop_idle=(len(cols)==10 and cols[2]=="C+G"
                      and all(indicator in ("-","0") for indicator in cols[3:9]))
        if not desktop_idle:
            active.append(pid)
    return {"utc":now(),"uuid":uuid,"free_mib":int(free),"utilization":int(load),
            "contexts":sorted({int(x) for x in contexts if x.strip()}),"active":active,"listed":listed,"pmon":pmon,
            "host_available":psutil.virtual_memory().available}


def require_release():
    sd=read(SD/"release.json")
    owned=read(SD/"owned-exit.json")
    mbpe=read(MBPE)
    if not (sd["pid"]==owned["pid"] and sd["exit_code"]==owned["exit_code"]==0
            and sd["process_absent"] and sd["context_absent"] and sd["gpu_uuid"]==UUID
            and mbpe["gpu_uuid"]==UUID and mbpe["process_absent"] and mbpe["context_absent"]
            and not psutil.pid_exists(sd["pid"]) and not psutil.pid_exists(mbpe["pid"])):
        raise ValueError("Previous owned process and context exits cannot be verified")
    sd_candidates = list(SD.parent.parent.glob("*/gpu-r01/release.json"))
    if any(p.stat().st_mtime_ns > (SD/"release.json").stat().st_mtime_ns for p in sd_candidates):
        raise ValueError("A newer SD device release needs a fresh audit")
    return sd,mbpe


def run(artifacts,cpu_preflight,study_root=ROOT,worker="studies/cifar10_fm_bf16_dense.py",extra_release=None):
    preflight=cpu_preflight/"numerics.json"
    receipt=artifacts/"device-admission.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    sd,mbpe=require_release()
    if extra_release is not None:
        latest=read(extra_release)
        if (latest["uuid"]!=UUID or latest["exit_code"]!=0 or not latest["process_absent"]
            or not latest["context_absent"] or psutil.pid_exists(latest["pid"])):
            raise ValueError("The immediately preceding owned GPU run has not released")
        mbpe=latest
    prior_attempts = [study_root/"release.json",*study_root.glob("device-*/release.json")]
    for path in prior_attempts:
        if path.exists():
            previous=read(path)
            if not previous["process_absent"] or not previous["context_absent"] or psutil.pid_exists(previous["pid"]):
                raise ValueError(f"An earlier worker has not released the device: {path}")
    if not read(preflight)["pass"]:
        raise ValueError("CPU numerical preflight did not pass")
    contract=read(preflight.with_name("manifest.json"))
    if not all(sha(Path(k))==v for k,v in contract["provenance"].items()):
        raise ValueError("CPU preflight sources changed")
    before=[snapshot(True) for _ in range(3)]
    desktop=set(map(int,sd["compute_after"]))
    ready=all(x["uuid"]==UUID and x["free_mib"]>=4096 and x["utilization"]<=15
              and x["host_available"]>=FLOOR and not x["active"] and set(x["contexts"])<=desktop
              and set(x["listed"])<=desktop
              and sd["pid"] not in x["contexts"] and mbpe["pid"] not in x["contexts"] for x in before)
    save(receipt,{"admitted":ready,"sd_pid":sd["pid"],"mbpe_prior_pid":mbpe["pid"],"snapshots":before,
                 "previous_sd_release_sha256":sha(SD/"release.json"),"previous_sd_exit_sha256":sha(SD/"owned-exit.json"),
                 "previous_mbpe_release_sha256":sha(MBPE),"cpu_numeric_sha256":sha(preflight),
                 "immediately_preceding_release_sha256":None if extra_release is None else sha(extra_release),
                 "cpu_numeric_path":str(preflight),
                 "earlier_attempt_releases":{str(path):sha(path) for path in prior_attempts if path.exists()}})
    if not ready:
        raise ValueError("Live GPU admission failed")
    args=[sys.executable,"-u",worker,"--mode","cuda",
          "--out",str(artifacts/"gpu"),"--admission",str(receipt)]
    env=os.environ.copy()
    # The live query verified the single board and its UUID. Use the ordinal
    # accepted by this Windows CUDA runtime and the preceding SD job.
    env["CUDA_VISIBLE_DEVICES"]="0"
    cache=artifacts/"cuda-cache"
    cache.mkdir()
    env["CUDA_CACHE_PATH"]=str(cache.resolve())
    polls=[]
    stopped=None
    clock=monotonic()
    started=now()
    with (artifacts/"gpu.log").open("xb") as log:
        child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while child.poll() is None:
                current=snapshot(False)
                polls.append(current)
                if current["uuid"]!=UUID or (set(current["contexts"])-desktop-{child.pid}):
                    stopped="Unidentified competing CUDA context"
                elif current["host_available"]<FLOOR:
                    stopped="Host memory floor"
                elif monotonic()-clock>TIMEOUT:
                    stopped="Owned process wall-clock bound"
                if stopped:
                    child.kill()
                    break
                sleep(.5)
        except Exception as exc:
            stopped=f"Supervisor query failure: {exc}"
            if child.poll() is None:
                child.kill()
        finally:
            child.wait(timeout=10)
    after=snapshot(True)
    end=now()
    release={"pid":child.pid,"context_absent":child.pid not in after["contexts"] and child.pid not in after["listed"],
             "process_absent":not psutil.pid_exists(child.pid),"uuid":UUID,"exit_code":child.returncode,
             "start_utc":started,"end_utc":end,"seconds":monotonic()-clock,"stop_reason":stopped,
             "after":after,"polls":polls,"argv":args}
    save(artifacts/"release.json",release)
    print("GPU worker",child.pid,release["exit_code"],release["stop_reason"],release["context_absent"],flush=True)
    if not release["context_absent"] or not release["process_absent"] or child.returncode:
        raise RuntimeError("Device worker did not complete with a verified release")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",choices=("bf16","position-chunks"),default="bf16")
    p.add_argument("--artifacts",type=Path)
    p.add_argument("--cpu-preflight",type=Path)
    a=p.parse_args()
    study_root=ROOT
    worker="studies/cifar10_fm_bf16_dense.py"
    extra_release=None
    if a.study=="position-chunks":
        study_root=Path("tmp/2026-12-08-cifar-exact-position-chunks")
        worker="studies/cifar10_fm_exact_position_chunks.py"
        extra_release=ROOT/"device-r05"/"release.json"
    artifacts=a.artifacts or study_root
    artifacts.mkdir(parents=True,exist_ok=True)
    run(artifacts,a.cpu_preflight or study_root/"cpu-preflight",study_root,worker,extra_release)
