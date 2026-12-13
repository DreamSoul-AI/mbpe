"""Recheck the predeclared green-channel fault on frozen RGB8 inputs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import cifar10_fm_med_bytes as study


def raw_green(image, position, tile=None):
    """Inject into RGB channel 1 through the real scanned byte stream."""
    side = len(image) if tile is None else tile
    y, x = position
    top, left = y//side*side, x//side*side
    rect = np.s_[top:top+side,left:left+side]
    decoded = image.copy()
    address = study.med.offset_inverse(np.arange(side*side*3),side,side)[y-top,x-left,1]
    stream = study.med.scan(image[rect]).copy()
    stream[address] = (int(stream[address])+1)&255
    decoded[rect] = study.med.offset_inverse(stream,side,side)
    changed = np.argwhere(image!=decoded)
    np.testing.assert_array_equal(changed,[[y,x,1]])
    return {"pixels":1,"channels":1,"maximum_manhattan":0,"crosses_next_tile":False}


def run(out):
    source = out/"faults.json"
    old = study.med.baseline.read(source)
    assert not old["formal_data_read"]
    with np.load(out/"inputs.npz",allow_pickle=False) as frozen:
        fit = [study.med.offset_inverse(row,32,32) for row in frozen["raw_fit"]]
        reference = frozen["reference"]
    count = 0
    for role,data in (("fit",fit),("dev",reference)):
        for i,image in enumerate(data):
            for y,x in study.FAULTS:
                assert raw_green(image,(y,x))==old["cases"][role]["raw"][i][f"{y},{x}"]
                count += 1
    cached = study.med.MOSAIC/"objects/input-256.npy"
    assert study.sha(cached)==old["real_64_input_sha256"]
    real = np.load(cached,allow_pickle=False)[:64,:64]
    y,x = np.indices((64,64))
    synthetic = np.repeat(((x+3*y).astype(np.uint8))[...,None],3,axis=2)
    for name,image in (("real",real),("synthetic",synthetic)):
        for mode,edge in (("frame",None),("tile",32)):
            assert raw_green(image,(20,29),edge)==old["cases"]["64"][name]["raw"][mode]
            count += 1
    study.med.save_json(out/"fault-green-readback.json",{"checks":count,"raw_scan_channel":1,
              "med_scan_channel":0,"both_target":"G","aggregate_unchanged":True,
              "old_raw_diagnostic_used":"R","original_fault_archive_sha256":study.sha(source),
              "inputs_sha256":study.sha(out/"inputs.npz"),"formal_data_read":False})
    print(f"{count} raw G fault replays match the recorded pixel/channel/radius metrics",flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
