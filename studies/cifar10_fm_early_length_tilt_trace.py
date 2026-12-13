"""Track the early length intervention and its surviving token changes."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_early_length_tilt import ROOT, SEEDS, STEPS, source
from cifar10_fm_endpoint_conditional import TARGET


def track(out):
    plan = read(out/"manifest.json")
    assert not plan["formal_reference_read"] and all(sha(Path(p))==h for p,h in plan["bindings"].items())
    samples = read(out/"samples.json")["rows"]
    assert len(samples) == len(plan["rows"])
    rows = []
    for item, variants in zip(plan["rows"],samples,strict=True):
        assert all(x["identity"]==item["identity"] and not x["failure"] for x in variants.values())
        assert all(sha(Path(x["path"]))==x["sha256"] for x in variants.values())
        with np.load(variants["zero"]["path"],allow_pickle=False) as z:
            baseline,refresh,widths = z["states"],z["refresh"],z["width_table"]
        for arm in ("toward","away"):
            with np.load(variants[arm]["path"],allow_pickle=False) as z:
                altered = z["states"]
                np.testing.assert_array_equal(refresh,z["refresh"])
                np.testing.assert_array_equal(widths,z["width_table"])
            for step in STEPS:
                at_next = altered[step+1] != baseline[step+1]
                before = altered[step] == baseline[step]
                different = before & refresh[step] & at_next
                different_width = different & (widths[altered[step+1]] != widths[baseline[step+1]])
                never = ~refresh[step+1:15].any(0)
                terminal = altered[15] != baseline[15]
                terminal_width = widths[altered[15]] != widths[baseline[15]]
                assert np.array_equal(different & never & terminal,different & never)
                assert np.array_equal(different_width & never & terminal_width,different_width & never)
                a,b = (int(widths[s[step+1]].sum()) for s in (altered,baseline))
                rows.append({"identity":item["identity"],"seed":item["training_seed"],"arm":arm,"step":step,
                    "before_equivalent_slots":int(before.sum()),"slots":len(before),
                    "absolute_byte_error_difference":abs(a-TARGET)-abs(b-TARGET),
                    "new_difference":int(different.sum()),"new_width_difference":int(different_width.sum()),
                    "unchanged_by_later_refresh":int((different & never).sum()),
                    "unchanged_width_by_later_refresh":int((different_width & never).sum()),
                    "later_refreshed":int((different & ~never).sum()),
                    "later_refreshed_still_differs":int((different & ~never & terminal).sum()),
                    "terminal_difference_all":int(terminal.sum()),"terminal_width_difference_all":int(terminal_width.sum())})
                if step == STEPS[0]:
                    assert before.all() and variants[arm]["steps"][step]["bytes_before"]==variants["zero"]["steps"][step]["bytes_before"]
    grouped = {}
    for seed in SEEDS:
        arms = {}
        for arm in ("toward","away"):
            arms[arm] = []
            for step in STEPS:
                cells = [r for r in rows if (r["seed"],r["arm"],r["step"])==(seed,arm,step)]
                assert len(cells)==6
                keys = ("slots","new_difference","new_width_difference","unchanged_by_later_refresh",
                        "later_refreshed","later_refreshed_still_differs","terminal_difference_all")
                arms[arm].append({"step":step,"mean_actual_gap_delta":float(np.mean([r["absolute_byte_error_difference"] for r in cells])),
                                  **{k:sum(r[k] for r in cells) for k in keys}})
        grouped[str(seed)] = arms
    source.save_json(out/"trace.json",{"rows":rows,"grouped":grouped,"formal_reference_read":False,
                                       "protocol_sha256":sha(ROOT/"trace-protocol.md")})
    print(grouped,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    track(a.out)
