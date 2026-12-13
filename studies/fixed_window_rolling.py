"""Replay frozen B1 image targets by delivering each byte only after prediction."""

import argparse
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import psutil
import torch

import fixed_window_batch_study as work


RUN = Path("tmp/2026-11-30-rolling-byte")
SOURCE = Path(__file__)
NATIVE = SOURCE.with_name("fixed_window_rolling_native.c")
WINDOW, OLD, TAPS = 192, 96, 23
MODES = ("raw", "cold", "rolling", "same-emitter-cold")
STAT_KEYS = ("emits", "starts", "gaps", "retained", "residuals", "parses", "identical", "feeds")
history, bench = work.history, work.bench


class Config(ct.Structure):
    pointer_names = ("styles", "left", "green", "identity", "selected", "relative", "ranges",
                     "slots", "widths", "words", "changes", "change_count", "ranks", "products", "token_ids")
    _fields_ = [(name, ct.c_void_p) for name in pointer_names] + [("grid", ct.c_int), ("templates", ct.c_int)]


def changed_dependencies(styles, left, green):
    keys = styles[WINDOW:]
    lf, gf = left[keys], green[keys]
    chained = np.where(lf >= 0, np.take_along_axis(gf, lf.clip(0), axis=1), -1)
    starts = np.arange(len(keys), dtype=np.int16)[:, None]
    keep = np.ones((len(keys) - 1, OLD - 1), dtype=bool)
    for dependency in (lf, gf, chained):
        absolute = np.where(dependency >= 0, dependency + starts, -1)
        keep &= absolute[1:, :-1] == absolute[:-1, 1:]
    changes = np.zeros((len(styles), OLD), dtype=np.uint8)
    change_count = np.zeros(len(styles), dtype=np.uint8)
    changes[WINDOW] = np.arange(OLD, dtype=np.uint8)
    change_count[WINDOW] = OLD
    for cut, matches in enumerate(keep, WINDOW + 1):
        indices = np.r_[np.flatnonzero(~matches), OLD - 1]
        changes[cut, :len(indices)] = indices
        change_count[cut] = len(indices)
    return changes, change_count


class StreamProgram:
    """Geometry and vocabulary shared across images, with no private image data."""

    def __init__(self, path, grid, kernel=None, *, rolling=False):
        self.library = ct.CDLL(str(path.resolve()))
        signatures = {
            "bytes": ([], ct.c_int),
            "reset": ([ct.c_void_p, ct.c_int, ct.c_int], ct.c_int),
            "feed": ([ct.c_void_p, ct.c_int], ct.c_int),
            "snapshot": ([ct.c_void_p, ct.c_void_p], ct.c_int),
            "render": ([ct.c_void_p] * 5, ct.c_int),
            "stats": ([ct.c_void_p] * 2, None),
        }
        for name, (args, result) in signatures.items():
            entry = getattr(self.library, f"mbpe_stream_{name}")
            entry.argtypes, entry.restype = args, result
            setattr(self, name, entry)
        tables = {"styles": np.arange(grid, dtype=np.int16)}
        if kernel is not None:
            if grid == 3072:
                styles, green, left, selected, relative, ranges, slots = kernel.routes
            else:
                left, selected, relative, ranges, slots = kernel.routes
                styles, green = tables["styles"], np.full_like(left, -1)
            ranks, products, token_ids, widths, words = kernel.rules
            tables.update(styles=styles, left=left, green=green, selected=selected, relative=relative,
                          ranges=ranges, slots=slots, ranks=ranks, products=products, token_ids=token_ids,
                          widths=widths, words=words, identity=np.full(OLD, -1, dtype=np.int16))
            if rolling:
                tables["changes"], tables["change_count"] = changed_dependencies(styles, left, green)
        self.tables = {name: np.ascontiguousarray(value) for name, value in tables.items()}
        self.extra_bytes = sum(self.tables[name].nbytes for name in ("changes", "change_count")
                               if name in self.tables)
        self.table_bytes = sum(array.nbytes for array in self.tables.values())
        pointers = [self.tables[name].ctypes.data if name in self.tables else None for name in Config.pointer_names]
        templates = len(tables["left"]) if "left" in tables else grid
        self.config = Config(*pointers, grid, templates)
        self.pointer = ct.byref(self.config)
        self.state_bytes = self.bytes()


class Stream:
    def __init__(self, program, arm):
        if arm != "raw" and "ranks" not in program.tables:
            raise ValueError("Compressed mode requires a frozen vocabulary")
        if arm == "rolling" and "changes" not in program.tables:
            raise ValueError("Rolling mode requires dependency transitions")
        self.program, self.mode = program, MODES.index(arm)
        self.state = np.empty((program.state_bytes + 7) // 8, dtype=np.uint64)
        self.address = self.state.ctypes.data
        self.ids = torch.empty((1, WINDOW), dtype=torch.int64)
        self.taps = torch.empty((1, TAPS), dtype=torch.int64)
        self.cut = torch.empty(1, dtype=torch.int64)
        self.outputs = (self.ids.data_ptr(), self.taps.data_ptr(), self.cut.data_ptr())
        self.reset()

    def reset(self):
        if self.program.reset(self.address, self.program.config.grid, self.mode) != 0:
            raise ValueError("Unsupported stream geometry")

    def feed(self, value):
        if not 0 <= value <= 255 or self.program.feed(self.address, value) < 0:
            raise ValueError("Input is outside the original byte stream")

    def render(self):
        width = self.program.render(self.address, self.program.pointer, *self.outputs)
        if width < 0:
            raise ValueError("No new eligible prediction cut")
        return self.ids[:, :width], self.cut

    def snapshot(self):
        raw = np.empty(WINDOW, dtype=np.uint8)
        if self.program.snapshot(self.address, raw.ctypes.data) < 0:
            raise ValueError("Less than one complete model window observed")
        return raw

    def stats(self):
        values = np.empty(len(STAT_KEYS), dtype=np.uint64)
        self.program.stats(self.address, values.ctypes.data)
        return {key: int(value) for key, value in zip(STAT_KEYS, values, strict=True)}


def chronological(panel):
    rows, cuts = (panel.metadata[key] for key in ("rows", "cuts"))
    grid = panel.images.shape[1]
    known, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
    groups = np.argsort(np.argsort(first))[inverse]
    order = np.lexsort((cuts, groups))
    if np.unique(rows * grid + cuts).size != len(cuts) or np.any((cuts < WINDOW) | (cuts >= grid)):
        raise ValueError("The frozen score cuts are duplicate or out of bounds")
    positions = np.split(order, np.cumsum(np.bincount(groups))[:-1])
    if len(positions) != len(known):
        raise ValueError("Frozen image groups do not agree")
    return [(int(rows[group[0]]), cuts[group], group) for group in positions]


def source_hashes(run):
    sources = (SOURCE, SOURCE.with_name("fixed_window_rolling_check.py"), NATIVE,
               NATIVE.with_name("mnist_window_cold_kernel.c"),
               run / "fixed_window_rolling_native.dll")
    return {path.name: history.digest_file(path) for path in sources}


def board_hash(groups):
    return sha256(np.concatenate([indices for _, _, indices in groups]).tobytes()).hexdigest()


def run_trial(panel, groups, run, arm, *, predict, memory=False):
    proc = psutil.Process()
    if proc.cpu_affinity() != [0] or torch.get_num_threads() != 1:
        raise ValueError("Timing requires one torch thread pinned to logical CPU 0")
    now, cpu_time = time.perf_counter_ns, time.process_time_ns
    memory_samples = [bench.memory_read(proc)] if memory else []
    wall_start, cpu_start, utc = now(), cpu_time(), bench.now()
    key = "raw" if arm == "raw" else "native"
    kernel, model, _, setup = panel.setup(key, False)
    program_start = now()
    program = StreamProgram(run / "fixed_window_rolling_native.dll", panel.images.shape[1], kernel,
                            rolling=arm == "rolling")
    stream = Stream(program, arm)
    if arm != "raw":
        model.block_taps = stream.taps
    steady_start = now()
    if memory:
        memory_samples.append(bench.memory_read(proc))
    count = sum(len(cuts) for _, cuts, _ in groups)
    latency = np.empty((count, 3), dtype=np.int64)
    paid, loss, index = 0, 0., 0
    totals = dict.fromkeys(STAT_KEYS, 0)
    first_output = None
    with torch.no_grad():
        for row, cuts, _ in groups:
            stream.reset()
            values = panel.images[row]
            cursor = 0
            for position in cuts:
                position = int(position)
                start = now()
                while cursor < position:
                    stream.feed(int(values[cursor]))
                    cursor += 1
                ids, cut = stream.render()
                prepared = now()
                if predict:
                    logp = model(ids, cut)
                predicted = now()
                if first_output is None:
                    first_output = predicted - wall_start
                target = int(values[position])
                if predict:
                    loss -= float(logp[0, target])
                stream.feed(target)
                cursor += 1
                paid += ids.numel()
                latency[index] = prepared - start, predicted - prepared, now() - predicted
                index += 1
            for name, value in stream.stats().items():
                totals[name] += value
            if memory:
                memory_samples.append(bench.memory_read(proc))
    wall, cpu = now() - wall_start, cpu_time() - cpu_start
    if predict:
        order = np.concatenate([indices for _, _, indices in groups])
        expected = panel.anchors[key][order].mean(dtype=np.float64)
        np.testing.assert_allclose(loss / count, expected, atol=1e-6, rtol=0)
    row = dict(dataset=panel.name, arm=arm, predict=predict, image_count=len(groups), targets=count,
               positions=paid, activation_bf16_192_bytes=384 * paid, wall_ns=wall, cpu_ns=cpu,
               setup_wall_ns=steady_start - wall_start, stream_setup_ns=steady_start - program_start,
               setup_ns=setup, first_output_ns=first_output, start_utc=utc, end_utc=bench.now(),
               nll_mean=loss / count if predict else None, stats=totals, affinity=proc.cpu_affinity(),
               threads=torch.get_num_threads(), priority=str(proc.nice()), state_bytes=program.state_bytes,
               table_bytes=program.table_bytes, extra_table_bytes=program.extra_bytes,
               tensor_buffer_bytes=(WINDOW + TAPS + 1) * 8, order_sha256=board_hash(groups))
    if memory:
        row["memory"] = memory_samples
    phases = ("input", "model", "score_and_feed", "request")
    measures = np.column_stack((latency, latency.sum(axis=1)))
    quantiles = np.quantile(measures, (0.5, 0.95, 0.99), axis=0).T
    row["phase_total_ns"] = dict(zip(phases, (int(x) for x in measures.sum(axis=0)), strict=True))
    row["latency_ns"] = {phase: dict(zip(("p50", "p95", "p99"), values.tolist(), strict=True))
                         for phase, values in zip(phases, quantiles, strict=True)}
    return row, latency


def measure(run, name, phase):
    frozen = history.read_json(run / "gate.json")
    if frozen["sources"] != source_hashes(run):
        raise ValueError("Rolling gate source changed")
    panel = work.load(name)
    groups = chronological(panel)
    board = frozen["panels"][name]
    if board["order_sha256"] != board_hash(groups) or board["metadata_sha256"] != panel.edge["metadata_sha256"]:
        raise ValueError("Frozen panel changed since the rolling gate")
    predict, memory = phase != "input", phase == "memory"
    if memory:
        groups = groups[:8]
    arms = MODES[:3] if predict else MODES
    path = run / f"{name}-{phase}-trials.jsonl"
    if path.exists():
        raise FileExistsError(path)
    for turn in range(1 if memory else len(arms)):
        for arm in arms[turn:] + arms[:turn]:
            row, latency = run_trial(panel, groups, run, arm, predict=predict, memory=memory)
            if not memory and row["positions"] != board["positions"]["raw" if arm == "raw" else "cold"]:
                raise ValueError("Measured tensor widths changed after the gate")
            if phase == "full":
                latency_path = run / f"latency-{name}-{arm}-{turn + 1}.npz"
                np.savez_compressed(latency_path, phases_ns=latency)
                row["latency_array"] = latency_path.as_posix()
            work.write_trial(path, {"round": turn + 1, **row})


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("dataset", choices=work.DATASETS)
    parse.add_argument("phase", choices=("full", "input", "memory"))
    parse.add_argument("--run", default=RUN, type=Path)
    args = parse.parse_args()
    history.configure_cpu()
    measure(args.run, args.dataset, args.phase)


if __name__ == "__main__":
    main()
