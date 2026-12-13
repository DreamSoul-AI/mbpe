"""Research-only ordered driver for a single CPU endpoint worker."""

from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event, enumerate as threads
from time import perf_counter, sleep, thread_time


def run_queue(items, produce, finish, *, depth, gap_s=0.):
    """Cap all submitted requests before another producer call can allocate a packet."""
    if depth not in (0, 1, 2) or gap_s < 0:
        raise ValueError("Expected inline execution or a one/two-request host queue")
    prefix = "mbpe-fm-cpu-tail"
    start, abort, pending = perf_counter(), Event(), deque()
    rows = [{"identity": i["identity"], "arrival_s": start + n * gap_s, "state": "not_started"}
            for n, i in enumerate(items)]
    peak_count = peak_bytes = queued_bytes = 0
    blocked = []

    def run_tail(packet):
        if abort.is_set():
            raise CancelledError()
        begin, active = perf_counter(), thread_time()
        try:
            value = finish(packet)
        except Exception:
            abort.set()
            raise
        return value, {"tail_start_s": begin, "tail_end_s": perf_counter(),
                       "tail_thread_cpu_s": thread_time() - active}

    def record(row, value):
        result, clocks = value
        row.update(clocks, result=result, state="completed" if result[0]["failure"] is None else "endpoint_failure")

    def retire():
        nonlocal queued_bytes
        future, row, amount = pending.popleft()
        try:
            record(row, future.result())
        except CancelledError:
            row["state"] = "cancelled"
        except Exception as err:
            row.update(state="endpoint_exception", error=f"{type(err).__name__}: {err}")
            abort.set()
        finally:
            queued_bytes -= amount

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=prefix) if depth else None
    try:
        for row, item in zip(rows, items, strict=True):
            while pending and pending[0][0].done():
                retire()
            if pool and len(pending) == depth and not abort.is_set():
                tick = perf_counter()
                retire()
                blocked.append(perf_counter() - tick)
            if abort.is_set():
                break
            remaining = row["arrival_s"] - perf_counter()
            if remaining > 0 and abort.wait(remaining):
                break
            row["produce_start_s"] = perf_counter()
            active = thread_time()
            try:
                packet = produce(item)
            except Exception as err:
                row.update(state="producer_exception", error=f"{type(err).__name__}: {err}")
                abort.set()
                break
            row.update(handoff_s=perf_counter(), producer_thread_cpu_s=thread_time() - active,
                       producer=packet.metrics, payload_bytes=packet.nbytes)
            peak_count = max(peak_count, len(pending)+1)
            peak_bytes = max(peak_bytes, queued_bytes+packet.nbytes)
            if abort.is_set():
                row["state"] = "cancelled_after_produce"
                del packet
                break
            if pool:
                pending.append((pool.submit(run_tail, packet), row, packet.nbytes))
                queued_bytes += packet.nbytes
            else:
                try:
                    record(row, run_tail(packet))
                except Exception as err:
                    row.update(state="endpoint_exception", error=f"{type(err).__name__}: {err}")
                if abort.is_set():
                    del packet
                    break
            del packet
    finally:
        if pool:
            while pending:
                if abort.is_set():
                    for future, _, _ in pending:
                        future.cancel()
                retire()
            pool.shutdown(wait=True, cancel_futures=True)
    return {"rows": rows, "batch_start_s": start,
            "offered_count": len(items), "peak_outstanding": peak_count,
            "peak_logical_payload_bytes": peak_bytes, "backpressure_wait_s": blocked,
            "worker_threads_after": sum(t.name.startswith(prefix) for t in threads()),
            "aborted": abort.is_set(), "retained_pending_count": len(pending)}
