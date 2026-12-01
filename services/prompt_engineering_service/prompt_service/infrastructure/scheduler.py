"""One worker, bounded queue and numeric rolling diagnostics."""
from time import perf_counter
from prompt_service.config import MAX_NEW_TOKENS, MAX_BATCH_TOKEN_BUDGET
def safe_batch(jobs, runner, oom_type=MemoryError,
               on_oom=None, events=None):
    if events is None:
        events = []
    try:
        outputs = runner(jobs)
        if len(outputs) != len(jobs):
            raise RuntimeError("Batch output count mismatch")
        events.append({"batch_size": len(jobs), "outcome": "ok"})
        return outputs
    except oom_type:
        events.append({"batch_size": len(jobs), "outcome": "oom"})
    except Exception as error:
        events.append({"batch_size": len(jobs), "outcome": "error"})
        return [RuntimeError("Model execution failed") for job in jobs]
    # We are outside the exception handler: its traceback is released.
    if on_oom is not None:
        on_oom()
    if len(jobs) == 1:
        return [RuntimeError("Model memory limit reached")]
    middle = len(jobs) // 2
    return (safe_batch(jobs[:middle], runner, oom_type, on_oom, events)
            + safe_batch(jobs[middle:], runner, oom_type, on_oom, events))


# Dynamic scheduler: one GPU worker, many independent requests
# FIFO scheduling, no intentional waiting for a lone request.
# While the GPU is busy, queued calls are combined up to the tested limit.
from collections import deque
from queue import Queue, Empty, Full
from threading import Thread, Lock
from concurrent.futures import Future, TimeoutError

class BatchScheduler:
    def __init__(self, max_batch=4, max_queue=32,
                 token_budget=MAX_BATCH_TOKEN_BUDGET,
                 runner=None, on_oom=None,
                 oom_type=MemoryError, history_limit=256, prepare=None, timeout=120):
        if max_batch < 1 or max_queue < 1 or history_limit < 1:
            raise ValueError("Positive capacity required")
        self.max_batch = max_batch
        self.token_budget = token_budget
        if runner is None:
            raise ValueError("Batch runner required")
        self.prepare = prepare
        self.timeout = timeout
        self.runner = runner
        self.on_oom = on_oom
        self.oom_type = oom_type
        self.queue = Queue(maxsize=max_queue)
        # Keep recent numeric diagnostics only; never store prompts or responses here.
        self.events = deque(maxlen=history_limit)
        self.records = deque(maxlen=history_limit)
        self.stats_lock = Lock()
        self.total_generations = 0
        self.total_oom = 0
        self.total_requests = 0
        self.total_queue_seconds = 0.0
        self.lock = Lock()
        self.closed = False
        self.active_since = None
        self.worker = Thread(target=self.work, daemon=True)
        self.worker.start()

    def submit(self, job, timeout=120):
        future = Future()
        item = (job, future, perf_counter())
        with self.lock:
            if self.closed:
                raise RuntimeError("Scheduler closed")
            try:
                self.queue.put_nowait(item)
            except Full:
                raise RuntimeError("Queue full; retry later") from None
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            # Queued work can be cancelled; active GPU work cannot.
            future.cancel()
            raise RuntimeError("Inference request timed out") from None

    def work(self):
        carry = None
        while True:
            if carry is None:
                first = self.queue.get()
            else:
                first, carry = carry, None
            if first is None:
                return
            batch = [first]
            longest = len(first[0]["ids"])
            while len(batch) < self.max_batch:
                try:
                    item = self.queue.get_nowait()
                except Empty:
                    break
                if item is None:
                    # close() only sends sentinel after submissions stop.
                    carry = None
                    self.execute(batch)
                    return
                width = max(longest, len(item[0]["ids"]))
                estimate = (width + MAX_NEW_TOKENS) * (len(batch) + 1)
                if estimate > self.token_budget:
                    carry = item
                    break
                batch.append(item)
                longest = width
            self.execute(batch)

    def execute(self, batch):
        # Shutdown and start of a batch use the same lock. Queued work is
        # rejected, not silently executed after shutdown.
        with self.lock:
            if self.closed:
                for item in batch:
                    item[1].cancel()
                return
            active = [item for item in batch if item[1].set_running_or_notify_cancel()]
            if active:
                self.active_since = perf_counter()
        if not active:
            return
        started = perf_counter()
        event_list = []
        try:
            outputs = safe_batch([item[0] for item in active], self.runner,
                                 self.oom_type, self.on_oom, event_list)
        except Exception as error:
            outputs = [RuntimeError("Model execution failed") for item in active]
        ended = perf_counter()
        with self.lock:
            self.active_since = None
        with self.stats_lock:
            self.events.extend(event_list)
            self.total_generations += len(event_list)
            self.total_oom += sum(e["outcome"] == "oom" for e in event_list)
        # Adapt DOWN after OOM for subsequent jobs; no untested growth.
        if any(e["outcome"] == "oom" for e in event_list):
            self.max_batch = max(1, self.max_batch // 2)
        for item, output in zip(active, outputs):
            job, future, arrived = item
            with self.stats_lock:
                self.records.append({"batch_size": len(active),
                                     "queue_seconds": started - arrived,
                                     "service_seconds": ended - started})
                self.total_requests += 1
                self.total_queue_seconds += started - arrived
            if isinstance(output, Exception):
                future.set_exception(output)
            else:
                future.set_result(output)

    def metrics(self):
        # Lifetime counters are independent of the rolling history.
        with self.stats_lock:
            return {
                "inference_attempts_finished": self.total_requests,
                "gpu_generation_attempts": self.total_generations,
                "oom_events": self.total_oom,
                "mean_queue_seconds": (self.total_queue_seconds / self.total_requests
                                       if self.total_requests else 0.0),
                "recent_record_count": len(self.records),
                "recent_event_count": len(self.events),
                "history_limit": self.records.maxlen
            }

    def generator(self, **kwargs):
        if self.prepare is None:
            raise ValueError("Job preparation required")
        return self.submit(self.prepare(**kwargs), timeout=self.timeout)

    def is_healthy(self):
        with self.lock:
            overdue = (self.active_since is not None and
                       perf_counter() - self.active_since > self.timeout)
            return not self.closed and self.worker.is_alive() and not overdue

    def close(self, wait_seconds=10):
        """Cancel queued jobs and wait only a limited time for active inference."""
        with self.lock:
            if not self.closed:
                self.closed = True
                while True:
                    try:
                        item = self.queue.get_nowait()
                    except Empty:
                        break
                    if item is not None:
                        item[1].cancel()
                # No new submissions are possible; there is space for the sentinel.
                self.queue.put_nowait(None)
        self.worker.join(timeout=wait_seconds)
        return not self.worker.is_alive()
