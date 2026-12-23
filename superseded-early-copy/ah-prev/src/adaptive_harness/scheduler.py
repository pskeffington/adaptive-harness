import threading
import time
from concurrent.futures import ThreadPoolExecutor


class Overloaded(Exception):
    pass


class DeadlineExceeded(Exception):
    pass


class TokenBucket:
    def __init__(self, tokens_per_minute: int, clock=time.monotonic):
        self.capacity = float(tokens_per_minute)
        self.rate = tokens_per_minute / 60.0
        self.tokens = self.capacity
        self.clock = clock
        self.updated = clock()
        self.lock = threading.Lock()

    def try_take(self, amount: int) -> bool:
        with self.lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            needed = min(float(amount), self.capacity)
            if self.tokens >= needed:
                self.tokens -= needed
                return True
            return False


class ResourceScheduler:
    def __init__(self, max_concurrency: int, queue_capacity: int, tokens_per_minute: int, metrics=None, clock=time.monotonic):
        self.executor = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="ah-exec")
        self.capacity = queue_capacity
        self.bucket = TokenBucket(tokens_per_minute, clock)
        self.metrics = metrics
        self.clock = clock
        self.lock = threading.Lock()
        self.pending = 0

    def submit(self, function, estimated_tokens: int, deadline=None):
        with self.lock:
            if self.pending >= self.capacity:
                raise Overloaded("queue capacity reached")
            if not self.bucket.try_take(estimated_tokens):
                raise Overloaded("token rate budget exhausted")
            self.pending += 1
            self._gauge()

        def run():
            try:
                if deadline is not None and self.clock() > deadline:
                    raise DeadlineExceeded("deadline passed before execution started")
                return function()
            finally:
                with self.lock:
                    self.pending -= 1
                    self._gauge()

        return self.executor.submit(run)

    def _gauge(self) -> None:
        if self.metrics:
            self.metrics.set("ah_scheduler_pending", self.pending)

    def depth(self) -> int:
        with self.lock:
            return self.pending

    def shutdown(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)
