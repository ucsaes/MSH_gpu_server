# stats.py ─────── 수정본
import time, logging, asyncio
from collections import defaultdict

class StatCounter:
    def __init__(self, name: str):
        self.name  = name
        self.count = 0
    def tick(self, n: int = 1):
        self.count += n

_counters     = {}  # 일반 key별
_client_counters = defaultdict(StatCounter)  # clientId → counter
_last_print   = time.time()

def bump(key: str, n: int = 1):
    if key not in _counters:
        _counters[key] = StatCounter(key)
    _counters[key].tick(n)

def bump_client(client_id: str, n: int = 1):
    if client_id not in _client_counters:
        _client_counters[client_id] = StatCounter(client_id)
    _client_counters[client_id].tick(n)

async def reporter(interval: float = 1.0, queue=None):
    global _last_print
    while True:
        await asyncio.sleep(interval)
        now, delta = time.time(), time.time() - _last_print
        _last_print = now

        lines = [f"\n─── FPS stats ({interval:.1f}s) ───────────────────────"]
        for counter in _counters.values():
            fps = counter.count / delta
            lines.append(f"{counter.name:10s}: {fps:7.1f} fps")
            counter.count = 0

        if _client_counters:
            lines.append("📡 Per-client fps:")
            for cid, counter in _client_counters.items():
                fps = counter.count / delta
                lines.append(f"  {cid[:6]}… : {fps:5.1f} fps")
                counter.count = 0

        if queue:
            lines.append(f"queue size : {queue.qsize():3d}/{queue.maxsize}")
        logging.info("\n".join(lines))
