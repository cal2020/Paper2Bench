"""Replay the trace through both caches and write one 0/1 hit per request."""
import json
from collections import Counter, OrderedDict

task = json.load(open("input.json"))


def replay(doorkeeper):
    cache, counts, hits = OrderedDict(), Counter(), []
    for item in task["requests"]:
        counts[item] += 1
        hits.append(int(item in cache))
        if item in cache:
            cache.move_to_end(item)
        elif len(cache) < task["capacity"]:
            cache[item] = True
        elif not doorkeeper or counts[item] > counts[next(iter(cache))]:
            cache.popitem(last=False)
            cache[item] = True
    return hits


json.dump({"baseline_hits": replay(False), "doorkeeper_hits": replay(True)}, open("predictions.json", "w"))
