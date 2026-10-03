from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch_geometric.data import Data, Dataset


@dataclass(frozen=True)
class Query:
    src: int
    dst: int
    time: float
    label: int
    event: int


class TemporalHistory:
    """Compact time-sorted incident-event index shared by every query."""
    def __init__(self, temporal):
        self.data = temporal
        self.incident = [[] for _ in range(temporal.num_nodes)]
        self.times = [[] for _ in range(temporal.num_nodes)]
        self.pair_times = {}
        for event, (u, v, t) in enumerate(zip(temporal.src.tolist(), temporal.dst.tolist(), temporal.ts.tolist())):
            self.incident[u].append(event)
            self.times[u].append(t)
            if v != u:
                self.incident[v].append(event)
                self.times[v].append(t)
            self.pair_times.setdefault((min(u, v), max(u, v)), []).append(t)

    def recent_events(self, node: int, before: float, limit: int):
        # bisect_left is intentional: events with timestamp == before are excluded.
        stop = bisect_left(self.times[node], before)
        return self.incident[node][max(0, stop - limit):stop]

    def connected_before(self, u: int, v: int, before: float):
        values = self.pair_times.get((min(u, v), max(u, v)), ())
        return bisect_left(values, before) > 0

    def connected_at_or_before(self, u: int, v: int, time: float):
        values = self.pair_times.get((min(u, v), max(u, v)), ())
        return bisect_right(values, time) > 0


def make_queries(temporal, history, event_indices, negative_ratio=1, seed=42):
    """Create positives and deterministic historical non-edge negatives."""
    generator = torch.Generator().manual_seed(seed)
    queries = []
    for event in event_indices.tolist():
        u, v, t = int(temporal.src[event]), int(temporal.dst[event]), float(temporal.ts[event])
        queries.append(Query(u, v, t, 1, event))
        made, attempts = 0, 0
        while made < negative_ratio and attempts < max(100, temporal.num_nodes * 2):
            candidate = int(torch.randint(0, temporal.num_nodes, (), generator=generator))
            attempts += 1
            if candidate == u or candidate == v or history.connected_at_or_before(u, candidate, t):
                continue
            queries.append(Query(u, candidate, t, 0, event))
            made += 1
        if made != negative_ratio:
            raise RuntimeError(f"could not sample {negative_ratio} negatives for event {event}")
    return queries


class TemporalLinkDataset(Dataset):
    """A query is the union of both endpoints' recent one-hop history."""
    def __init__(self, temporal, history, queries, max_neighbors=10, cache_size=4096,
                 time_scale=None):
        super().__init__()
        self.temporal = temporal
        self.history = history
        self.queries = list(queries)
        self.max_neighbors = max_neighbors
        self.cache_size = cache_size
        self.cache = OrderedDict()
        if time_scale is None:
            unique_times = torch.unique_consecutive(temporal.ts)
            gaps = unique_times[1:] - unique_times[:-1]
            positive_gaps = gaps[gaps > 0]
            time_scale = float(positive_gaps.median()) if positive_gaps.numel() else 1.0
        self.time_scale = float(time_scale)
        self.time_scale = max(self.time_scale, 1.0)

    def len(self):
        return len(self.queries)

    def get(self, index):
        index = int(index)
        if index in self.cache:
            value = self.cache.pop(index)
            self.cache[index] = value
            return value.clone()
        value = self._build(self.queries[index], index)
        if self.cache_size:
            self.cache[index] = value
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return value.clone()

    def _build(self, query, sample_id):
        left = self.history.recent_events(query.src, query.time, self.max_neighbors)
        right = self.history.recent_events(query.dst, query.time, self.max_neighbors)
        events = sorted(set(left + right), key=lambda e: (float(self.temporal.ts[e]), e))
        nodes = {query.src, query.dst}
        for event in events:
            nodes.add(int(self.temporal.src[event]))
            nodes.add(int(self.temporal.dst[event]))
        node_ids = sorted(nodes)
        local = {node: pos for pos, node in enumerate(node_ids)}
        sources, targets, attrs, edge_times = [], [], [], []
        for event in events:
            u, v = int(self.temporal.src[event]), int(self.temporal.dst[event])
            raw = self.temporal.edge_features[int(self.temporal.edge_ids[event])]
            age = torch.log1p(torch.tensor((query.time - float(self.temporal.ts[event])) / self.time_scale)).item()
            attr = torch.cat((raw, torch.tensor([age], dtype=torch.float32)))
            sources.extend((local[u], local[v]))
            targets.extend((local[v], local[u]))
            attrs.extend((attr, attr))
            edge_times.extend((float(self.temporal.ts[event]), float(self.temporal.ts[event])))
        edge_dim = self.temporal.edge_features.size(1) + 1
        edge_attr = torch.stack(attrs) if attrs else torch.empty((0, edge_dim), dtype=torch.float32)
        src_mask = torch.zeros(len(node_ids), dtype=torch.bool)
        dst_mask = torch.zeros(len(node_ids), dtype=torch.bool)
        src_mask[local[query.src]] = True
        dst_mask[local[query.dst]] = True
        role = torch.zeros(len(node_ids), dtype=torch.long)
        role[src_mask] += 1
        role[dst_mask] += 2
        return Data(
            x=self.temporal.node_features[node_ids],
            edge_index=torch.tensor([sources, targets], dtype=torch.long),
            edge_attr=edge_attr,
            edge_time=torch.tensor(edge_times, dtype=torch.float64),
            node_ids=torch.tensor(node_ids),
            src_mask=src_mask,
            dst_mask=dst_mask,
            role=role,
            y=torch.tensor([query.label], dtype=torch.long),
            query_time=torch.tensor([query.time], dtype=torch.float64),
            sample_id=torch.tensor([sample_id]),
            event_id=torch.tensor([query.event]),
        )

