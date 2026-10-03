from collections import OrderedDict
from pathlib import Path

import torch
from torch_geometric.data import Data, Dataset


CACHE_VERSION = 1


def _pack(temporal, history, queries, max_neighbors, time_scale):
    node_parts, node_ptr = [], [0]
    edge_parts, edge_ptr = [], [0]
    feature_parts, age_parts, edge_time_parts = [], [], []
    src_positions, dst_positions, labels = [], [], []
    query_times, event_ids = [], []

    for query in queries:
        left = history.recent_events(query.src, query.time, max_neighbors)
        right = history.recent_events(query.dst, query.time, max_neighbors)
        events = sorted(set(left + right), key=lambda e: (float(temporal.ts[e]), e))
        nodes = {query.src, query.dst}
        for event in events:
            nodes.add(int(temporal.src[event]))
            nodes.add(int(temporal.dst[event]))
        node_ids = sorted(nodes)
        local = {node: position for position, node in enumerate(node_ids)}

        sources, targets, feature_ids, ages, edge_times = [], [], [], [], []
        for event in events:
            u, v = int(temporal.src[event]), int(temporal.dst[event])
            sources.extend((local[u], local[v]))
            targets.extend((local[v], local[u]))
            feature_id = int(temporal.edge_ids[event])
            feature_ids.extend((feature_id, feature_id))
            age = torch.log1p(torch.tensor(
                (query.time - float(temporal.ts[event])) / time_scale
            )).item()
            ages.extend((age, age))
            edge_times.extend((float(temporal.ts[event]), float(temporal.ts[event])))

        node_parts.append(torch.tensor(node_ids, dtype=torch.long))
        node_ptr.append(node_ptr[-1] + len(node_ids))
        edge_parts.append(torch.tensor([sources, targets], dtype=torch.long))
        edge_ptr.append(edge_ptr[-1] + len(sources))
        feature_parts.append(torch.tensor(feature_ids, dtype=torch.long))
        age_parts.append(torch.tensor(ages, dtype=torch.float32))
        edge_time_parts.append(torch.tensor(edge_times, dtype=torch.float64))
        src_positions.append(local[query.src])
        dst_positions.append(local[query.dst])
        labels.append(query.label)
        query_times.append(query.time)
        event_ids.append(query.event)

    return {
        "node_ids": torch.cat(node_parts),
        "node_ptr": torch.tensor(node_ptr, dtype=torch.long),
        "edge_index": torch.cat(edge_parts, dim=1),
        "edge_ptr": torch.tensor(edge_ptr, dtype=torch.long),
        "edge_feature_ids": torch.cat(feature_parts),
        "edge_age": torch.cat(age_parts),
        "edge_time": torch.cat(edge_time_parts),
        "src_position": torch.tensor(src_positions, dtype=torch.long),
        "dst_position": torch.tensor(dst_positions, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "query_time": torch.tensor(query_times, dtype=torch.float64),
        "event_ids": torch.tensor(event_ids, dtype=torch.long),
    }


class PackedTemporalLinkDataset(Dataset):
    """Disk-backed compact topology; global high-dimensional features stay shared."""

    def __init__(self, temporal, tensors, cache_size=10000):
        super().__init__()
        self.temporal = temporal
        self.tensors = tensors
        self.cache_size = cache_size
        self.cache = OrderedDict()

    def len(self):
        return self.tensors["labels"].numel()

    def get(self, index):
        index = int(index)
        if index in self.cache:
            value = self.cache.pop(index)
            self.cache[index] = value
            return value.clone()

        node_start, node_stop = self.tensors["node_ptr"][index:index + 2].tolist()
        edge_start, edge_stop = self.tensors["edge_ptr"][index:index + 2].tolist()
        node_ids = self.tensors["node_ids"][node_start:node_stop]
        edge_index = self.tensors["edge_index"][:, edge_start:edge_stop]
        feature_ids = self.tensors["edge_feature_ids"][edge_start:edge_stop]
        age = self.tensors["edge_age"][edge_start:edge_stop].unsqueeze(-1)
        raw_edge_attr = self.temporal.edge_features[feature_ids]

        src_mask = torch.zeros(node_ids.numel(), dtype=torch.bool)
        dst_mask = torch.zeros(node_ids.numel(), dtype=torch.bool)
        src_mask[int(self.tensors["src_position"][index])] = True
        dst_mask[int(self.tensors["dst_position"][index])] = True
        role = torch.zeros(node_ids.numel(), dtype=torch.long)
        role[src_mask] += 1
        role[dst_mask] += 2
        value = Data(
            x=self.temporal.node_features[node_ids],
            edge_index=edge_index,
            edge_attr=torch.cat((raw_edge_attr, age), dim=-1),
            edge_time=self.tensors["edge_time"][edge_start:edge_stop],
            node_ids=node_ids,
            src_mask=src_mask,
            dst_mask=dst_mask,
            role=role,
            y=self.tensors["labels"][index:index + 1],
            query_time=self.tensors["query_time"][index:index + 1],
            sample_id=torch.tensor([index]),
            event_id=self.tensors["event_ids"][index:index + 1],
        )
        if self.cache_size:
            self.cache[index] = value
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return value.clone()


def load_or_build_cache(temporal, history, query_factory, path, metadata,
                        max_neighbors, time_scale, cache_size=10000,
                        rebuild=False):
    path = Path(path)
    expected = {"version": CACHE_VERSION, **metadata}
    if path.exists() and not rebuild:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("metadata") != expected:
            raise RuntimeError(f"incompatible packed cache: {path}; use --rebuild-cache")
        print(f"loaded packed cache: {path}", flush=True)
    else:
        queries = query_factory()
        tensors = _pack(temporal, history, queries, max_neighbors, time_scale)
        payload = {"metadata": expected, "tensors": tensors}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        print(f"saved packed cache: {path}", flush=True)
    return PackedTemporalLinkDataset(temporal, payload["tensors"], cache_size)
