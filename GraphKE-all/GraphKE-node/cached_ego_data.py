from pathlib import Path

import torch
from torch_geometric.data import Data, Dataset


def build_ego_cache(graph, hops: int, path: Path):
    """Precompute topology only; node features remain stored once in the full graph."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_nodes = graph.num_nodes
    sources, targets = graph.edge_index.cpu().tolist()
    outgoing = [[] for _ in range(num_nodes)]
    undirected = [set() for _ in range(num_nodes)]
    for source, target in zip(sources, targets):
        outgoing[source].append(target)
        undirected[source].add(target)
        undirected[target].add(source)

    records = []
    for center in range(num_nodes):
        visited = {center}
        frontier = {center}
        for _ in range(hops):
            frontier = {neighbor for node in frontier for neighbor in undirected[node]} - visited
            visited.update(frontier)
        subset = sorted(visited)
        local = {node: position for position, node in enumerate(subset)}
        local_sources, local_targets = [], []
        for source in subset:
            for target in outgoing[source]:
                if target in local:
                    local_sources.append(local[source])
                    local_targets.append(local[target])
        edge_index = torch.tensor([local_sources, local_targets], dtype=torch.long)
        records.append((torch.tensor(subset, dtype=torch.long), edge_index, local[center]))
        if (center + 1) % 500 == 0 or center + 1 == num_nodes:
            print(f"building {hops}-hop ego cache: {center + 1}/{num_nodes}", flush=True)

    payload = {
        "version": 1,
        "num_nodes": num_nodes,
        "num_edges": graph.num_edges,
        "hops": hops,
        "records": records,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    print(f"saved ego cache: {path}", flush=True)
    return payload


class CachedEgoNodeDataset(Dataset):
    def __init__(self, full_graph, hops=2, cache_path=None):
        super().__init__()
        self.graph = full_graph.cpu()
        if cache_path is None:
            raise ValueError("cache_path is required")
        cache_path = Path(cache_path)
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            valid = (payload.get("num_nodes") == self.graph.num_nodes
                     and payload.get("num_edges") == self.graph.num_edges
                     and payload.get("hops") == hops)
            if not valid:
                raise RuntimeError(f"Stale or incompatible ego cache: {cache_path}")
        else:
            payload = build_ego_cache(self.graph, hops, cache_path)
        self.records = payload["records"]

    def len(self):
        return len(self.records)

    def get(self, node):
        subset, edge_index, center = self.records[int(node)]
        target_mask = torch.zeros(subset.numel(), dtype=torch.bool)
        target_mask[center] = True
        return Data(
            x=self.graph.x[subset],
            edge_index=edge_index,
            y=self.graph.y[int(node)].view(1),
            target_mask=target_mask,
            node_id=torch.tensor([int(node)]),
        )
