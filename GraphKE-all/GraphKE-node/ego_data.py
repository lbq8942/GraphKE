import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import k_hop_subgraph


class EgoNodeDataset(Dataset):
    """One node-classification sample is a rooted k-hop induced subgraph."""

    def __init__(self, full_graph, hops=2):
        super().__init__()
        self.graph = full_graph.cpu()
        self.hops = hops

    def len(self):
        return self.graph.num_nodes

    def get(self, node):
        subset, edge_index, mapping, _ = k_hop_subgraph(
            int(node), self.hops, self.graph.edge_index,
            relabel_nodes=True, num_nodes=self.graph.num_nodes,
        )
        target_mask = torch.zeros(subset.numel(), dtype=torch.bool)
        target_mask[int(mapping)] = True
        return Data(
            x=self.graph.x[subset],
            edge_index=edge_index,
            y=self.graph.y[node].view(1),
            target_mask=target_mask,
            node_id=torch.tensor([int(node)]),
        )
