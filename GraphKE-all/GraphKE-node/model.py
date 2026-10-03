import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv


class NodeLayer(nn.Module):
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.conv = GCNConv(channels, channels)
        self.up_proj = nn.Linear(channels, channels * 2)
        self.down_proj = nn.Linear(channels * 2, channels)
        self.norm = nn.LayerNorm(channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        message = F.relu(self.conv(x, edge_index))
        ff = self.down_proj(F.relu(self.up_proj(message)))
        return self.norm(x + F.dropout(ff, p=self.dropout, training=self.training))


class NodeClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super().__init__()
        self.embed_tokens = nn.Linear(in_channels, hidden_channels)
        self.layers = nn.ModuleList([
            NodeLayer(hidden_channels, dropout) for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, data):
        x = F.dropout(data.x, p=self.dropout, training=self.training)
        x = F.relu(self.embed_tokens(x))
        for layer in self.layers:
            x = layer(x, data.edge_index)
        return self.classifier(x)


def build_model(dataset, args):
    return NodeClassifier(
        dataset.num_features,
        args.hidden_channels,
        dataset.num_classes,
        args.num_layers,
        args.dropout,
    )


def resolve_module(model: nn.Module, path: str):
    module = model
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module
