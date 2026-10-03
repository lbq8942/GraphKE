import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv, GPSConv


class GINMLP(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.up_proj = nn.Linear(channels, channels)
        self.act_fn = nn.ReLU()
        self.down_proj = nn.Linear(channels, channels)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)))


class GPSLayer(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.gps_conv = GPSConv(
            channels=channels,
            conv=GINConv(GINMLP(channels)),
            heads=heads,
            dropout=dropout,
            norm="layer_norm",
        )
        self.post_norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        return self.dropout(self.post_norm(x + self.gps_conv(x, edge_index, batch=batch)))


class EgoGPSClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads, dropout):
        super().__init__()
        self.embed_tokens = nn.Linear(in_channels, hidden_channels)
        self.layers = nn.ModuleList([
            GPSLayer(hidden_channels, heads, dropout) for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, data):
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        x = F.relu(self.embed_tokens(data.x))
        for layer in self.layers:
            x = layer(x, data.edge_index, batch)
        return self.classifier(x[data.target_mask])


def resolve_module(model, path):
    module = model
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module
