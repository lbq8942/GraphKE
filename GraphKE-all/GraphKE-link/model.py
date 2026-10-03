import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv, GPSConv


class GINMLP(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.up_proj = nn.Linear(channels, channels)
        self.act_fn = nn.ReLU()
        self.down_proj = nn.Linear(channels, channels)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)))


class EdgeGPSLayer(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        # GPS global attention consumes nodes; GINE is the local branch that consumes edge_attr.
        self.gps_conv = GPSConv(channels, GINEConv(GINMLP(channels)),
                                heads=heads, dropout=dropout, norm="layer_norm")
        self.post_norm = nn.LayerNorm(channels)
        self.up_proj = nn.Linear(channels, 2 * channels)
        self.down_proj = nn.Linear(2 * channels, channels)
        self.ffn_norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.post_norm(x + self.gps_conv(x, edge_index, batch=batch, edge_attr=edge_attr))
        update = self.down_proj(F.relu(self.up_proj(x)))
        return self.dropout(self.ffn_norm(x + update))


class TemporalGPSLinkPredictor(nn.Module):
    def __init__(self, node_channels, edge_channels, hidden_channels=64, num_layers=10,
                 heads=4, dropout=0.1):
        super().__init__()
        self.embed_tokens = nn.Linear(node_channels, hidden_channels)
        self.role_embedding = nn.Embedding(4, hidden_channels)
        self.edge_encoder = nn.Sequential(nn.Linear(edge_channels, hidden_channels), nn.ReLU(),
                                          nn.Linear(hidden_channels, hidden_channels))
        self.layers = nn.ModuleList([EdgeGPSLayer(hidden_channels, heads, dropout)
                                     for _ in range(num_layers)])
        self.classifier = nn.Sequential(
            nn.Linear(4 * hidden_channels, 2 * hidden_channels), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(2 * hidden_channels, 2),
        )

    def forward(self, data):
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        x = F.relu(self.embed_tokens(data.x)) + self.role_embedding(data.role)
        edge_attr = self.edge_encoder(data.edge_attr)
        for layer in self.layers:
            x = layer(x, data.edge_index, edge_attr, batch)
        src, dst = x[data.src_mask], x[data.dst_mask]
        pair = torch.cat((src, dst, (src - dst).abs(), src * dst), dim=-1)
        return self.classifier(pair)


def resolve_module(model, path):
    module = model
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module

