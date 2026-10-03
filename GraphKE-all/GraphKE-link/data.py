from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


FILES = {
    "enron": ("enron", "enron"),
    "socialevo": ("socialevo", "socialevolve_2weeks"),
}


@dataclass
class TemporalData:
    src: torch.Tensor
    dst: torch.Tensor
    ts: torch.Tensor
    edge_ids: torch.Tensor
    edge_features: torch.Tensor
    node_features: torch.Tensor

    @property
    def num_nodes(self):
        return self.node_features.size(0)

    @property
    def num_events(self):
        return self.src.numel()


@dataclass
class LinkSplit:
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def load_temporal_data(name: str, root: Path) -> TemporalData:
    folder, stem = FILES[name]
    base = Path(root) / folder
    frame = pd.read_csv(base / f"ml_{stem}.csv")
    required = {"u", "i", "ts", "idx"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV lacks columns {sorted(required - set(frame.columns))}")
    order = np.argsort(frame["ts"].to_numpy(), kind="stable")
    frame = frame.iloc[order].reset_index(drop=True)
    edge_features = np.load(base / f"ml_{stem}.npy")
    node_features = np.load(base / f"ml_{stem}_node.npy")
    edge_ids = frame["idx"].to_numpy(np.int64)
    if edge_ids.max(initial=0) >= len(edge_features):
        raise ValueError("edge idx is outside the edge feature array")
    maximum_node = max(frame["u"].max(), frame["i"].max())
    if maximum_node >= len(node_features):
        raise ValueError("node id is outside the node feature array")
    return TemporalData(
        src=torch.from_numpy(frame["u"].to_numpy(np.int64, copy=True)),
        dst=torch.from_numpy(frame["i"].to_numpy(np.int64, copy=True)),
        ts=torch.from_numpy(frame["ts"].to_numpy(np.float64, copy=True)),
        edge_ids=torch.from_numpy(edge_ids.copy()),
        edge_features=torch.from_numpy(np.array(edge_features, copy=True)).float(),
        node_features=torch.from_numpy(np.array(node_features, copy=True)).float(),
    )


def chronological_split(timestamps: torch.Tensor, train_ratio: float, val_ratio: float) -> LinkSplit:
    """Split at timestamp boundaries, so equal-time events never cross a split."""
    n = timestamps.numel()
    train_cut = timestamps[min(round(n * train_ratio), n - 1)]
    val_cut = timestamps[min(round(n * (train_ratio + val_ratio)), n - 1)]
    train = torch.where(timestamps < train_cut)[0]
    val = torch.where((timestamps >= train_cut) & (timestamps < val_cut))[0]
    test = torch.where(timestamps >= val_cut)[0]
    return LinkSplit(train, val, test)


def fixed_count_split(num_available: int, num_events=5000, num_train=4000, num_val=500) -> LinkSplit:
    """Take the first time-ordered events and split exactly by event count."""
    if num_events > num_available:
        raise ValueError(f"requested {num_events} events, but dataset contains {num_available}")
    if num_train + num_val >= num_events:
        raise ValueError("train + validation must leave at least one test event")
    indices = torch.arange(num_events)
    return LinkSplit(indices[:num_train], indices[num_train:num_train + num_val],
                     indices[num_train + num_val:])

