from dataclasses import dataclass
from pathlib import Path

import torch
from torch_geometric.datasets import Planetoid


@dataclass
class NodeSplit:
    train: torch.Tensor
    val: torch.Tensor
    edit_pool: torch.Tensor
    locality_pool: torch.Tensor
    test: torch.Tensor

    def as_dict(self):
        return {name: getattr(self, name).cpu() for name in self.__dataclass_fields__}


def load_dataset(name: str, root: Path):
    dataset = Planetoid(root=str(root), name=name)
    data = dataset[0]
    data.x = data.x.float()
    return dataset, data


def _stratified_indices(y: torch.Tensor, ratios, seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = [[] for _ in ratios]
    for label in torch.unique(y, sorted=True):
        indices = torch.where(y == label)[0]
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        boundaries = []
        used = 0
        for ratio in ratios[:-1]:
            used += round(indices.numel() * ratio)
            boundaries.append(min(used, indices.numel()))
        chunks = torch.tensor_split(indices, boundaries)
        for group, chunk in zip(groups, chunks):
            group.append(chunk)
    return [torch.cat(parts)[torch.randperm(sum(x.numel() for x in parts), generator=generator)]
            for parts in groups]


def make_split(data, args) -> NodeSplit:
    ratios = [args.train_ratio, args.val_ratio, args.edit_ratio, args.locality_ratio]
    ratios.append(1.0 - sum(ratios))
    values = _stratified_indices(data.y.cpu(), ratios, args.seed)
    return NodeSplit(*values)


def load_or_create_split(data, args) -> NodeSplit:
    ratio_tag = f"t{round(args.train_ratio*1000):03d}_v{round(args.val_ratio*1000):03d}_e{round(args.edit_ratio*1000):03d}_l{round(args.locality_ratio*1000):03d}"
    path = args.output_root / "artifacts" / f"{args.dataset.lower()}_split_{ratio_tag}_seed{args.seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        split = NodeSplit(**saved["indices"])
        if saved["num_nodes"] != data.num_nodes:
            raise RuntimeError(f"Saved split {path} belongs to a different graph")
        return split
    split = make_split(data, args)
    torch.save({"num_nodes": data.num_nodes, "seed": args.seed, "indices": split.as_dict()}, path)
    return split


def select_evaluation_nodes(logits, data, split: NodeSplit, args):
    pred = logits.argmax(dim=-1).cpu()
    y = data.y.cpu()
    edit_pool = split.edit_pool.cpu()
    locality_pool = split.locality_pool.cpu()
    edit = edit_pool[pred[edit_pool] != y[edit_pool]]
    locality = locality_pool[pred[locality_pool] == y[locality_pool]]
    generator = torch.Generator().manual_seed(args.seed + 1)
    edit = edit[torch.randperm(edit.numel(), generator=generator)]
    locality = locality[torch.randperm(locality.numel(), generator=generator)]
    if edit.numel() < args.num_edits:
        raise RuntimeError(
            f"Only {edit.numel()} misclassified nodes are available in edit_pool; "
            f"requested {args.num_edits}. Increase --edit-ratio or reduce --num-edits."
        )
    if locality.numel() == 0:
        raise RuntimeError("No correctly classified locality nodes are available")
    return edit[:args.num_edits].to(logits.device), locality[:args.num_locality].to(logits.device)
