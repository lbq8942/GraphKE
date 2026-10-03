import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from config import parse_args
from data import load_dataset, load_or_create_split
from cached_ego_data import CachedEgoNodeDataset
from ego_editors import betaedit, compute_stats, ft_full
from ego_model import EgoGPSClassifier
from metrics import evaluate_edit, summarize


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(dataset, args, device):
    return EgoGPSClassifier(dataset.num_features, args.hidden_channels, dataset.num_classes,
                            args.num_layers, args.num_heads, args.dropout).to(device)


def loader(ego, indices, args, shuffle=False):
    values = indices.cpu().tolist() if torch.is_tensor(indices) else list(indices)
    return DataLoader(Subset(ego, values), batch_size=args.batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model, ego, indices, args, device, num_classes):
    model.eval()
    output = torch.full((len(ego), num_classes), float("nan"))
    for batch in loader(ego, indices, args):
        batch = batch.to(device)
        output[batch.node_id.cpu()] = model(batch).cpu()
    return output


def accuracy_from_logits(logits, labels, indices):
    idx = indices.cpu()
    return (logits[idx].argmax(-1) == labels[idx]).float().mean().item()


def weight_path(args):
    return args.output_root / "weights" / f"{args.dataset.lower()}_gps10_hop{args.num_hops}_seed{args.seed}.pt"


def train(dataset, graph, ego, split, args, device):
    model = make_model(dataset, args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    train_loader = loader(ego, split.train, args, shuffle=True)
    best_state, best_val, stale = None, -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
        val_logits = predict(model, ego, split.val, args, device, dataset.num_classes)
        val = accuracy_from_logits(val_logits, graph.y, split.val)
        if val > best_val:
            best_val, stale = val, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:04d} loss={total_loss/len(split.train):.4f} val={val:.4f} best={best_val:.4f}")
        if args.target_val_accuracy is not None and best_val >= args.target_val_accuracy:
            print(f"reached target validation accuracy {args.target_val_accuracy:.4f}; stopping")
            break
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    path = weight_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "best_val_accuracy": best_val,
                "architecture": {"hidden_channels": args.hidden_channels,
                    "num_layers": args.num_layers, "num_heads": args.num_heads,
                    "dropout": args.dropout, "num_hops": args.num_hops}}, path)
    print(f"saved checkpoint: {path}")
    return model


def load_model(dataset, args, device):
    checkpoint = torch.load(weight_path(args), map_location=device, weights_only=False)
    for key, value in checkpoint["architecture"].items():
        setattr(args, key, value)
    model = make_model(dataset, args, device)
    model.load_state_dict(checkpoint["state_dict"])
    return model


def choose_nodes(clean_logits, graph, split, args):
    pred, labels = clean_logits.argmax(-1), graph.y.cpu()
    train = split.train.cpu()
    edits = train[pred[train] != labels[train]]
    correct = train[pred[train] == labels[train]]
    generator = torch.Generator().manual_seed(args.seed + 1)
    edits = edits[torch.randperm(len(edits), generator=generator)]
    correct = correct[torch.randperm(len(correct), generator=generator)]
    if len(edits) < args.num_edits:
        raise RuntimeError(f"train split contains only {len(edits)} clean-model errors, need {args.num_edits}")
    if len(correct) <= args.num_locality:
        raise RuntimeError("Not enough clean-correct train nodes for locality and covariance sets")
    locality = correct[:args.num_locality]
    covariance = correct[args.num_locality:]
    return edits[:args.num_edits], locality, covariance, edits


def run_edits(method, clean_model, dataset, graph, ego, split, edits, locality, covariance, all_train_errors, args, device):
    all_needed = torch.unique(torch.cat([all_train_errors, locality, split.test.cpu()]))
    clean_logits = predict(clean_model, ego, all_needed, args, device, dataset.num_classes)
    clean_pred = clean_logits.argmax(-1)
    references = {"locality": clean_logits[locality].softmax(-1),
                  "test": clean_logits[split.test.cpu()].softmax(-1)}
    edit_errors = all_train_errors
    stats = None
    delta_cache = None
    if method == "betaedit":
        paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
        stats = compute_stats(clean_model, loader(ego, covariance, args), paths, args, device)
        if args.delta_cache is not None:
            cached = torch.load(args.delta_cache, map_location="cpu", weights_only=False)
            if cached["dataset"].lower() != args.dataset.lower() or cached["edit_layers"] != args.edit_layers:
                raise RuntimeError("Delta cache dataset/edit_layers do not match this run")
            delta_cache = cached["deltas"]

    out = args.output_root / "results" / "with_distribution_metric" / args.dataset.lower()
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.result_tag}" if args.result_tag else ""
    path = out / f"{method}_gps10_hop{args.num_hops}_seed{args.seed}_n{len(edits)}{tag}.json"
    partial_path = path.with_suffix(".partial.json")
    records = []
    evaluation_nodes = torch.unique(torch.cat([locality, split.test.cpu(), edit_errors]))
    graph_cpu = graph.cpu()
    for number, node in enumerate(edits.tolist(), 1):
        sample = ego[node].to(device)
        edited, diagnostic = (ft_full(clean_model, sample, args) if method == "ft-full"
                              else betaedit(clean_model, sample, args, stats,
                                            None if delta_cache is None else delta_cache.get(node)))
        logits = predict(edited, ego, evaluation_nodes, args, device, dataset.num_classes)
        # The edited node may not occur in evaluation_nodes when edit_errors was altered externally.
        if torch.isnan(logits[node]).any():
            logits[node] = predict(edited, ego, [node], args, device, dataset.num_classes)[node]
        row = evaluate_edit(logits, node, int(graph_cpu.y[node]), graph_cpu, locality,
                            split.test.cpu(), references, edit_errors, clean_pred)
        row.update(diagnostic)
        records.append(row)
        partial_path.write_text(json.dumps({"dataset": args.dataset, "method": method,
                                           "completed": number, "per_edit": records},
                                          indent=2, ensure_ascii=False), encoding="utf-8")
        if number == 1 or number % 10 == 0 or number == len(edits):
            print(f"{method} {number}/{len(edits)} success={row['success']:.0f} locality={row['locality_retention']:.4f}")

    payload = {
        "dataset": args.dataset, "method": method,
        "sample_definition": f"rooted_{args.num_hops}_hop_ego_graph",
        "num_gps_layers": args.num_layers, "single_sample_independent": True,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "summary": summarize(records), "per_edit": records,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    print(f"saved results: {path}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    dataset, graph = load_dataset(args.dataset, args.data_root)
    split = load_or_create_split(graph, args)
    cache_path = args.data_root / args.dataset / "processed" / f"ego_hop{args.num_hops}.pt"
    ego = CachedEgoNodeDataset(graph, hops=args.num_hops, cache_path=cache_path)
    model = train(dataset, graph, ego, split, args, device) if args.mode in {"prepare", "all"} else load_model(dataset, args, device)
    model.eval()
    candidates = torch.unique(torch.cat([split.train, split.val, split.test]))
    clean = predict(model, ego, candidates, args, device, dataset.num_classes)
    print(f"clean val={accuracy_from_logits(clean, graph.y, split.val):.4f} test={accuracy_from_logits(clean, graph.y, split.test):.4f}")
    edits, locality, covariance, all_train_errors = choose_nodes(clean, graph, split, args)
    artifact = args.output_root / "artifacts" / f"{args.dataset.lower()}_gps10_hop{args.num_hops}_evaluation_seed{args.seed}.pt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"edit_nodes": edits, "locality_nodes": locality, "covariance_nodes": covariance}, artifact)
    if args.mode in {"edit", "all"}:
        methods = ["ft-full", "betaedit"] if args.method == "both" else [args.method]
        for method in methods:
            run_edits(method, model, dataset, graph, ego, split, edits, locality, covariance, all_train_errors, args, device)


if __name__ == "__main__":
    main()
