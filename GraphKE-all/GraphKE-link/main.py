import json
import random
from datetime import datetime

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from config import parse_args
from data import fixed_count_split, load_temporal_data
from editors import betaedit, compute_stats, ft_full
from metrics import binary_metrics, distribution_drift, summarize
from link_edit import choose_edit_sets, run_link_edits
from model import TemporalGPSLinkPredictor
from packed_cache import load_or_build_cache
from temporal_dataset import TemporalHistory, make_queries


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(data, args, device):
    return TemporalGPSLinkPredictor(data.node_features.size(1), data.edge_features.size(1) + 1,
                                    args.hidden_channels, args.num_layers, args.num_heads,
                                    args.dropout).to(device)


def loader(dataset, args, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model, dataset, args, device):
    model.eval()
    logits, labels = [], []
    for batch in loader(dataset, args):
        batch = batch.to(device)
        logits.append(model(batch).cpu())
        labels.append(batch.y.cpu())
    return torch.cat(logits), torch.cat(labels)


def checkpoint_path(args):
    return args.output_root / "weights" / f"{args.dataset}_e{args.num_events}_gps{args.num_layers}_n{args.max_neighbors}_seed{args.seed}.pt"


def train(data, train_set, val_set, args, device):
    model = make_model(data, args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_state, best_ap, stale = None, -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loader(train_set, args, shuffle=True):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y)
            loss.backward()
            optimizer.step()
            total += loss.item() * batch.num_graphs
        val_logits, val_labels = predict(model, val_set, args, device)
        scores = binary_metrics(val_logits, val_labels)
        if scores["average_precision"] > best_ap:
            best_ap, stale = scores["average_precision"], 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        print(f"epoch={epoch:03d} loss={total/len(train_set):.4f} val_ap={scores['average_precision']:.4f} val_auc={scores['auroc']:.4f}")
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    path = checkpoint_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    architecture = {name: getattr(args, name) for name in
                    ("hidden_channels", "num_layers", "num_heads", "dropout", "max_neighbors")}
    torch.save({"state_dict": best_state, "architecture": architecture, "best_val_ap": best_ap}, path)
    print(f"saved checkpoint: {path}")
    return model


def load_model(data, args, device):
    saved = torch.load(checkpoint_path(args), map_location=device, weights_only=False)
    for key, value in saved["architecture"].items():
        setattr(args, key, value)
    model = make_model(data, args, device)
    model.load_state_dict(saved["state_dict"])
    return model


def run_edits(method, clean_model, train_set, test_set, clean_logits, labels, args, device):
    predictions = clean_logits.argmax(-1)
    errors = torch.where(predictions != labels)[0]
    correct = torch.where(predictions == labels)[0]
    generator = torch.Generator().manual_seed(args.seed + 9)
    errors = errors[torch.randperm(len(errors), generator=generator)][:args.num_edits]
    locality = correct[torch.randperm(len(correct), generator=generator)][:args.num_locality]
    if not len(errors):
        raise RuntimeError("clean model has no test errors to edit")
    locality_set = [test_set[int(index)] for index in locality]
    reference = clean_logits[locality].softmax(-1)
    stats = None
    if method == "betaedit":
        paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
        stats = compute_stats(clean_model, loader(train_set, args, shuffle=True), paths, args, device)
    records = []
    for number, index in enumerate(errors.tolist(), 1):
        sample = test_set[index].to(device)
        edited, diagnostic = (ft_full(clean_model, sample, args) if method == "ft-full"
                              else betaedit(clean_model, sample, args, stats))
        edited_sample = edited(sample).detach().cpu()
        local_logits, _ = predict(edited, locality_set, args, device)
        row = {"sample": index, "target": int(sample.y),
               "success": float(edited_sample.argmax(-1).item() == sample.y.item()),
               "target_probability": edited_sample.softmax(-1)[0, sample.y.item()].item(), **diagnostic}
        row.update(distribution_drift(local_logits, reference))
        records.append(row)
        print(f"{method} {number}/{len(errors)} success={row['success']:.0f} locality={row['locality_retention']:.4f}")
    out = args.output_root / "results" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{method}_gps{args.num_layers}_n{args.max_neighbors}_seed{args.seed}.json"
    payload = {"dataset": args.dataset, "method": method, "timestamp": datetime.now().isoformat(),
               "sample_definition": "two_endpoint_recent_one_hop_history_strictly_before_t",
               "summary": summarize(records), "per_edit": records,
               "hyperparameters": {k: str(v) if hasattr(v, "parts") else v for k, v in vars(args).items()}}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved results: {path}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    data = load_temporal_data(args.dataset, args.data_root)
    split = fixed_count_split(data.num_events, args.num_events,
                              args.num_train_events, args.num_val_events)
    history = TemporalHistory(data)
    train_times = torch.unique_consecutive(data.ts[split.train])
    train_gaps = train_times[1:] - train_times[:-1]
    train_gaps = train_gaps[train_gaps > 0]
    time_scale = float(train_gaps.median()) if train_gaps.numel() else 1.0
    sets = []
    split_values = (("train", split.train), ("val", split.val), ("test", split.test))
    for offset, (split_name, indices) in enumerate(split_values):
        query_seed = args.seed + offset
        cache_path = (args.cache_root / args.dataset /
                      f"e{args.num_events}_n{args.max_neighbors}_neg{args.negative_ratio}_"
                      f"seed{args.seed}_{split_name}.pt")
        metadata = {
            "dataset": args.dataset, "split": split_name,
            "num_events": args.num_events,
            "num_train_events": args.num_train_events,
            "num_val_events": args.num_val_events,
            "max_neighbors": args.max_neighbors,
            "negative_ratio": args.negative_ratio,
            "query_seed": query_seed,
            "num_positive_events": len(indices),
            "num_nodes": data.num_nodes,
            "num_source_events": data.num_events,
            "time_scale": time_scale,
        }
        query_factory = lambda idx=indices, seed=query_seed: make_queries(
            data, history, idx, args.negative_ratio, seed
        )
        sets.append(load_or_build_cache(
            data, history, query_factory, cache_path, metadata,
            args.max_neighbors, time_scale, args.cache_size, args.rebuild_cache,
        ))
    train_set, val_set, test_set = sets
    print(f"using_events={args.num_events}/{data.num_events} nodes={data.num_nodes} "
          f"positive_events train/val/test={len(split.train)}/{len(split.val)}/{len(split.test)} "
          f"samples={len(train_set)}/{len(val_set)}/{len(test_set)}")
    if args.mode == "cache":
        return
    model = train(data, train_set, val_set, args, device) if args.mode in {"prepare", "all"} else load_model(data, args, device)
    test_logits, test_labels = predict(model, test_set, args, device)
    print("test", json.dumps(binary_metrics(test_logits, test_labels)))
    if args.mode in {"edit", "all"}:
        train_logits, train_labels = predict(model, train_set, args, device)
        edits, locality, covariance, all_train_errors = choose_edit_sets(
            train_logits, train_labels, args
        )
        artifact = (args.output_root / "artifacts" /
                    f"{args.dataset}_link_evaluation_seed{args.seed}.pt")
        artifact.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"edit_samples": edits, "locality_samples": locality,
                    "covariance_samples": covariance,
                    "all_train_errors": all_train_errors}, artifact)
        print(f"edit selection: train_errors={len(all_train_errors)} "
              f"edits={len(edits)} locality={len(locality)} "
              f"covariance={len(covariance)}", flush=True)
        for method in (["ft-full", "betaedit"] if args.method == "both" else [args.method]):
            run_link_edits(
                method, model, train_set, test_set, train_logits, train_labels,
                test_logits, test_labels, edits, locality, covariance,
                all_train_errors, args, device, loader, predict,
            )


if __name__ == "__main__":
    main()

