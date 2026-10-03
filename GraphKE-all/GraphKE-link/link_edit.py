import json
from datetime import datetime

import torch

from delta_cache_io import load_delta_map
from editors import ft_full
from pair_editors import betaedit, compute_stats
from metrics import binary_metrics, distribution_drift, summarize


def choose_edit_sets(train_logits, train_labels, args):
    predictions = train_logits.argmax(-1)
    errors = torch.where(predictions != train_labels)[0]
    correct = torch.where(predictions == train_labels)[0]
    generator = torch.Generator().manual_seed(args.seed + 1)
    errors = errors[torch.randperm(len(errors), generator=generator)]
    correct = correct[torch.randperm(len(correct), generator=generator)]
    if len(errors) < args.num_edits:
        raise RuntimeError(
            f"train split contains only {len(errors)} clean-model errors, need {args.num_edits}"
        )
    if len(correct) <= args.num_locality:
        raise RuntimeError("not enough clean-correct train samples for locality and covariance sets")
    return errors[:args.num_edits], correct[:args.num_locality], correct[args.num_locality:], errors


def run_link_edits(method, clean_model, train_set, test_set, train_logits, train_labels,
                   test_logits, test_labels, edits, locality, covariance,
                   all_train_errors, args, device, loader_fn, predict_fn):
    locality_set = [train_set[int(index)] for index in locality]
    covariance_set = [train_set[int(index)] for index in covariance]
    error_set = [train_set[int(index)] for index in all_train_errors]
    references = {
        "locality": train_logits[locality].softmax(-1),
        "test": test_logits.softmax(-1),
    }
    clean_local_pred = train_logits[locality].argmax(-1)
    stats = None
    delta_by_sample = {}
    if method == "betaedit":
        paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
        stats = compute_stats(
            clean_model, loader_fn(covariance_set, args, shuffle=True), paths, args, device
        )
        delta_by_sample = load_delta_map(args, edits)

    out = args.output_root / "results" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{method}_gps{args.num_layers}_n{args.max_neighbors}_seed{args.seed}_edits{len(edits)}.json"
    partial_path = path.with_suffix(".partial.json")
    records = []
    for number, index in enumerate(edits.tolist(), 1):
        sample = train_set[index].to(device)
        if method == "ft-full":
            edited, diagnostic = ft_full(clean_model, sample, args)
        else:
            cached_delta, cached_diagnostics = delta_by_sample[index]
            edited, diagnostic = betaedit(
                clean_model, sample, args, stats, cached_delta, cached_diagnostics
            )
        edited_sample = edited(sample).detach().cpu()
        local_logits, _ = predict_fn(edited, locality_set, args, device)
        edited_test_logits, _ = predict_fn(edited, test_set, args, device)
        error_logits, _ = predict_fn(edited, error_set, args, device)
        target = int(sample.y.item())
        row = {
            "sample": index,
            "target": target,
            "success": float(edited_sample.argmax(-1).item() == target),
            "target_probability": edited_sample.softmax(-1)[0, target].item(),
            **diagnostic,
        }
        row.update(distribution_drift(local_logits, references["locality"], "locality"))
        row.update({f"test_{key}": value
                    for key, value in binary_metrics(edited_test_logits, test_labels).items()})
        row.update(distribution_drift(edited_test_logits, references["test"], "test"))

        peer_mask = (train_labels[all_train_errors] == target) & (all_train_errors != index)
        row["same_target_generalization"] = (
            (error_logits.argmax(-1)[peer_mask] == target).float().mean().item()
            if peer_mask.any() else float("nan")
        )
        negative_locality = train_labels[locality] != target
        row["undesired_flip_rate"] = (
            (local_logits.argmax(-1)[negative_locality] !=
             clean_local_pred[negative_locality]).float().mean().item()
            if negative_locality.any() else float("nan")
        )
        row["target_leakage_rate"] = (
            (local_logits.argmax(-1)[negative_locality] == target).float().mean().item()
            if negative_locality.any() else float("nan")
        )
        records.append(row)
        partial_path.write_text(json.dumps({
            "dataset": args.dataset, "method": method,
            "completed": number, "per_edit": records,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{method} {number}/{len(edits)} success={row['success']:.0f} "
              f"locality={row['locality_retention']:.4f} "
              f"test_ap={row['test_average_precision']:.4f}", flush=True)

    payload = {
        "dataset": args.dataset,
        "method": method,
        "timestamp": datetime.now().isoformat(),
        "edit_source": "clean_model_errors_in_train_split",
        "locality_source": "clean_model_correct_in_train_split",
        "covariance_source": "remaining_clean_model_correct_in_train_split",
        "sample_definition": "two_endpoint_recent_one_hop_history_strictly_before_t",
        "summary": summarize(records),
        "per_edit": records,
        "hyperparameters": {
            key: str(value) if hasattr(value, "parts") else value
            for key, value in vars(args).items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    print(f"saved results: {path}", flush=True)
