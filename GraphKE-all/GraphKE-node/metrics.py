import math

import torch
from torch.nn import functional as F


def distribution_metrics(new_logits, reference_probs, indices, labels):
    if indices.numel() == 0:
        return {"accuracy": math.nan, "retention": math.nan, "kl": math.nan, "js": math.nan}
    indices = indices.to(new_logits.device)
    labels = labels.to(new_logits.device)
    ref = reference_probs.to(new_logits.device)
    probs = new_logits[indices].softmax(dim=-1).clamp_min(1e-12)
    ref = ref.clamp_min(1e-12)
    middle = 0.5 * (probs + ref)
    kl = (ref * (ref.log() - probs.log())).sum(dim=-1).mean()
    js = 0.5 * (
        (ref * (ref.log() - middle.log())).sum(dim=-1)
        + (probs * (probs.log() - middle.log())).sum(dim=-1)
    ).mean()
    return {
        "accuracy": (probs.argmax(-1) == labels).float().mean().item(),
        "retention": (probs.argmax(-1) == ref.argmax(-1)).float().mean().item(),
        "kl": kl.item(),
        "js": js.item(),
    }


def evaluate_edit(logits, node, target, data, locality, test, references, edit_pool, clean_pred):
    pred = logits.argmax(dim=-1)
    result = {
        "node": int(node),
        "target": int(target),
        "success": float(pred[node].item() == target),
        "target_probability": logits[node].softmax(-1)[target].item(),
    }
    for name, indices in (("locality", locality), ("test", test)):
        values = distribution_metrics(logits, references[name], indices, data.y[indices])
        result.update({f"{name}_{key}": value for key, value in values.items()})

    peers = edit_pool[(data.y[edit_pool] == target) & (edit_pool != node)]
    if peers.numel():
        # edit_pool consists of clean-model errors, so this cannot reward pre-existing correct predictions.
        result["same_target_generalization"] = (pred[peers] == target).float().mean().item()
        result["same_target_count"] = int(peers.numel())
    else:
        result["same_target_generalization"] = math.nan
        result["same_target_count"] = 0

    negatives = locality[data.y[locality] != target]
    result["undesired_flip_rate"] = (
        (pred[negatives] != clean_pred[negatives]).float().mean().item() if negatives.numel() else math.nan
    )
    result["target_leakage_rate"] = (
        (pred[negatives] == target).float().mean().item() if negatives.numel() else math.nan
    )
    return result


def summarize(records):
    summary = {}
    numeric_keys = sorted({key for row in records for key, value in row.items()
                           if isinstance(value, (int, float)) and key not in {"node", "target"}})
    for key in numeric_keys:
        values = torch.tensor([row[key] for row in records if key in row and not math.isnan(row[key])], dtype=torch.float64)
        if values.numel():
            summary[key] = {
                "mean": values.mean().item(),
                "std": values.std(unbiased=False).item(),
                "count": int(values.numel()),
            }
    return summary
