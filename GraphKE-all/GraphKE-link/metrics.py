import math

import torch


def binary_metrics(logits, labels):
    labels = labels.long().cpu()
    probabilities = logits.softmax(-1)[:, 1].cpu()
    prediction = logits.argmax(-1).cpu()
    accuracy = (prediction == labels).float().mean().item()
    positives, negatives = labels == 1, labels == 0
    if positives.any() and negatives.any():
        order = torch.argsort(probabilities, descending=True)
        ranked = labels[order]
        tp = ranked.cumsum(0).float()
        fp = (1 - ranked).cumsum(0).float()
        tpr = torch.cat((torch.zeros(1), tp / positives.sum()))
        fpr = torch.cat((torch.zeros(1), fp / negatives.sum()))
        auroc = torch.trapezoid(tpr, fpr).item()
        precision = tp / torch.arange(1, len(ranked) + 1)
        ap = precision[ranked.bool()].mean().item()
    else:
        auroc = ap = math.nan
    return {"accuracy": accuracy, "auroc": auroc, "average_precision": ap}


def distribution_drift(logits, reference, prefix="locality"):
    p = logits.softmax(-1).clamp_min(1e-12)
    q = reference.clamp_min(1e-12)
    middle = 0.5 * (p + q)
    kl = (q * (q.log() - p.log())).sum(-1).mean().item()
    js = 0.5 * ((q * (q.log() - middle.log())).sum(-1) +
                (p * (p.log() - middle.log())).sum(-1)).mean().item()
    retention = (p.argmax(-1) == q.argmax(-1)).float().mean().item()
    return {f"{prefix}_retention": retention, f"{prefix}_kl": kl, f"{prefix}_js": js}


def summarize(records):
    result = {}
    keys = {key for row in records for key, value in row.items()
            if isinstance(value, (int, float)) and key not in {"sample", "target"}}
    for key in sorted(keys):
        values = torch.tensor([row[key] for row in records if key in row and not math.isnan(row[key])],
                              dtype=torch.float64)
        if values.numel():
            result[key] = {"mean": values.mean().item(), "std": values.std(unbiased=False).item(),
                           "count": values.numel()}
    return result

