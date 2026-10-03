"""Metrics for measuring prediction drift after a model edit."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def collect_prediction_distributions(model, loader, device=None):
    """Collect clean-model class probabilities in deterministic loader order."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    probabilities = []
    for batch in loader:
        logits = model(batch.to(device))
        probabilities.append(F.softmax(logits, dim=-1).cpu())

    if not probabilities:
        return torch.empty((0, 0), dtype=torch.float32)
    return torch.cat(probabilities, dim=0)


@torch.no_grad()
def evaluate_prediction_drift(model, loader, reference_probs, device=None):
    """Compare edited predictions with clean predictions on the same samples.

    KL is D_KL(clean || edited). KL and JS are first computed per sample and
    then macro-averaged across the dataset. Natural logarithms are used, so JS
    lies in [0, ln(2)].
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    edited_probs = collect_prediction_distributions(model, loader, device)
    reference_probs = reference_probs.cpu()

    if edited_probs.shape != reference_probs.shape:
        raise ValueError(
            "Reference and edited probability shapes differ: "
            f"{tuple(reference_probs.shape)} vs {tuple(edited_probs.shape)}"
        )
    if reference_probs.numel() == 0:
        return {"match_rate": 0.0, "kl_div": 0.0, "js_div": 0.0}

    eps = torch.finfo(torch.float64).eps
    clean = reference_probs.to(torch.float64).clamp_min(eps)
    edited = edited_probs.to(torch.float64).clamp_min(eps)
    clean = clean / clean.sum(dim=-1, keepdim=True)
    edited = edited / edited.sum(dim=-1, keepdim=True)
    midpoint = 0.5 * (clean + edited)

    kl_per_sample = (clean * (clean.log() - edited.log())).sum(dim=-1)
    js_per_sample = 0.5 * (
        (clean * (clean.log() - midpoint.log())).sum(dim=-1)
        + (edited * (edited.log() - midpoint.log())).sum(dim=-1)
    )
    match_rate = (clean.argmax(dim=-1) == edited.argmax(dim=-1)).double().mean()

    return {
        "match_rate": match_rate.item(),
        "kl_div": kl_per_sample.mean().item(),
        "js_div": js_per_sample.mean().item(),
    }


@torch.no_grad()
def evaluate_same_label_generalization(
        model, edit_dataset, target_label, excluded_indices, batch_size=32, device=None
):
    """Evaluate transfer to other edit samples with the same target label.

    The currently edited sample(s) are excluded. ``rate`` is ``None`` when no
    other sample has the target label, so callers can skip that edit instead
    of treating an undefined rate as zero.
    """
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import to_dense_batch

    if device is None:
        device = next(model.parameters()).device

    target_label = int(target_label)
    excluded_indices = set(excluded_indices)
    samples = []
    for index in range(len(edit_dataset)):
        if index in excluded_indices:
            continue
        sample = edit_dataset[index]
        if sample.y.numel() != 1:
            raise ValueError("Generalization metric expects one graph label per sample")
        if int(sample.y.item()) == target_label:
            samples.append(sample)

    if not samples:
        return {"rate": None, "correct": 0, "total": 0}

    model.eval()
    correct = 0
    total = 0
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False)
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        if logits.dim() == 2 and logits.shape[0] != batch.y.shape[0]:
            dense_logits, mask = to_dense_batch(logits, batch.batch)
            logits = dense_logits.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        predictions = logits.argmax(dim=-1)
        correct += (predictions == target_label).sum().item()
        total += predictions.numel()

    return {"rate": correct / total, "correct": correct, "total": total}


@torch.no_grad()
def build_same_label_similarity_neighbors(
        model, edit_dataset, target_module, batch_size=32, device=None
):
    """Select same-label nearest/farthest graphs using clean-model features.

    Node representations are captured at the output of the first edit module
    and mean-pooled into one vector per graph. The returned neighbor selection
    remains fixed throughout all edits and can be shared by editing methods.
    """
    import nethook
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import global_mean_pool

    if device is None:
        device = next(model.parameters()).device

    module = nethook.get_module(model, target_module)
    captured = []

    def capture_output(_module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not torch.is_tensor(output):
            raise TypeError(
                f"Module {target_module} output must be a tensor, got {type(output)}"
            )
        captured.append(output.detach())

    graph_representations = []
    labels = []
    handle = module.register_forward_hook(capture_output)
    model.eval()
    try:
        loader = DataLoader(edit_dataset, batch_size=batch_size, shuffle=False)
        for batch in loader:
            batch = batch.to(device)
            captured.clear()
            model(batch)
            if len(captured) != 1:
                raise RuntimeError(
                    f"Expected one activation from {target_module}, got {len(captured)}"
                )
            node_features = captured[0]
            if node_features.dim() != 2 or node_features.shape[0] != batch.num_nodes:
                raise ValueError(
                    f"Expected node features [num_nodes, dim] from {target_module}, "
                    f"got {tuple(node_features.shape)} for {batch.num_nodes} nodes"
                )
            graph_representations.append(
                global_mean_pool(node_features, batch.batch).cpu()
            )
            labels.append(batch.y.detach().view(-1).cpu())
    finally:
        handle.remove()

    representations = torch.cat(graph_representations, dim=0)
    labels = torch.cat(labels, dim=0)
    normalized = F.normalize(representations.to(torch.float64), p=2, dim=-1)
    similarities = normalized @ normalized.T

    neighbors = []
    for index in range(len(edit_dataset)):
        candidate_mask = labels.eq(labels[index])
        candidate_mask[index] = False
        candidate_indices = candidate_mask.nonzero(as_tuple=False).view(-1)
        if candidate_indices.numel() == 0:
            neighbors.append(None)
            continue
        candidate_similarities = similarities[index, candidate_indices]
        nearest_offset = int(candidate_similarities.argmax().item())
        farthest_offset = int(candidate_similarities.argmin().item())
        nearest_index = int(candidate_indices[nearest_offset].item())
        farthest_index = int(candidate_indices[farthest_offset].item())
        neighbors.append({
            "nearest_index": nearest_index,
            "farthest_index": farthest_index,
            "nearest_similarity": float(similarities[index, nearest_index].item()),
            "farthest_similarity": float(similarities[index, farthest_index].item()),
        })
    return neighbors


@torch.no_grad()
def evaluate_nearest_farthest_generalization(
        model, edit_dataset, target_label, neighbor_info, device=None
):
    """Evaluate whether fixed nearest/farthest graphs predict target_label."""
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import to_dense_batch

    if neighbor_info is None:
        return None
    if device is None:
        device = next(model.parameters()).device

    indices = [neighbor_info["nearest_index"], neighbor_info["farthest_index"]]
    samples = [edit_dataset[index] for index in indices]
    batch = next(iter(DataLoader(samples, batch_size=2, shuffle=False))).to(device)
    model.eval()
    logits = model(batch)
    if logits.dim() == 2 and logits.shape[0] != batch.y.shape[0]:
        dense_logits, mask = to_dense_batch(logits, batch.batch)
        logits = dense_logits.sum(dim=1) / mask.sum(dim=1, keepdim=True)
    predictions = logits.argmax(dim=-1)
    target_label = int(target_label)
    return {
        "nearest_correct": float(predictions[0].item() == target_label),
        "farthest_correct": float(predictions[1].item() == target_label),
        **neighbor_info,
    }


def make_diverse_label_order(dataset, batch_size, seed=42):
    """Return the same samples ordered into label-diverse consecutive batches."""
    import random
    from collections import defaultdict

    rng = random.Random(seed)
    buckets = defaultdict(list)
    for sample in dataset:
        buckets[int(sample.y.item())].append(sample)
    for samples in buckets.values():
        rng.shuffle(samples)

    ordered = []
    while any(buckets.values()):
        batch = []
        available = [label for label, samples in buckets.items() if samples]
        available.sort(key=lambda label: len(buckets[label]), reverse=True)
        # First take at most one sample per label to maximize diversity.
        for label in available:
            if len(batch) == batch_size:
                break
            batch.append(buckets[label].pop())
        # Fill remaining positions from the largest remaining buckets.
        while len(batch) < batch_size and any(buckets.values()):
            label = max(buckets, key=lambda key: len(buckets[key]))
            if not buckets[label]:
                break
            batch.append(buckets[label].pop())
        ordered.extend(batch)
    return ordered


@torch.no_grad()
def evaluate_heldout_edit_accuracy(
        model, edit_dataset, excluded_indices, batch_size=32, device=None
):
    """Evaluate target-label accuracy on edit samples outside current batch."""
    from collections import Counter
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import to_dense_batch

    if device is None:
        device = next(model.parameters()).device
    excluded = set(excluded_indices)
    samples = [edit_dataset[i] for i in range(len(edit_dataset)) if i not in excluded]
    if not samples:
        return {"accuracy": None, "correct": 0, "total": 0, "majority_baseline": None}
    labels = [int(sample.y.item()) for sample in samples]
    majority_baseline = max(Counter(labels).values()) / len(labels)
    correct = total = 0
    model.eval()
    for batch in DataLoader(samples, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        logits = model(batch)
        if logits.dim() == 2 and logits.shape[0] != batch.y.shape[0]:
            dense, mask = to_dense_batch(logits, batch.batch)
            logits = dense.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        predictions = logits.argmax(dim=-1)
        correct += (predictions == batch.y).sum().item()
        total += batch.y.numel()
    return {
        "accuracy": correct / total, "correct": correct, "total": total,
        "majority_baseline": majority_baseline,
    }


@torch.no_grad()
def collect_dataset_predictions(model, dataset, batch_size=32, device=None):
    """Collect clean-model predictions in dataset order."""
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import to_dense_batch
    if device is None:
        device = next(model.parameters()).device
    predictions = []
    model.eval()
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        logits = model(batch)
        if logits.dim() == 2 and logits.shape[0] != batch.y.shape[0]:
            dense, mask = to_dense_batch(logits, batch.batch)
            logits = dense.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        predictions.append(logits.argmax(dim=-1).cpu())
    return torch.cat(predictions)


@torch.no_grad()
def evaluate_selective_generalization(
        model, edit_dataset, current_index, target_label, negative_dataset,
        batch_size=32, device=None
):
    """Evaluate desired transfer and leakage with a clean-correct locality set.

    Positives are other edit samples with the current target label. Negatives
    are locality samples whose true label differs from the current target.
    The locality set is assumed to be correctly predicted by the clean model.
    """
    from torch_geometric.loader import DataLoader
    from torch_geometric.utils import to_dense_batch
    if device is None:
        device = next(model.parameters()).device
    target_label = int(target_label)
    positive_samples = [
        edit_dataset[i] for i in range(len(edit_dataset))
        if i != current_index and int(edit_dataset[i].y.item()) == target_label
    ]
    negative_samples = [
        sample for sample in negative_dataset if int(sample.y.item()) != target_label
    ]

    def target_prediction_rate(samples):
        if not samples:
            return None
        target_count = total = 0
        model.eval()
        for batch in DataLoader(samples, batch_size=batch_size, shuffle=False):
            batch = batch.to(device)
            logits = model(batch)
            if logits.dim() == 2 and logits.shape[0] != batch.y.shape[0]:
                dense, mask = to_dense_batch(logits, batch.batch)
                logits = dense.sum(dim=1) / mask.sum(dim=1, keepdim=True)
            predictions = logits.argmax(dim=-1)
            target_count += predictions.eq(target_label).sum().item()
            total += predictions.numel()
        return target_count / total

    desired = target_prediction_rate(positive_samples)
    leakage = target_prediction_rate(negative_samples)
    return {
        "same_target_tpr": desired,
        "target_leakage_fpr": leakage,
        "selective_generalization": desired - leakage if desired is not None and leakage is not None else None,
        "desired_flip_rate": desired,
        "undesired_flip_rate": leakage,
        "same_target_total": len(positive_samples),
        "different_target_total": len(negative_samples),
    }
