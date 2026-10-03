import copy

import torch
from torch.nn import functional as F

from model import resolve_module


def _root_mask(batch):
    return batch.src_mask | batch.dst_mask


def _pool_roots(value, batch):
    """One activation per graph: mean of its two endpoint rows."""
    roots = _root_mask(batch)
    batch_index = getattr(batch, "batch", None)
    if batch_index is None:
        batch_index = torch.zeros(value.size(0), dtype=torch.long, device=value.device)
    graph_ids = batch_index[roots]
    selected = value[roots]
    count = int(getattr(batch, "num_graphs", 1))
    pooled = value.new_zeros((count, value.size(-1)))
    pooled.index_add_(0, graph_ids, selected)
    denom = torch.bincount(graph_ids, minlength=count).clamp_min(1).to(value.dtype).unsqueeze(-1)
    return pooled / denom


@torch.no_grad()
def capture_pairs(model, batch, path, use_input):
    saved = {}

    def hook(_module, inputs, output):
        saved["value"] = _pool_roots(inputs[0] if use_input else output, batch).detach().clone()

    handle = resolve_module(model, path).register_forward_hook(hook)
    model(batch)
    handle.remove()
    return saved["value"]


@torch.no_grad()
def compute_stats(model, loader, paths, args, device):
    activations = {path: [] for path in paths}
    count = 0
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        remaining = args.cov_samples - count
        if remaining <= 0:
            break
        for path in paths:
            activations[path].append(capture_pairs(model, batch, path, True)[:remaining].cpu())
        count += min(batch.num_graphs, remaining)
    result = {}
    for path in paths:
        x = torch.cat(activations[path]).to(device).float()
        covariance = x.T @ x / max(x.size(0), 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        basis = eigenvectors[:, eigenvalues < args.projection_threshold]
        result[path] = {"covariance": covariance, "projection": basis @ basis.T}
    return result


def optimize_delta(model, sample, path, args):
    module = resolve_module(model, path)
    delta = torch.zeros(module.out_features, device=sample.x.device, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=args.delta_lr)

    def inject(_module, _inputs, output):
        edited = output.clone()
        edited[_root_mask(sample)] += delta
        return edited

    handle = module.register_forward_hook(inject)
    model.eval()
    for step in range(args.delta_steps):
        optimizer.zero_grad(set_to_none=True)
        ce = F.cross_entropy(model(sample), sample.y)
        loss = ce + args.delta_weight_decay * delta.square().mean()
        loss.backward()
        optimizer.step()
        if ce.item() <= args.edit_loss_threshold:
            break
    with torch.no_grad():
        logits = model(sample)
        probabilities = logits.softmax(dim=-1)
        delta_success = float(logits.argmax(dim=-1).item() == sample.y.item())
        delta_target_probability = probabilities[0, sample.y.item()].item()
    handle.remove()
    return (delta.detach(), step + 1, F.cross_entropy(logits, sample.y).item(),
            delta_success, delta_target_probability)


def betaedit(clean_model, sample, args, stats):
    model = copy.deepcopy(clean_model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
    base = capture_pairs(model, sample, paths[-1], False)
    delta, steps, ce, delta_success, delta_target_probability = optimize_delta(
        model, sample, paths[-1], args
    )
    target = base + delta.unsqueeze(0)
    with torch.no_grad():
        for path in paths:
            x = capture_pairs(model, sample, path, True)
            residual = target - capture_pairs(model, sample, paths[-1], False)
            covariance, projection = stats[path]["covariance"], stats[path]["projection"]
            dim = x.size(-1)
            matrix = (x.T @ x + args.mu1 * covariance) @ projection
            matrix += args.mu2 * torch.eye(dim, device=x.device)
            right = residual.T @ x @ projection
            update = torch.linalg.solve(matrix.T, right.T).T
            resolve_module(model, path).weight.add_(update)
    return model, {
        "optimization_steps": steps,
        "optimization_ce": ce,
        "delta_norm": delta.norm().item(),
        "delta_success": delta_success,
        "delta_target_probability": delta_target_probability,
    }


def ft_full(clean_model, sample, args):
    model = copy.deepcopy(clean_model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.ft_lr)
    model.eval()
    for step in range(args.ft_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(sample), sample.y)
        loss.backward()
        optimizer.step()
        if loss.item() <= args.edit_loss_threshold:
            break
    return model, {"optimization_steps": step + 1, "optimization_ce": loss.item()}

