import copy

import torch
from torch.nn import functional as F

from ego_model import resolve_module


@torch.no_grad()
def capture_centers(model, batch, path, use_input):
    saved = {}

    def hook(_module, inputs, output):
        value = inputs[0] if use_input else output
        saved["value"] = value[batch.target_mask].detach().clone()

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
            activations[path].append(capture_centers(model, batch, path, True)[:remaining].cpu())
        count += min(batch.num_graphs, remaining)
    stats = {}
    for path in paths:
        x = torch.cat(activations[path], dim=0).to(device).float()
        covariance = x.T @ x / max(x.shape[0], 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        basis = eigenvectors[:, eigenvalues < args.projection_threshold]
        stats[path] = {"covariance": covariance, "projection": basis @ basis.T}
    return stats


def optimize_delta(model, sample, last_path, args):
    module = resolve_module(model, last_path)
    clean_center_output = capture_centers(model, sample, last_path, False)
    max_delta_norm = None
    if args.max_delta_norm_ratio is not None:
        max_delta_norm = args.max_delta_norm_ratio * clean_center_output.norm()
    delta = torch.zeros(module.out_features, device=sample.x.device, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=args.delta_lr)

    def inject(_module, _inputs, output):
        edited = output.clone()
        edited[sample.target_mask] += delta
        return edited

    handle = module.register_forward_hook(inject)
    model.eval()
    for step in range(args.delta_steps):
        optimizer.zero_grad(set_to_none=True)
        ce = F.cross_entropy(model(sample), sample.y)
        loss = ce + args.delta_weight_decay * delta.norm(p=2)
        loss.backward()
        optimizer.step()
        if max_delta_norm is not None:
            with torch.no_grad():
                current_norm = delta.norm(p=2)
                if current_norm > max_delta_norm:
                    delta.mul_(max_delta_norm / current_norm)
        if ce.item() <= args.edit_loss_threshold:
            break
    if args.shrink_delta:
        with torch.no_grad():
            raw_delta = delta.detach().clone()
            current_logits = model(sample)
            if current_logits.argmax(dim=-1).item() == sample.y.item():
                low, high = 0.0, 1.0
                for _ in range(16):
                    middle = (low + high) / 2
                    delta.copy_(raw_delta * middle)
                    if model(sample).argmax(dim=-1).item() == sample.y.item():
                        high = middle
                    else:
                        low = middle
                safe_scale = min(1.0, high * args.shrink_safety_factor)
                delta.copy_(raw_delta * safe_scale)
    with torch.no_grad():
        final_logits = model(sample)
        final_ce = F.cross_entropy(final_logits, sample.y).item()
        final_probs = final_logits.softmax(dim=-1)
        delta_success = float(final_logits.argmax(dim=-1).item() == sample.y.item())
        target_probability = final_probs[0, sample.y.item()].item()
    handle.remove()
    return delta.detach(), step + 1, final_ce, delta_success, target_probability


def betaedit(clean_model, sample, args, stats, cached_delta=None):
    model = copy.deepcopy(clean_model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
    last_path = paths[-1]
    base = capture_centers(model, sample, last_path, False)
    if cached_delta is None:
        delta, steps, ce, delta_success, delta_target_probability = optimize_delta(
            model, sample, last_path, args)
    else:
        delta = cached_delta.to(sample.x.device)
        def inject_cached(_module, _inputs, output):
            edited = output.clone()
            edited[sample.target_mask] += delta
            return edited
        handle = resolve_module(model, last_path).register_forward_hook(inject_cached)
        with torch.no_grad():
            cached_logits = model(sample)
            ce = F.cross_entropy(cached_logits, sample.y).item()
            delta_success = float(cached_logits.argmax(dim=-1).item() == sample.y.item())
            delta_target_probability = cached_logits.softmax(dim=-1)[0, sample.y.item()].item()
        handle.remove()
        steps = 0
    target_representation = base + delta.unsqueeze(0)
    with torch.no_grad():
        for path in paths:
            x = capture_centers(model, sample, path, True)
            residual = target_representation - capture_centers(model, sample, last_path, False)
            covariance = stats[path]["covariance"]
            projection = stats[path]["projection"]
            dim = x.shape[-1]
            matrix = (x.T @ x + args.mu1 * covariance) @ projection
            matrix += args.mu2 * torch.eye(dim, device=x.device)
            right = residual.T @ x @ projection
            update = torch.linalg.solve(matrix.T, right.T).T
            resolve_module(model, path).weight.add_(update)
    return model, {"optimization_steps": steps, "optimization_ce": ce,
                   "delta_norm": delta.norm().item(),
                   "delta_success": delta_success,
                   "delta_target_probability": delta_target_probability}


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
