import copy

import torch
from torch.nn import functional as F

from model import resolve_module


def endpoint_activations(value, batch):
    """Return [num_graphs, 2, dim], ordered as (source, destination)."""
    source_rows = torch.where(batch.src_mask)[0]
    destination_rows = torch.where(batch.dst_mask)[0]
    return torch.stack((value[source_rows], value[destination_rows]), dim=1)


@torch.no_grad()
def capture_endpoints(model, batch, path, use_input):
    saved = {}

    def hook(_module, inputs, output):
        value = inputs[0] if use_input else output
        saved["value"] = endpoint_activations(value, batch).detach().clone()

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
            saved = {}

            def hook(_module, inputs, _output):
                saved["value"] = inputs[0].detach()

            handle = resolve_module(model, path).register_forward_hook(hook)
            model(batch)
            handle.remove()
            activations[path].append(saved["value"][:remaining].cpu())
        count += min(batch.num_nodes, remaining)
    result = {}
    for path in paths:
        x = torch.cat(activations[path]).to(device).float()
        covariance = x.T @ x / max(x.size(0), 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        basis = eigenvectors[:, eigenvalues < args.projection_threshold]
        result[path] = {"covariance": covariance, "projection": basis @ basis.T}
    return result


def optimize_pair_delta(model, sample, path, args):
    module = resolve_module(model, path)
    delta = torch.zeros((2, module.out_features), device=sample.x.device, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=args.delta_lr)
    state = {"scale": 1.0}

    def inject(_module, _inputs, output):
        edited = output.clone()
        edited[sample.src_mask] += state["scale"] * delta[0]
        edited[sample.dst_mask] += state["scale"] * delta[1]
        return edited

    handle = module.register_forward_hook(inject)
    model.eval()
    for step in range(args.delta_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(sample), sample.y)
        loss.backward()
        optimizer.step()
        if loss.item() <= args.delta_loss_threshold:
            break

    with torch.no_grad():
        unscaled_logits = model(sample)
        unscaled_probability = unscaled_logits.softmax(-1)[0, sample.y.item()].item()
        unscaled_success = unscaled_logits.argmax(-1).item() == sample.y.item()
        unscaled_ce = F.cross_entropy(unscaled_logits, sample.y).item()
        delta_was_scaled = unscaled_probability >= args.delta_target_probability
        if delta_was_scaled:
            low, high = 0.0, 1.0
            for _ in range(16):
                middle = (low + high) / 2
                state["scale"] = middle
                probability = model(sample).softmax(-1)[0, sample.y.item()].item()
                if probability >= args.delta_target_probability:
                    high = middle
                else:
                    low = middle
            state["scale"] = min(1.0, 1.05 * high)
        logits = model(sample)
        probability = logits.softmax(-1)[0, sample.y.item()].item()
        scaled_delta = state["scale"] * delta.detach()
        diagnostics = {
            "optimization_steps": step + 1,
            "optimization_ce": unscaled_ce,
            "unscaled_delta_success": float(unscaled_success),
            "unscaled_delta_target_probability": unscaled_probability,
            "unscaled_delta_a_norm": delta[0].detach().norm().item(),
            "unscaled_delta_b_norm": delta[1].detach().norm().item(),
            "delta_was_scaled": float(delta_was_scaled),
            "delta_scale": state["scale"],
            "scaled_delta_ce": F.cross_entropy(logits, sample.y).item(),
            "delta_success": float(logits.argmax(-1).item() == sample.y.item()),
            "delta_target_probability": probability,
            "delta_a_norm": scaled_delta[0].norm().item(),
            "delta_b_norm": scaled_delta[1].norm().item(),
            "delta_norm": scaled_delta.norm().item(),
        }
    handle.remove()
    return scaled_delta, diagnostics


def betaedit(clean_model, sample, args, stats, cached_delta=None, cached_diagnostics=None):
    model = copy.deepcopy(clean_model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
    base = capture_endpoints(model, sample, paths[-1], False)
    if cached_delta is None:
        delta, diagnostics = optimize_pair_delta(model, sample, paths[-1], args)
    else:
        delta = cached_delta.to(sample.x.device)
        diagnostics = dict(cached_diagnostics)
        diagnostics["delta_loaded_from_cache"] = 1.0
    diagnostics["writeback_attempted"] = 1.0
    target = base + delta.unsqueeze(0)
    with torch.no_grad():
        for path in paths:
            x = capture_endpoints(model, sample, path, True).reshape(2, -1)
            current = capture_endpoints(model, sample, paths[-1], False)
            residual = (target - current).reshape(2, -1)
            covariance, projection = stats[path]["covariance"], stats[path]["projection"]
            dim = x.size(-1)
            matrix = (x.T @ x + args.mu1 * covariance) @ projection
            matrix += args.mu2 * torch.eye(dim, device=x.device)
            right = residual.T @ x @ projection
            update = torch.linalg.solve(matrix.T, right.T).T
            resolve_module(model, path).weight.add_(update)
    return model, diagnostics
