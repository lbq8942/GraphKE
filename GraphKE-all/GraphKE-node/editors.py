import copy

import torch
from torch.nn import functional as F

from model import resolve_module


@torch.no_grad()
def capture(model, data, module_path, node_indices, use_input):
    module = resolve_module(model, module_path)
    saved = {}

    def hook(_module, inputs, output):
        value = inputs[0] if use_input else output
        saved["value"] = value[node_indices].detach().clone()

    handle = module.register_forward_hook(hook)
    model(data)
    handle.remove()
    return saved["value"]


@torch.no_grad()
def compute_betaedit_stats(model, data, train_indices, module_paths, args):
    if train_indices.numel() > args.cov_samples:
        generator = torch.Generator().manual_seed(args.seed + 2)
        choice = torch.randperm(train_indices.numel(), generator=generator)[:args.cov_samples]
        train_indices = train_indices[choice]
    train_indices = train_indices.to(data.x.device)
    stats = {}
    model.eval()
    for path in module_paths:
        x = capture(model, data, path, train_indices, use_input=True).float()
        covariance = x.T @ x / max(x.shape[0], 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        projection = eigenvectors[:, eigenvalues < args.projection_threshold]
        projection = projection @ projection.T
        stats[path] = {"covariance": covariance, "projection": projection}
    return stats


def optimize_target_delta(model, data, node, target, last_module, args):
    module = resolve_module(model, last_module)
    delta = torch.zeros(module.out_features, device=data.x.device, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=args.delta_lr)

    def inject(_module, _inputs, output):
        edited = output.clone()
        edited[node] = edited[node] + delta
        return edited

    handle = module.register_forward_hook(inject)
    model.eval()
    final_loss = None
    for step in range(args.delta_steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(data)
        ce = F.cross_entropy(logits[node].unsqueeze(0), data.y[node].view(1))
        loss = ce + args.delta_weight_decay * delta.square().mean()
        loss.backward()
        optimizer.step()
        final_loss = ce.item()
        if final_loss <= args.edit_loss_threshold:
            break
    handle.remove()
    return delta.detach(), step + 1, final_loss


def apply_betaedit(clean_model, data, node, args, stats):
    model = copy.deepcopy(clean_model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    paths = [args.edit_modules.format(layer) for layer in args.edit_layers]
    last_path = paths[-1]
    node_tensor = torch.tensor([node], device=data.x.device)
    base_last = capture(model, data, last_path, node_tensor, use_input=False)
    delta, steps, loss = optimize_target_delta(model, data, node, int(data.y[node]), last_path, args)
    y_star = base_last + delta.unsqueeze(0)

    with torch.no_grad():
        for path in paths:
            x = capture(model, data, path, node_tensor, use_input=True)
            current_last = capture(model, data, last_path, node_tensor, use_input=False)
            residual = y_star - current_last
            covariance = stats[path]["covariance"]
            projection = stats[path]["projection"]
            dim = x.shape[1]
            matrix = (x.T @ x + args.mu1 * covariance) @ projection
            matrix = matrix + args.mu2 * torch.eye(dim, device=x.device)
            right = residual.T @ x @ projection
            delta_weight = torch.linalg.solve(matrix.T, right.T).T
            resolve_module(model, path).weight.add_(delta_weight.to(resolve_module(model, path).weight.dtype))
    return model, {"optimization_steps": steps, "optimization_ce": loss,
                   "delta_norm": delta.norm().item()}


def apply_ft_full(clean_model, data, node, args):
    model = copy.deepcopy(clean_model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.ft_lr)
    model.eval()
    final_loss = None
    for step in range(args.ft_steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(data)
        loss = F.cross_entropy(logits[node].unsqueeze(0), data.y[node].view(1))
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss <= args.edit_loss_threshold:
            break
    return model, {"optimization_steps": step + 1, "optimization_ce": final_loss}
