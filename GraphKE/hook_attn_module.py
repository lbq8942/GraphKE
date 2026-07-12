import torch
import torch.nn.functional as F
from typing import Optional, Callable, Dict, Any

_probe_fn: Optional[Callable] = None

def _patched_forward_with_probe(gps_conv, x, edge_index, batch=None, **kwargs):

    attn = gps_conv.attn
    num_heads = attn.num_heads
    head_dim = attn.head_dim
    embed_dim = attn.embed_dim

    qkv_weight = attn.in_proj_weight
    qkv_bias = attn.in_proj_bias
    out_proj_weight = attn.out_proj.weight
    out_proj_bias = attn.out_proj.bias

    qkv = F.linear(x, qkv_weight, qkv_bias)
    q, k, v = qkv.chunk(3, dim=-1)

    B = batch.max().item() + 1 if batch is not None else 1
    N_max = x.size(0)  
    E, H, D = embed_dim, num_heads, head_dim

    if batch is not None:
        from torch_geometric.utils import to_dense_batch
        q_dense, mask = to_dense_batch(q, batch)
        k_dense, _ = to_dense_batch(k, batch)
        v_dense, _ = to_dense_batch(v, batch)
        N_max = q_dense.size(1)
    else:
        mask = torch.ones(1, N_max, dtype=torch.bool, device=x.device)
        q_dense, k_dense, v_dense = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)

    q_dense = q_dense.view(B, N_max, H, D).transpose(1, 2)
    k_dense = k_dense.view(B, N_max, H, D).transpose(1, 2)
    v_dense = v_dense.view(B, N_max, H, D).transpose(1, 2)

    scale = D ** -0.5
    attn_weights = torch.matmul(q_dense, k_dense.transpose(-2, -1)) * scale
    pad_mask = ~mask.unsqueeze(1).unsqueeze(2)
    attn_weights = attn_weights.masked_fill(pad_mask, float('-inf'))
    attn_weights = F.softmax(attn_weights, dim=-1).masked_fill(pad_mask, 0.0)
    attn_output = torch.matmul(attn_weights, v_dense)

    out_proj_input_dense = attn_output.transpose(1, 2).contiguous().view(B, N_max, E)

    if _probe_fn is not None:
        out_proj_input_dense = _probe_fn("out_proj_input", out_proj_input_dense, mask, batch)

    h_attn_dense = F.linear(out_proj_input_dense, out_proj_weight, out_proj_bias)

    if _probe_fn is not None:
        h_attn_dense = _probe_fn("out_proj_output", h_attn_dense, mask, batch)

    h_attn = h_attn_dense[mask]
    h_attn = F.dropout(h_attn, p=gps_conv.dropout, training=gps_conv.training)
    h_attn = h_attn + x

    h = gps_conv.norm1(h_attn)
    mlp_out = gps_conv.mlp(h)
    mlp_out = F.dropout(mlp_out, p=gps_conv.dropout, training=gps_conv.training)
    out = gps_conv.norm2(h + mlp_out)

    return out

def _run_patched_forward(model, target_module, batch):

    global _probe_fn
    gps_conv = model.get_submodule(target_module)
    original_forward = gps_conv.forward

    gps_conv.forward = lambda x, ei, b=None, **kw: \
        _patched_forward_with_probe(gps_conv, x, ei, b, **kw)

    with torch.no_grad():
        _ = model(batch)

    gps_conv.forward = original_forward

def get_out_proj_input(model, target_module, batch, edit_idx=None):
    captured = {}

    def _capture_input(stage, tensor, mask, batch):
        if stage == "out_proj_input":
            captured['tensor'] = tensor[mask].detach().clone()
        return tensor  

    global _probe_fn
    _probe_fn = _capture_input
    _run_patched_forward(model, target_module, batch)
    _probe_fn = None

    act = captured['tensor']
    if edit_idx is not None:
        act = act[edit_idx]
    return act

def get_out_proj_output(model, target_module, batch, edit_idx=None):
    captured = {}

    def _capture_output(stage, tensor, mask, batch):
        if stage == "out_proj_output":
            captured['tensor'] = tensor[mask].detach().clone()
        return tensor  

    global _probe_fn
    _probe_fn = _capture_output
    _run_patched_forward(model, target_module, batch)
    _probe_fn = None

    y_clean = captured['tensor']
    if edit_idx is not None:
        y_clean = y_clean[edit_idx]
    return y_clean

import torch
import torch.nn.functional as F
from typing import Optional, Dict, Any

_edit_fn = None

def _patched_forward_with_edit(gps_conv, x, edge_index, batch=None, **kwargs):

    attn = gps_conv.attn
    num_heads = attn.num_heads
    head_dim = attn.head_dim
    embed_dim = attn.embed_dim

    qkv_weight = attn.in_proj_weight  
    qkv_bias = attn.in_proj_bias  
    out_proj_weight = attn.out_proj.weight  
    out_proj_bias = attn.out_proj.bias  

    qkv = F.linear(x, qkv_weight, qkv_bias)  
    q, k, v = qkv.chunk(3, dim=-1)  

    B = batch.max().item() + 1 if batch is not None else 1
    N = x.size(0)
    E = embed_dim
    H = num_heads
    D = head_dim

    if batch is not None:
        from torch_geometric.utils import to_dense_batch
        q_dense, mask = to_dense_batch(q, batch)  
        k_dense, _ = to_dense_batch(k, batch)
        v_dense, _ = to_dense_batch(v, batch)
    else:
        mask = torch.ones(1, N, dtype=torch.bool, device=x.device)
        q_dense = q.unsqueeze(0)
        k_dense = k.unsqueeze(0)
        v_dense = v.unsqueeze(0)

    N_max = q_dense.size(1)

    q_dense = q_dense.view(B, N_max, H, D).transpose(1, 2)  
    k_dense = k_dense.view(B, N_max, H, D).transpose(1, 2)
    v_dense = v_dense.view(B, N_max, H, D).transpose(1, 2)

    scale = D ** -0.5
    attn_weights = torch.matmul(q_dense, k_dense.transpose(-2, -1)) * scale

    pad_mask = ~mask.unsqueeze(1).unsqueeze(2)  
    attn_weights = attn_weights.masked_fill(pad_mask, float('-inf'))
    attn_weights = F.softmax(attn_weights, dim=-1)
    attn_weights = attn_weights.masked_fill(pad_mask, 0.0)

    attn_output = torch.matmul(attn_weights, v_dense)  

    out_proj_input = attn_output.transpose(1, 2).contiguous().view(B, N_max, E)

    h_attn_dense = F.linear(out_proj_input, out_proj_weight, out_proj_bias)

    if _edit_fn is not None:
        h_attn_dense = _edit_fn(h_attn_dense, mask, batch)

    h_attn = h_attn_dense[mask]  

    h_attn = F.dropout(h_attn, p=gps_conv.dropout, training=gps_conv.training)
    h_attn = h_attn + x  

    h = gps_conv.norm1(h_attn)
    mlp_out = gps_conv.mlp(h)
    mlp_out = F.dropout(mlp_out, p=gps_conv.dropout, training=gps_conv.training)
    out = gps_conv.norm2(h + mlp_out)

    return out

def optimize_target_delta_attn(
        model: torch.nn.Module,
        target_module: str,
        edit_data,
        node_mask: Optional[torch.Tensor] = None,
        edit_weight_decay: float = 0.1,
        opt_steps: int = 1000,
        opt_lr: float = 5e-2,
        improve_threshold: float = 0.001,
        patience: int = 10,
        hard_patience: int = 50,
        abs_edit_loss_stop: float = 0.15,
        max_delta_norm_ratio: float = 1.0,
        ratio_boost_factor: float = 2.0,
        decay_reduce_factor: float = 0.5,
) -> Dict[str, Any]:
    global _edit_fn

    model.eval()
    device = next(model.parameters()).device
    gps_conv = model.get_submodule(target_module)
    original_forward = gps_conv.forward

    clean_state = {}

    def _clean_edit_fn(h_attn_dense, mask, batch):

        clean_state['output'] = h_attn_dense[mask].detach().clone()
        return h_attn_dense  

    _edit_fn = _clean_edit_fn
    gps_conv.forward = lambda x, edge_index, batch=None, **kw: \
        _patched_forward_with_edit(gps_conv, x, edge_index, batch, **kw)

    with torch.no_grad():
        _ = model(edit_data)

    y_clean = clean_state['output']

    if node_mask is not None:
        assert node_mask.shape[0] == y_clean.shape[0], \
            f"node_mask size {node_mask.shape[0]} != y_clean size {y_clean.shape[0]}"
        edit_idx = node_mask.nonzero(as_tuple=True)[0]
        y_clean_edit = y_clean[edit_idx]
    else:
        edit_idx = None
        y_clean_edit = y_clean

    n_edit, hidden_dim = y_clean_edit.shape
    print(f"📌 Optimizing delta for {n_edit} nodes at {target_module}.out_proj")

    y_clean_avg_norm = y_clean_edit.norm(dim=1).mean().item()
    cur_max_ratio = max_delta_norm_ratio
    cur_weight_decay = edit_weight_decay
    cur_max_allowed_norm = cur_max_ratio * y_clean_avg_norm

    print(f"  ‖y_clean‖_avg = {y_clean_avg_norm:.4f}")
    print(f"  Initial max_ratio={cur_max_ratio}, weight_decay={cur_weight_decay}")
    print(f"  Patience: soft={patience}, hard={hard_patience}, threshold={improve_threshold}")

    delta = torch.zeros(n_edit, hidden_dim, requires_grad=True, device=device)
    optimizer = torch.optim.Adam([delta], lr=opt_lr)

    for p in model.parameters():
        p.requires_grad_(False)

    def loss_fn(out, data):
        return F.cross_entropy(out, data.y)

    def _delta_edit_fn(h_attn_dense, mask, batch):

        h_attn_dense = h_attn_dense.clone()
        sparse_out = h_attn_dense[mask]
        if edit_idx is not None:
            sparse_out[edit_idx] = sparse_out[edit_idx] + delta
        else:
            sparse_out = sparse_out + delta
        h_attn_dense[mask] = sparse_out
        return h_attn_dense

    _edit_fn = _delta_edit_fn
    with torch.no_grad():
        init_out = model(edit_data)
    init_edit_loss = loss_fn(init_out, edit_data).item()

    best_loss = init_edit_loss
    best_delta = delta.detach().clone()
    best_step = -1
    stagnant_count = 0
    hard_stagnant_count = 0
    loss_history = [init_edit_loss]

    print(f"  Initial edit_loss: {init_edit_loss:.6f}")

    if init_edit_loss < abs_edit_loss_stop:
        print(f"  ✅ Initial edit_loss {init_edit_loss:.6f} < {abs_edit_loss_stop}, skipping optimization.")
    else:

        for it in range(opt_steps):
            optimizer.zero_grad()

            _edit_fn = _delta_edit_fn
            out = model(edit_data)

            node_norm_mean = delta.norm(dim=1).mean()
            edit_loss = loss_fn(out, edit_data)
            loss = edit_loss + cur_weight_decay * node_norm_mean
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                current_delta_avg_norm = delta.norm(dim=1).mean()
                if current_delta_avg_norm > cur_max_allowed_norm:
                    scale_factor = cur_max_allowed_norm / current_delta_avg_norm
                    delta.data.mul_(scale_factor)
                    node_norm_mean = delta.norm(dim=1).mean()

            cur_edit_loss = edit_loss.item()
            loss_history.append(cur_edit_loss)

            improvement = best_loss - cur_edit_loss

            if improvement >= improve_threshold:
                hard_stagnant_count = 0
            else:
                hard_stagnant_count += 1

            if improvement >= improve_threshold:
                best_loss = cur_edit_loss
                best_delta = delta.detach().clone()
                best_step = it
                stagnant_count = 0
            else:
                stagnant_count += 1

            if stagnant_count >= patience and cur_edit_loss >= abs_edit_loss_stop:
                old_ratio, old_decay = cur_max_ratio, cur_weight_decay
                cur_max_ratio = min(cur_max_ratio * ratio_boost_factor, 100)
                cur_weight_decay = max(cur_weight_decay * decay_reduce_factor, 1e-3)
                cur_max_allowed_norm = cur_max_ratio * y_clean_avg_norm

                print(
                    f"  🔧 Auto-adjust at step {it}: "
                    f"ratio {old_ratio:.4f}→{cur_max_ratio:.4f}, "
                    f"decay {old_decay:.6f}→{cur_weight_decay:.6f} "
                    f"(loss={cur_edit_loss:.6f})"
                )
                stagnant_count = 0

            if it % 50 == 0 or it == opt_steps - 1:
                print(
                    f"  Step {it:04d} | EditLoss: {cur_edit_loss:.6f} | Best: {best_loss:.6f} "
                    f"(step {best_step}) | Soft: {stagnant_count}/{patience} "
                    f"| Hard: {hard_stagnant_count}/{hard_patience} "
                    f"| Δnorm: {node_norm_mean.item():.4f}/{cur_max_allowed_norm:.4f}"
                )

            if cur_edit_loss < abs_edit_loss_stop:
                print(f"  ✅ Target reached: edit_loss={cur_edit_loss:.6f} < {abs_edit_loss_stop} at step {it}")
                break

            if hard_stagnant_count >= hard_patience:
                print(
                    f"  🛑 Hard early stop at step {it}: no improvement >= {improve_threshold} "
                    f"for {hard_patience} steps. Best loss: {best_loss:.6f} (step {best_step})"
                )
                break

    _edit_fn = None
    gps_conv.forward = original_forward  

    final_delta_avg_norm = best_delta.norm(dim=1).mean().item()
    print(f"  Initial output norm: {y_clean_avg_norm:.4f}")
    print(f"  Optimized output norm: {(y_clean_edit + best_delta).norm(dim=1).mean().item():.4f}")
    print(f"  Final ‖δ‖_avg: {final_delta_avg_norm:.4f} / max {cur_max_allowed_norm:.4f} "
          f"({'✅ within limit' if final_delta_avg_norm <= cur_max_allowed_norm + 1e-6 else '❌ EXCEEDED'})")
    print(f"🎯 Delta optimized. Best edit_loss: {best_loss:.6f} (step {best_step}), ||δ||={final_delta_avg_norm:.4f}")

    if node_mask == None:
        edit_idx=torch.arange(edit_data.num_nodes, device=device)

    return {
        "delta": best_delta,
        "y_clean": y_clean_edit.detach(),
        "edit_idx": edit_idx,
        "hidden_dim": hidden_dim,
        "best_loss": best_loss,
        "best_step": best_step,
        "loss_history": loss_history,
    }

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch
import math

@torch.no_grad()
def compute_covariance_attn(
        model: torch.nn.Module,
        target_module: str,  
        pretrain_loader,
        save_path: str = None,
):
    model.eval()
    device = next(model.parameters()).device

    collected_inputs = []
    gps_conv = model.get_submodule(target_module)
    original_forward = gps_conv.forward

    mha = gps_conv.attn
    if not isinstance(mha, nn.MultiheadAttention):
        raise TypeError(f"Expected MultiheadAttention, got {type(mha)}")

    embed_dim = mha.embed_dim
    num_heads = mha.num_heads
    head_dim = embed_dim // num_heads
    assert embed_dim % num_heads == 0

    in_proj_weight = mha.in_proj_weight
    in_proj_bias = mha.in_proj_bias
    out_proj_weight = mha.out_proj.weight
    out_proj_bias = mha.out_proj.bias
    verified = False  
    collected_inputs = []  
    def _patched_forward(x, edge_index, batch=None, **kwargs):
        nonlocal verified
        hs = []
        if gps_conv.conv is not None:
            h = gps_conv.conv(x, edge_index, **kwargs)
            h = F.dropout(h, p=gps_conv.dropout, training=gps_conv.training)
            h = h + x
            if gps_conv.norm1 is not None:
                h = gps_conv.norm1(h, batch=batch) if gps_conv.norm_with_batch else gps_conv.norm1(h)
            hs.append(h)

        h_dense, mask = to_dense_batch(x, batch)
        B, N, E = h_dense.shape

        if in_proj_weight is not None:
            qkv = F.linear(h_dense, in_proj_weight, in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            q = F.linear(h_dense, mha.q_proj_weight, mha.q_proj_bias)
            k = F.linear(h_dense, mha.k_proj_weight, mha.k_proj_bias)
            v = F.linear(h_dense, mha.v_proj_weight, mha.v_proj_bias)

        q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, N, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, num_heads, head_dim).transpose(1, 2)

        scale = math.sqrt(head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale

        padding_mask = ~mask  
        padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)  
        attn_weights = attn_weights.masked_fill(padding_mask, float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = F.dropout(attn_weights, p=mha.dropout, training=gps_conv.training)

        attn_output = torch.matmul(attn_weights, v)

        out_proj_input = attn_output.transpose(1, 2).contiguous().view(B, N, E)

        sparse_input = out_proj_input[mask].detach().cpu()
        collected_inputs.append(sparse_input)

        h_attn = F.linear(out_proj_input, out_proj_weight, out_proj_bias)
        h = h_attn[mask]
        h = F.dropout(h, p=gps_conv.dropout, training=gps_conv.training)
        h = h + x
        if gps_conv.norm2 is not None:
            h = gps_conv.norm2(h, batch=batch) if gps_conv.norm_with_batch else gps_conv.norm2(h)
        hs.append(h)

        out = sum(hs)
        out = out + gps_conv.mlp(out)
        if gps_conv.norm3 is not None:
            out = gps_conv.norm3(out, batch=batch) if gps_conv.norm_with_batch else gps_conv.norm3(out)

        if not verified:
            with torch.no_grad():
                out_ref = original_forward(x, edge_index, batch=batch, **kwargs)

            max_abs_diff = (out - out_ref).abs().max().item()
            rel_diff = max_abs_diff / (out_ref.abs().max().item() + 1e-8)

            print(f"\n🔍 Verification | max_abs_diff={max_abs_diff:.2e} | rel_diff={rel_diff:.2e}")

            if max_abs_diff > 1e-4:
                raise RuntimeError(
                    f"❌ Manual MHA output mismatch! max_abs_diff={max_abs_diff:.6f}\n"
                    f"This means the manual implementation has a bug. "
                    f"DO NOT proceed with covariance computation."
                )
            else:
                print("✅ Manual MHA verified! Output matches original forward.\n")
                verified = True

        return out

    gps_conv.forward = _patched_forward

    C = None
    n_total = 0
    hidden_dim = None

    try:
        for batch_idx, data in enumerate(pretrain_loader):
            data = data.to(device)
            collected_inputs.clear()
            _ = model(data)

            if not collected_inputs:
                raise RuntimeError("No input captured! Check batch/mask logic.")

            x0 = torch.cat(collected_inputs, dim=0).to(device)
            if C is None:
                hidden_dim = x0.shape[-1]
                C = torch.zeros(hidden_dim, hidden_dim, device=device)

            C += x0.T @ x0
            n_total += x0.shape[0]

            if batch_idx % 20 == 0:
                print(f"  Cov batch {batch_idx} | {n_total} samples")
    finally:
        gps_conv.forward = original_forward

    C /= n_total
    print(f"✅ Done: {n_total} samples, dim={hidden_dim}, ||C||={C.norm():.2f}")
    return {"C": C, "n_samples": n_total, "hidden_dim": hidden_dim}