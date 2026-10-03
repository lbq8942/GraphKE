
import torch
import nethook
import torch.nn.functional as F
from typing import List, Optional

def optimize_target_delta(
        model: torch.nn.Module,
        target_module: str,
        edit_data,
        node_mask: Optional[torch.Tensor] = None,
        edit_weight_decay: float = 0.1,
        opt_steps: int = 1000,
        opt_lr: float = 5e-2,
        improve_threshold: float = 0.001,
        patience: int = 10,
        hard_patience: int = 50,  #  
        abs_edit_loss_stop: float = 0.15,#
        max_delta_norm_ratio: float = 1,
        ratio_boost_factor: float = 2,
        decay_reduce_factor: float = 0.5,
) -> dict:
    """
     Hook +  delta

    
      1.  (patience):  patience  best_loss   
      2.  (hard_patience):  hard_patience  best_loss  < improve_threshold   break
      3. : edit_loss < abs_edit_loss_stop  
    """
    model.eval()
    device = next(model.parameters()).device

    # ==================== 1.  ====================
    clean_state = {}

    def record_clean_io(module, input_args, output):
        clean_state['input'] = input_args[0].detach().clone()
        clean_state['output'] = output.detach().clone()

    target_layer = nethook.get_module(model, target_module)
    hook_handle = target_layer.register_forward_hook(record_clean_io)

    with torch.no_grad():
        _ = model(edit_data)

    hook_handle.remove()

    y_clean = clean_state['output']
    x_star_full = clean_state['input']

    if node_mask is not None:
        assert node_mask.shape[0] == y_clean.shape[0]
        edit_idx = node_mask.nonzero(as_tuple=True)[0]
        y_clean_edit = y_clean[edit_idx]
        x_star = x_star_full[edit_idx]
    else:
        edit_idx = None
        y_clean_edit = y_clean
        x_star = x_star_full

    n_edit, hidden_dim = y_clean_edit.shape
    print(f" Optimizing delta for {n_edit} nodes at {target_module}")

    # ==================== 2.  ====================
    y_clean_avg_norm = y_clean_edit.norm(dim=1).mean().item()

    cur_max_ratio = max_delta_norm_ratio
    cur_weight_decay = edit_weight_decay
    cur_max_allowed_norm = cur_max_ratio * y_clean_avg_norm

    print(f"  y_clean_avg = {y_clean_avg_norm:.4f}")
    print(f"  Initial max_ratio={cur_max_ratio}, weight_decay={cur_weight_decay}")
    print(f"  Patience: soft={patience}, hard={hard_patience}, threshold={improve_threshold}")

    delta = torch.zeros(n_edit, hidden_dim, requires_grad=True, device=device)
    optimizer = torch.optim.Adam([delta], lr=opt_lr)
    loss_history = []

    def edit_output_fn(cur_out, cur_layer):
        if cur_layer == target_module:
            cur_out = cur_out.clone()
            if edit_idx is not None:
                cur_out[edit_idx] = cur_out[edit_idx] + delta
            else:
                cur_out = cur_out + delta
        return cur_out

    nethook.set_requires_grad(False, model)

    def loss_fn(out, data):
        return F.cross_entropy(out, data.y)

    # ==================== 3. Loss &  best_delta ====================
    with torch.no_grad():
        with nethook.TraceDict(module=model, layers=[target_module], edit_output=edit_output_fn):
            init_out = model(edit_data)
        init_edit_loss = loss_fn(init_out, edit_data).item()

    best_loss = init_edit_loss
    best_delta = delta.detach().clone()
    best_step = -1

    stagnant_count = 0  # 
    hard_stagnant_count = 0  #  

    adjust_history = []
    loss_history.append(init_edit_loss)
    print(f"  Initial edit_loss: {init_edit_loss:.6f}")

    if init_edit_loss < abs_edit_loss_stop:
        print(f"   Initial edit_loss {init_edit_loss:.6f} < {abs_edit_loss_stop}, skipping optimization.")
    else:
        # ==================== 4.  ====================
        for it in range(opt_steps):
            optimizer.zero_grad()
            with nethook.TraceDict(
                    module=model, layers=[target_module],
                    edit_output=edit_output_fn,
            ):
                out = model(edit_data)

            node_norm_mean = delta.norm(dim=1).mean()
            edit_loss = loss_fn(out, edit_data)

            loss = edit_loss + cur_weight_decay * node_norm_mean
            loss.backward()
            optimizer.step()

            # ==========  Norm  ==========
            with torch.no_grad():
                current_delta_avg_norm = delta.norm(dim=1).mean()
                if current_delta_avg_norm > cur_max_allowed_norm:
                    scale_factor = cur_max_allowed_norm / current_delta_avg_norm
                    delta.data.mul_(scale_factor)
                    node_norm_mean = delta.norm(dim=1).mean()

            cur_edit_loss = edit_loss.item()
            loss_history.append(cur_edit_loss)

            # ---------- Best Loss  &  Patience  ----------
            improvement = best_loss - cur_edit_loss

            #   threshold 
            if improvement >= improve_threshold:
                hard_stagnant_count = 0
            else:
                hard_stagnant_count += 1

            # 
            if improvement >= improve_threshold:
            # if improvement > 0:
                best_loss = cur_edit_loss
                best_delta = delta.detach().clone()
                best_step = it
                stagnant_count = 0
            else:
                stagnant_count += 1

            # ----------  ----------
            if (stagnant_count >= patience
                    and cur_edit_loss >= abs_edit_loss_stop):
                old_ratio, old_decay = cur_max_ratio, cur_weight_decay

                cur_max_ratio *= ratio_boost_factor
                cur_max_ratio = min(cur_max_ratio, 100)
                cur_weight_decay *= decay_reduce_factor
                cur_weight_decay = max(cur_weight_decay, 1e-3)
                cur_max_allowed_norm = cur_max_ratio * y_clean_avg_norm

                adjust_history.append((it, old_ratio, cur_max_ratio, old_decay, cur_weight_decay))
                print(
                    f"   Auto-adjust at step {it}: "
                    f"ratio {old_ratio:.4f}{cur_max_ratio:.4f}, "
                    f"decay {old_decay:.6f}{cur_weight_decay:.6f} "
                    f"(loss={cur_edit_loss:.6f})"
                )

                stagnant_count = 0  # 
                #   hard_stagnant_count
                #  >= threshold hard

            # ----------  ----------
            if it % 50 == 0 or it == opt_steps - 1:
                print(
                    f"  Step {it:04d} | EditLoss: {cur_edit_loss:.6f} | Best: {best_loss:.6f} "
                    f"(step {best_step}) | Soft: {stagnant_count}/{patience} "
                    f"| Hard: {hard_stagnant_count}/{hard_patience} "
                    f"| norm: {node_norm_mean.item():.4f}/{cur_max_allowed_norm:.4f}"
                )

            # ---------- 1: edit_loss  ----------
            if cur_edit_loss < abs_edit_loss_stop:
                print(f"   Target reached: edit_loss={cur_edit_loss:.6f} < {abs_edit_loss_stop} at step {it}")
                break

            # ----------  2:  ----------
            if hard_stagnant_count >= hard_patience:
                print(
                    f"   Hard early stop at step {it}: no improvement >= {improve_threshold} "
                    f"for {hard_patience} steps. Best loss: {best_loss:.6f} (step {best_step})"
                )
                break

    # ==================== 5.  ====================
    final_delta_avg_norm = best_delta.norm(dim=1).mean().item()
    print(f"  Initial output norm: {y_clean_avg_norm:.4f}")
    print(f"  Optimized output norm: {(y_clean_edit + best_delta).norm(dim=1).mean().item():.4f}")
    print(f"  Final _avg: {final_delta_avg_norm:.4f} / max {cur_max_allowed_norm:.4f} "
          f"({' within limit' if final_delta_avg_norm <= cur_max_allowed_norm + 1e-6 else ' EXCEEDED'})")
    print(f" Delta optimized. Best edit_loss: {best_loss:.6f} (step {best_step}), ||||={final_delta_avg_norm:.4f}")

    if node_mask == None:
        edit_idx=torch.arange(edit_data.num_nodes, device=device)

    return {
        "delta": best_delta,
        "y_clean": y_clean_edit.detach(),
        "x_star": x_star.detach(),
        "edit_idx": edit_idx,
        "hidden_dim": hidden_dim,
        "best_loss": best_loss,
        "best_step": best_step,
        # "final_max_ratio": cur_max_ratio,
        # "final_weight_decay": cur_weight_decay,
        # "adjust_history": adjust_history,
    }

def merge_local_edit_indices(
        local_edit_indices: List[Optional[torch.Tensor]],
        ptr: torch.Tensor,
        device: torch.device | str = 'cpu'
) -> Optional[torch.Tensor]:
    """
    edit_idxBatchedit_idx

    Args:
        local_edit_indices: num_graphs
            Nonefull()
            Tensor
        ptr: PyG Batchptr, shape[num_graphs+1]
             ptr[i] ~ ptr[i+1]-1 iBatch
        device: tensor

    Returns:
        global_edit_idx: [N_selected_total] 
                         fullNone
    """
    # None(full)None
    if all(idx is None for idx in local_edit_indices):
        return None

    global_indices = []
    all_full = True  # full

    for g_id, local_idx in enumerate(local_edit_indices):
        offset = ptr[g_id].item()
        n_nodes_in_graph = (ptr[g_id + 1] - ptr[g_id]).item()

        if local_idx is None:
            # full  
            g_global = torch.arange(offset, offset + n_nodes_in_graph, device=device)
        else:
            # mask + 
            all_full = False
            g_global = local_idx.to(device) + offset

        global_indices.append(g_global)

    # 
    if all_full:
        return None

    return torch.cat(global_indices, dim=0).long()

def get_output(model,target_module,batch,edit_idx):
    # ==========   Hook  y_clean ==========
    real_clean_state = {}

    def capture_real_output(module, input_args, output):
        """ down_proj """
        real_clean_state['output'] = output.detach().clone()

    target_layer = nethook.get_module(model, target_module)
    hook_handle = target_layer.register_forward_hook(capture_real_output)

    with torch.no_grad():
        _ = model(batch)

    hook_handle.remove()

    y_clean_real = real_clean_state['output']  # [N_total_nodes, D]  [N_edit, D]

    #  edit_idx  optimize_target_delta 
    if edit_idx is not None:
        y_clean_real = y_clean_real[edit_idx]

    return y_clean_real


def get_input(model, module_path, batch, edit_idx):
    """MEMITX1"""
    activations = {}

    def hook_fn(module, input_args, output):
        # input_args[0]  tensor
        activations["input"] = input_args[0].detach()

    target_module = nethook.get_module(model, module_path)
    handle = target_module.register_forward_hook(hook_fn)

    with torch.no_grad():
        _ = model(batch)

    handle.remove()
    act = activations["input"]

    # edit_idxNone
    if edit_idx is not None:
        act = act[edit_idx]

    return act  # [N_nodes, D_in]

