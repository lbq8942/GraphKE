import os

import torch
import nethook
import copy
import torch.nn.functional as F
from compute_cov import compute_covariance
from compute_v import optimize_target_delta,get_output,get_input,merge_local_edit_indices
import numpy as np
from torch_geometric.loader import DataLoader

import copy
import numpy as np
import torch
from typing import List, Dict, Any

import torch
from torch_geometric.utils import degree

def get_node_mask(
        edit_data,
        strategy: str = "full",
        p: float = 0.5,
        seed: int | None = None
) -> torch.Tensor | None:
    num_nodes = edit_data.num_nodes
    device = edit_data.x.device if hasattr(edit_data, 'x') else 'cpu'

    if strategy == "full":
        return None

    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    if strategy not in ("random", "high_degree", "low_degree"):
        raise ValueError(f"Unknown strategy: {strategy}. "
                         f"Choose from 'full', 'random', 'high_degree', 'low_degree'")

    k = max(1, int(round(num_nodes * p)))  

    if strategy == "random":
        if seed is not None:
            torch.manual_seed(seed)
        indices = torch.randperm(num_nodes, device=device)[:k]

    elif strategy in ("high_degree", "low_degree"):
        edge_index = edit_data.edge_index
        deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float)

        if strategy == "high_degree":

            indices = torch.topk(deg, k=k, largest=True).indices
        else:  

            indices = torch.topk(deg, k=k, largest=False).indices

    node_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    node_mask[indices] = True

    print(f"🎭 Node mask [{strategy}]: selected {k}/{num_nodes} nodes ({p*100:.1f}%)")
    return node_mask

def split_batch(dataset, batch_size):
    for i in range(0, len(dataset), batch_size):
        batch_samples = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]
        yield batch_samples

def get_activations_by_graphs(
        get_fn,  
        model,
        mod_path,
        graph_list,  
        edit_idx_per_graph,  
        graphs_per_chunk=4,  
        device=None
):
    if device is None:
        device = next(model.parameters()).device

    all_activations = []
    num_graphs = len(graph_list)

    for chunk_start in range(0, num_graphs, graphs_per_chunk):
        chunk_end = min(chunk_start + graphs_per_chunk, num_graphs)

        chunk_graphs = graph_list[chunk_start:chunk_end]
        chunk_edit_indices = edit_idx_per_graph[chunk_start:chunk_end]

        valid_mask = [idx is not None and idx.numel() > 0 for idx in chunk_edit_indices]
        if not any(valid_mask):
            continue

        valid_graphs = [g for g, v in zip(chunk_graphs, valid_mask) if v]
        valid_edit_idx = [e for e, v in zip(chunk_edit_indices, valid_mask) if v]

        from torch_geometric.loader import DataLoader
        mini_loader = DataLoader(valid_graphs, batch_size=len(valid_graphs), shuffle=False)
        mini_batch = next(iter(mini_loader)).to(device)

        ptr = mini_batch.ptr  
        merged_local_edit_idx = []
        for i, eidx in enumerate(valid_edit_idx):
            merged_local_edit_idx.append(eidx + ptr[i])
        merged_edit_idx = torch.cat(merged_local_edit_idx, dim=0)

        with torch.no_grad():
            act = get_fn(model, mod_path, mini_batch, merged_edit_idx)

        all_activations.append(act)

    return torch.cat(all_activations, dim=0) if all_activations else torch.tensor([], device=device)

def get_cache(args, opt_result, device):
    last_module_part = args.edit_modules.split('.')[-1]  

    last_layer = args.edit_layers[-1]  

    cache_file = f"{args.data_root}/cache_v-{last_module_part}-{last_layer}-{args.dataset}{args.pretrain_path}.pt"
    if not os.path.exists(cache_file):

        return []

    load_list = torch.load(cache_file)[:args.num_edits]  
    result_list = []

    for save_dict in load_list:
        result_dict = {}
        for k, v in save_dict.items():
            if torch.is_tensor(v):

                result_dict[k] = v.to(device)
            else:
                result_dict[k] = v
        result_list.append(result_dict)

    print(f"Loaded {len(result_list)} optimization results from {cache_file} to {device}")
    return result_list

def cache_v(args, opt_result, device):

    last_module_part = args.edit_modules.split('.')[-1]  

    last_layer = args.edit_layers[-1]  

    cache_file = f"{args.data_root}/cache_v-{last_module_part}-{last_layer}-{args.dataset}{args.pretrain_path}.pt"

    if not os.path.exists(cache_file):
        save_list = []
        for result_dict in opt_result:
            save_dict = {
                k: v.cpu() if torch.is_tensor(v) else v
                for k, v in result_dict.items()
            }
            save_list.append(save_dict)

        torch.save(save_list, cache_file)
        print(f"Saved {len(save_list)} optimization results to {cache_file}")
    return opt_result

def get_project(C):
    U, S, _ = torch.linalg.svd(C, full_matrices=False)
    threshold = 0.02
    small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]

    return U[:, small_singular_indices] @ U[:, small_singular_indices].T

def apply_ke(
        args,
        model: torch.nn.Module,
        pretrain_dataset,
        edit_dataset,
        loc_dataset,
        test_dataset,
        damp: float = 1e-4,
):
    global compute_covariance, get_input, get_output, optimize_target_delta  
    pretrain_loader = DataLoader(pretrain_dataset, batch_size=args.batch_size, shuffle=False)
    loc_loader = DataLoader(loc_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    if args.edit_setting=="seq":
        args.use_cache=False 

    target_modules=args.target_modules
    num_layers = len(target_modules)
    edit_attn=False
    if "attn" in target_modules[0]:
        edit_attn=True
        from hook_attn_module import compute_covariance_attn,get_out_proj_input,get_out_proj_output,optimize_target_delta_attn
        compute_covariance=compute_covariance_attn
        get_input=get_out_proj_input
        get_output=get_out_proj_output
        optimize_target_delta=optimize_target_delta_attn
        for i in range(len(target_modules)):
            target_modules[i]=target_modules[i][:17]
    last_module = target_modules[-1]

    model.eval()
    device = next(model.parameters()).device
    clean_state_dict = copy.deepcopy(model.state_dict())

    print(f"\n📊 Computing covariance matrices for {num_layers} layers...")
    cov_stats_per_layer = {}

    for mod_path in target_modules:
        print(f"  Computing C0 for: {mod_path}")
        cache_file = f"{args.data_root}/cache_c-{mod_path}-{args.dataset}{args.pretrain_path}.pt"
        if not os.path.exists(cache_file):
            cov_stats_per_layer[mod_path] = compute_covariance(
                model=model,
                target_module=mod_path,
                pretrain_loader=pretrain_loader,
            )
            cov_stats_per_layer[mod_path]["C"]=cov_stats_per_layer[mod_path]["C"].cpu()
            torch.save(cov_stats_per_layer[mod_path], cache_file)
        else:
            cov_stats_per_layer[mod_path]=torch.load(cache_file)

        cov_stats_per_layer[mod_path]["C"]=cov_stats_per_layer[mod_path]["C"].to(device)
        if args.ke_alg=="betaedit":
            cov_stats_per_layer[mod_path]["P"]=get_project(cov_stats_per_layer[mod_path]["C"])
        if args.edit_setting=="seq":

            cov_stats_per_layer[mod_path]["cache"]=torch.zeros_like(cov_stats_per_layer[mod_path]["C"])
    print("✅ All covariance matrices computed.\n")

    all_verify_results = []
    edits = []
    edits_loc = []
    test_acc=[]
    if args.use_cache:
        all_opt_results=get_cache(args, None, device)
    else:
        all_opt_results=[]
    sample_index=0

    for batch_dataset in split_batch(edit_dataset, args.bs):

        opt_results = []
        single_graph_list = []  
        single_edit_idx_list = []  

        if args.edit_setting=="batch":
            model.load_state_dict(clean_state_dict)

        for sample in batch_dataset:
            sample_loader = DataLoader([sample], batch_size=1, shuffle=False)
            sample_one = next(iter(sample_loader))
            sample_one = sample_one.to(device)
            target_labels = sample_one.y
            print(f"\n{'=' * 60}")
            print(f"Multi-Layer MEMIT | {sample_one.num_graphs} graphs | Layers: {num_layers}")
            print(f"Targets: {target_labels.cpu().tolist()}")
            print(f"{'=' * 60}")

            node_mask=get_node_mask(sample_one, strategy=args.node_strategy,p=args.node_percentage)
            if args.use_cache and len(all_opt_results)==args.num_edits:
                opt_result=all_opt_results[sample_index]
            else:
                opt_result = optimize_target_delta(
                    model=model,
                    target_module=last_module,  
                    edit_data=sample_one,
                    abs_edit_loss_stop=args.min_loss,
                    node_mask=node_mask,
                    opt_lr=5e-2
                )
                if args.use_cache:
                    all_opt_results.append(opt_result)
            sample_index=sample_index+1
            opt_results.append(opt_result)
            single_graph_list.append(sample)  
            single_edit_idx_list.append(opt_result["edit_idx"])  

        delta = torch.cat([opt_result["delta"] for opt_result in opt_results], dim=0)
        y_clean = torch.cat([opt_result["y_clean"] for opt_result in opt_results], dim=0)
        hidden_dim = opt_results[0]["hidden_dim"]

        y_star = y_clean + delta  
        n_edit = y_star.shape[0]

        print(f"🎯 y_star optimized at {last_module}, ||delta||={delta.norm():.4f}")

        for layer_i, mod_path in enumerate(target_modules):
            print(f"\n--- Editing Layer {layer_i + 1}/{num_layers}: {mod_path} ---")

            C0 = cov_stats_per_layer[mod_path]["C"]  
            if args.ke_alg == "betaedit":
                P=cov_stats_per_layer[mod_path]["P"]

            x1 = get_activations_by_graphs(
                get_input, model, mod_path,
                graph_list=single_graph_list,
                edit_idx_per_graph=single_edit_idx_list,
                graphs_per_chunk=min(args.batch_size,args.bs),  
                device=device
            )

            y_current_last = get_activations_by_graphs(
                get_output, model, last_module,
                graph_list=single_graph_list,
                edit_idx_per_graph=single_edit_idx_list,
                graphs_per_chunk=min(args.batch_size,args.bs),
                device=device
            )

            R = y_star - y_current_last  

            input_dim = x1.shape[1]

            if args.ke_alg == "betaedit":
                if args.edit_setting=="batch":
                    M=(x1.T @ x1 + args.mu1 * C0)@P + args.mu2 * torch.eye(input_dim, device=device)
                else:
                    cache=cov_stats_per_layer[mod_path]["cache"]
                    M=(x1.T @ x1 + cache+args.mu1 * C0)@P + args.mu2 * torch.eye(input_dim, device=device)

                    cov_stats_per_layer[mod_path]["cache"]=cache+x1.T @ x1

                RX1 = R.T @ x1@P  
            else:
                if args.edit_setting=="batch":
                    M = x1.T @ x1 + args.lamb * C0 + damp * torch.eye(input_dim, device=device)
                else:
                    cache=cov_stats_per_layer[mod_path]["cache"]
                    M = x1.T @ x1 + cache+ args.lamb * C0 + damp * torch.eye(input_dim, device=device)

                    cov_stats_per_layer[mod_path]["cache"]=cache+x1.T @ x1

                RX1 = R.T @ x1  

            delta_W = torch.linalg.solve(M.T, RX1.T).T  

            recon_err = (R.T).norm(dim=0).mean().item()
            print(f"  ||R|| (residual to correct): {recon_err:.6f}")

            recon_err = (delta_W @ x1.T - R.T).norm(dim=0).mean().item()
            print(f"  Reconstruction error: {recon_err:.6f}")

            target_linear = nethook.get_module(model, mod_path+".attn.out_proj" if edit_attn else mod_path)
            orig_norm = target_linear.weight.data.norm()
            target_linear.weight.data += delta_W
            new_norm = target_linear.weight.data.norm()

            print(f"  ✏️  ||W||: {orig_norm:.4f} → {new_norm:.4f}, ||ΔW||={delta_W.norm():.4f}")

        if args.edit_setting=="batch":
            batch_loader_ = DataLoader(batch_dataset, batch_size=args.batch_size, shuffle=False)
            results = eval_edit(model, batch_loader_, loc_loader,test_loader)
        else:
            pre_dataset=edit_dataset[:sample_index]
            batch_loader_ = DataLoader(pre_dataset, batch_size=args.batch_size, shuffle=False)
            results = eval_edit(model, batch_loader_, loc_loader,test_loader)
        print(f"\n📈 Edit Success Rate: {results['edit_success']:.4f}")
        print(f"🛡️  Preserve Rate: {results['preserve_acc']}")
        edits.append(results["edit_success"])
        edits_loc.append(results["preserve_acc"])
        test_acc.append(results["test_acc"])

    if args.use_cache:
        cache_v(args,all_opt_results,device)

    print(f"\n{'=' * 60}")
    summary = {
        "edit_success": float(np.mean(edits)),
        "preserve_rate": float(np.mean(edits_loc)),
        "test_acc": float(np.mean(test_acc)),
        "edit_success_std": float(np.std(edits)),
        "preserve_rate_std": float(np.std(edits_loc)),
        "test_acc_std": float(np.std(test_acc)),
    }
    print(f"  Avg Edit Success:    {summary['edit_success']:.4f}")
    print(f"  Avg Preserve Rate:  {summary['preserve_rate']:.4f}")
    print(f"  Avg Test Acc:  {summary['test_acc']:.4f}")
    print(f"{'=' * 60}")

    if args.edit_setting=="seq":
        res={}
        res["edit_success"]=edits
        res["preserve_acc"]=edits_loc
        res["test_acc"]=test_acc
        torch.save(res,args.result_dir+"/{}-{}-{}{}.pt".format(args.dataset,"seq",args.method,args.pretrain_path))
    return summary

def eval_edit(
        model: torch.nn.Module,
        edit_loader,
        preserve_loader,
        test_loader,
        device: torch.device = None,
) -> Dict[str, float]:
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    results = {}

    print("🔍 Evaluating edit success...")
    edit_correct = 0
    edit_total = 0

    with torch.no_grad():
        for edit_batch in edit_loader:
            edit_batch = edit_batch.to(device)
            edit_out = model(edit_batch)

            edit_preds = edit_out.argmax(dim=-1)
            edit_correct += (edit_preds == edit_batch.y).sum().item()
            edit_total += edit_batch.y.size(0)

    edit_success = edit_correct / edit_total if edit_total > 0 else 0.0
    results["edit_success"] = edit_success
    results["edit_correct"] = edit_correct
    results["edit_total"] = edit_total
    print(f"  ✅ Edit Success: {edit_correct}/{edit_total} ({edit_success:.4f})")

    print("🛡️ Evaluating preserve set (locality)...")
    preserve_correct = 0
    preserve_total = 0

    with torch.no_grad():
        for pre_batch in preserve_loader:
            pre_out = model(pre_batch.to(device))
            pre_preds = pre_out.argmax(dim=-1)
            preserve_correct += (pre_preds == pre_batch.y.to(device)).sum().item()
            preserve_total += pre_batch.y.size(0)

    preserve_acc = preserve_correct / preserve_total if preserve_total > 0 else 0.0

    forget_rate = 1.0 - preserve_acc

    results["preserve_acc"] = preserve_acc
    results["preserve_correct"] = preserve_correct
    results["preserve_total"] = preserve_total
    print(f"  🛡️ Preserve Acc: {preserve_correct}/{preserve_total} ({preserve_acc:.4f})")
    print(f"  ⚠️ Forget Rate: {forget_rate:.4f}")

    print("🛡️ Evaluating test set...")
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for pre_batch in test_loader:
            pre_out = model(pre_batch.to(device))
            pre_preds = pre_out.argmax(dim=-1)
            test_correct += (pre_preds == pre_batch.y.to(device)).sum().item()
            test_total += pre_batch.y.size(0)

    test_acc = test_correct / test_total if test_total > 0 else 0.0

    results["test_acc"] = test_acc
    results["test_correct"] = test_correct
    results["test_total"] = test_total
    print(f"  🛡️ test Acc: {test_correct}/{test_total} ({test_acc:.4f})")

    return results