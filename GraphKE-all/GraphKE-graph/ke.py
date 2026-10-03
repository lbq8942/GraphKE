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
from locality_metrics import (
    collect_prediction_distributions,
    evaluate_prediction_drift,
    evaluate_same_label_generalization,
    build_same_label_similarity_neighbors,
    evaluate_nearest_farthest_generalization,
    evaluate_heldout_edit_accuracy,
    evaluate_selective_generalization,
)


def get_node_mask(
        edit_data,
        strategy: str = "full",
        p: float = 0.5,
        seed: int | None = None
) -> torch.Tensor | None:
    """
    (batch_size=1PyG Data)

    Args:
        edit_data: PyG Data (batch_size=1)
        strategy:  ("full" | "random" | "high_degree" | "low_degree")
        p:  (0, 1]full
        seed: random

    Returns:
        node_mask: shape[num_nodes]boolstrategy="full"None
    """
    num_nodes = edit_data.num_nodes
    device = edit_data.x.device if hasattr(edit_data, 'x') else 'cpu'

    # ========== 1. Fullmask ==========
    if strategy == "full":
        return None

    # ==========  ==========
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p}")
    if strategy not in ("random", "high_degree", "low_degree"):
        raise ValueError(f"Unknown strategy: {strategy}. "
                         f"Choose from 'full', 'random', 'high_degree', 'low_degree'")

    k = max(1, int(round(num_nodes * p)))  # 1

    # ========== 2. Random ==========
    if strategy == "random":
        if seed is not None:
            torch.manual_seed(seed)
        indices = torch.randperm(num_nodes, device=device)[:k]

    # ========== 3/4. Degree-based ==========
    elif strategy in ("high_degree", "low_degree"):
        edge_index = edit_data.edge_index
        deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float)

        if strategy == "high_degree":
            # k
            indices = torch.topk(deg, k=k, largest=True).indices
        else:  # low_degree
            # k
            indices = torch.topk(deg, k=k, largest=False).indices

    # ========== bool mask ==========
    node_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    node_mask[indices] = True

    print(f" Node mask [{strategy}]: selected {k}/{num_nodes} nodes ({p*100:.1f}%)")
    return node_mask

def split_batch(dataset, batch_size):
    """
     dataset  batch batch  batch_size 

    Args:
        dataset: PyG dataset 
        batch_size:  batch 

    Yields:
         yield  batch_size 
    """
    for i in range(0, len(dataset), batch_size):
        batch_samples = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]
        yield batch_samples


def get_activations_by_graphs(
        get_fn,  # get_input  get_output
        model,
        mod_path,
        graph_list,  # List[Data]: 
        edit_idx_per_graph,  # List[Tensor]: edit_idx
        graphs_per_chunk=4,  # 
        device=None
):
    """
    

    Returns:
        activations: [total_edit_nodes, D] graph_list
    """
    if device is None:
        device = next(model.parameters()).device

    all_activations = []
    num_graphs = len(graph_list)

    for chunk_start in range(0, num_graphs, graphs_per_chunk):
        chunk_end = min(chunk_start + graphs_per_chunk, num_graphs)

        # ========== 1. chunkedit_idx ==========
        chunk_graphs = graph_list[chunk_start:chunk_end]
        chunk_edit_indices = edit_idx_per_graph[chunk_start:chunk_end]

        # 
        valid_mask = [idx is not None and idx.numel() > 0 for idx in chunk_edit_indices]
        if not any(valid_mask):
            continue

        valid_graphs = [g for g, v in zip(chunk_graphs, valid_mask) if v]
        valid_edit_idx = [e for e, v in zip(chunk_edit_indices, valid_mask) if v]

        # ========== 2. mini-batchPyGcollateptr/batch ==========
        from torch_geometric.loader import DataLoader
        mini_loader = DataLoader(valid_graphs, batch_size=len(valid_graphs), shuffle=False)
        mini_batch = next(iter(mini_loader)).to(device)

        # ========== 3. mini-batchedit_idx ==========
        # PyG collate
        # edit_idx
        ptr = mini_batch.ptr  # [num_valid_graphs+1]
        merged_local_edit_idx = []
        for i, eidx in enumerate(valid_edit_idx):
            merged_local_edit_idx.append(eidx + ptr[i])
        merged_edit_idx = torch.cat(merged_local_edit_idx, dim=0)

        # ========== 4.  ==========
        with torch.no_grad():
            act = get_fn(model, mod_path, mini_batch, merged_edit_idx)

        all_activations.append(act)

    return torch.cat(all_activations, dim=0) if all_activations else torch.tensor([], device=device)

def get_cache(args, opt_result, device):
    last_module_part = args.edit_modules.split('.')[-1]  #  'down_proj'

    #  args.edit_layers 
    last_layer = args.edit_layers[-1]  #  4
    # args.target_modules[-1]
    # 
    cache_file = f"{args.data_root}/cache_v-{last_module_part}-{last_layer}-{args.dataset}{args.pretrain_path}.pt"
    if not os.path.exists(cache_file):
        # 
        return []
    #  tensor 
    load_list = torch.load(cache_file, map_location="cpu")[:args.num_edits]  # 
    result_list = []

    for save_dict in load_list:
        result_dict = {}
        for k, v in save_dict.items():
            if torch.is_tensor(v):
                #  tensor 
                result_dict[k] = v.to(device)
            else:
                result_dict[k] = v
        result_list.append(result_dict)

    print(f"Loaded {len(result_list)} optimization results from {cache_file} to {device}")
    return result_list

def cache_v(args, opt_result, device):
    """

    Args:
        args:  data_root  dataset
        opt_result:  None 
        device: 

    Returns:
         opt_result  None
         opt_result  Nonetensor 
    """
    #  args.edit_modules 
    last_module_part = args.edit_modules.split('.')[-1]  #  'down_proj'

    #  args.edit_layers 
    last_layer = args.edit_layers[-1]  #  4
    # 
    cache_file = f"{args.data_root}/cache_v-{last_module_part}-{last_layer}-{args.dataset}{args.pretrain_path}.pt"
    #  tensor  CPU
    if not os.path.exists(cache_file):#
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
    # print("the number of small singular values",len(small_singular_indices))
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
    """
    Multi-layer MEMIT Batch Knowledge Editing with Sequential Residual Propagation.

    Args:
        target_modules: 
                        e.g., ["layers.1...down_proj", "layers.2...down_proj", "layers.3...down_proj"]
    """
    global compute_covariance, get_input, get_output, optimize_target_delta  # 
    pretrain_loader = DataLoader(pretrain_dataset, batch_size=args.batch_size, shuffle=False)
    loc_loader = DataLoader(loc_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    preserve_reference_probs = collect_prediction_distributions(model, loc_loader)
    test_reference_probs = collect_prediction_distributions(model, test_loader)

    if args.edit_setting=="seq":
        args.use_cache=False #v

    target_modules=args.target_modules
    similarity_module = target_modules[0]
    num_layers = len(target_modules)
    edit_attn=False
    if "attn" in target_modules[0]:
        edit_attn=True
        from hook_attn_module import compute_covariance_attn,get_out_proj_input,get_out_proj_output,optimize_target_delta_attn
        compute_covariance=compute_covariance_attn
        get_input=get_out_proj_input#attentionpytorchhook
        get_output=get_out_proj_output
        optimize_target_delta=optimize_target_delta_attn
        for i in range(len(target_modules)):
            target_modules[i]=target_modules[i][:17]
    last_module = target_modules[-1]

    model.eval()
    device = next(model.parameters()).device
    clean_state_dict = copy.deepcopy(model.state_dict())
    similarity_neighbors = None
    if args.edit_setting == "batch" and args.bs == 1:
        print(f" Caching clean representations from {similarity_module}...")
        similarity_neighbors = build_same_label_similarity_neighbors(
            model, edit_dataset, similarity_module, args.batch_size, device
        )

    # ==========  C0 ==========
    print(f"\n Computing covariance matrices for {num_layers} layers...")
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
            cov_stats_per_layer[mod_path]=torch.load(cache_file, map_location="cpu")

        cov_stats_per_layer[mod_path]["C"]=cov_stats_per_layer[mod_path]["C"].to(device)
        if args.ke_alg=="betaedit":
            cov_stats_per_layer[mod_path]["P"]=get_project(cov_stats_per_layer[mod_path]["C"])
        if args.edit_setting=="seq":
            #
            cov_stats_per_layer[mod_path]["cache"]=torch.zeros_like(cov_stats_per_layer[mod_path]["C"])
    print(" All covariance matrices computed.\n")

    all_verify_results = []
    edits = []
    edits_loc = []
    test_acc=[]
    test_match = []
    preserve_kl = []
    preserve_js = []
    test_kl = []
    test_js = []
    generalization_rates = []
    generalization_set_sizes = []
    nearest_generalization = []
    farthest_generalization = []
    heldout_edit_accuracies = []
    heldout_majority_baselines = []
    batch_distinct_labels = []
    target_leakage_rates = []
    selective_generalization_rates = []
    desired_flip_rates = []
    undesired_flip_rates = []
    if args.use_cache:
        all_opt_results=get_cache(args, None, device)#[]
    else:
        all_opt_results=[]#[]
    sample_index=0
    # for batch_idx, (batch, loc_batch) in enumerate(zip(edit_loader, loc_loader)):
    for batch_dataset in split_batch(edit_dataset, args.bs):
        batch_start_index = sample_index
        # batch  batch_size  Data 
        opt_results = []
        single_graph_list = []  #  batch_one
        single_edit_idx_list = []  #  edit_idx
        # 
        # batch_loader = DataLoader(batch_dataset, batch_size=args.bs, shuffle=False)
        # batch_one=next(iter(batch_loader)).to(device)
        if args.edit_setting=="batch":
            model.load_state_dict(clean_state_dict)#batchbatch

        for sample in batch_dataset:#
            sample_loader = DataLoader([sample], batch_size=1, shuffle=False)
            sample_one = next(iter(sample_loader))
            sample_one = sample_one.to(device)
            target_labels = sample_one.y
            print(f"\n{'=' * 60}")
            print(f"Multi-Layer MEMIT | {sample_one.num_graphs} graphs | Layers: {num_layers}")
            print(f"Targets: {target_labels.cpu().tolist()}")
            print(f"{'=' * 60}")
            # ========== STEP 1:  delta  y_star ==========
            node_mask=get_node_mask(sample_one, strategy=args.node_strategy,p=args.node_percentage)#full,high_degree
            if args.use_cache and len(all_opt_results)==args.num_edits:#all_opt_results
                opt_result=all_opt_results[sample_index]
            else:#
                opt_result = optimize_target_delta(
                    model=model,
                    target_module=last_module,  #  
                    edit_data=sample_one,#batch
                    abs_edit_loss_stop=args.min_loss,
                    node_mask=node_mask,
                    opt_lr=5e-2
                )
                if args.use_cache:
                    all_opt_results.append(opt_result)
            sample_index=sample_index+1#
            opt_results.append(opt_result)
            single_graph_list.append(sample)  #  
            single_edit_idx_list.append(opt_result["edit_idx"])  #  


        delta = torch.cat([opt_result["delta"] for opt_result in opt_results], dim=0)
        y_clean = torch.cat([opt_result["y_clean"] for opt_result in opt_results], dim=0)
        hidden_dim = opt_results[0]["hidden_dim"]
        # edit_idx = merge_local_edit_indices([opt_result["edit_idx"] for opt_result in opt_results],batch_one.ptr,device)

        # delta = opt_result["delta"]  # [N_nodes, D]
        # y_clean = opt_result["y_clean"]  # [N_nodes, D]
        # hidden_dim = opt_result["hidden_dim"]
        # edit_idx = opt_result["edit_idx"]

        y_star = y_clean + delta  # [N_nodes, D]
        n_edit = y_star.shape[0]

        print(f" y_star optimized at {last_module}, ||delta||={delta.norm():.4f}")

        # ========== STEP 2:  +  ==========
        for layer_i, mod_path in enumerate(target_modules):
            print(f"\n--- Editing Layer {layer_i + 1}/{num_layers}: {mod_path} ---")

            C0 = cov_stats_per_layer[mod_path]["C"]  # [D, D]
            if args.ke_alg == "betaedit":
                P=cov_stats_per_layer[mod_path]["P"]

            # args.graphs_per_chunk=2
            # 
            # x1: [N_nodes, D_in]
            x1 = get_activations_by_graphs(
                get_input, model, mod_path,
                graph_list=single_graph_list,
                edit_idx_per_graph=single_edit_idx_list,
                graphs_per_chunk=min(args.batch_size,args.bs),  # 2~4
                device=device
            )

            #  
            y_current_last = get_activations_by_graphs(
                get_output, model, last_module,
                graph_list=single_graph_list,
                edit_idx_per_graph=single_edit_idx_list,
                graphs_per_chunk=min(args.batch_size,args.bs),
                device=device
            )
            # x1 = get_input(model, mod_path, batch_one, edit_idx)

            # 
            # ""
            #  y_star  R
            # y_current_last = get_output(model, last_module, batch_one, edit_idx)

            R = y_star - y_current_last  # [N_nodes, D_out]
            # R = (y_star - y_current_last)/np.sqrt((len(target_modules)-layer_i))  # [N_nodes, D_out]


            # M = X1^T @ X1 + *C0 + *I
            input_dim = x1.shape[1]
            # M = x1.T @ x1 + (len(target_modules)-layer_i)*args.lamb * C0 + damp * torch.eye(input_dim, device=device)
            if args.ke_alg == "betaedit":
                if args.edit_setting=="batch":
                    M=(x1.T @ x1 + args.mu1 * C0)@P + args.mu2 * torch.eye(input_dim, device=device)
                else:
                    cache=cov_stats_per_layer[mod_path]["cache"]#
                    M=(x1.T @ x1 + cache+args.mu1 * C0)@P + args.mu2 * torch.eye(input_dim, device=device)
                    #
                    cov_stats_per_layer[mod_path]["cache"]=cache+x1.T @ x1

                RX1 = R.T @ x1@P  # [D_out, D_in]
            else:
                if args.edit_setting=="batch":
                    M = x1.T @ x1 + args.lamb * C0 + damp * torch.eye(input_dim, device=device)
                else:
                    cache=cov_stats_per_layer[mod_path]["cache"]
                    M = x1.T @ x1 + cache+ args.lamb * C0 + damp * torch.eye(input_dim, device=device)
                    #
                    cov_stats_per_layer[mod_path]["cache"]=cache+x1.T @ x1
                # W = R^T @ X1 @ M^{-1}
                RX1 = R.T @ x1  # [D_out, D_in]

            delta_W = torch.linalg.solve(M.T, RX1.T).T  # [D_out, D_in]

            recon_err = (R.T).norm(dim=0).mean().item()
            print(f"  ||R|| (residual to correct): {recon_err:.6f}")
            # 
            recon_err = (delta_W @ x1.T - R.T).norm(dim=0).mean().item()
            print(f"  Reconstruction error: {recon_err:.6f}")
            # 
            target_linear = nethook.get_module(model, mod_path+".attn.out_proj" if edit_attn else mod_path)
            orig_norm = target_linear.weight.data.norm()
            target_linear.weight.data += delta_W
            new_norm = target_linear.weight.data.norm()

            print(f"    ||W||: {orig_norm:.4f}  {new_norm:.4f}, ||W||={delta_W.norm():.4f}")

            #  
            #  get_output / get_input_activation 
            # ""

        # ========== STEP 3:  ==========
        if args.edit_setting=="batch":
            batch_loader_ = DataLoader(batch_dataset, batch_size=args.batch_size, shuffle=False)
            results = eval_edit(
                model, batch_loader_, loc_loader, test_loader,
                preserve_reference_probs, test_reference_probs
            )
            if args.bs == 1:
                generalization = evaluate_same_label_generalization(
                    model=model,
                    edit_dataset=edit_dataset,
                    target_label=int(batch_dataset[0].y.item()),
                    excluded_indices=[batch_start_index],
                    batch_size=args.batch_size,
                    device=device,
                )
                if generalization["rate"] is None:
                    print(" Generalization: skipped (no other edit sample has this target label)")
                else:
                    generalization_rates.append(generalization["rate"])
                    generalization_set_sizes.append(generalization["total"])
                    print(
                        f" Generalization: {generalization['correct']}/"
                        f"{generalization['total']} ({generalization['rate']:.4f})"
                    )
                    distance_generalization = evaluate_nearest_farthest_generalization(
                        model, edit_dataset, int(batch_dataset[0].y.item()),
                        similarity_neighbors[batch_start_index], device
                    )
                    nearest_generalization.append(distance_generalization["nearest_correct"])
                    farthest_generalization.append(distance_generalization["farthest_correct"])
                    print(
                        f"   Nearest: {int(distance_generalization['nearest_correct'])} "
                        f"(cos={distance_generalization['nearest_similarity']:.4f}) | "
                        f"Farthest: {int(distance_generalization['farthest_correct'])} "
                        f"(cos={distance_generalization['farthest_similarity']:.4f})"
                    )
        else:#
            pre_dataset=edit_dataset[:sample_index]#batch_dataset
            batch_loader_ = DataLoader(pre_dataset, batch_size=args.batch_size, shuffle=False)
            results = eval_edit(
                model, batch_loader_, loc_loader, test_loader,
                preserve_reference_probs, test_reference_probs
            )
        if args.heldout_edit_eval and args.edit_setting == "batch":
            heldout = evaluate_heldout_edit_accuracy(
                model, edit_dataset, range(batch_start_index, sample_index),
                args.batch_size, device
            )
            heldout_edit_accuracies.append(heldout["accuracy"])
            heldout_majority_baselines.append(heldout["majority_baseline"])
            distinct = len({int(sample.y.item()) for sample in batch_dataset})
            batch_distinct_labels.append(distinct)
            print(f" Held-out edit accuracy: {heldout['correct']}/{heldout['total']} "
                  f"({heldout['accuracy']:.4f}), majority={heldout['majority_baseline']:.4f}, "
                  f"batch labels={distinct}")

        if args.edit_setting == "batch" and args.bs == 1:
            selective = evaluate_selective_generalization(
                model, edit_dataset, batch_start_index, int(batch_dataset[0].y.item()),
                loc_dataset, args.batch_size, device
            )
            target_leakage_rates.append(selective["target_leakage_fpr"])
            selective_generalization_rates.append(selective["selective_generalization"])
            if selective["desired_flip_rate"] is not None:
                desired_flip_rates.append(selective["desired_flip_rate"])
            if selective["undesired_flip_rate"] is not None:
                undesired_flip_rates.append(selective["undesired_flip_rate"])
            desired_text = "N/A" if selective["desired_flip_rate"] is None else f"{selective['desired_flip_rate']:.4f}"
            undesired_text = "N/A" if selective["undesired_flip_rate"] is None else f"{selective['undesired_flip_rate']:.4f}"
            print(f" Selective generalization: TPR={selective['same_target_tpr']:.4f}, "
                  f"FPR={selective['target_leakage_fpr']:.4f}, "
                  f"TPR-FPR={selective['selective_generalization']:.4f}, "
                  f"desired/undesired flips={desired_text}/{undesired_text}")

        print(f"\n Edit Success Rate: {results['edit_success']:.4f}")
        print(f"  Preserve Rate: {results['preserve_acc']}")
        edits.append(results["edit_success"])
        edits_loc.append(results["preserve_match_rate"])
        test_acc.append(results["test_acc"])
        test_match.append(results["test_match_rate"])
        preserve_kl.append(results["preserve_kl_div"])
        preserve_js.append(results["preserve_js_div"])
        test_kl.append(results["test_kl_div"])
        test_js.append(results["test_js_div"])

    if args.use_cache:
        cache_v(args,all_opt_results,device)#

    print(f"\n{'=' * 60}")
    summary = {
        "edit_success": float(np.mean(edits)),
        "preserve_rate": float(np.mean(edits_loc)),
        "test_acc": float(np.mean(test_acc)),
        "test_match_rate": float(np.mean(test_match)),
        "preserve_kl_div": float(np.mean(preserve_kl)),
        "preserve_js_div": float(np.mean(preserve_js)),
        "test_kl_div": float(np.mean(test_kl)),
        "test_js_div": float(np.mean(test_js)),
        "edit_success_std": float(np.std(edits)),
        "preserve_rate_std": float(np.std(edits_loc)),
        "test_acc_std": float(np.std(test_acc)),
        "test_match_rate_std": float(np.std(test_match)),
        "preserve_kl_div_std": float(np.std(preserve_kl)),
        "preserve_js_div_std": float(np.std(preserve_js)),
        "test_kl_div_std": float(np.std(test_kl)),
        "test_js_div_std": float(np.std(test_js)),
        "generalization_rate": float(np.mean(generalization_rates)) if generalization_rates else None,
        "generalization_rate_std": float(np.std(generalization_rates)) if generalization_rates else None,
        "generalization_valid_edits": len(generalization_rates),
        "generalization_set_size_mean": float(np.mean(generalization_set_sizes)) if generalization_set_sizes else 0.0,
        "nearest_generalization_rate": float(np.mean(nearest_generalization)) if nearest_generalization else None,
        "nearest_generalization_rate_std": float(np.std(nearest_generalization)) if nearest_generalization else None,
        "farthest_generalization_rate": float(np.mean(farthest_generalization)) if farthest_generalization else None,
        "farthest_generalization_rate_std": float(np.std(farthest_generalization)) if farthest_generalization else None,
        "heldout_edit_accuracy": float(np.mean(heldout_edit_accuracies)) if heldout_edit_accuracies else None,
        "heldout_edit_accuracy_std": float(np.std(heldout_edit_accuracies)) if heldout_edit_accuracies else None,
        "heldout_majority_baseline": float(np.mean(heldout_majority_baselines)) if heldout_majority_baselines else None,
        "batch_distinct_labels_mean": float(np.mean(batch_distinct_labels)) if batch_distinct_labels else None,
        "batch_distinct_labels_min": int(np.min(batch_distinct_labels)) if batch_distinct_labels else None,
        "target_leakage_rate": float(np.mean(target_leakage_rates)) if target_leakage_rates else None,
        "target_leakage_rate_std": float(np.std(target_leakage_rates)) if target_leakage_rates else None,
        "selective_generalization": float(np.mean(selective_generalization_rates)) if selective_generalization_rates else None,
        "selective_generalization_std": float(np.std(selective_generalization_rates)) if selective_generalization_rates else None,
        "desired_flip_rate": float(np.mean(desired_flip_rates)) if desired_flip_rates else None,
        "desired_flip_rate_std": float(np.std(desired_flip_rates)) if desired_flip_rates else None,
        "undesired_flip_rate": float(np.mean(undesired_flip_rates)) if undesired_flip_rates else None,
        "undesired_flip_rate_std": float(np.std(undesired_flip_rates)) if undesired_flip_rates else None,
    }
    print(f"  Avg Edit Success:    {summary['edit_success']:.4f}")
    print(f"  Avg Preserve Rate:  {summary['preserve_rate']:.4f}")
    print(f"  Avg Test Acc:  {summary['test_acc']:.4f}")
    print(f"  Avg Test Match Rate: {summary['test_match_rate']:.4f}")
    if summary["generalization_rate"] is not None:
        print(f"  Avg Generalization:  {summary['generalization_rate']:.4f}  {summary['generalization_rate_std']:.4f}")
        print(f"  Nearest Generalization: {summary['nearest_generalization_rate']:.4f}  {summary['nearest_generalization_rate_std']:.4f}")
        print(f"  Farthest Generalization: {summary['farthest_generalization_rate']:.4f}  {summary['farthest_generalization_rate_std']:.4f}")
    if summary["heldout_edit_accuracy"] is not None:
        print(f"  Held-out Edit Accuracy: {summary['heldout_edit_accuracy']:.4f}  {summary['heldout_edit_accuracy_std']:.4f}")
        print(f"  Held-out Majority Baseline: {summary['heldout_majority_baseline']:.4f}")
        print(f"  Batch Distinct Labels: mean={summary['batch_distinct_labels_mean']:.2f}, min={summary['batch_distinct_labels_min']}")
    if summary["selective_generalization"] is not None:
        print(f"  Target Leakage FPR: {summary['target_leakage_rate']:.4f}  {summary['target_leakage_rate_std']:.4f}")
        print(f"  Selective Generalization: {summary['selective_generalization']:.4f}  {summary['selective_generalization_std']:.4f}")
        desired_summary = "N/A" if summary["desired_flip_rate"] is None else f"{summary['desired_flip_rate']:.4f}"
        undesired_summary = "N/A" if summary["undesired_flip_rate"] is None else f"{summary['undesired_flip_rate']:.4f}"
        print(f"  Desired / Undesired Flip: {desired_summary} / {undesired_summary}")
    print(f"  Avg Preserve KL / JS: {summary['preserve_kl_div']:.6f} / {summary['preserve_js_div']:.6f}")
    print(f"  Avg Test KL / JS: {summary['test_kl_div']:.6f} / {summary['test_js_div']:.6f}")
    print(f"{'=' * 60}")

    if args.edit_setting=="seq":
        res={}
        res["edit_success"]=edits
        res["preserve_acc"]=edits_loc
        res["test_acc"]=test_acc
        res["test_match_rate"] = test_match
        res["preserve_kl_div"] = preserve_kl
        res["preserve_js_div"] = preserve_js
        res["test_kl_div"] = test_kl
        res["test_js_div"] = test_js
        torch.save(res,args.result_dir+"/{}-{}-{}{}.pt".format(args.dataset,"seq",args.method,args.pretrain_path))
    return summary


def eval_edit(
        model: torch.nn.Module,
        edit_loader,
        preserve_loader,
        test_loader,
        preserve_reference_probs,
        test_reference_probs,
        device: torch.device = None,
) -> Dict[str, float]:
    """
    
      1. Edit Success: 
      2. Preserve Acc: 

    Args:
        model: 
        edit_batch:  ( .y )
        preserve_loader:  DataLoader ( batch  .y )
        device: 

    Returns:
         edit_success, preserve_acc, forget_rate 
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    results = {}

    # ==================== 1.  ====================
    print(" Evaluating edit success...")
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
    print(f"   Edit Success: {edit_correct}/{edit_total} ({edit_success:.4f})")

    # ==================== 2. Locality ====================
    print(" Evaluating preserve set (locality)...")
    preserve_correct = 0
    preserve_total = 0

    with torch.no_grad():
        for pre_batch in preserve_loader:
            pre_out = model(pre_batch.to(device))
            pre_preds = pre_out.argmax(dim=-1)
            preserve_correct += (pre_preds == pre_batch.y.to(device)).sum().item()
            preserve_total += pre_batch.y.size(0)

    preserve_acc = preserve_correct / preserve_total if preserve_total > 0 else 0.0
    # Forget Rate = 1 - Preserve Acc/
    forget_rate = 1.0 - preserve_acc

    results["preserve_acc"] = preserve_acc
    results["preserve_correct"] = preserve_correct
    results["preserve_total"] = preserve_total
    preserve_drift = evaluate_prediction_drift(model, preserve_loader, preserve_reference_probs, device)
    results["preserve_match_rate"] = preserve_drift["match_rate"]
    results["preserve_kl_div"] = preserve_drift["kl_div"]
    results["preserve_js_div"] = preserve_drift["js_div"]
    print(f"   Preserve Acc: {preserve_correct}/{preserve_total} ({preserve_acc:.4f})")
    print(f"   Forget Rate: {forget_rate:.4f}")
    print(f"  Distribution drift  KL: {results['preserve_kl_div']:.6f}, JS: {results['preserve_js_div']:.6f}")

    # ==================== 2. Locality ====================
    print(" Evaluating test set...")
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
    test_drift = evaluate_prediction_drift(model, test_loader, test_reference_probs, device)
    results["test_match_rate"] = test_drift["match_rate"]
    results["test_kl_div"] = test_drift["kl_div"]
    results["test_js_div"] = test_drift["js_div"]
    print(f"   test Acc: {test_correct}/{test_total} ({test_acc:.4f})")
    print(f"  Test Match Rate: {results['test_match_rate']:.4f}")
    print(f"  Distribution drift  KL: {results['test_kl_div']:.6f}, JS: {results['test_js_div']:.6f}")

    return results