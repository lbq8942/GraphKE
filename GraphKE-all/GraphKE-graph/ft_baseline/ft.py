import copy
import math
import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional
import nethook
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset
import random
import torch_geometric
import os
from .lora import inject_lora,merge_and_unload_lora
from locality_metrics import (
    collect_prediction_distributions,
    evaluate_prediction_drift,
    evaluate_same_label_generalization,
    build_same_label_similarity_neighbors,
    evaluate_nearest_farthest_generalization,
    evaluate_heldout_edit_accuracy,
    evaluate_selective_generalization,
)

def set_seed(seed=42):
    """"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # GPU

    # 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch_geometric.seed_everything(seed)
    # Python
    os.environ['PYTHONHASHSEED'] = str(seed)

    print(f": {seed}")


def apply_ft(
        args,
        model: torch.nn.Module,
        edit_dataset,
        loc_dataset,
        test_dataset,
        ft_epochs: int = 1000,  # Batch
        device: Optional[torch.device] = None,
        early_stop_patience: int = 50,
        loss_threshold: float = 0.15,
        min_epochs: int = 5,
) -> dict:
    """
    Fine-Tuning Baseline for Knowledge Editing.
    Batch(args.bs) + Batch(train_bs)
    """
    set_seed(args.seed)#dataloader
    mode=args.ft_mode
    ft_lr=args.ft_lr
    weight_decay=args.ft_wd
    assert mode in ("partial", "full","lora"), f"Unknown mode: {mode}"
    if device is None:
        device = next(model.parameters()).device
    train_bs=args.batch_size
    # Batch
    clean_state_dict = copy.deepcopy(model.state_dict())
    lora_injected_modules = []
    # Loc loader 
    loc_loader = DataLoader(loc_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    preserve_reference_probs = collect_prediction_distributions(model, loc_loader)
    test_reference_probs = collect_prediction_distributions(model, test_loader)

    all_edit_success = []
    all_preserve_correct = []
    edits=[]
    edits_loc=[]
    test_acc=[]
    test_match=[]
    preserve_kl=[]
    preserve_js=[]
    test_kl=[]
    test_js=[]
    generalization_rates=[]
    generalization_set_sizes=[]
    nearest_generalization=[]
    farthest_generalization=[]
    heldout_edit_accuracies=[]
    heldout_majority_baselines=[]
    batch_distinct_labels=[]
    target_leakage_rates=[]
    selective_generalization_rates=[]
    desired_flip_rates=[]
    undesired_flip_rates=[]

    # ========== 1.  args.bs  edit_dataset ==========
    total_samples = len(edit_dataset)
    logical_bs = args.bs
    num_logical_batches = math.ceil(total_samples / logical_bs)
    target_modules = getattr(args, 'target_modules', None)
    similarity_neighbors = None
    if args.edit_setting == "batch" and logical_bs == 1:
        print(f" Caching clean representations from {target_modules[0]}...")
        similarity_neighbors = build_same_label_similarity_neighbors(
            model, edit_dataset, target_modules[0], args.batch_size, device
        )
    if mode == "partial" or mode=="lora":
        # ft_lr = 1e-2
        assert target_modules is not None and len(target_modules) > 0, \
            "target_modules must be provided when mode='partial' or mode='lora'"

    for lb_idx in range(num_logical_batches):
        start_idx = lb_idx * logical_bs
        end_idx = min(start_idx + logical_bs, total_samples)

        # Batch
        current_subset = Subset(edit_dataset, range(start_idx, end_idx))
        current_n_graphs = len(current_subset)

        # Batch DataLoader
        train_loader = DataLoader(
            current_subset,
            batch_size=train_bs,
            shuffle=True,  # shuffle
            drop_last=False
        )

        # Batchshuffle
        eval_batch = next(iter(DataLoader(current_subset, batch_size=current_n_graphs, shuffle=False)))
        eval_batch = eval_batch.to(device)
        target_labels = eval_batch.y

        print(f"\n{'=' * 60}")
        print(f"FT Baseline [{mode.upper()}] | Logical Batch {lb_idx + 1}/{num_logical_batches} "
              f"| Samples: {current_n_graphs} | Train BS: {train_bs}")
        print(f"Targets: {target_labels.cpu().tolist()}")
        print(f"{'=' * 60}")

        if mode == "lora" and lora_injected_modules:
            merge_and_unload_lora(model, target_modules)
            lora_injected_modules = []

        # ========== 2.  ==========
        if args.edit_setting == "batch":#
            model.load_state_dict(clean_state_dict)
        model.train()
        # if args.ft_mode in ["partial", "lora"] and "proj" in args.edit_modules and args.bs==1:
        #     model.eval()#the training of batch size of 1 will not be effective because batch size 1 cause batch norm in FNN fail.
        # target_layers_for_partial_lora = [mod_path[:8] for mod_path in target_modules]
        # ========== 3.  ==========
        if mode == "partial":
            for param in model.parameters():
                param.requires_grad = False
            # for name, param in model.named_parameters():
            #     #  target_layers 
            #     if any(name.startswith(layer) for layer in target_layers_for_partial_lora):
            #         param.requires_grad = True
            #     else:
            #         param.requires_grad = False
            trainable_params = []
            for mod_path in target_modules:
                module = nethook.get_module(model, mod_path)
                for name, param in module.named_parameters():
                    if 'weight' in name:  # 
                        param.requires_grad = True
                        trainable_params.append(param)
                    else:
                        param.requires_grad = False  # bias 
            print(f" Partial FT: {len(trainable_params)} params unfrozen "
                  f"({sum(p.numel() for p in trainable_params):,} elements)")
        elif mode == "lora":
            assert target_modules is not None and len(target_modules) > 0, \
                "target_modules must be provided when mode='lora'"
            lora_rank = getattr(args, 'lora_rank', 8)
            lora_alpha = getattr(args, 'lora_alpha', 16.0)

            # 
            for param in model.parameters():
                param.requires_grad = False

            # LoRALoRAA/Brequires_grad=True
            lora_injected_modules = inject_lora(model, target_modules,
                                                rank=lora_rank, alpha=lora_alpha)
            lora_param_count = sum(p.numel() for m in lora_injected_modules
                                   for p in m.parameters() if p.requires_grad)
            print(f" LoRA Injected: {len(lora_injected_modules)} modules | "
                  f"Rank={lora_rank} Alpha={lora_alpha} | "
                  f"{lora_param_count:,} trainable params")
        else:
            for param in model.parameters():
                param.requires_grad = True
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f" Full FT: {total_params:,} params trainable")

        #   list
        # trainable_params = [p for p in model.parameters() if p.requires_grad]
        # print(f" Optimizer receives {len(trainable_params)} trainable params")
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=ft_lr,
            weight_decay=weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        # ========== 4.  (Batch + Early Stopping) ==========
        best_loss = float("inf")
        best_state_dict = None
        epochs_no_improve = 0
        stop_reason = ""
        actual_epochs = 0

        for epoch in range(ft_epochs):
            epoch_losses = []

            # BatchBatch
            for mini_batch in train_loader:
                mini_batch = mini_batch.to(device)
                mini_labels = mini_batch.y

                optimizer.zero_grad()
                out = model(mini_batch)

                #  Graph-level pooling 
                if out.dim() == 2 and mini_labels.dim() == 1 and out.shape[0] != mini_labels.shape[0]:
                    from torch_geometric.utils import to_dense_batch
                    dense_out, mask = to_dense_batch(out, mini_batch.batch)
                    graph_out = dense_out.sum(dim=1) / mask.sum(dim=1, keepdim=True)
                    loss = criterion(graph_out, mini_labels)
                else:
                    loss = criterion(out, mini_labels)

                loss_=loss

                # l2_norm = sum(p.pow(2).sum() for p in trainable_params)#weight_decay
                # reg_loss = weight_decay * 0.5 * l2_norm
                # loss_=loss_+reg_loss

                loss_.backward()

                # if epoch % 20 == 0:
                #     print(f"  CE Loss: {ce_loss:.6f} | L2 Reg: {reg_loss:.6f} | Ratio: {reg_loss / ce_loss:.4%}")


                optimizer.step()
                epoch_losses.append(loss.item())

            # epochlossBatch
            avg_epoch_loss = float(np.mean(epoch_losses))
            actual_epochs = epoch + 1

            # ---  ---
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                best_state_dict = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # ---  ---
            log_interval = 10
            if (epoch + 1) % log_interval == 0 or epoch == 0 or avg_epoch_loss < loss_threshold:
                marker = " " if epochs_no_improve == 0 else ""
                print(f"  Epoch {epoch + 1:>3}/{ft_epochs} | Avg Loss: {avg_epoch_loss:.4f} | "
                      f"Best: {best_loss:.4f} | NoImprove: {epochs_no_improve}{marker}")

            # --- Early Stopping  ---
            if epoch + 1 >= min_epochs:
                if avg_epoch_loss < loss_threshold:
                    stop_reason = f" Loss ({avg_epoch_loss:.4f}) < threshold ({loss_threshold})"
                    break
                if epochs_no_improve >= early_stop_patience:
                    stop_reason = f" Early stopping: no improvement for {early_stop_patience} epochs"
                    break
            elif epoch + 1 == ft_epochs:
                stop_reason = f" Reached max epochs ({ft_epochs})"

        # ========== 5.  ==========
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            print(f" Loaded best checkpoint | Best Loss: {best_loss:.4f} | "
                  f"Actual Epochs: {actual_epochs} | Stop: {stop_reason}")
        else:
            print(f" No valid checkpoint saved, using final weights")

        if mode == "lora" and lora_injected_modules:
            merge_and_unload_lora(model, target_modules)
            print(f" LoRA weights merged into original Linear layers")
            lora_injected_modules = []  # merge

        # ========== 6.  (Batch) ==========
        if args.edit_setting == "seq":
            current_subset = Subset(edit_dataset, range(0, end_idx))#
            # Batch DataLoader
            train_loader = DataLoader(
                current_subset,
                batch_size=train_bs,
                shuffle=True,  # shuffle
                drop_last=False
            )

        model.eval()
        with torch.no_grad():
            results = eval_edit(
                model, train_loader, loc_loader, test_loader,
                preserve_reference_probs, test_reference_probs
            )

            if args.edit_setting == "batch" and logical_bs == 1:
                generalization = evaluate_same_label_generalization(
                    model=model,
                    edit_dataset=edit_dataset,
                    target_label=int(eval_batch.y.item()),
                    excluded_indices=[start_idx],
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
                        model, edit_dataset, int(eval_batch.y.item()),
                        similarity_neighbors[start_idx], device
                    )
                    nearest_generalization.append(distance_generalization["nearest_correct"])
                    farthest_generalization.append(distance_generalization["farthest_correct"])
                    print(
                        f"   Nearest: {int(distance_generalization['nearest_correct'])} "
                        f"(cos={distance_generalization['nearest_similarity']:.4f}) | "
                        f"Farthest: {int(distance_generalization['farthest_correct'])} "
                        f"(cos={distance_generalization['farthest_similarity']:.4f})"
                    )

        if args.heldout_edit_eval and args.edit_setting == "batch":
            heldout = evaluate_heldout_edit_accuracy(
                model, edit_dataset, range(start_idx, end_idx), args.batch_size, device
            )
            heldout_edit_accuracies.append(heldout["accuracy"])
            heldout_majority_baselines.append(heldout["majority_baseline"])
            distinct = len(set(int(y) for y in eval_batch.y.detach().cpu().tolist()))
            batch_distinct_labels.append(distinct)
            print(f" Held-out edit accuracy: {heldout['correct']}/{heldout['total']} "
                  f"({heldout['accuracy']:.4f}), majority={heldout['majority_baseline']:.4f}, "
                  f"batch labels={distinct}")

        if args.edit_setting == "batch" and logical_bs == 1:
            selective = evaluate_selective_generalization(
                model, edit_dataset, start_idx, int(eval_batch.y.item()),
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
    print(summary)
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
        torch.save(res,args.result_dir+"/{}-{}-{}-{}{}.pt".format(args.dataset,"seq",args.method,args.ft_mode,args.pretrain_path))
    return summary

def eval_edit(
        model: torch.nn.Module,
        edit_loader,          #  edit_batch  edit_loader (DataLoader)
        preserve_loader,
        test_loader,
        preserve_reference_probs,
        test_reference_probs,
        device: torch.device = None,
):
    """
    Batch
      1. Edit Success: 
      2. Preserve Acc: 

    Args:
        model: 
        edit_loader:  DataLoader (batch, shuffle=False)
        preserve_loader:  DataLoader
        device: 
    Returns:
        dict with edit_success, preserve_acc, forget_rate 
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
        for batch in edit_loader:
            batch = batch.to(device)
            out = model(batch)

            #  Graph-level pooling 
            if out.dim() == 2 and batch.y.dim() == 1 and out.shape[0] != batch.y.shape[0]:
                from torch_geometric.utils import to_dense_batch
                dense_out, mask = to_dense_batch(out, batch.batch)
                out = dense_out.sum(dim=1) / mask.sum(dim=1, keepdim=True)

            preds = out.argmax(dim=-1)
            edit_correct += (preds == batch.y).sum().item()
            edit_total += batch.y.size(0)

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
            pre_batch = pre_batch.to(device)
            pre_out = model(pre_batch)

            #  pooling 
            if pre_out.dim() == 2 and pre_batch.y.dim() == 1 and pre_out.shape[0] != pre_batch.y.shape[0]:
                from torch_geometric.utils import to_dense_batch
                dense_out, mask = to_dense_batch(pre_out, pre_batch.batch)
                pre_out = dense_out.sum(dim=1) / mask.sum(dim=1, keepdim=True)

            pre_preds = pre_out.argmax(dim=-1)
            preserve_correct += (pre_preds == pre_batch.y).sum().item()
            preserve_total += pre_batch.y.size(0)

    preserve_acc = preserve_correct / preserve_total if preserve_total > 0 else 0.0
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
    print(" Evaluating test set (locality)...")
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for pre_batch in test_loader:
            pre_batch = pre_batch.to(device)
            pre_out = model(pre_batch)

            #  pooling 
            if pre_out.dim() == 2 and pre_batch.y.dim() == 1 and pre_out.shape[0] != pre_batch.y.shape[0]:
                from torch_geometric.utils import to_dense_batch
                dense_out, mask = to_dense_batch(pre_out, pre_batch.batch)
                pre_out = dense_out.sum(dim=1) / mask.sum(dim=1, keepdim=True)

            pre_preds = pre_out.argmax(dim=-1)
            test_correct += (pre_preds == pre_batch.y).sum().item()
            test_total += pre_batch.y.size(0)

    test_acc = test_correct / test_total if test_total > 0 else 0.0
    # forget_rate = 1.0 - test_acc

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
    # print(f"   Forget Rate: {forget_rate:.4f}")


    return results