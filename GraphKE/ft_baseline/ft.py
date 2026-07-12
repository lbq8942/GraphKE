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

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch_geometric.seed_everything(seed)

    os.environ['PYTHONHASHSEED'] = str(seed)

def apply_ft(
        args,
        model: torch.nn.Module,
        edit_dataset,
        loc_dataset,
        test_dataset,
        ft_epochs: int = 1000,  
        device: Optional[torch.device] = None,
        early_stop_patience: int = 50,
        loss_threshold: float = 0.15,
        min_epochs: int = 5,
) -> dict:
    set_seed(args.seed)
    mode=args.ft_mode
    ft_lr=args.ft_lr
    weight_decay=args.ft_wd
    assert mode in ("partial", "full","lora"), f"Unknown mode: {mode}"
    if device is None:
        device = next(model.parameters()).device
    train_bs=args.batch_size

    clean_state_dict = copy.deepcopy(model.state_dict())
    lora_injected_modules = []

    loc_loader = DataLoader(loc_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    all_edit_success = []
    all_preserve_correct = []
    edits=[]
    edits_loc=[]
    test_acc=[]

    total_samples = len(edit_dataset)
    logical_bs = args.bs
    num_logical_batches = math.ceil(total_samples / logical_bs)
    target_modules = getattr(args, 'target_modules', None)
    if mode == "partial" or mode=="lora":

        assert target_modules is not None and len(target_modules) > 0, \
            "target_modules must be provided when mode='partial' or mode='lora'"

    for lb_idx in range(num_logical_batches):
        start_idx = lb_idx * logical_bs
        end_idx = min(start_idx + logical_bs, total_samples)

        current_subset = Subset(edit_dataset, range(start_idx, end_idx))
        current_n_graphs = len(current_subset)

        train_loader = DataLoader(
            current_subset,
            batch_size=train_bs,
            shuffle=True,  
            drop_last=False
        )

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

        if args.edit_setting == "batch":
            model.load_state_dict(clean_state_dict)
        model.train()

        if mode == "partial":
            for param in model.parameters():
                param.requires_grad = False

            trainable_params = []
            for mod_path in target_modules:
                module = nethook.get_module(model, mod_path)
                for name, param in module.named_parameters():
                    if 'weight' in name:  
                        param.requires_grad = True
                        trainable_params.append(param)
                    else:
                        param.requires_grad = False  
            print(f"🔓 Partial FT: {len(trainable_params)} params unfrozen "
                  f"({sum(p.numel() for p in trainable_params):,} elements)")
        elif mode == "lora":
            assert target_modules is not None and len(target_modules) > 0, \
                "target_modules must be provided when mode='lora'"
            lora_rank = getattr(args, 'lora_rank', 8)
            lora_alpha = getattr(args, 'lora_alpha', 16.0)

            for param in model.parameters():
                param.requires_grad = False

            lora_injected_modules = inject_lora(model, target_modules,
                                                rank=lora_rank, alpha=lora_alpha)
            lora_param_count = sum(p.numel() for m in lora_injected_modules
                                   for p in m.parameters() if p.requires_grad)
            print(f"🔧 LoRA Injected: {len(lora_injected_modules)} modules | "
                  f"Rank={lora_rank} Alpha={lora_alpha} | "
                  f"{lora_param_count:,} trainable params")
        else:
            for param in model.parameters():
                param.requires_grad = True
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"🔓 Full FT: {total_params:,} params trainable")

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=ft_lr,
            weight_decay=weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        best_loss = float("inf")
        best_state_dict = None
        epochs_no_improve = 0
        stop_reason = ""
        actual_epochs = 0

        for epoch in range(ft_epochs):
            epoch_losses = []

            for mini_batch in train_loader:
                mini_batch = mini_batch.to(device)
                mini_labels = mini_batch.y

                optimizer.zero_grad()
                out = model(mini_batch)

                if out.dim() == 2 and mini_labels.dim() == 1 and out.shape[0] != mini_labels.shape[0]:
                    from torch_geometric.utils import to_dense_batch
                    dense_out, mask = to_dense_batch(out, mini_batch.batch)
                    graph_out = dense_out.sum(dim=1) / mask.sum(dim=1, keepdim=True)
                    loss = criterion(graph_out, mini_labels)
                else:
                    loss = criterion(out, mini_labels)

                loss_=loss

                loss_.backward()

                optimizer.step()
                epoch_losses.append(loss.item())

            avg_epoch_loss = float(np.mean(epoch_losses))
            actual_epochs = epoch + 1

            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                best_state_dict = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            log_interval = 10
            if (epoch + 1) % log_interval == 0 or epoch == 0 or avg_epoch_loss < loss_threshold:
                marker = " ★" if epochs_no_improve == 0 else ""
                print(f"  Epoch {epoch + 1:>3}/{ft_epochs} | Avg Loss: {avg_epoch_loss:.4f} | "
                      f"Best: {best_loss:.4f} | NoImprove: {epochs_no_improve}{marker}")

            if epoch + 1 >= min_epochs:
                if avg_epoch_loss < loss_threshold:
                    stop_reason = f"✅ Loss ({avg_epoch_loss:.4f}) < threshold ({loss_threshold})"
                    break
                if epochs_no_improve >= early_stop_patience:
                    stop_reason = f"⏹️ Early stopping: no improvement for {early_stop_patience} epochs"
                    break
            elif epoch + 1 == ft_epochs:
                stop_reason = f"🏁 Reached max epochs ({ft_epochs})"

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            print(f"🔄 Loaded best checkpoint | Best Loss: {best_loss:.4f} | "
                  f"Actual Epochs: {actual_epochs} | Stop: {stop_reason}")
        else:
            print(f"⚠️ No valid checkpoint saved, using final weights")

        if mode == "lora" and lora_injected_modules:
            merge_and_unload_lora(model, target_modules)
            print(f"✅ LoRA weights merged into original Linear layers")
            lora_injected_modules = []  

        if args.edit_setting == "seq":
            current_subset = Subset(edit_dataset, range(0, end_idx))

            train_loader = DataLoader(
                current_subset,
                batch_size=train_bs,
                shuffle=True,  
                drop_last=False
            )

        model.eval()
        with torch.no_grad():
            results = eval_edit(model, train_loader, loc_loader,test_loader)

        print(f"\n📈 Edit Success Rate: {results['edit_success']:.4f}")
        print(f"🛡️  Preserve Rate: {results['preserve_acc']}")
        edits.append(results["edit_success"])
        edits_loc.append(results["preserve_acc"])
        test_acc.append(results["test_acc"])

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
    print(summary)
    if args.edit_setting=="seq":
        res={}
        res["edit_success"]=edits
        res["preserve_acc"]=edits_loc
        res["test_acc"]=test_acc
        torch.save(res,args.result_dir+"/{}-{}-{}-{}{}.pt".format(args.dataset,"seq",args.method,args.ft_mode,args.pretrain_path))
    return summary

def eval_edit(
        model: torch.nn.Module,
        edit_loader,          
        preserve_loader,
        test_loader,
        device: torch.device = None,
):
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    results = {}

    print("🔍 Evaluating edit success...")
    edit_correct = 0
    edit_total = 0

    with torch.no_grad():
        for batch in edit_loader:
            batch = batch.to(device)
            out = model(batch)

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
    print(f"  ✅ Edit Success: {edit_correct}/{edit_total} ({edit_success:.4f})")

    print("🛡️ Evaluating preserve set (locality)...")
    preserve_correct = 0
    preserve_total = 0

    with torch.no_grad():
        for pre_batch in preserve_loader:
            pre_batch = pre_batch.to(device)
            pre_out = model(pre_batch)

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
    print(f"  🛡️ Preserve Acc: {preserve_correct}/{preserve_total} ({preserve_acc:.4f})")
    print(f"  ⚠️ Forget Rate: {forget_rate:.4f}")

    print("🛡️ Evaluating test set (locality)...")
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for pre_batch in test_loader:
            pre_batch = pre_batch.to(device)
            pre_out = model(pre_batch)

            if pre_out.dim() == 2 and pre_batch.y.dim() == 1 and pre_out.shape[0] != pre_batch.y.shape[0]:
                from torch_geometric.utils import to_dense_batch
                dense_out, mask = to_dense_batch(pre_out, pre_batch.batch)
                pre_out = dense_out.sum(dim=1) / mask.sum(dim=1, keepdim=True)

            pre_preds = pre_out.argmax(dim=-1)
            test_correct += (pre_preds == pre_batch.y).sum().item()
            test_total += pre_batch.y.size(0)

    test_acc = test_correct / test_total if test_total > 0 else 0.0

    results["test_acc"] = test_acc
    results["test_correct"] = test_correct
    results["test_total"] = test_total
    print(f"  🛡️ test Acc: {test_correct}/{test_total} ({test_acc:.4f})")

    return results