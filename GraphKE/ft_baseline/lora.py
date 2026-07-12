import torch
import torch.nn as nn
import math

def get_module(model, name):
    for n, m in model.named_modules():
        if n == name:
            return m
    raise LookupError(name)

def get_parent_and_name(model, path):
    parts = path.rsplit('.', 1)
    if len(parts) == 1:
        return model, parts[0]
    parent = get_module(model, parts[0])
    return parent, parts[1]

class LoRALinear(nn.Module):

    def __init__(self, original_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.original = original_linear
        in_f, out_f = original_linear.in_features, original_linear.out_features

        self.lora_A = nn.Parameter(torch.empty(in_f, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
        self.scaling = alpha / rank

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):

        return self.original(x) + (x @ self.lora_A @ self.lora_B) * self.scaling

def inject_lora(model, target_modules, rank=8, alpha=16.0):

    injected = []
    device=next(model.parameters()).device
    for mod_path in target_modules:
        parent, name = get_parent_and_name(model, mod_path)
        child = getattr(parent, name)
        if isinstance(child, nn.Linear):
            lora_wrap = LoRALinear(child, rank=rank, alpha=alpha).to(device)
            setattr(parent, name, lora_wrap)
            injected.append(lora_wrap)
        else:
            print(f"⚠️ Skip {mod_path}: not nn.Linear ({type(child).__name__})")
    return injected

def merge_and_unload_lora(model, target_modules):

    for mod_path in target_modules:
        parent, name = get_parent_and_name(model, mod_path)
        wrap = getattr(parent, name)
        if isinstance(wrap, LoRALinear):

            delta_w = (wrap.lora_B.T @ wrap.lora_A.T) * wrap.scaling
            wrap.original.weight.data += delta_w

            setattr(parent, name, wrap.original)