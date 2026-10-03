import torch
import nethook
from typing import Optional


@torch.no_grad()
def compute_covariance(
    model: torch.nn.Module,
    target_module: str,
    pretrain_loader,
    # device: str = "cuda",
    save_path: Optional[str] = None,
) -> dict:
    """
     C = E[X0 @ X0^T]
    

    Returns:
        stats: dict with keys 'C' [D, D], 'n_samples', 'hidden_dim'
    """
    model.eval()
    device=next(model.parameters()).device


    hidden_dim = None
    C = None
    n_total = 0

    for batch_idx, data in enumerate(pretrain_loader):
        data = data.to(device)

        with nethook.TraceDict(
            module=model,
            layers=[target_module],
            retain_input=True,
            retain_output=False,
        ) as tr:
            _ = model(data)

        x0 = tr[target_module].input  # [N_b, D]

        if C is None:
            hidden_dim = x0.shape[-1]
            C = torch.zeros(hidden_dim, hidden_dim, device=device)

        C += x0.T @ x0
        n_total += x0.shape[0]

        if batch_idx % 20 == 0:
            print(f"  Cov batch {batch_idx} | {n_total} samples accumulated")

    C /= n_total

    stats = {
        "C": C,              #  CPU 
        "n_samples": n_total,
        "hidden_dim": hidden_dim,
        "target_module": target_module,
    }

    print(f" Covariance computed: {n_total} samples, dim={hidden_dim}, ||C||={C.norm():.2f}")

    # if save_path:#
    #     torch.save(stats, save_path)
    #     print(f"   Saved to {save_path}")

    return stats
