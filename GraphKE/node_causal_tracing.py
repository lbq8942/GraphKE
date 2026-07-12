import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from torch_geometric.utils import to_dense_batch, degree
from torch_geometric.nn.attention import PerformerAttention

NOISE_RATIO = 0.8  
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOISE_STD = 2.0

class NodeTracingGPSConv(nn.Module):

    def __init__(self, original_gps_conv):
        super().__init__()
        self.gps = original_gps_conv

        self._recording = False
        self._recorded_node_states: Optional[torch.Tensor] = None  
        self._restore_node_states: Optional[torch.Tensor] = None  

    def set_restore(self, states: Optional[torch.Tensor]):
        self._restore_node_states = states

    def clear_restore(self):
        self._restore_node_states = None

    def forward(self, x, edge_index, batch=None, **kwargs):
        gps = self.gps
        hs = []

        if gps.conv is not None:
            h = gps.conv(x, edge_index, **kwargs)
            h = F.dropout(h, p=gps.dropout, training=gps.training)
            h = h + x
            if gps.norm1 is not None:
                h = gps.norm1(h, batch=batch) if gps.norm_with_batch else gps.norm1(h)
            hs.append(h)

        h_dense, mask = to_dense_batch(x, batch)
        if isinstance(gps.attn, nn.MultiheadAttention):
            h_dense, _ = gps.attn(h_dense, h_dense, h_dense,
                                  key_padding_mask=~mask, need_weights=False)
        elif isinstance(gps.attn, PerformerAttention):
            h_dense = gps.attn(h_dense, mask=mask)
        else:
            raise ValueError(f"Unsupported attn type: {type(gps.attn)}")
        h_attn = h_dense[mask]

        h = h_attn
        h = F.dropout(h, p=gps.dropout, training=gps.training)
        h = h + x
        if gps.norm2 is not None:
            h = gps.norm2(h, batch=batch) if gps.norm_with_batch else gps.norm2(h)
        hs.append(h)

        out = sum(hs)  

        if self._recording:
            self._recorded_node_states = out.detach().clone()

        if self._restore_node_states is not None:

            out = out.clone()
            restore_mask = (self._restore_node_states != 0).any(dim=-1)
            out[restore_mask] = self._restore_node_states[restore_mask]

        up_out = gps.mlp[0](out)
        mlp_mid = gps.mlp[1](up_out)
        mlp_mid = gps.mlp[2](mlp_mid)
        down_out = gps.mlp[3](mlp_mid)
        mlp_out = gps.mlp[4](down_out)

        out = out + mlp_out
        if gps.norm3 is not None:
            out = gps.norm3(out, batch=batch) if gps.norm_with_batch else gps.norm3(out)

        return out

class NodeCausalTracer:
    def __init__(self, model, num_layers: int):
        self.num_layers = num_layers
        self.device = DEVICE
        self.model = model.to(self.device)
        self.model.eval()

        self.original_gps_convs = []
        self.tracing_wrappers = []

        for i in range(num_layers):
            original_conv = self.model.layers[i].gps_conv
            self.original_gps_convs.append(original_conv)
            wrapper = NodeTracingGPSConv(original_conv)
            self.tracing_wrappers.append(wrapper)
            self.model.layers[i].gps_conv = wrapper

    def restore_model(self):
        for i in range(self.num_layers):
            self.model.layers[i].gps_conv = self.original_gps_convs[i]
        self.tracing_wrappers.clear()
        self.original_gps_convs.clear()

    @torch.no_grad()
    def _collect_clean_node_states(self, data) -> List[torch.Tensor]:

        for w in self.tracing_wrappers:
            w._recording = True
            w._recorded_node_states = None

        _ = self.model(data)

        states = [w._recorded_node_states for w in self.tracing_wrappers]
        for w in self.tracing_wrappers:
            w._recording = False
            w._recorded_node_states = None
        return states

    def _add_noise(self, data):
        noisy_data = data.clone()
        mask = torch.rand_like(noisy_data.x) < NOISE_RATIO
        noisy_data.x[mask] = 0.0
        return noisy_data

    @torch.no_grad()
    def trace(self, sample) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sample = sample.to(self.device)
        target_label = sample.y.item()
        num_nodes = sample.x.size(0)

        clean_states = self._collect_clean_node_states(sample)
        clean_logits = self.model(sample)
        p_clean = F.softmax(clean_logits, dim=-1).squeeze(0)[target_label].item()

        last_layer_states = clean_states[-1]  

        if hasattr(self.model, 'pool') or hasattr(self.model, 'readout'):
            pool_fn = getattr(self.model, 'pool', None) or getattr(self.model, 'readout')
            graph_repr = pool_fn(last_layer_states, sample.batch)  
        else:

            graph_repr = last_layer_states.mean(dim=0, keepdim=True)  

        semantic_align = F.cosine_similarity(
            last_layer_states, graph_repr.expand_as(last_layer_states), dim=-1
        ).cpu().numpy()  

        noisy_sample = self._add_noise(sample)
        p_noisy = F.softmax(self.model(noisy_sample), dim=-1).squeeze(0)[target_label].item()

        print(f"[NodeTrace] Clean P={p_clean:.4f} | Noisy P={p_noisy:.4f} | Δ={p_clean - p_noisy:.4f}")
        if p_noisy >= p_clean * 0.95:
            print("⚠️  Warning: Noise insufficient. Try increasing NOISE_STD.")

        delta_p = np.zeros(num_nodes)
        for v in range(num_nodes):
            for l_idx in range(self.num_layers):
                node_state_v = clean_states[l_idx][v:v + 1]
                full_restore = torch.zeros_like(clean_states[l_idx])
                full_restore[v] = node_state_v
                self.tracing_wrappers[l_idx].set_restore(full_restore)

            p_restore = F.softmax(
                self.model(noisy_sample), dim=-1
            ).squeeze(0)[target_label].item()
            delta_p[v] = p_restore - p_noisy

            for l_idx in range(self.num_layers):
                self.tracing_wrappers[l_idx].clear_restore()

        deg = degree(sample.edge_index[0], num_nodes=num_nodes, dtype=torch.float)
        node_degrees = deg.cpu().numpy()

        return delta_p, node_degrees, semantic_align

def plot_degree_contribution_boxplot(delta_p, node_degrees, title="Causal Contribution by Node Degree"):
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np

    df = pd.DataFrame({
        'degree': node_degrees,
        'delta_p': delta_p
    })

    df_sorted = df.sort_values('degree').reset_index(drop=True)
    n = len(df_sorted)

    group_size = n // 3
    remainder = n % 3

    if remainder == 0:
        group_sizes = [group_size, group_size, group_size]
    elif remainder == 1:
        group_sizes = [group_size, group_size, group_size + 1]
    else:  
        group_sizes = [group_size, group_size + 1, group_size + 1]

    idx1 = group_sizes[0]
    idx2 = idx1 + group_sizes[1]

    group1 = df_sorted.iloc[:idx1]  
    group2 = df_sorted.iloc[idx1:idx2]  
    group3 = df_sorted.iloc[idx2:]  

    groups = [group1, group2, group3]
    group_names = ['Small Degree\n(Low)', 'Medium Degree\n(Mid)', 'Large Degree\n(High)']

    means = [g['delta_p'].mean() for g in groups]
    stds = [g['delta_p'].std() for g in groups]
    counts = [len(g) for g in groups]
    degree_ranges = [
        f"{g['degree'].min():.0f}-{g['degree'].max():.0f}" for g in groups
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    x_pos = np.arange(len(group_names))

    bars = ax.bar(x_pos, means, yerr=stds, capsize=5,
                  color=['#2c7bb6', '#fdae61', '#d7191c'],
                  alpha=0.7, edgecolor='black', linewidth=1,
                  error_kw={'elinewidth': 2, 'ecolor': 'black', 'capthick': 2})

    for i, (bar, mean, std, count, degree_range) in enumerate(zip(bars, means, stds, counts, degree_ranges)):
        height = bar.get_height()

        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                f'{mean:.3f}\n±{std:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.text(bar.get_x() + bar.get_width() / 2., -0.05,
                f'n={count}\ndeg:{degree_range}',
                ha='center', va='top', fontsize=9, color='gray')

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

    ax.set_xlabel("Node Degree Group", fontsize=13)
    ax.set_ylabel("Average ΔP (Restore - Noisy)", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(group_names, fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2c7bb6', alpha=0.7, label=f'Small Degree (n={counts[0]})'),
        Patch(facecolor='#fdae61', alpha=0.7, label=f'Medium Degree (n={counts[1]})'),
        Patch(facecolor='#d7191c', alpha=0.7, label=f'Large Degree (n={counts[2]})')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.show()

    print(f"\n📊 Degree Group Statistics:")
    print(f"{'Group':<15} {'Degree Range':<15} {'Count':<8} {'Mean ΔP':<12} {'Std ΔP':<12}")
    print("-" * 65)
    for name, range_str, count, mean, std in zip(group_names, degree_ranges, counts, means, stds):
        print(f"{name.strip():<15} {range_str:<15} {count:<8} {mean:<12.4f} {std:<12.4f}")

def plot_node_importance_analysis(delta_p, node_degrees, semantic_align,
                                   title="Node Causal Tracing Analysis"):
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr

    fig, axes = plt.subplots(1, 3, figsize=(21, 5))

    metrics = [
        ("Node Degree", node_degrees),
        ("Semantic Alignment (cos sim)", semantic_align),
    ]

    for ax, (metric_name, metric_vals) in zip(axes[:2], metrics):
        scatter = ax.scatter(metric_vals, delta_p, c=delta_p, cmap='RdBu_r',
                             s=30, alpha=0.7, edgecolors='k', linewidths=0.3)
        ax.set_xlabel(metric_name, fontsize=12)
        ax.set_ylabel("ΔP (Restore - Noisy)", fontsize=12)
        ax.set_title(f"{title}: vs {metric_name}", fontsize=13)
        plt.colorbar(scatter, ax=ax, label="ΔP")

        if len(delta_p) > 2:
            z = np.polyfit(metric_vals, delta_p, 1)
            p_line = np.poly1d(z)
            x_sorted = np.sort(metric_vals)
            ax.plot(x_sorted, p_line(x_sorted), "r--", alpha=0.8, label="Linear Fit")

            pr, pp = pearsonr(metric_vals, delta_p)
            sr, sp = spearmanr(metric_vals, delta_p)
            stats_text = f"Pearson r={pr:.3f} (p={pp:.2e})\nSpearman ρ={sr:.3f} (p={sp:.2e})"
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax.legend(fontsize=10)

    ax3 = axes[2]
    ax3.scatter(node_degrees, semantic_align, c='steelblue', s=30, alpha=0.7, edgecolors='k', linewidths=0.3)
    ax3.set_xlabel("Node Degree", fontsize=12)
    ax3.set_ylabel("Semantic Alignment", fontsize=12)
    ax3.set_title("Degree vs Semantic Alignment", fontsize=13)
    if len(node_degrees) > 2:
        pr3, pp3 = spearmanr(node_degrees, semantic_align)
        ax3.text(0.05, 0.95, f"Spearman ρ={pr3:.3f}\n(p={pp3:.2e})",
                 transform=ax3.transAxes, fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.show()

def node_causal_tracing_main(model, sample, num_layers):
    tracer = None
    try:
        tracer = NodeCausalTracer(model, num_layers=num_layers)

        delta_p, node_degrees, semantic_align = tracer.trace(sample)

        top_k = min(10, len(delta_p))
        top_indices = np.argsort(delta_p)[::-1][:top_k]
        print(f"\n{'Rank':<6} {'Node':<8} {'ΔP':>10} {'Degree':>8} {'SemAlign':>10}")
        print("-" * 48)
        for rank, idx in enumerate(top_indices):
            print(f"{rank+1:<6} {idx:<8} {delta_p[idx]:>+10.4f} {node_degrees[idx]:>8.0f} {semantic_align[idx]:>10.4f}")

        plot_degree_contribution_boxplot(delta_p, node_degrees)

        print("done")

    finally:
        if tracer is not None:
            tracer.restore_model()