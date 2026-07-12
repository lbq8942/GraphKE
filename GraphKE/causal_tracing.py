import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn.attention import PerformerAttention

WINDOW_SIZE = 3       
NOISE_RATIO = 0.4     
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM=False
mu,sigma=1,1

TRACED_MODULES = ['mpnn_down', 'attn', 'global_down']

results_norm=[]
results_contri=[]

class TracingGPSConv(nn.Module):

    def __init__(self, original_gps_conv):
        super().__init__()
        self.gps = original_gps_conv

        self._restore = {k: None for k in TRACED_MODULES}
        self._recording = False
        self._recorded_states = {}
        self._hook_handle = None

        if self.gps.conv is not None:
            target = self.gps.conv.nn.down_proj
            self._hook_handle = target.register_forward_hook(self._mpnn_down_hook)

    def _mpnn_down_hook(self, module, input, output):
        if self._recording:
            self._recorded_states['mpnn_down'] = output.detach().clone()

        if self._restore['mpnn_down'] is not None:
            return self._restore['mpnn_down']

        return None  

    def set_restore(self, states: Dict[str, Optional[torch.Tensor]]):
        for k, v in states.items():
            if k in self._restore:
                self._restore[k] = v

    def clear_restore(self):
        self._restore = {k: None for k in TRACED_MODULES}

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
            h_dense, _ = gps.attn(
                h_dense, h_dense, h_dense,
                key_padding_mask=~mask, need_weights=False
            )
        elif isinstance(gps.attn, PerformerAttention):
            h_dense = gps.attn(h_dense, mask=mask)
        else:
            raise ValueError(f"Unsupported attn type: {type(gps.attn)}")

        h = h_dense[mask]

        if self._recording:
            self._recorded_states['attn'] = h.detach().clone()
        if self._restore['attn'] is not None:
            h = self._restore['attn']

        h = F.dropout(h, p=gps.dropout, training=gps.training)
        h = h + x
        if gps.norm2 is not None:
            h = gps.norm2(h, batch=batch) if gps.norm_with_batch else gps.norm2(h)
        hs.append(h)

        out = sum(hs)

        up_out = gps.mlp[0](out)
        mlp_mid = gps.mlp[1](up_out)
        mlp_mid = gps.mlp[2](mlp_mid)

        down_out = gps.mlp[3](mlp_mid)
        if self._recording:
            self._recorded_states['global_down'] = down_out.detach().clone()
        if self._restore['global_down'] is not None:
            down_out = self._restore['global_down']

        mlp_out = gps.mlp[4](down_out)
        out = out + mlp_out
        if gps.norm3 is not None:
            out = gps.norm3(out, batch=batch) if gps.norm_with_batch else gps.norm3(out)

        return out

class CausalTracer:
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
            wrapper = TracingGPSConv(original_conv)
            self.tracing_wrappers.append(wrapper)
            self.model.layers[i].gps_conv = wrapper

    def restore_model(self):

        for w in self.tracing_wrappers:
            if w._hook_handle is not None:
                w._hook_handle.remove()
        for i in range(self.num_layers):
            self.model.layers[i].gps_conv = self.original_gps_convs[i]
        self.tracing_wrappers.clear()
        self.original_gps_convs.clear()

    @torch.no_grad()
    def _collect_clean_states(self, data) -> Dict[Tuple[int, str], torch.Tensor]:

        states = {}
        for w in self.tracing_wrappers:
            w._recording = True
            w._recorded_states = {}

        _ = self.model(data)

        for l_idx, w in enumerate(self.tracing_wrappers):
            for mod_name in TRACED_MODULES:
                states[(l_idx, mod_name)] = w._recorded_states[mod_name]
            w._recording = False
            w._recorded_states = {}
        return states

    def _add_noise(self, data):

        noisy_data = data.clone()
        mask = torch.rand_like(noisy_data.x) < NOISE_RATIO
        if RANDOM:
            noisy_data.x=mu*torch.randn_like(noisy_data.x)+sigma+noisy_data.x
        else:
            noisy_data.x[mask] = 0.0
        return noisy_data

    @torch.no_grad()
    def trace(self, sample) -> torch.Tensor:
        sample = sample.to(self.device)
        target_label = sample.y.item()

        clean_states = self._collect_clean_states(sample)
        p_clean = F.softmax(
            self.model(sample), dim=-1
        ).squeeze(0)[target_label].item()

        noisy_sample = self._add_noise(sample)
        p_noisy = F.softmax(
            self.model(noisy_sample), dim=-1
        ).squeeze(0)[target_label].item()

        print(f"[Trace] Clean P={p_clean:.4f} | Noisy P={p_noisy:.4f} | Max Δ={p_clean - p_noisy:.4f}")
        results_norm.append(p_clean - p_noisy)
        if p_noisy >= p_clean * 0.95:
            print("⚠️  Warning: Noise did not corrupt prediction. Try increasing NOISE_RATIO.")

        significance = torch.zeros(self.num_layers, len(TRACED_MODULES))
        half_w = WINDOW_SIZE // 2

        for l in range(self.num_layers):
            win_start = max(0, l - half_w)
            win_end = min(self.num_layers, l + half_w + 1)

            for m_idx, mod_name in enumerate(TRACED_MODULES):

                for li in range(win_start, win_end):
                    self.tracing_wrappers[li].set_restore({
                        mod_name: clean_states[(li, mod_name)]
                    })

                p_restore = F.softmax(
                    self.model(noisy_sample), dim=-1
                ).squeeze(0)[target_label].item()

                significance[l, m_idx] = p_restore - p_noisy

                for li in range(win_start, win_end):
                    self.tracing_wrappers[li].clear_restore()

        return significance.cpu()

def causal_tracing_main(model, sample, NUM_LAYERS):
    tracer = None
    try:
        tracer = CausalTracer(model, num_layers=NUM_LAYERS)
        heatmap = tracer.trace(sample)

        col_names = ['MPNN↓', 'Attn', 'Global↓']
        header = f"{'Layer':<6}" + "".join(f"{n:>10}" for n in col_names)
        print(f"\n{header}")
        print("-" * 36)
        for l in range(NUM_LAYERS):
            row = f"{l:<6}" + "".join(
                f"{heatmap[l, i]:>+10.4f}" for i in range(len(TRACED_MODULES))
            )
            print(row)

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        vmax = max(abs(heatmap.min()), abs(heatmap.max())).item() or 0.1
        im = ax.imshow(
            heatmap.numpy(), aspect='auto',
            cmap='RdBu_r', vmin=-vmax, vmax=vmax
        )
        results_contri.append(heatmap.numpy())
        ax.set_yticks(range(NUM_LAYERS))
        ax.set_yticklabels([f"Layer {i}" for i in range(NUM_LAYERS)])
        ax.set_xticks(range(len(TRACED_MODULES)))
        ax.set_xticklabels(col_names)
        plt.colorbar(im, label="ΔP (Restore - Noisy)")
        plt.title(f"Causal Tracing (Window={WINDOW_SIZE}, Noise={NOISE_RATIO})")
        plt.tight_layout()

        print("done")

    finally:
        if tracer is not None:
            tracer.restore_model()

