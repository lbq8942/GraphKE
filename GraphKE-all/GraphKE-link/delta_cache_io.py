import torch


def delta_cache_path(args):
    return (args.cache_root / "delta" /
            f"{args.dataset}_e{args.num_events}_gps{args.num_layers}_n{args.max_neighbors}_"
            f"seed{args.seed}_edits{args.num_edits}_p{args.delta_target_probability:.2f}.pt")


def load_delta_map(args, edits):
    path = delta_cache_path(args)
    if not path.exists():
        raise RuntimeError(f"missing delta cache: {path}; run cache_deltas.py first")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not torch.equal(saved["edit_samples"], edits.cpu()):
        raise RuntimeError(f"delta cache edit samples do not match: {path}")
    if len(saved["deltas"]) != len(edits):
        raise RuntimeError(f"incomplete delta cache: {path}")
    mapping = {
        int(sample_id): (saved["deltas"][position], saved["diagnostics"][position])
        for position, sample_id in enumerate(edits.tolist())
    }
    print(f"loaded delta cache: {path}", flush=True)
    return mapping
