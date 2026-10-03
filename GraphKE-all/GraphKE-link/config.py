import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Temporal GPS link prediction and model editing")
    parser.add_argument("--dataset", choices=["enron", "socialevo"], required=True)
    parser.add_argument("--mode", choices=["cache", "prepare", "edit", "all"], default="all")
    parser.add_argument("--method", choices=["ft-full", "betaedit", "both"], default="both")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=10)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-neighbors", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-events", type=int, default=5000,
                        help="Use the first N time-ordered positive events.")
    parser.add_argument("--num-train-events", type=int, default=4000)
    parser.add_argument("--num-val-events", type=int, default=500)
    parser.add_argument("--negative-ratio", type=int, default=1)
    parser.add_argument("--cache-size", type=int, default=10000)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "cache")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--num-edits", type=int, default=100)
    parser.add_argument("--num-locality", type=int, default=300)
    parser.add_argument("--cov-samples", type=int, default=1000)
    parser.add_argument("--ft-lr", type=float, default=1e-3)
    parser.add_argument("--ft-steps", type=int, default=100)
    parser.add_argument("--edit-loss-threshold", type=float, default=1e-3)
    parser.add_argument("--delta-lr", type=float, default=0.2)
    parser.add_argument("--delta-steps", type=int, default=1000)
    parser.add_argument("--delta-loss-threshold", type=float, default=0.15)
    parser.add_argument("--delta-target-probability", type=float, default=1.10)
    parser.add_argument("--projection-threshold", type=float, default=0.02)
    parser.add_argument("--mu1", type=float, default=None)
    parser.add_argument("--mu2", type=float, default=None)
    parser.add_argument("--edit-modules", default="layers.{}.gps_conv.conv.nn.down_proj")
    parser.add_argument("--edit-layers", type=int, nargs="+", default=[8, 9])
    args = parser.parse_args()
    default_mu = {"enron": (0.1, 0.01), "socialevo": (1.0, 0.1)}
    if args.mu1 is None:
        args.mu1 = default_mu[args.dataset][0]
    if args.mu2 is None:
        args.mu2 = default_mu[args.dataset][1]
    if not 0 < args.num_train_events < args.num_events:
        parser.error("num-train-events must be between zero and num-events")
    if not 0 < args.num_val_events < args.num_events - args.num_train_events:
        parser.error("num-val-events must leave at least one test event")
    if args.max_neighbors < 0 or args.negative_ratio < 0:
        parser.error("max-neighbors and negative-ratio must be non-negative")
    if max(args.edit_layers) >= args.num_layers:
        parser.error("edit layer indices must be smaller than num-layers")
    return args
