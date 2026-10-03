import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def _defaults(dataset: str) -> dict:
    path = ROOT / "configs" / "dataset_edit_defaults.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    return values.get(dataset.upper(), values["_default"])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Independent node-level model editing on Cora/CiteSeer."
    )
    parser.add_argument("--dataset", choices=["Cora", "CiteSeer"], required=True)
    parser.add_argument("--mode", choices=["prepare", "edit", "all"], default="all")
    parser.add_argument("--method", choices=["ft-full", "betaedit", "both"], default="both")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=10)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-hops", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--target-val-accuracy", type=float, default=None,
                        help="Stop once validation accuracy reaches this value.")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)

    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--edit-ratio", type=float, default=0.0)
    parser.add_argument("--locality-ratio", type=float, default=0.0)
    parser.add_argument("--num-edits", type=int, default=100)
    parser.add_argument("--loc-ratio", type=float, default=3.0)
    parser.add_argument("--num-locality", type=int, default=None,
                        help="Override num_edits * loc_ratio.")

    parser.add_argument("--ft-lr", type=float, default=1e-3)
    parser.add_argument("--ft-steps", type=int, default=100)
    parser.add_argument("--edit-loss-threshold", type=float, default=1e-3)
    parser.add_argument("--delta-lr", type=float, default=0.1)
    parser.add_argument("--delta-steps", type=int, default=100)
    parser.add_argument("--delta-weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-delta-norm-ratio", type=float, default=None)
    parser.add_argument("--shrink-delta", action="store_true")
    parser.add_argument("--shrink-safety-factor", type=float, default=1.05)
    parser.add_argument("--delta-cache", type=Path, default=None)
    parser.add_argument("--result-tag", default=None)
    parser.add_argument("--cov-samples", type=int, default=1000)
    parser.add_argument("--projection-threshold", type=float, default=0.02)
    parser.add_argument("--mu1", type=float)
    parser.add_argument("--mu2", type=float)
    parser.add_argument("--edit-modules")
    parser.add_argument("--edit-layers", type=int, nargs="+")
    args = parser.parse_args()
    if args.num_locality is None:
        args.num_locality = int(args.num_edits * args.loc_ratio)

    defaults = _defaults(args.dataset)
    for name in ("mu1", "mu2", "edit_modules", "edit_layers"):
        if getattr(args, name) is None:
            setattr(args, name, defaults[name])
    if args.num_layers <= max(args.edit_layers):
        parser.error("--num-layers must be larger than every --edit-layers index")
    used = args.train_ratio + args.val_ratio + args.edit_ratio + args.locality_ratio
    if used >= 1:
        parser.error("train/val/edit/locality ratios must sum to less than 1 (remainder is test)")
    return args
