import argparse
import json
from pathlib import Path


EDIT_DEFAULTS_PATH = Path(__file__).resolve().parent / 'configs' / 'dataset_edit_defaults.json'


def load_dataset_edit_defaults(dataset):
    """Load the four dataset-specific BetaEdit defaults."""
    with EDIT_DEFAULTS_PATH.open('r', encoding='utf-8') as f:
        all_defaults = json.load(f)

    fallback = all_defaults.get('_default', {})
    dataset_defaults = all_defaults.get(dataset.upper(), fallback)
    required = {'mu1', 'mu2', 'edit_modules', 'edit_layers'}
    missing = required - dataset_defaults.keys()
    if missing:
        raise ValueError(
            f'{EDIT_DEFAULTS_PATH}  {dataset} : {sorted(missing)}'
        )
    return dataset_defaults
# ====================  ====================
def parse_args():
    parser = argparse.ArgumentParser(description='Graph Transformer for TUDataset')

    # 
    parser.add_argument('--dataset', type=str, default='PROTEINS',
                        help=' (PROTEINS, MUTAG, NCI1, ENZYMES, TRIANGLES)')
    parser.add_argument('--data_root', type=str, default='data',
                        help='')
    parser.add_argument('--use_node_attr', action='store_true', default=True,
                        help='')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='')

    # 
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='')
    parser.add_argument('--num_layers', type=int, default=10,
                        help='GPS')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--use_degree_feat', action='store_true', default=True,
                        help='')

    # 
    parser.add_argument('--train', action='store_true',
                        help=' ()')
    parser.add_argument('--on_eval', action='store_true',
                        help='')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='')
    parser.add_argument('--epochs', type=int, default=200,
                        help='')
    parser.add_argument('--patience', type=int, default=30,
                        help='Early stopping')
    parser.add_argument('--scheduler_patience', type=int, default=20,
                        help='')
    parser.add_argument('--scheduler_mode', type=str, default='max',
                        choices=['min', 'max'], help='')
    parser.add_argument('--use_class_weights', action='store_true', default=False,
                        help='')
    parser.add_argument('--pretrain_path', type=str, default='',
                        help='')

    #
    parser.add_argument('--method', type=str, default='ke',
                        help='',choices=["ke","ft"])
    parser.add_argument('--ke_alg', type=str, default='betaedit',
                        help='ke',choices=["memit","betaedit"])
    parser.add_argument('--ft_lr', type=float, default=1e-4,
                        help='ftbaseline')
    parser.add_argument('--ft_wd', type=float, default=5e-5,
                        help='ftbaselineweigth_decay')
    parser.add_argument('--ft_mode', type=str, default='full',
                        help='',choices=["full","partial","lora"])
    parser.add_argument('--mu2', type=float, default=None,
                        help='betaeditdataset')
    parser.add_argument('--mu1', type=float, default=None,
                        help='betaeditdataset')
    parser.add_argument('--strategy', type=str, default='random',
                        help='')
    parser.add_argument('--node_strategy', type=str, default='full',
                        help='',choices=["full","high_degree","low_degree"])
    parser.add_argument('--node_percentage', type=float, default=0.1,
                        help='')
    parser.add_argument('--edit_setting', type=str, default='batch',
                        help='',choices=["batch","seq"])
    parser.add_argument('--bs', type=int, default=1,
                        help='')
    parser.add_argument('--num_edits', type=int, default=100,
                        help='')
    parser.add_argument('--loc_ratio', type=float, default=3,
                        help='')
    parser.add_argument('--min_loss', type=float, default=0.15,
                        help='loss')
    parser.add_argument('--lamb', type=float, default=100,
                        help='')
    parser.add_argument('--edit_modules', type=str, default=None,
                        help='dataset')#conv.nn.down_proj,conv.nn.up_proj
    #"layers.{}.gps_conv.mlp.3"mlp,
    # "layers.{}.gps_conv.mlp.0"mlp
    parser.add_argument('--edit_layers', type=int, nargs='+', default=None,
                        help='dataset: --edit_layers 3 4')
    parser.add_argument('--results_file', type=str, default='default',
                        help='')
    parser.add_argument('--use_cache', action='store_true',
                        help='')
    parser.add_argument('--diverse_edit_batches', action='store_true',
                        help='')
    parser.add_argument('--heldout_edit_eval', action='store_true',
                        help='')

    # 
    parser.add_argument('--seed', type=int, default=42,
                        help='')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU-1CPU')
    parser.add_argument('--print_every', type=int, default=10,
                        help='')
    parser.add_argument('--weight_dir', type=str, default='./weight',
                        help='')
    parser.add_argument('--result_dir', type=str, default='./result',
                        help='')

    # 
    args = parser.parse_args()

    # 
    dataset_defaults = load_dataset_edit_defaults(args.dataset)
    for key in ('mu1', 'mu2', 'edit_modules', 'edit_layers'):
        if getattr(args, key) is None:
            setattr(args, key, dataset_defaults[key])

    #  target_modules 
    args.target_modules = [
        args.edit_modules.format(layer) for layer in args.edit_layers
    ]

    return args