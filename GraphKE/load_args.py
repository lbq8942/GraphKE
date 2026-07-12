import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Graph Transformer for TUDataset')

    parser.add_argument('--dataset', type=str, default='PROTEINS',
                        help='dataset (PROTEINS, MUTAG, NCI1, ENZYMES, TRIANGLES)')
    parser.add_argument('--data_root', type=str, default='data',
                        help='dir')
    parser.add_argument('--use_node_attr', action='store_true', default=True,
                        help='node attr')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='train_ratio')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='val_ratio')

    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='hidden_dim')
    parser.add_argument('--num_layers', type=int, default=10,
                        help='num_layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='num_heads')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='dropout')
    parser.add_argument('--use_degree_feat', action='store_true', default=True,
                        help='use_degree_feat')

    parser.add_argument('--train', action='store_true',
                        help='train')
    parser.add_argument('--on_eval', action='store_true',
                        help='on_eval')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='batch_size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='GraphKE')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='GraphKE')
    parser.add_argument('--epochs', type=int, default=200,
                        help='GraphKE')
    parser.add_argument('--patience', type=int, default=30,
                        help='GraphKE')
    parser.add_argument('--scheduler_patience', type=int, default=20,
                        help='GraphKE')
    parser.add_argument('--scheduler_mode', type=str, default='max',
                        choices=['min', 'max'], help='GraphKE')
    parser.add_argument('--use_class_weights', action='store_true', default=False,
                        help='GraphKE')
    parser.add_argument('--pretrain_path', type=str, default='',
                        help='GraphKE')

    parser.add_argument('--method', type=str, default='ke',
                        help='GraphKE',choices=["ke","ft"])
    parser.add_argument('--ke_alg', type=str, default='betaedit',
                        help='GraphKE',choices=["memit","betaedit"])
    parser.add_argument('--ft_lr', type=float, default=1e-4,
                        help='GraphKE')
    parser.add_argument('--ft_wd', type=float, default=5e-5,
                        help='GraphKE')
    parser.add_argument('--ft_mode', type=str, default='full',
                        help='GraphKE',choices=["full","partial","lora"])
    parser.add_argument('--mu2', type=float, default=1,
                        help='GraphKE')
    parser.add_argument('--mu1', type=float, default=100,
                        help='GraphKE')
    parser.add_argument('--strategy', type=str, default='random',
                        help='GraphKE')
    parser.add_argument('--node_strategy', type=str, default='full',
                        help='GraphKE',choices=["full","high_degree","low_degree"])
    parser.add_argument('--node_percentage', type=float, default=0.1,
                        help='GraphKE')
    parser.add_argument('--edit_setting', type=str, default='batch',
                        help='GraphKE',choices=["batch","seq"])
    parser.add_argument('--bs', type=int, default=1,
                        help='GraphKE')
    parser.add_argument('--num_edits', type=int, default=100,
                        help='GraphKE')
    parser.add_argument('--loc_ratio', type=float, default=3,
                        help='GraphKE')
    parser.add_argument('--min_loss', type=float, default=0.15,
                        help='GraphKE')
    parser.add_argument('--lamb', type=float, default=100,
                        help='GraphKE')
    parser.add_argument('--edit_modules', type=str,
                        default='layers.{}.gps_conv.mlp.3',#this is to edit the fnn
                        help='GraphKE')

    parser.add_argument('--edit_layers', type=int, nargs='+', default=[7,8],
                        help='GraphKE: --edit_layers 3 4')
    parser.add_argument('--results_file', type=str, default='default',
                        help='GraphKE')
    parser.add_argument('--use_cache', action='store_true',
                        help='GraphKE')

    parser.add_argument('--seed', type=int, default=42,
                        help='GraphKE')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GraphKE')
    parser.add_argument('--print_every', type=int, default=10,
                        help='GraphKE')
    parser.add_argument('--weight_dir', type=str, default='./weight',
                        help='GraphKE')
    parser.add_argument('--result_dir', type=str, default='./result',
                        help='GraphKE')

    args = parser.parse_args()

    args.target_modules = [
        args.edit_modules.format(layer) for layer in args.edit_layers
    ]

    return args