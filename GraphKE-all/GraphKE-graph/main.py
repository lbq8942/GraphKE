# import faulthandler
# faulthandler.enable()
import torch
import os
import json
from ke import apply_ke
from ft_baseline.ft import apply_ft
from load_args import parse_args
from load_dataset import load_and_prepare_data,load_ke_data
from graph_transformer import GraphTransformer, train_model, load_model
from test import validate, evaluate, print_classification_results, print_regression_results
import numpy as np
import random
import torch_geometric

def set_seed(seed=42):
    """"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # GPU

    # 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch_geometric.seed_everything(seed)
    # Python
    os.environ['PYTHONHASHSEED'] = str(seed)

    print(f": {seed}")

def main():
    args = parse_args()
    set_seed(42)
    print("\n" + "=" * 70)
    print("Knowledge Editing in Graph Transformers")
    print("=" * 70)
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("=" * 70)

    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    print(f"\n: {device}")

    os.makedirs(args.weight_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    # 
    data = load_and_prepare_data(args, device)

    # 
    model = GraphTransformer(
        in_channels=data['num_node_features'],
        hidden_channels=args.hidden_dim,
        out_channels=data['out_channels'],
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        use_degree_feat=args.use_degree_feat,
    ).to(device)

    def debug_module_structure(model, target_module=None):
        """"""
        print("\n" + "=" * 60)
        print("")
        print("=" * 60)

        if target_module:
            print(f": {target_module}")
            try:
                # 
                parts = target_module.split('.')
                current = model
                for i, part in enumerate(parts):
                    current = getattr(current, part)
                    print(f"  {'->' * i} {part}: {type(current)}")
                print(f" ")
                return True
            except AttributeError as e:
                print(f" : {e}")
                return False

        # GPS
        print("\n:")
        for name, module in model.named_modules():
            if 'gps_conv' in name or 'attn' in name or 'out_proj' in name:
                print(f"  {name}: {type(module)}")

        return False

    # debug_module_structure(model)
    print(f"\n: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    model_path = os.path.join(args.weight_dir, '{}{}.pt'.format(args.dataset,args.pretrain_path))

    if not os.path.exists(model_path) or args.train:
        print("\n...")
        # validate
        train_model(model, data['train_loader'], data['val_loader'],
                    data['criterion'], args, device, data['is_regression'], validate,on_eval=args.on_eval)
        print("\n")

    load_model(model, model_path)
    pretrain_dataset, edit_dataset,loc_dataset,test_dataset=load_ke_data(args,model,data['train_loader'],data['test_loader'],device,data['is_regression'])
    if args.diverse_edit_batches:
        from locality_metrics import make_diverse_label_order
        edit_dataset = make_diverse_label_order(edit_dataset, args.bs, args.seed)
        distinct_counts = [
            len({int(sample.y.item()) for sample in edit_dataset[i:i + args.bs]})
            for i in range(0, len(edit_dataset), args.bs)
        ]
        print(f": distinct labels min={min(distinct_counts)}, mean={np.mean(distinct_counts):.2f}")
    #preservation_loader
    results={}
    if args.method=="ft":
        results=apply_ft(args,model,edit_dataset,loc_dataset,test_dataset,loss_threshold=args.min_loss)
    elif args.method=="ke":
        results=apply_ke(args,model,pretrain_dataset,edit_dataset,loc_dataset,test_dataset)#
    results_file=os.path.join(args.result_dir,'{}-{}-{}.txt'.format(args.method,args.dataset,args.results_file))
    with open(results_file, 'a') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        f.write('\n')  # 
    causal_tracing=False
    if causal_tracing:
        from torch_geometric.loader import DataLoader
        pretrain_loader = DataLoader(pretrain_dataset, batch_size=1, shuffle=False)
        from node_causal_tracing import node_causal_tracing_main
        from causal_tracing import causal_tracing_main

        for sample in pretrain_loader:#pre
            if sample.y.item()==2:
                causal_tracing_main(model, sample, args.num_layers)#
                # node_causal_tracing_main(model, sample, args.num_layers)#
    # causal_tracing_main(model, sample, args.num_layers)
    print("done")
    # preservation_results = evaluate(model, preservation_loader, data['criterion'], device, data['is_regression'])
    # edit_results = evaluate(model, edit_loader, data['criterion'], device, data['is_regression'])
    #
        # print("\n...")
        # load_model(model, model_path)
        # results = evaluate(model, data['test_loader'], data['criterion'], device, data['is_regression'])
        #
        # if data['is_regression']:
        #     print_regression_results(results)
        # else:
        #     print_classification_results(results)
        #
        # results = evaluate(model, data['train_loader'], data['criterion'], device, data['is_regression'])
        #
        # if data['is_regression']:
        #     print_regression_results(results,test_type="")
        # else:
        #     print_classification_results(results,test_type="")


if __name__ == "__main__":
    main()

