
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

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch_geometric.seed_everything(seed)

    os.environ['PYTHONHASHSEED'] = str(seed)


def main():
    args = parse_args()
    set_seed(42)
    print("\n" + "=" * 70)
    print("Knowledge Editing in Graph Transformers")
    print("=" * 70)
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("=" * 70)

    device = torch.device('cuda:{}'.format(args.gpu))

    os.makedirs(args.weight_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    data = load_and_prepare_data(args, device)

    model = GraphTransformer(
        in_channels=data['num_node_features'],
        hidden_channels=args.hidden_dim,
        out_channels=data['out_channels'],
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        use_degree_feat=args.use_degree_feat,
    ).to(device)



    model_path = os.path.join(args.weight_dir, '{}{}.pt'.format(args.dataset,args.pretrain_path))

    if not os.path.exists(model_path) or args.train:
        train_model(model, data['train_loader'], data['val_loader'],
                    data['criterion'], args, device, data['is_regression'], validate,on_eval=args.on_eval)

    load_model(model, model_path)
    pretrain_dataset, edit_dataset,loc_dataset,test_dataset=load_ke_data(args,model,data['train_loader'],data['test_loader'],device,data['is_regression'])

    results={}
    if args.method=="ft":
        results=apply_ft(args,model,edit_dataset,loc_dataset,test_dataset,loss_threshold=args.min_loss)
    elif args.method=="ke":
        results=apply_ke(args,model,pretrain_dataset,edit_dataset,loc_dataset,test_dataset)
    results_file=os.path.join(args.result_dir,'{}-{}-{}.txt'.format(args.method,args.dataset,args.results_file))
    with open(results_file, 'a') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        f.write('\n')  
    causal_tracing=False
    if causal_tracing:
        from torch_geometric.loader import DataLoader
        pretrain_loader = DataLoader(pretrain_dataset, batch_size=1, shuffle=False)
        from node_causal_tracing import node_causal_tracing_main
        from causal_tracing import causal_tracing_main

        for sample in pretrain_loader:
            if sample.y.item()==2:
                causal_tracing_main(model, sample, args.num_layers)

    print("done")

if __name__ == "__main__":
    main()

