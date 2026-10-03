import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import AddLaplacianEigenvectorPE,AddRandomWalkPE
import os

class SafeLaplacianPE(AddLaplacianEigenvectorPE):
    """ < k  k """
    def forward(self, data):
        num_nodes = data.num_nodes
        actual_k = min(self.k, num_nodes - 1) if num_nodes > 1 else 0
        if actual_k <= 0:
            # PE
            data[self.attr_name] = torch.zeros(num_nodes, self.k)
            return data
        #  k 
        original_k = self.k
        self.k = actual_k
        data = super().forward(data)
        self.k = original_k
        # k
        pe = data[self.attr_name]
        if pe.size(1) < original_k:
            pad = torch.zeros(pe.size(0), original_k - pe.size(1))
            data[self.attr_name] = torch.cat([pe, pad], dim=1)
        return data

def load_and_prepare_data(args, device):
    """"""

    # 
    print(f"\n: {args.dataset}")
    # ==================== 1.  ====================
    # 
    if "REDDIT" in args.dataset:
        transform = SafeLaplacianPE(k=8, attr_name='x')
        # transform = AddLaplacianEigenvectorPE(k=8, attr_name='x')#k=88
        dataset = TUDataset(root=args.data_root, name=args.dataset, pre_transform=transform)#pre_transform
    elif "COLLAB" in args.dataset:
        transform =  AddRandomWalkPE(walk_length=20, attr_name='x')
        # transform = AddLaplacianEigenvectorPE(k=8, attr_name='x')#k=88
        dataset = TUDataset(root=args.data_root, name=args.dataset,
                            pre_transform=transform)  # pre_transform
    else:
        dataset = TUDataset(root=args.data_root, name=args.dataset, use_node_attr=True)
    #pycharmio
    # 
    is_regression = hasattr(dataset, 'task') and dataset.task == 'regression'

    # 
    if not is_regression:
        # 
        dataset.data.y = dataset.data.y.long()

    print(f":")
    print(f"  - : {len(dataset)}")
    print(f"  - : {dataset.num_node_features}")
    print(f"  : {'' if is_regression else ''}")
    if not is_regression:
        print(f" - : {dataset.num_classes}")
        print(f"  - : {dataset.num_classes}")

    # 
    sample = dataset[0]
    print(f"\n:")
    print(f"  - : {sample.num_nodes}")
    print(f"  - : {sample.num_edges}")
    print(f"  - shape: {sample.x.shape}")
    print(f"  - : {sample.y.item()}")

    # 
    num_graphs = len(dataset)
    train_end = int(num_graphs * args.train_ratio)
    val_end = train_end + int(num_graphs * args.val_ratio)

    torch.manual_seed(args.seed)
    indices = torch.randperm(num_graphs)

    train_dataset = dataset[indices[:train_end]]
    val_dataset = dataset[indices[train_end:val_end]]
    test_dataset = dataset[indices[val_end:]]

    print(f"\n: {len(train_dataset)} / {len(val_dataset)} / {len(test_dataset)}")

    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)


    out_channels = dataset.num_classes
    if is_regression:
        out_channels = 1
        criterion = torch.nn.MSELoss()
    else:
        if args.use_class_weights:
            from sklearn.utils.class_weight import compute_class_weight
            labels = [data.y.item() for data in train_dataset]
            unique_labels = np.unique(labels)
            class_weights = compute_class_weight('balanced', classes=unique_labels, y=labels)
            class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
            criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = torch.nn.CrossEntropyLoss()

    # 
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'criterion': criterion,
        'num_node_features': dataset.num_node_features,
        'out_channels': out_channels,
        'is_regression': is_regression,
    }


import torch
import numpy as np
import random
import copy
from torch_geometric.loader import DataLoader


@torch.no_grad()
def get_correct_and_wrong_samples(model, loader, device, is_regression=False):
    """
    
    : (correct_samples, wrong_samples)
    """
    model.eval()
    correct_samples = []
    wrong_samples = []

    for data in loader:
        data = data.to(device)
        out = model(data)

        if is_regression:
            preds = out.squeeze().cpu().numpy()
            labels = data.y.cpu().numpy()
            correct_mask = np.abs(preds - labels) < 0.1
        else:
            preds = out.argmax(dim=1).cpu().numpy()
            labels = data.y.cpu().numpy()
            correct_mask = (preds == labels)

        wrong_mask = ~correct_mask

        for i in range(data.num_graphs):
            if correct_mask[i]:
                correct_samples.append(data[i].cpu())
            else:
                wrong_samples.append(data[i].cpu())

    return correct_samples, wrong_samples


def split_preservation_and_locality(correct_samples, num_locality, seed=42):
    """(A)(C)"""
    rng = random.Random(seed)
    n_correct = len(correct_samples)

    if num_locality > n_correct:
        raise ValueError(f"({num_locality})({n_correct})")

    indices = list(range(n_correct))
    rng.shuffle(indices)

    locality_indices = indices[:num_locality]
    preservation_indices = indices[num_locality:]

    dataset_c = [correct_samples[i] for i in locality_indices]
    dataset_a = [correct_samples[i] for i in preservation_indices]

    return dataset_a, dataset_c


def prepare_edit_set(wrong_samples, num_edits, seed=42):
    """B"""
    rng = random.Random(seed)
    n_wrong = len(wrong_samples)

    if num_edits > n_wrong:
        raise ValueError(f"({num_edits})({n_wrong})")

    indices = list(range(n_wrong))
    rng.shuffle(indices)
    edit_indices = indices[:num_edits]

    dataset_b = [copy.deepcopy(wrong_samples[i]) for i in edit_indices]

    return dataset_b


def load_ke_data(args, model, loader, test_loader,device, is_regression=False):
    """"""
    num_edits = int(getattr(args, 'num_edits', None))
    if num_edits is None:
        raise ValueError(" args.num_edits")
    loc_ratio = getattr(args, 'loc_ratio', 1.0)
    num_locality = int(num_edits * loc_ratio)

    edit_data_path = args.data_root+'/edit{}_{}.pt'.format(args.pretrain_path,args.dataset)
    if os.path.exists(edit_data_path):
        loaded_dict = torch.load(edit_data_path, weights_only=False)
        pretrain_dataset = loaded_dict['pretrain_dataset']
        edit_dataset = loaded_dict['edit_dataset'][:num_edits]
        loc_dataset = loaded_dict['loc_dataset'][:num_locality]
        test_dataset = loaded_dict['test_dataset'][:num_locality]
        return pretrain_dataset,edit_dataset,loc_dataset,test_dataset

    print("...")
    correct_samples, wrong_samples = get_correct_and_wrong_samples(
        model, loader, device, is_regression=is_regression
    )

    total = len(loader.dataset)
    acc = len(correct_samples) / total if total > 0 else 0
    print(f": {total} | : {len(correct_samples)} ({acc:.4f}) | : {len(wrong_samples)}")


    seed = getattr(args, 'seed', 42)

    dataset_b = prepare_edit_set(wrong_samples, num_edits, seed)
    dataset_a, dataset_c = split_preservation_and_locality(
        correct_samples, num_locality, seed
    )

    print(f": A={len(dataset_a)}, B={len(dataset_b)}, C={len(dataset_c)}")
    eval_testloader(model, test_loader, device, is_regression)

    if not os.path.exists(edit_data_path) and "DBLP" not in args.dataset:
        #
        data_dict = {
            'pretrain_dataset': dataset_a,
            'edit_dataset': dataset_b,
            'loc_dataset': dataset_c,
            'test_dataset': test_loader.dataset
        }
        torch.save(data_dict, edit_data_path)

    return dataset_a, dataset_b, dataset_c,test_loader.dataset


def eval_testloader(model, loader, device, is_regression=False):
    """"""
    print("...")
    correct_samples, wrong_samples = get_correct_and_wrong_samples(
        model, loader, device, is_regression=is_regression
    )

    total = len(loader.dataset)
    acc = len(correct_samples) / total if total > 0 else 0
    print(f": {total} | : {len(correct_samples)} ({acc:.4f}) | : {len(wrong_samples)}")








