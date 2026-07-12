import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import AddLaplacianEigenvectorPE,AddRandomWalkPE
import os

class SafeLaplacianPE(AddLaplacianEigenvectorPE):

    def forward(self, data):
        num_nodes = data.num_nodes
        actual_k = min(self.k, num_nodes - 1) if num_nodes > 1 else 0
        if actual_k <= 0:

            data[self.attr_name] = torch.zeros(num_nodes, self.k)
            return data

        original_k = self.k
        self.k = actual_k
        data = super().forward(data)
        self.k = original_k

        pe = data[self.attr_name]
        if pe.size(1) < original_k:
            pad = torch.zeros(pe.size(0), original_k - pe.size(1))
            data[self.attr_name] = torch.cat([pe, pad], dim=1)
        return data

def load_and_prepare_data(args, device):


    if "REDDIT" in args.dataset:
        transform = SafeLaplacianPE(k=8, attr_name='x')

        dataset = TUDataset(root=args.data_root, name=args.dataset, pre_transform=transform)
    elif "COLLAB" in args.dataset:
        transform =  AddRandomWalkPE(walk_length=20, attr_name='x')

        dataset = TUDataset(root=args.data_root, name=args.dataset,
                            pre_transform=transform)  
    else:
        dataset = TUDataset(root=args.data_root, name=args.dataset, use_node_attr=True)

    is_regression = hasattr(dataset, 'task') and dataset.task == 'regression'

    if not is_regression:

        dataset.data.y = dataset.data.y.long()


    sample = dataset[0]

    num_graphs = len(dataset)
    train_end = int(num_graphs * args.train_ratio)
    val_end = train_end + int(num_graphs * args.val_ratio)

    torch.manual_seed(args.seed)
    indices = torch.randperm(num_graphs)

    train_dataset = dataset[indices[:train_end]]
    val_dataset = dataset[indices[train_end:val_end]]
    test_dataset = dataset[indices[val_end:]]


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

    rng = random.Random(seed)
    n_correct = len(correct_samples)

    indices = list(range(n_correct))
    rng.shuffle(indices)

    locality_indices = indices[:num_locality]
    preservation_indices = indices[num_locality:]

    dataset_c = [correct_samples[i] for i in locality_indices]
    dataset_a = [correct_samples[i] for i in preservation_indices]

    return dataset_a, dataset_c

def prepare_edit_set(wrong_samples, num_edits, seed=42):

    rng = random.Random(seed)
    n_wrong = len(wrong_samples)

    indices = list(range(n_wrong))
    rng.shuffle(indices)
    edit_indices = indices[:num_edits]

    dataset_b = [copy.deepcopy(wrong_samples[i]) for i in edit_indices]

    return dataset_b

def load_ke_data(args, model, loader, test_loader,device, is_regression=False):

    num_edits = int(getattr(args, 'num_edits', None))
    loc_ratio = getattr(args, 'loc_ratio', 1.0)
    num_locality = int(num_edits * loc_ratio)

    edit_data_path = args.data_root+'/edit{}_{}.pt'.format(args.pretrain_path,args.dataset)
    if os.path.exists(edit_data_path):
        loaded_dict = torch.load(edit_data_path)
        pretrain_dataset = loaded_dict['pretrain_dataset']
        edit_dataset = loaded_dict['edit_dataset'][:num_edits]
        loc_dataset = loaded_dict['loc_dataset'][:num_locality]
        test_dataset = loaded_dict['test_dataset'][:num_locality]
        return pretrain_dataset,edit_dataset,loc_dataset,test_dataset

    correct_samples, wrong_samples = get_correct_and_wrong_samples(
        model, loader, device, is_regression=is_regression
    )

    total = len(loader.dataset)
    acc = len(correct_samples) / total if total > 0 else 0

    seed = getattr(args, 'seed', 42)

    dataset_b = prepare_edit_set(wrong_samples, num_edits, seed)
    dataset_a, dataset_c = split_preservation_and_locality(
        correct_samples, num_locality, seed
    )

    eval_testloader(model, test_loader, device, is_regression)

    if not os.path.exists(edit_data_path) and "DBLP" not in args.dataset:

        data_dict = {
            'pretrain_dataset': dataset_a,
            'edit_dataset': dataset_b,
            'loc_dataset': dataset_c,
            'test_dataset': test_loader.dataset
        }
        torch.save(data_dict, edit_data_path)

    return dataset_a, dataset_b, dataset_c,test_loader.dataset

def eval_testloader(model, loader, device, is_regression=False):

    correct_samples, wrong_samples = get_correct_and_wrong_samples(
        model, loader, device, is_regression=is_regression
    )

    total = len(loader.dataset)
    acc = len(correct_samples) / total if total > 0 else 0

