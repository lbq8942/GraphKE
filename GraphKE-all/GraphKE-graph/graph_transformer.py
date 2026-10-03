import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GPSConv, GINConv, global_add_pool
from torch_geometric.utils import degree
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import json
from sklearn.metrics import accuracy_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GPSConv, GINConv, global_add_pool
from torch_geometric.utils import degree


class GINMLP(nn.Module):
    """GINMLPhook"""

    def __init__(self, hidden_channels):
        super().__init__()
        self.up_proj = nn.Linear(hidden_channels, hidden_channels)
        self.act_fn = nn.ReLU()
        self.down_proj = nn.Linear(hidden_channels, hidden_channels)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)))


class GraphTransformerLayer(nn.Module):
    """
     Graph Transformer Layer
     HF  DecoderLayer / EncoderLayer
    """

    def __init__(self, hidden_channels, num_heads, dropout, norm='batch_norm'):#layer_norm
        super().__init__()

        # 1.  MPNN (GIN)
        gin_mlp = GINMLP(hidden_channels)
        local_conv = GINConv(gin_mlp)

        # 2.  Attention +  Conv  (GPS)
        # GPSConv  attention  conv 
        try:
            self.gps_conv = GPSConv(
                channels=hidden_channels,
                conv=local_conv,
                heads=num_heads,
                dropout=dropout,
            norm=norm,  #  'layer_norm'
            )
        except TypeError:
            #  torch_geometric
            self.gps_conv = GPSConv(
                channels=hidden_channels,
                conv=local_conv,
                heads=num_heads,
            norm=norm,  #  'layer_norm'
            )

        # 3.  (Post-Norm)
        self.post_conv_norm = nn.LayerNorm(hidden_channels)

        # 4. Dropout (hook)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        residual = x  #  

        # GPS Convolution (Local GIN + Global Attention )
        x = self.gps_conv(x, edge_index, batch)

        #  
        #  x  GPSConv  down_proj 
        #  LayerNorm 
        x = x + residual

        # Norm + Dropout
        x = self.post_conv_norm(x)
        x = self.dropout(x)
        return x

    # def forward(self, x, edge_index, batch):
    #     # GPS Convolution (Local + Global)
    #     x = self.gps_conv(x, edge_index, batch)
    #     # Norm + Dropout
    #     x = self.post_conv_norm(x)
    #     x = self.dropout(x)
    #     return x


class ClassifierHead(nn.Module):
    """
    
     HF  pooler / classifier 
    """

    def __init__(self, hidden_channels, out_channels, dropout):
        super().__init__()
        mid_channels = hidden_channels // 2
        low_channels = hidden_channels // 4

        self.fc1 = nn.Linear(hidden_channels, mid_channels)
        self.act_fn1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(mid_channels, low_channels)
        self.act_fn2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.out_proj = nn.Linear(low_channels, out_channels)

    def forward(self, x):
        x = self.dropout1(self.act_fn1(self.fc1(x)))
        x = self.dropout2(self.act_fn2(self.fc2(x)))
        x = self.out_proj(x)
        return x


class GraphTransformer(nn.Module):
    """
    Graph Transformer
    Hook
    """

    def __init__(self,
                 in_channels,
                 hidden_channels=64,
                 out_channels=2,
                 num_layers=4,
                 num_heads=4,
                 dropout=0.1,
                 use_degree_feat=True):
        super().__init__()

        self.use_degree_feat = use_degree_feat
        input_dim = in_channels + (1 if use_degree_feat else 0)

        # ==================== Embedding ====================
        self.embed_tokens = nn.Linear(input_dim, hidden_channels)

        # ==================== Transformer Layers ====================
        #  ModuleList  layers.0, layers.1 ... 
        self.layers = nn.ModuleList([
            GraphTransformerLayer(hidden_channels, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # ==================== Pooling & Head ====================
        # global_add_pool hook
        self.classifier = ClassifierHead(hidden_channels, out_channels, dropout)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # 
        if self.use_degree_feat:
            deg = degree(edge_index[0], num_nodes=x.size(0), dtype=torch.float).view(-1, 1)
            x = torch.cat([x, deg], dim=1)

        # Embedding
        x = self.embed_tokens(x)

        # Transformer Layers
        for layer in self.layers:
            x = layer(x, edge_index, batch)

        # Global Pooling
        x = global_add_pool(x, batch)

        # Classification
        out = self.classifier(x)
        return out

from tqdm import tqdm
# ====================  ====================
def train_epoch(model, loader, optimizer, criterion, device, is_regression=False):
    """epoch loss  accuracy"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for data in tqdm(loader):
        data = data.to(device)
        optimizer.zero_grad()

        out = model(data)
        loss = criterion(out, data.y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.num_graphs

        # 
        if not is_regression:
            preds = out.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(data.y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)

    # 
    if not is_regression and len(all_preds) > 0:
        from sklearn.metrics import accuracy_score
        train_acc = accuracy_score(all_labels, all_preds)

        #  Dropout 
        model.eval()
        eval_preds = []
        eval_labels = []
        with torch.no_grad():
            for data in loader:
                data = data.to(device)
                out = model(data)  #  Dropout
                preds = out.argmax(dim=1)
                eval_preds.extend(preds.cpu().numpy())
                eval_labels.extend(data.y.cpu().numpy())
        train_acc_without_dropout = accuracy_score(eval_labels, eval_preds)
        model.train()  # 

        # print(f"  []  - Dropout: {train_acc:.4f} | Dropout: {train_acc_without_dropout:.4f}")
        return avg_loss, train_acc_without_dropout
        # return avg_loss, train_acc
    else:
        return avg_loss, 0


def train_model(model, train_loader, val_loader, criterion, args, device, is_regression, validate_fn,on_eval=False):
    """"""
    # 
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min' if is_regression else 'max',
        factor=0.5,
        patience=args.scheduler_patience,
        min_lr=1e-6
    )

    # 
    best_val_metric = float('inf') if is_regression else 0
    patience_counter = 0
    train_history = {
        'train_loss': [],
        'train_acc': [],  #  train_acc
        'val_loss': [],
        'val_acc': []
    }

    print("\n" + "="*70)
    print("...")
    print("="*70)

    for epoch in range(1, args.epochs + 1):
        #  loss  acc
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, is_regression)

        # test.pyvalidate
        val_results = validate_fn(model, val_loader, criterion, device, is_regression)
        val_loss = val_results['loss']
        val_acc = val_results.get('accuracy', 0)

        # 
        if is_regression:
            scheduler.step(val_loss)
        else:
            scheduler.step(val_acc if args.scheduler_mode == 'max' else val_loss)

        # 
        train_history['train_loss'].append(train_loss)
        train_history['val_loss'].append(val_loss)
        if not is_regression:
            train_history['train_acc'].append(train_acc)
            train_history['val_acc'].append(val_acc)

        if on_eval:
            loss2best=val_loss
            acc2best=val_acc
        else:
            loss2best=train_loss
            acc2best=train_acc

        # Early stopping
        if is_regression:
            improved = loss2best < best_val_metric
        else:
            improved = acc2best > best_val_metric

        if improved:
            best_val_metric = loss2best if is_regression else acc2best
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.weight_dir, '{}{}.pt'.format(args.dataset,args.pretrain_path)))
            print(f"    - Epoch {epoch}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1

        #  train_acc
        if epoch % args.print_every == 0 or epoch == 1:
            if is_regression:
                print(f"Epoch {epoch:03d}/{args.epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"LR: {optimizer.param_groups[0]['lr']:.6f}")
            else:
                print(f"Epoch {epoch:03d}/{args.epochs} | "
                      f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                      f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    return best_val_metric

def load_model(model, model_path):
    """"""
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=next(model.parameters()).device))
        print(f": {model_path}")
        return True
    else:
        print(f": {model_path}")
        return False