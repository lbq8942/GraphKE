import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os

@torch.no_grad()
def validate(model, loader, criterion, device, is_regression=False):
    """"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    for data in loader:
        data = data.to(device)
        out = model(data)
        loss = criterion(out, data.y)

        total_loss += loss.item() * data.num_graphs

        if is_regression:
            preds = out.squeeze().cpu().numpy()
            all_preds.extend(preds)
        else:
            preds = out.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())

        all_labels.extend(data.y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)

    results = {'loss': avg_loss}

    if is_regression:
        mae = np.mean(np.abs(np.array(all_preds) - np.array(all_labels)))
        results['mae'] = mae
    else:
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        results['accuracy'] = accuracy
        results['f1'] = f1
        results['predictions'] = all_preds
        results['labels'] = all_labels

    return results


@torch.no_grad()
def evaluate(model, loader, criterion, device, is_regression=False):
    """"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for data in loader:
        data = data.to(device)
        out = model(data)
        loss = criterion(out, data.y)

        total_loss += loss.item() * data.num_graphs

        if is_regression:
            preds = out.squeeze().cpu().numpy()
            all_preds.extend(preds)
        else:
            probs = torch.softmax(out, dim=1)
            preds = out.argmax(dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

        all_labels.extend(data.y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)

    if is_regression:
        mae = np.mean(np.abs(np.array(all_preds) - np.array(all_labels)))
        return {
            'loss': avg_loss,
            'mae': mae,
            'predictions': all_preds,
            'labels': all_labels,
        }
    else:
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'f1': f1,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
        }


def print_classification_results(results, class_names=None, test_type=""):
    """"""
    print(f"\n{test_type}:")
    print(f"  - Loss: {results['loss']:.4f}")
    print(f"  - Accuracy: {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"  - F1 Score (weighted): {results['f1']:.4f}")

    # 
    print(f"\n:")
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(set(results['labels'])))]
    print(classification_report(results['labels'], results['predictions'], target_names=class_names))


def print_regression_results(results, test_type=""):
    """"""
    print(f"\n{test_type}:")
    print(f"  - MSE: {results['loss']:.4f}")
    print(f"  - RMSE: {np.sqrt(results['loss']):.4f}")
    print(f"  - MAE: {results['mae']:.4f}")


def test_model(args, device, data, model):
    """"""
    model_path = args.model_path if args.model_path else os.path.join(args.output_dir, 'best_model.pt')

    from graph_transformer import load_model
    if not load_model(model, model_path):
        print(": ")
        return None

    print("\n...")
    results = evaluate(model, data['test_loader'], data['criterion'], device, data['is_regression'])

    if data['is_regression']:
        print_regression_results(results)
    else:
        num_classes = data['out_channels']
        class_names = [f"Class {i}" for i in range(num_classes)]
        print_classification_results(results, class_names)

    return results