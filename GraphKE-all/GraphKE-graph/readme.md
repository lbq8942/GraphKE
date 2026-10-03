
# GraphKE 

This project implements knowledge editing for Graph Transformers (GTs), supporting batch/sequential editing, multiple editing algorithms (BetaEdit / MEMIT), cache mechanisms, and various benchmark datasets.

## Example Command

```bash
python main.py \
  --gpu 1 \
  --batch_size 32 \
  --bs 1 \
  --num_edits 100 \
  --use_cache \
  --method ke \
  --ke_alg betaedit \
  --edit_setting batch \
  --edit_modules "layers.{}.gps_conv.mlp.3" \
  --dataset PROTEINS
```

## Argument Descriptions

| Argument | Description                                                                                                                                               |
|----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--gpu` | GPU device ID to use (e.g., `1` means the second GPU)                                                                                                     |
| `--batch_size` | Batch size used during **pre-training** phase (independent from editing batch size)                                                                       |
| `--bs` | **Batch size for batch editing** (how many samples are processed per editing batch)                                                                       |
| `--num_edits` | Size of the edit set (total number of samples to edit)                                                                                                    |
| `--use_cache` | Whether to cache the edited representations $V_e'$. Enable this to speed up repeated experiments                                                          |
| `--method` | Editing method type:<br> - `ft`: Fine-Tuning<br> - `ke`: Use GraphKE framework                                                                            |
| `--ke_alg` | When `--method ke` is set, specifies the GraphKE algorithm:<br> - **`betaedit` (recommended)**<br> - `memit` (also supported)                             |
| `--edit_setting` | Editing strategy:<br> - `batch`: Batch editing (process multiple samples simultaneously)<br> - `sequential`: Sequential editing (edit samples one by one) |
| `--edit_modules` | Target modules to edit within the model. `"layers.{}.gps_conv.mlp.3"`  refers to **FNN** (Feed-Forward Network module)                                    |
| `--dataset` | Name of the dataset to use, e.g., `PROTEINS`, `TRIANGLES`, etc.                                                                                           |


## Dataset-specific BetaEdit defaults

The four main BetaEdit hyperparameters (`mu1`, `mu2`, `edit_modules`, and
`edit_layers`) are recorded in `configs/dataset_edit_defaults.json`. When they
are omitted from the command line, `load_args.py` selects them from the dataset
name. Explicit command-line values always override the recorded defaults.

| Dataset | `mu1` | `mu2` | `edit_modules` | `edit_layers` |
|---|---:|---:|---|---|
| PROTEINS | 100 | 1 | `layers.{}.gps_conv.conv.nn.down_proj` | `3 4` |
| TRIANGLES | 10 | 0.1 | `layers.{}.gps_conv.conv.nn.down_proj` | `7 8` |

