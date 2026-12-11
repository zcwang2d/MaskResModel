# Data manifests

The CSV files in this directory are pair manifests from the local experiment.
They contain the original absolute image paths used on the author's machine.
The image files themselves are not redistributed.

For a new machine, either:

1. place TNO and RoadScene images at the paths recorded in the CSV files; or
2. regenerate manifests with the dataset preparation scripts under `code/`; or
3. edit `ir_path` and `vis_path` to match the local dataset layout.

The expected CSV columns are:

- `pair_id`
- `ir_path`
- `vis_path`
- `rule`

The training/validation split is generated deterministically by
`experiments/train_multi_seed.py` when `--val-csv` is not supplied.
