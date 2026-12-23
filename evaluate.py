import os
import random

import matplotlib.pyplot as plt
import hydra
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from hydra.utils import get_class
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from gnn_ssl.models.base.utils import load_checkpoint

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _compute_batch_metrics(batch, batch_idx, models, metrics, save_grids=False):
    x, y = batch[0]

    x = _dict_to_device(x, DEVICE)
    y = _dict_to_device(y, DEVICE)
    
    results, predictions, grids = {}, {}, {}

    for model_name, model in models.items():
        x_model = _clone_dict(x)
        y_hat = model(x_model)
        # Estimated (x, y), the position the metrics score
        predictions[model_name] = y_hat["source_coordinates"].detach().cpu()
        results[model_name] = {}
        for metric_name, metric in metrics.items():
            values = metric(y_hat, y)
            if isinstance(values, dict): # It computed multiple metrics
                results[model_name].update(values)
            else:
                results[model_name][metric_name] = values.detach().cpu()
        # Raw output grid (evaluation.save_grids); grid models and SLF only (TDOA has none).
        # Targets are read after the metrics, which reduce them to (batch, 2).
        if save_grids and "grid" in y_hat:
            grids[model_name] = {
                "grid": y_hat["grid"].detach().cpu(),
                "pred": predictions[model_name],
                "room_dims": x["metadata"]["global"]["room_dims"][:, :2].detach().cpu(),
                "source_coordinates": y["source_coordinates"].reshape(-1, y["source_coordinates"].shape[-1])[:, :2].detach().cpu(),
            }
    return results, predictions, grids


def _evaluate_dataset(dataset_name: str, config: DictConfig, models: dict, metrics: dict, batch_size: int):
    print(f"Evaluating models on dataset '{dataset_name}'")
    # 1. Load evaluation dataset
    dataset_config = config["dataset"]
    inputs = config["inputs_eval"]

    dataloader = get_class(dataset_config["class"])
    dataset = dataloader(config, inputs["dataset_paths"][dataset_name], batch_size=batch_size)

    # Only evaluate on compatible models
    models = {
        model_name: model["model"] for model_name, model in models.items()
        if dataset_name in model["evaluate_on"]
    }

    # Deterministic 0.5 s crop: the loader crops with Python's `random`, which each
    # DataLoader worker seeds from the torch RNG. Reseeding here makes the crops of
    # this test set independent of run, model and dataset order.
    seed = config["evaluation"].get("seed")
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    grids_dir = config["evaluation"]["grids_dir"] if config["evaluation"].get("save_grids") else None
    metrics = _compute_metrics(dataset_name, dataset, models, metrics, grids_dir)

    return metrics


def load_models(config):
    """The one model of this call (config/evaluate.yaml), keyed by its results label:
    model.name in capitals (GNN_GCC, TDOA, ...), the model column of the CSVs."""
    model_config = config["model"]
    model = get_class(model_config["class"])(model_config)
    models = {
        model_config["name"].upper(): {
            "model": model.to(DEVICE).eval(),
            "evaluate_on": config["evaluation"]["evaluate_on"],
        }
    }

    # Checkpoint for trained models; null for classical baselines
    checkpoint_path = config["inputs_eval"]["checkpoint_path"]
    if checkpoint_path is not None:
        load_checkpoint(model, checkpoint_path)

    return models


def _load_metrics(config):
    metrics = {}
    for metric_name, metric_config in config["evaluation"]["metrics"].items():
        metric_class = metric_config["class"]
        metric_config = metric_config["config"] if "config" in metric_config else {}
        metric = get_class(metric_class)(**metric_config)
        metrics[metric_name] = metric

    return metrics


def _compute_metrics(dataset_name: str, dataloader: DataLoader, models: dict, metrics: dict,
                     grids_dir: str = None):
    if not models:
        return pd.DataFrame()

    # 1. Compute metrics for all batches
    batch_metrics, batch_predictions, batch_grids = [], [], []
    for i, batch in enumerate(tqdm(dataloader)):
        results, predictions, grids = _compute_batch_metrics(
            batch, i, models, metrics, save_grids=grids_dir is not None)
        batch_metrics.append(results)
        batch_predictions.append(predictions)
        batch_grids.append(grids)

    if grids_dir is not None:
        _save_grids(batch_grids, dataset_name, grids_dir)

    # 2. Group metrics for all batches
    metrics = _group_batch_metrics(batch_metrics, batch_predictions, dataset_name)

    # 3. Compute aggregate metrics
    _plot_histograms(metrics, dataset_name)
    
    return metrics


def _group_batch_metrics(batch_metrics: list, batch_predictions: list, dataset_name: str):
    "Group batch metrics into a Pandas dataframe"
    metrics = {}
    df_metrics = []

    model_names = list(batch_metrics[0].keys())
    metric_names = list(batch_metrics[0][model_names[0]].keys())

    for model_name in batch_metrics[0].keys():
        metrics[model_name] = {}
        predictions = torch.cat([p[model_name] for p in batch_predictions])
        metric_names = batch_metrics[0][model_name].keys()
        for metric_name in metric_names:
            errors = torch.cat([result[model_name][metric_name] for result in batch_metrics])
            metrics[model_name][metric_name] = errors

            df = pd.DataFrame.from_dict({
                "value": errors.tolist(),
                "model": [model_name]*len(errors),
                "metric": [metric_name]*len(errors),
                "dataset": [dataset_name]*len(errors)} ,orient='index').transpose()
            df["pred_x"], df["pred_y"] = predictions[:, 0].tolist(), predictions[:, 1].tolist()
                
            df_metrics.append(df)

    return pd.concat(df_metrics)


def _save_grids(batch_grids: list, dataset_name: str, grids_dir: str):
    """Raw output grids of one test set (evaluation.save_grids): <grids_dir>/<dataset>.npz with
    grid (N, n, n), pred (N, 2) (the argmax decoding the metrics scored), room_dims (N, 2),
    source_coordinates (N, 2); rows in per-sample CSV order (sample_idx). One model per call."""
    for model_name in batch_grids[0].keys():
        arrays = {
            key: torch.cat([g[model_name][key] for g in batch_grids]).numpy()
            for key in batch_grids[0][model_name].keys()
        }
        arrays["grid"] = arrays["grid"].astype(np.float32)
        os.makedirs(grids_dir, exist_ok=True)
        path = os.path.join(grids_dir, f"{dataset_name}.npz")
        np.savez(path, model=model_name, **arrays)
        print(f"Wrote {path}")


def _plot_histograms(df: pd.DataFrame, dataset_name: str):
    """Plot one histogram per metric, comparing all models for a given dataset
    """

    # the first key in the dict is the model, the second is the metric
    
    metric_names = df["metric"].unique()

    # Create a plot for each metric
    for metric_name in metric_names:
        fig, ax = plt.subplots()
        ax.set_title(f"{metric_name}")
        df_metric = df[df["metric"] == metric_name]
        try:
            sns.histplot(
                df_metric, x="value",
                hue="model", multiple="layer",
                palette="Blues",
                ax=ax
            )
        except TypeError:
            continue

        ax.set_xlabel("Error (m)")
        ax.set_ylabel("Num. test cases")
        os.makedirs("outputs", exist_ok=True)
        plt.savefig(f"outputs/{dataset_name}_{metric_name}.png")
        plt.close(fig)


@hydra.main(config_path="config", config_name="evaluate", version_base=None)
def main(config: DictConfig):
    """Evaluate the model and produce histograms
    Args:
        config (DictConfig): Configuration automatically loaded by Hydra.
                                        See the config/ directory for the configuration
    """

    # 1. Load models and checkpoints
    models = load_models(config)

    # 2. Load metrics
    metrics = _load_metrics(config)

    # 3. Evaluate metrics for every model, for each dataset
    inputs = config["inputs_eval"]
    dataset_names = list(inputs["dataset_paths"].keys())
    batch_size = config["evaluation"]["batch_size"]

    results = []
    for dataset_name in dataset_names:
        dataset_results = _evaluate_dataset(dataset_name, config, models, metrics, batch_size)
        results.append(dataset_results)

    results = pd.concat(results, ignore_index=True)
    
    results.to_csv("results.csv")
    _write_per_sample(results, config)


def _write_per_sample(results: pd.DataFrame, config: DictConfig):
    """Per-sample CSV for scripts/analyze.py: results (with the predicted pred_x, pred_y)
    plus sample_idx (position in the test set), seed and checkpoint of the trained run
    (empty for baselines), run label."""
    checkpoint_path = config["inputs_eval"]["checkpoint_path"]
    df = results.copy()
    df["sample_idx"] = df.groupby("dataset", sort=False).cumcount()
    df["seed"] = config["training"]["seed"] if checkpoint_path is not None else pd.NA
    df["run_label"] = config["evaluation"]["run_name"]
    df["checkpoint"] = checkpoint_path if checkpoint_path is not None else pd.NA
    path = config["evaluation"]["per_sample_csv"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Wrote {path}")


def _dict_to_device(d, device):
    new_d = {}
    for key, value in d.items():
        if isinstance(value, torch.Tensor):
            new_d[key] = value.to(device)
        elif isinstance(value, dict):
            new_d[key] = _dict_to_device(value, device)
        else:
            new_d[key] = value
    return new_d


def _clone_dict(d):
    new_d = {}
    for key, value in d.items():
        if isinstance(value, torch.Tensor):
            new_d[key] = value.clone()
        elif isinstance(value, dict):
            new_d[key] = _clone_dict(value)
        else:
            new_d[key] = value
    return new_d


if __name__ == "__main__":
    main()
