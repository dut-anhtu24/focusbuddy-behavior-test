"""
Evaluator for Module 2: Metrics (AUROC, AUPRC, Best F1, Latency, Params)
and Contract 3.2 stream generation.
"""

import time
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from .models import StatisticalBaseline, masked_feature_errors
from .contracts import BaselineErrorOutput


class Module2Evaluator:
    """
    Evaluator for baseline learning models.
    Calculates reconstruction/prediction error, standardizes against validation baseline,
    computes AUROC, AUPRC, F1-score, inference latency, and exports error streams.
    """
    def __init__(self, device: Optional[str] = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    def extract_errors(
        self,
        model: Union[nn.Module, StatisticalBaseline],
        dataloader: DataLoader,
        val_mean: Optional[float] = None,
        val_std: Optional[float] = None
    ) -> Dict[str, np.ndarray]:
        """
        Extracts raw errors, feature contributions, normalized errors, labels, timestamps, and quality flags.
        """
        all_raw_errors = []
        all_feature_contribs = []
        all_labels = []
        all_timestamps = []
        all_qualities = []
        all_sessions = []

        is_torch = isinstance(model, nn.Module)
        if is_torch:
            model.eval()
            model.to(self.device)

        with torch.no_grad():
            for batch in dataloader:
                x_t = batch["X"]
                mask_t = batch["mask"]

                if is_torch:
                    x_dev = x_t.to(self.device)
                    mask_dev = mask_t.to(self.device)

                    if hasattr(model, "forward") and hasattr(model, "tcn"):
                        # Causal TCN Predictor
                        pred = model(x_dev)
                        target = x_dev[:, 1:, :]
                        pred_shifted = pred[:, :-1, :]
                        mask_shifted = mask_dev[:, 1:, :]
                        diff_sq = (pred_shifted - target) ** 2 * mask_shifted
                        valid_per_feat = torch.sum(mask_shifted, dim=1) + 1e-8
                        feat_err = torch.sum(diff_sq, dim=1) / valid_per_feat  # (B, F)
                        raw_err = torch.mean(feat_err, dim=1)                  # (B,)
                    elif hasattr(model, "compute_context_aware_error"):
                        # ContextAwareAutoencoder
                        raw_err, feat_err, _ = model.compute_context_aware_error(x_dev, mask_dev)
                    elif hasattr(model, "encode") and hasattr(model, "decode"):
                        # VAE
                        recon_x, _, _ = model(x_dev)
                        feat_err = masked_feature_errors(recon_x, x_dev, mask_dev)
                        raw_err = torch.mean(feat_err, dim=1)
                    else:
                        # LSTM-AE or Transformer-AE
                        recon_x = model(x_dev)
                        feat_err = masked_feature_errors(recon_x, x_dev, mask_dev)
                        raw_err = torch.mean(feat_err, dim=1)

                    raw_err_np = raw_err.cpu().numpy()
                    feat_err_np = feat_err.cpu().numpy()
                else:
                    # Statistical Baseline (numpy)
                    raw_err_np, feat_err_np = model.predict_window_error(x_t.numpy(), mask_t.numpy())

                all_raw_errors.append(raw_err_np)
                all_feature_contribs.append(feat_err_np)

                if "label" in batch:
                    all_labels.append(batch["label"].numpy())
                if "timestamp" in batch:
                    all_timestamps.append(batch["timestamp"].numpy())
                if "session_id" in batch:
                    all_sessions.extend(batch["session_id"])

                # Quality flag: valid if average presence ratio and confidence >= threshold
                # mask is (B, T, F). Check mean mask per window
                mean_mask = mask_t.mean(dim=(1, 2)).numpy()
                all_qualities.append(mean_mask >= 0.5)

        raw_errors = np.concatenate(all_raw_errors, axis=0)
        feature_contribs = np.concatenate(all_feature_contribs, axis=0)

        # Baseline normalization: Z-score relative to normal validation baseline
        if val_mean is None or val_std is None:
            # Use own stats (e.g. when evaluating validation set itself)
            calc_mean = float(np.mean(raw_errors))
            calc_std = float(np.std(raw_errors) + 1e-6)
            norm_errors = (raw_errors - calc_mean) / calc_std
        else:
            calc_mean = val_mean
            calc_std = max(val_std, 1e-6)
            norm_errors = (raw_errors - val_mean) / calc_std

        # Clean any non-finite values if present
        norm_errors = np.nan_to_num(norm_errors, nan=0.0, posinf=10.0, neginf=-10.0)

        results = {
            "raw_errors": raw_errors,
            "normalized_errors": norm_errors,
            "feature_contributions": feature_contribs,
            "baseline_mean": calc_mean,
            "baseline_std": calc_std
        }
        if all_labels:
            results["labels"] = np.concatenate(all_labels, axis=0)
        if all_timestamps:
            results["timestamps"] = np.concatenate(all_timestamps, axis=0)
        if all_qualities:
            results["quality_flags"] = np.concatenate(all_qualities, axis=0)
        if all_sessions:
            results["session_ids"] = all_sessions

        return results

    def measure_latency(
        self,
        model: Union[nn.Module, StatisticalBaseline],
        sample_batch: torch.Tensor,
        sample_mask: torch.Tensor,
        n_warmup: int = 20,
        n_iters: int = 100
    ) -> float:
        """
        Measures inference latency in milliseconds per single window.
        """
        is_torch = isinstance(model, nn.Module)
        single_x = sample_batch[:1]
        single_m = sample_mask[:1]

        if is_torch:
            model.eval()
            model.to(self.device)
            single_x = single_x.to(self.device)
            single_m = single_m.to(self.device)

            # Warmup
            with torch.no_grad():
                for _ in range(n_warmup):
                    _ = model(single_x)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

            # Benchmark
            start_time = time.perf_counter()
            with torch.no_grad():
                for _ in range(n_iters):
                    _ = model(single_x)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_time = time.perf_counter() - start_time
        else:
            np_x = single_x.numpy()
            np_m = single_m.numpy()
            for _ in range(n_warmup):
                _ = model.predict_window_error(np_x, np_m)
            start_time = time.perf_counter()
            for _ in range(n_iters):
                _ = model.predict_window_error(np_x, np_m)
            total_time = time.perf_counter() - start_time

        return (total_time / n_iters) * 1000.0  # ms/window

    def evaluate_model(
        self,
        model_name: str,
        model: Union[nn.Module, StatisticalBaseline],
        val_loader: DataLoader,
        test_loader: DataLoader
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        """
        Comprehensive evaluation of a model on Test set.
        Returns:
            metrics: Dict with AUROC, AUPRC, Best_F1, Latency_ms, Params
            test_results: Dict with arrays of errors, labels, etc.
        """
        # 1. Baseline stats from Validation set (normal rhythm)
        val_res = self.extract_errors(model, val_loader)
        val_mean = val_res["baseline_mean"]
        val_std = val_res["baseline_std"]

        # 2. Extract errors on Test set
        test_res = self.extract_errors(model, test_loader, val_mean=val_mean, val_std=val_std)
        y_true = test_res["labels"]
        norm_scores = test_res["normalized_errors"]

        # 3. AUROC & AUPRC
        auroc = float(roc_auc_score(y_true, norm_scores))
        precisions, recalls, thresholds = precision_recall_curve(y_true, norm_scores)
        auprc = float(auc(recalls, precisions))

        # 4. Vectorized Best F1-score across thresholds
        f1_scores = 2.0 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
        if len(f1_scores) > 0:
            best_idx = int(np.argmax(f1_scores))
            best_f1 = float(f1_scores[best_idx])
            best_th = float(thresholds[best_idx])
        else:
            best_f1 = 0.0
            best_th = 0.0

        # 5. Measure Latency
        first_batch = next(iter(test_loader))
        lat_ms = self.measure_latency(model, first_batch["X"], first_batch["mask"])

        # 6. Parameter count
        param_count = model.count_parameters()

        metrics = {
            "model_name": model_name,
            "auroc": auroc,
            "auprc": auprc,
            "best_f1": best_f1,
            "best_threshold": best_th,
            "latency_ms": lat_ms,
            "param_count": param_count,
            "val_mean": val_mean,
            "val_std": val_std
        }
        return metrics, test_res

    def export_error_stream(
        self,
        test_results: Dict[str, np.ndarray],
        output_csv_path: str
    ) -> List[BaselineErrorOutput]:
        """
        Converts test extraction into Contract 3.2 BaselineErrorOutput stream and saves to CSV.
        """
        timestamps = test_results["timestamps"]
        raw_errors = test_results["raw_errors"]
        norm_errors = test_results["normalized_errors"]
        feat_contribs = test_results["feature_contributions"]
        qualities = test_results["quality_flags"]

        stream_items: List[BaselineErrorOutput] = []
        lines = ["timestamp_sec,raw_error,normalized_error,quality_flag"]

        for i in range(len(timestamps)):
            item = BaselineErrorOutput(
                timestamp_sec=float(timestamps[i]),
                raw_error=float(raw_errors[i]),
                normalized_error=float(norm_errors[i]),
                feature_contributions=feat_contribs[i],
                quality_flag=bool(qualities[i])
            )
            stream_items.append(item)
            lines.append(f"{item.timestamp_sec:.2f},{item.raw_error:.6f},{item.normalized_error:.6f},{item.quality_flag}")

        with open(output_csv_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return stream_items
