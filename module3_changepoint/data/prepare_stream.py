"""
Prepares continuous evaluation streams and event metadata for Module 3.
Reads exported error streams from Module 2, extracts continuous ground truth events,
and identifies normal phases with short micro-movements (1-3s) for transparent FAR/hour evaluation.
"""

import os
import json
from typing import Dict, List, Any
import numpy as np


def extract_ground_truth_events(
    timestamps: np.ndarray,
    labels: np.ndarray,
    session_ids: np.ndarray,
    feature_contributions: np.ndarray,
    feature_names: List[str],
    min_event_duration_sec: float = 2.0
) -> List[Dict[str, Any]]:
    """
    Extracts contiguous ground truth anomaly / posture change events per session.
    """
    events = []
    unique_sessions = np.unique(session_ids)
    event_idx = 1

    for sid in unique_sessions:
        mask = (session_ids == sid)
        s_times = timestamps[mask]
        s_labels = labels[mask]
        s_feats = feature_contributions[mask]

        if len(s_times) < 2:
            continue
        dt_step = float(np.median(np.diff(s_times)))

        in_event = False
        start_idx = 0

        for i in range(len(s_labels)):
            if s_labels[i] == 1 and not in_event:
                in_event = True
                start_idx = i
            elif s_labels[i] == 0 and in_event:
                in_event = False
                end_idx = i - 1
                start_t = float(s_times[start_idx])
                end_t = float(s_times[end_idx])
                duration = float(end_t - start_t + dt_step)

                if duration >= min_event_duration_sec:
                    # Find top contributing features during this event
                    mean_contrib = np.mean(s_feats[start_idx:end_idx+1], axis=0)
                    top_indices = np.argsort(mean_contrib)[-3:][::-1]
                    top_feats = [feature_names[j] for j in top_indices]

                    events.append({
                        "event_id": f"evt_{event_idx:03d}",
                        "session_id": str(sid),
                        "start_sec": round(start_t, 3),
                        "end_sec": round(end_t, 3),
                        "duration_sec": round(duration, 3),
                        "event_type": "posture_change",
                        "top_contributing_features": top_feats
                    })
                    event_idx += 1

        if in_event:
            end_idx = len(s_labels) - 1
            start_t = float(s_times[start_idx])
            end_t = float(s_times[end_idx])
            duration = float(end_t - start_t + dt_step)
            if duration >= min_event_duration_sec:
                mean_contrib = np.mean(s_feats[start_idx:end_idx+1], axis=0)
                top_indices = np.argsort(mean_contrib)[-3:][::-1]
                top_feats = [feature_names[j] for j in top_indices]

                events.append({
                    "event_id": f"evt_{event_idx:03d}",
                    "session_id": str(sid),
                    "start_sec": round(start_t, 3),
                    "end_sec": round(end_t, 3),
                    "duration_sec": round(duration, 3),
                    "event_type": "posture_change",
                    "top_contributing_features": top_feats
                })
                event_idx += 1

    return events


def prepare_module3_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mod2_data_dir = os.path.join(base_dir, "module2_baseline", "data")
    mod3_data_dir = os.path.join(base_dir, "module3_changepoint", "data")
    os.makedirs(mod3_data_dir, exist_ok=True)

    # 1. Load exported error stream from Module 2
    stream_npz_path = os.path.join(mod3_data_dir, "module2_best_error_stream.npz")
    assert os.path.exists(stream_npz_path), f"Module 2 error stream not found at: {stream_npz_path}"
    stream_data = np.load(stream_npz_path, allow_pickle=True)

    timestamps = stream_data["timestamps"]
    labels = stream_data["labels"]
    session_ids = stream_data["session_ids"]
    feat_contribs = stream_data["feature_contributions"]
    feature_names = list(stream_data["feature_names"])
    norm_errors = stream_data["normalized_errors"]

    # 2. Extract ground truth events
    gt_events = extract_ground_truth_events(
        timestamps=timestamps,
        labels=labels,
        session_ids=session_ids,
        feature_contributions=feat_contribs,
        feature_names=feature_names,
        min_event_duration_sec=2.0
    )

    # 3. Analyze micro-movements in normal phases (1-3s spikes)
    normal_windows = (labels == 0)
    norm_err_normal = norm_errors[normal_windows]
    micro_spikes = (norm_err_normal > 1.0)
    micro_spike_ratio = float(np.mean(micro_spikes))

    # Calculate total normal duration
    unique_sessions = np.unique(session_ids)
    total_normal_sec = 0.0
    total_stream_sec = 0.0

    session_summaries = {}
    for sid in unique_sessions:
        s_mask = (session_ids == sid)
        s_ts = timestamps[s_mask]
        s_labels = labels[s_mask]
        s_dur = float(s_ts[-1] - s_ts[0])
        dt_step = float(np.median(np.diff(s_ts)))
        s_norm_dur = float(np.sum(s_labels == 0) * dt_step)
        total_normal_sec += s_norm_dur
        total_stream_sec += s_dur

        s_evs = [e for e in gt_events if e["session_id"] == sid]
        session_summaries[str(sid)] = {
            "total_windows": int(np.sum(s_mask)),
            "duration_sec": round(s_dur, 1),
            "normal_duration_sec": round(s_norm_dur, 1),
            "dt_step_sec": round(dt_step, 2),
            "event_count": len(s_evs)
        }

    # 4. Save ground truth events json
    gt_path = os.path.join(mod3_data_dir, "ground_truth_events.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_events, f, indent=2)

    # 5. Save summary stream metadata
    stream_meta = {
        "dataset_name": "MultiPosture-Test-Stream",
        "total_windows": len(timestamps),
        "total_stream_duration_sec": round(total_stream_sec, 2),
        "total_normal_duration_sec": round(total_normal_sec, 2),
        "total_normal_hours": round(total_normal_sec / 3600.0, 4),
        "event_count": len(gt_events),
        "evaluation_tolerance_sec": 3.0,
        "sample_rate_step_hz": 5.0,  # dt = 0.2s
        "micro_movement_spike_ratio_normal": round(micro_spike_ratio, 4),
        "sessions": session_summaries
    }
    meta_path = os.path.join(mod3_data_dir, "module3_stream_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(stream_meta, f, indent=2)

    print("[*] Module 3 Stream Data Successfully Prepared:")
    print(f"  Test stream windows: {len(timestamps):,}")
    print(f"  Extracted ground-truth events: {len(gt_events)} across {len(unique_sessions)} sessions")
    print(f"  Total stream duration: {total_stream_sec:.1f}s | Total normal duration: {total_normal_sec:.1f}s ({total_normal_sec / 3600.0:.3f} hours)")
    print(f"  Micro-motion spike ratio in normal phases (Z > 1.0): {micro_spike_ratio:.1%}")
    print(f"  Saved ground-truth events to: {gt_path}")
    print(f"  Saved stream metadata to: {meta_path}")

    return gt_events, stream_meta


if __name__ == "__main__":
    prepare_module3_data()
