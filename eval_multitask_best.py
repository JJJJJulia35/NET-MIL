#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import glob
import json
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    f1_score,
)

from model import MultiTaskTwoBranchMIL


# =========================
# IO
# =========================
def load_features(h5_path: str) -> np.ndarray:
    import h5py
    with h5py.File(h5_path, "r") as f:
        feats = f["features"][:]
    return feats


def get_feature_bag_path(data_dir: str, slide_id: str) -> str:
    sid = str(slide_id)
    return os.path.join(data_dir, sid, f"{sid}_features.h5")


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# Model helpers
# =========================
def build_model(
    input_feature_size_g: int,
    input_feature_size_c: int,
    model_size: str = "small",
    p_dropout_fc: float = 0.5,
    p_dropout_atn: float = 0.25,
    n_classes_g: int = 2,
    n_classes_c: int = 2,
) -> torch.nn.Module:
    model = MultiTaskTwoBranchMIL(
        model_size=model_size,
        input_feature_size_g=input_feature_size_g,
        input_feature_size_c=input_feature_size_c,
        dropout=True,
        p_dropout_fc=p_dropout_fc,
        p_dropout_atn=p_dropout_atn,
        n_classes_g=n_classes_g,
        n_classes_c=n_classes_c,
    )
    return model


def load_state_dict_flexible(model: torch.nn.Module, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)


# =========================
# Fold style detection
# =========================
def detect_fold_columns(df: pd.DataFrame):
    fold_pairs = []
    for col in df.columns:
        if col.startswith("fold-"):
            parts = col.split("-")
            if len(parts) == 2:
                try:
                    fid = int(parts[1])
                    fold_pairs.append((fid, col))
                except ValueError:
                    pass
    fold_pairs.sort(key=lambda x: x[0])
    fold_ids = [x[0] for x in fold_pairs]
    fold_cols = [x[1] for x in fold_pairs]
    return fold_ids, fold_cols


# =========================
# Checkpoint resolve (supports glob)
# =========================
def resolve_ckpt(path_or_pattern: str, fold: int = None) -> str:
    if path_or_pattern is None:
        raise ValueError("Checkpoint path/pattern is None")

    s = path_or_pattern
    if fold is not None and "{fold}" in s:
        s = s.format(fold=fold)

    if any(ch in s for ch in ["*", "?", "["]):
        cands = [c for c in glob.glob(s, recursive=True) if os.path.isfile(c)]

        if len(cands) == 0 and s.endswith(".pt"):
            s2 = s[:-3] + ".pth"
            cands = [c for c in glob.glob(s2, recursive=True) if os.path.isfile(c)]
        if len(cands) == 0 and s.endswith(".pth"):
            s2 = s[:-4] + ".pt"
            cands = [c for c in glob.glob(s2, recursive=True) if os.path.isfile(c)]

        if len(cands) == 0:
            raise FileNotFoundError(f"Checkpoint glob not found: {s}")

        cands.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return cands[0]

    if os.path.isfile(s):
        return s

    if os.path.isdir(s):
        cands = []
        cands += glob.glob(os.path.join(s, "*.pt"))
        cands += glob.glob(os.path.join(s, "*.pth"))
        if len(cands) == 0:
            cands += glob.glob(os.path.join(s, "**/*.pt"), recursive=True)
            cands += glob.glob(os.path.join(s, "**/*.pth"), recursive=True)

        cands = [c for c in cands if os.path.isfile(c)]
        if len(cands) == 0:
            raise FileNotFoundError(f"No checkpoint files found in dir: {s}")

        cands.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return cands[0]

    raise FileNotFoundError(f"Invalid checkpoint path/pattern: {s}")


# =========================
# Metrics
# =========================
def safe_auc_binary(y_true, prob_pos):
    y_true = np.asarray(y_true, dtype=int)
    prob_pos = np.asarray(prob_pos, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, prob_pos))


def cm_to_stats(cm):
    cm = np.asarray(cm, dtype=int)
    if cm.shape != (2, 2):
        raise ValueError(f"Expected 2x2 confusion matrix, got {cm.shape}")

    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total > 0 else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # recall of positive
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    balanced_accuracy = (
        (sensitivity + specificity) / 2.0
        if (not np.isnan(sensitivity) and not np.isnan(specificity))
        else float("nan")
    )
    youden = (
        sensitivity + specificity - 1.0
        if (not np.isnan(sensitivity) and not np.isnan(specificity))
        else float("nan")
    )

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "npv": float(npv),
        "youden": float(youden),
    }


def compute_metrics_binary(y_true, probs_2col, preds, class_names):
    y_true = np.asarray(y_true, dtype=int)
    preds = np.asarray(preds, dtype=int)
    probs_2col = np.asarray(probs_2col, dtype=float)

    if len(y_true) == 0:
        cm = np.zeros((2, 2), dtype=int)
        return {
            "accuracy": float("nan"),
            "auc": float("nan"),
            "f1": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "npv": float("nan"),
            "youden": float("nan"),
            "report": "EMPTY",
        }, cm

    auc = safe_auc_binary(y_true, probs_2col[:, 1])
    f1 = float(f1_score(y_true, preds, average="binary", zero_division=0))

    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    stats = cm_to_stats(cm)

    report = classification_report(
        y_true, preds, target_names=class_names, zero_division=0, digits=4
    )

    metrics = {
        "accuracy": stats["accuracy"],
        "auc": auc,
        "f1": f1,
        "sensitivity": stats["sensitivity"],
        "specificity": stats["specificity"],
        "balanced_accuracy": stats["balanced_accuracy"],
        "precision": stats["precision"],
        "npv": stats["npv"],
        "youden": stats["youden"],
        "report": report,
    }
    return metrics, cm


def apply_threshold(prob_pos, t):
    return (np.asarray(prob_pos, dtype=float) >= float(t)).astype(int)


def choose_threshold_binary(
    y_true,
    prob_pos,
    class_names,
    strategy="youden",
    t_min=0.1,
    t_max=0.9,
    steps=81,
):
    """
    strategy:
      - youden
      - balanced_accuracy
      - f1
    """
    y_true = np.asarray(y_true, dtype=int)
    prob_pos = np.asarray(prob_pos, dtype=float)

    if len(y_true) == 0:
        return {
            "best_threshold": 0.5,
            "selection_metric": strategy,
            "selection_score": float("nan"),
            "metrics": None,
            "cm": None,
            "report": "EMPTY",
        }

    probs_2col = np.stack([1.0 - prob_pos, prob_pos], axis=1)

    best_t = 0.5
    best_score = -np.inf
    best_metrics = None
    best_cm = None

    for t in np.linspace(t_min, t_max, steps):
        preds = apply_threshold(prob_pos, t)
        metrics_t, cm_t = compute_metrics_binary(y_true, probs_2col, preds, class_names)

        if strategy == "youden":
            score = metrics_t["youden"]
        elif strategy == "balanced_accuracy":
            score = metrics_t["balanced_accuracy"]
        elif strategy == "f1":
            score = metrics_t["f1"]
        else:
            raise ValueError(f"Unknown threshold strategy: {strategy}")

        if np.isnan(score):
            continue

        if score > best_score:
            best_score = float(score)
            best_t = float(t)
            best_metrics = metrics_t
            best_cm = cm_t

    if best_metrics is None:
        preds = apply_threshold(prob_pos, 0.5)
        best_metrics, best_cm = compute_metrics_binary(y_true, probs_2col, preds, class_names)
        best_score = float("nan")
        best_t = 0.5

    return {
        "best_threshold": float(best_t),
        "selection_metric": strategy,
        "selection_score": float(best_score) if not np.isnan(best_score) else float("nan"),
        "metrics": best_metrics,
        "cm": best_cm,
        "report": best_metrics["report"],
    }


# =========================
# Plots
# =========================
def save_confusion_matrix(cm, class_names, out_png):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def save_roc_binary(y_true, prob_pos, auc, out_png):
    y_true = np.asarray(y_true, dtype=int)
    prob_pos = np.asarray(prob_pos, dtype=float)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, prob_pos)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# =========================
# Inference (two-branch)
# =========================
def infer_slides_two_branch(model, device, slide_ids, data_dir_g, data_dir_c):
    probs_g_list, preds_g_list = [], []
    probs_c_list, preds_c_list = [], []

    for sid in slide_ids:
        sid = str(sid)

        h5_g = get_feature_bag_path(data_dir_g, sid)
        h5_c = get_feature_bag_path(data_dir_c, sid)

        if not os.path.isfile(h5_g):
            raise FileNotFoundError(f"[G] Missing feature file: {h5_g}")
        if not os.path.isfile(h5_c):
            raise FileNotFoundError(f"[CgA] Missing feature file: {h5_c}")

        feats_g = load_features(h5_g)
        feats_c = load_features(h5_c)

        feats_g = torch.from_numpy(feats_g).float().to(device)
        feats_c = torch.from_numpy(feats_c).float().to(device)

        with torch.no_grad():
            logits_g, prob_g, hat_g, logits_c, prob_c, hat_c, _, _ = model(feats_g, feats_c)

        prob_g = prob_g.squeeze(0).detach().cpu().numpy()
        prob_c = prob_c.squeeze(0).detach().cpu().numpy()
        pred_g = int(hat_g.item())
        pred_c = int(hat_c.item())

        probs_g_list.append(prob_g)
        preds_g_list.append(pred_g)
        probs_c_list.append(prob_c)
        preds_c_list.append(pred_c)

    probs_g = np.stack(probs_g_list, axis=0)
    preds_g = np.asarray(preds_g_list, dtype=int)
    probs_c = np.stack(probs_c_list, axis=0)
    preds_c = np.asarray(preds_c_list, dtype=int)

    return (probs_g, preds_g), (probs_c, preds_c)


# =========================
# Save helpers
# =========================
def metrics_brief_dict(metrics):
    keys = [
        "accuracy",
        "auc",
        "f1",
        "sensitivity",
        "specificity",
        "balanced_accuracy",
        "precision",
        "npv",
        "youden",
    ]
    out = {}
    for k in keys:
        v = metrics.get(k, None)
        if isinstance(v, float) and np.isnan(v):
            out[k] = None
        else:
            out[k] = v
    return out


def write_metrics_txt(
    out_txt,
    title,
    ckpt_path,
    metrics_g,
    cm_g,
    metrics_c,
    cm_c,
    threshold_strategy=None,
    threshold_info_g=None,
    threshold_info_c=None,
    fixed_info_g=None,
    fixed_info_c=None,
):
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"{title}\n")
        f.write(f"checkpoint: {ckpt_path}\n\n")

        if threshold_strategy is not None:
            f.write(f"threshold_selection_strategy: {threshold_strategy}\n\n")

        f.write("=== Task G (G1/G2) ===\n")
        f.write(json.dumps(metrics_brief_dict(metrics_g), ensure_ascii=False, indent=2) + "\n\n")
        f.write("Classification report (current predictions):\n")
        f.write(metrics_g["report"] + "\n\n")
        f.write("Confusion matrix:\n")
        f.write(str(cm_g) + "\n\n")

        if threshold_info_g is not None:
            f.write("Chosen threshold info (G):\n")
            f.write(json.dumps({
                "best_threshold": threshold_info_g["best_threshold"],
                "selection_metric": threshold_info_g["selection_metric"],
                "selection_score": threshold_info_g["selection_score"],
            }, ensure_ascii=False, indent=2) + "\n\n")
            f.write("Metrics at chosen threshold (G):\n")
            f.write(json.dumps(metrics_brief_dict(threshold_info_g["metrics"]), ensure_ascii=False, indent=2) + "\n\n")
            f.write("Classification report (chosen threshold):\n")
            f.write(threshold_info_g["report"] + "\n\n")

        if fixed_info_g is not None:
            f.write("Fixed threshold info (G):\n")
            f.write(json.dumps({
                "fixed_threshold": fixed_info_g["fixed_threshold"],
                "metrics": metrics_brief_dict(fixed_info_g["metrics"]),
            }, ensure_ascii=False, indent=2) + "\n\n")
            f.write("Classification report (fixed threshold):\n")
            f.write(fixed_info_g["metrics"]["report"] + "\n\n")
            f.write("Confusion matrix (fixed threshold):\n")
            f.write(str(np.asarray(fixed_info_g["cm"])) + "\n\n")

        f.write("=== Task CgA ===\n")
        f.write(json.dumps(metrics_brief_dict(metrics_c), ensure_ascii=False, indent=2) + "\n\n")
        f.write("Classification report (current predictions):\n")
        f.write(metrics_c["report"] + "\n\n")
        f.write("Confusion matrix:\n")
        f.write(str(cm_c) + "\n\n")

        if threshold_info_c is not None:
            f.write("Chosen threshold info (CgA):\n")
            f.write(json.dumps({
                "best_threshold": threshold_info_c["best_threshold"],
                "selection_metric": threshold_info_c["selection_metric"],
                "selection_score": threshold_info_c["selection_score"],
            }, ensure_ascii=False, indent=2) + "\n\n")
            f.write("Metrics at chosen threshold (CgA):\n")
            f.write(json.dumps(metrics_brief_dict(threshold_info_c["metrics"]), ensure_ascii=False, indent=2) + "\n\n")
            f.write("Classification report (chosen threshold):\n")
            f.write(threshold_info_c["report"] + "\n\n")

        if fixed_info_c is not None:
            f.write("Fixed threshold info (CgA):\n")
            f.write(json.dumps({
                "fixed_threshold": fixed_info_c["fixed_threshold"],
                "metrics": metrics_brief_dict(fixed_info_c["metrics"]),
            }, ensure_ascii=False, indent=2) + "\n\n")
            f.write("Classification report (fixed threshold):\n")
            f.write(fixed_info_c["metrics"]["report"] + "\n\n")
            f.write("Confusion matrix (fixed threshold):\n")
            f.write(str(np.asarray(fixed_info_c["cm"])) + "\n\n")


def save_predictions_csv(
    out_csv,
    fold_tag,
    slide_ids,
    y_g,
    pred_g,
    prob_g,
    y_c,
    pred_c,
    prob_c,
):
    df_out = pd.DataFrame({
        "fold_tag": [fold_tag] * len(slide_ids),
        "slide_id": [str(x) for x in slide_ids],

        "label_g": y_g,
        "pred_g": pred_g,
        "prob_g0": prob_g[:, 0],
        "prob_g1": prob_g[:, 1],

        "label_cga": y_c,
        "pred_cga": pred_c,
        "prob_cga0": prob_c[:, 0],
        "prob_cga1": prob_c[:, 1],
    })
    df_out.to_csv(out_csv, index=False)


# =========================
# Eval one split (argmax + chosen threshold)
# =========================
def eval_split_two_task(df_split, fold_tag, ckpt_path, args, device, out_subdir):
    os.makedirs(out_subdir, exist_ok=True)

    slide_ids = df_split["slide_id"].astype(str).tolist()
    y_g = df_split["label"].astype(int).values

    if "label_cga" in df_split.columns:
        y_c_raw = df_split["label_cga"].values
        y_c = np.array([-1 if pd.isna(x) else int(x) for x in y_c_raw], dtype=int)
    else:
        y_c = np.full(len(df_split), -1, dtype=int)

    model = build_model(
        input_feature_size_g=args.input_feature_size_g,
        input_feature_size_c=args.input_feature_size_cga,
        model_size=args.model_size,
        p_dropout_fc=args.p_dropout_fc,
        p_dropout_atn=args.p_dropout_atn,
        n_classes_g=2,
        n_classes_c=2,
    )
    load_state_dict_flexible(model, ckpt_path, device)
    model.to(device)
    model.eval()

    (prob_g, pred_g_argmax), (prob_c, pred_c_argmax) = infer_slides_two_branch(
        model=model,
        device=device,
        slide_ids=slide_ids,
        data_dir_g=args.data_dir_g,
        data_dir_c=args.data_dir_cga,
    )

    class_names_g = ["G1", "G2"]
    class_names_c = ["CgA-", "CgA+"]

    # ---- argmax / 0.5 threshold metrics ----
    metrics_g_argmax, cm_g_argmax = compute_metrics_binary(y_g, prob_g, pred_g_argmax, class_names_g)

    valid_c = (y_c >= 0)
    if np.any(valid_c):
        metrics_c_argmax, cm_c_argmax = compute_metrics_binary(
            y_c[valid_c], prob_c[valid_c], pred_c_argmax[valid_c], class_names_c
        )
    else:
        metrics_c_argmax = {
            "accuracy": float("nan"),
            "auc": float("nan"),
            "f1": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "npv": float("nan"),
            "youden": float("nan"),
            "report": "NO_CGA_LABELS",
        }
        cm_c_argmax = np.zeros((2, 2), dtype=int)

    pred_csv_argmax = os.path.join(out_subdir, "predictions_argmax.csv")
    save_predictions_csv(
        pred_csv_argmax, fold_tag, slide_ids, y_g, pred_g_argmax, prob_g, y_c, pred_c_argmax, prob_c
    )

    save_confusion_matrix(cm_g_argmax, class_names_g, os.path.join(out_subdir, "confusion_matrix_g_argmax.png"))
    save_roc_binary(y_g, prob_g[:, 1], metrics_g_argmax["auc"], os.path.join(out_subdir, "roc_g.png"))

    if np.any(valid_c):
        save_confusion_matrix(cm_c_argmax, class_names_c, os.path.join(out_subdir, "confusion_matrix_cga_argmax.png"))
        save_roc_binary(y_c[valid_c], prob_c[valid_c, 1], metrics_c_argmax["auc"], os.path.join(out_subdir, "roc_cga.png"))

    # ---- chosen threshold on current split ----
    threshold_info_g = choose_threshold_binary(
        y_true=y_g,
        prob_pos=prob_g[:, 1],
        class_names=class_names_g,
        strategy=args.threshold_strategy,
        t_min=args.t_min,
        t_max=args.t_max,
        steps=args.t_steps,
    )
    pred_g_thr = apply_threshold(prob_g[:, 1], threshold_info_g["best_threshold"])

    if np.any(valid_c):
        threshold_info_c = choose_threshold_binary(
            y_true=y_c[valid_c],
            prob_pos=prob_c[valid_c, 1],
            class_names=class_names_c,
            strategy=args.threshold_strategy,
            t_min=args.t_min,
            t_max=args.t_max,
            steps=args.t_steps,
        )
        pred_c_thr_all = pred_c_argmax.copy()
        pred_c_thr_all[valid_c] = apply_threshold(prob_c[valid_c, 1], threshold_info_c["best_threshold"])
    else:
        threshold_info_c = None
        pred_c_thr_all = pred_c_argmax.copy()

    pred_csv_thr = os.path.join(out_subdir, "predictions_chosenthr.csv")
    save_predictions_csv(
        pred_csv_thr, fold_tag, slide_ids, y_g, pred_g_thr, prob_g, y_c, pred_c_thr_all, prob_c
    )

    # ---- summary uses argmax AUC + chosen-threshold threshold-based metrics ----
    summary = {
        "split": fold_tag,
        "n": int(len(slide_ids)),
        "n_cga_labeled": int(np.sum(valid_c)),
        "checkpoint": ckpt_path,

        # threshold-free
        "auc_g": float(metrics_g_argmax["auc"]) if not np.isnan(metrics_g_argmax["auc"]) else None,
        "auc_cga": float(metrics_c_argmax["auc"]) if not np.isnan(metrics_c_argmax["auc"]) else None,

        # argmax reference
        "acc_g_argmax": float(metrics_g_argmax["accuracy"]) if not np.isnan(metrics_g_argmax["accuracy"]) else None,
        "acc_cga_argmax": float(metrics_c_argmax["accuracy"]) if not np.isnan(metrics_c_argmax["accuracy"]) else None,
        "f1_g_argmax": float(metrics_g_argmax["f1"]) if not np.isnan(metrics_g_argmax["f1"]) else None,
        "f1_cga_argmax": float(metrics_c_argmax["f1"]) if not np.isnan(metrics_c_argmax["f1"]) else None,

        # chosen threshold
        "threshold_strategy": args.threshold_strategy,
        "chosen_t_g": float(threshold_info_g["best_threshold"]),
        "sens_g": float(threshold_info_g["metrics"]["sensitivity"]) if not np.isnan(threshold_info_g["metrics"]["sensitivity"]) else None,
        "spec_g": float(threshold_info_g["metrics"]["specificity"]) if not np.isnan(threshold_info_g["metrics"]["specificity"]) else None,
        "ba_g": float(threshold_info_g["metrics"]["balanced_accuracy"]) if not np.isnan(threshold_info_g["metrics"]["balanced_accuracy"]) else None,
        "f1_g": float(threshold_info_g["metrics"]["f1"]) if not np.isnan(threshold_info_g["metrics"]["f1"]) else None,

        "chosen_t_cga": float(threshold_info_c["best_threshold"]) if threshold_info_c else None,
        "sens_cga": float(threshold_info_c["metrics"]["sensitivity"]) if threshold_info_c and not np.isnan(threshold_info_c["metrics"]["sensitivity"]) else None,
        "spec_cga": float(threshold_info_c["metrics"]["specificity"]) if threshold_info_c and not np.isnan(threshold_info_c["metrics"]["specificity"]) else None,
        "ba_cga": float(threshold_info_c["metrics"]["balanced_accuracy"]) if threshold_info_c and not np.isnan(threshold_info_c["metrics"]["balanced_accuracy"]) else None,
        "f1_cga": float(threshold_info_c["metrics"]["f1"]) if threshold_info_c and not np.isnan(threshold_info_c["metrics"]["f1"]) else None,
    }

    if summary["auc_g"] is not None and summary["auc_cga"] is not None:
        summary["macro_auc"] = 0.5 * (summary["auc_g"] + summary["auc_cga"])
    else:
        summary["macro_auc"] = None

    write_metrics_txt(
        os.path.join(out_subdir, "metrics.txt"),
        title=f"=== {fold_tag} ===",
        ckpt_path=ckpt_path,
        metrics_g=metrics_g_argmax,
        cm_g=cm_g_argmax,
        metrics_c=metrics_c_argmax,
        cm_c=cm_c_argmax,
        threshold_strategy=args.threshold_strategy,
        threshold_info_g=threshold_info_g,
        threshold_info_c=threshold_info_c,
        fixed_info_g=None,
        fixed_info_c=None,
    )

    return summary, pd.read_csv(pred_csv_argmax), pd.read_csv(pred_csv_thr), threshold_info_g, threshold_info_c


# =========================
# Test fixed-threshold eval
# =========================
def eval_test_fixed(df_test, ckpt_path, args, device, out_subdir, fixed_t_g, fixed_t_cga):
    os.makedirs(out_subdir, exist_ok=True)

    slide_ids = df_test["slide_id"].astype(str).tolist()
    y_g = df_test["label"].astype(int).values

    if "label_cga" in df_test.columns:
        y_c_raw = df_test["label_cga"].values
        y_c = np.array([-1 if pd.isna(x) else int(x) for x in y_c_raw], dtype=int)
    else:
        y_c = np.full(len(df_test), -1, dtype=int)

    model = build_model(
        input_feature_size_g=args.input_feature_size_g,
        input_feature_size_c=args.input_feature_size_cga,
        model_size=args.model_size,
        p_dropout_fc=args.p_dropout_fc,
        p_dropout_atn=args.p_dropout_atn,
        n_classes_g=2,
        n_classes_c=2,
    )
    load_state_dict_flexible(model, ckpt_path, device)
    model.to(device)
    model.eval()

    (prob_g, _pred_g_argmax), (prob_c, _pred_c_argmax) = infer_slides_two_branch(
        model=model,
        device=device,
        slide_ids=slide_ids,
        data_dir_g=args.data_dir_g,
        data_dir_c=args.data_dir_cga,
    )

    class_names_g = ["G1", "G2"]
    class_names_c = ["CgA-", "CgA+"]

    pred_g_fx = apply_threshold(prob_g[:, 1], fixed_t_g)
    metrics_g_fx, cm_g_fx = compute_metrics_binary(y_g, prob_g, pred_g_fx, class_names_g)

    fixed_info_g = {
        "fixed_threshold": float(fixed_t_g),
        "metrics": metrics_g_fx,
        "cm": cm_g_fx.tolist(),
    }

    valid_c = (y_c >= 0)
    if np.any(valid_c):
        pred_c_fx_full = apply_threshold(prob_c[:, 1], fixed_t_cga)
        pred_c_fx = pred_c_fx_full[valid_c]
        y_c_valid = y_c[valid_c]
        prob_c_valid = prob_c[valid_c]

        metrics_c_fx, cm_c_fx = compute_metrics_binary(y_c_valid, prob_c_valid, pred_c_fx, class_names_c)
        fixed_info_c = {
            "fixed_threshold": float(fixed_t_cga),
            "metrics": metrics_c_fx,
            "cm": cm_c_fx.tolist(),
        }
        pred_c_out = pred_c_fx_full
    else:
        metrics_c_fx = {
            "accuracy": float("nan"),
            "auc": float("nan"),
            "f1": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "npv": float("nan"),
            "youden": float("nan"),
            "report": "NO_CGA_LABELS",
        }
        cm_c_fx = np.zeros((2, 2), dtype=int)
        fixed_info_c = None
        pred_c_out = np.full(len(slide_ids), -1, dtype=int)

    pred_csv_fx = os.path.join(out_subdir, "predictions_fixedthr.csv")
    save_predictions_csv(pred_csv_fx, "test_fixed", slide_ids, y_g, pred_g_fx, prob_g, y_c, pred_c_out, prob_c)

    save_confusion_matrix(cm_g_fx, class_names_g, os.path.join(out_subdir, "confusion_matrix_g_fixedthr.png"))
    if np.any(valid_c):
        save_confusion_matrix(cm_c_fx, class_names_c, os.path.join(out_subdir, "confusion_matrix_cga_fixedthr.png"))

    write_metrics_txt(
        os.path.join(out_subdir, "metrics_fixedthr.txt"),
        title="=== TEST (FIXED THRESH) ===",
        ckpt_path=ckpt_path,
        metrics_g=metrics_g_fx,
        cm_g=cm_g_fx,
        metrics_c=metrics_c_fx,
        cm_c=cm_c_fx,
        threshold_strategy=args.threshold_strategy,
        threshold_info_g=None,
        threshold_info_c=None,
        fixed_info_g=fixed_info_g,
        fixed_info_c=fixed_info_c,
    )

    summary_fixed = {
        "split": "test_fixed",
        "n": int(len(slide_ids)),
        "n_cga_labeled": int(np.sum(valid_c)),
        "checkpoint": ckpt_path,
        "threshold_strategy": args.threshold_strategy,

        "fixed_t_g": float(fixed_t_g),
        "auc_g": float(metrics_g_fx["auc"]) if not np.isnan(metrics_g_fx["auc"]) else None,
        "sens_g": float(metrics_g_fx["sensitivity"]) if not np.isnan(metrics_g_fx["sensitivity"]) else None,
        "spec_g": float(metrics_g_fx["specificity"]) if not np.isnan(metrics_g_fx["specificity"]) else None,
        "ba_g": float(metrics_g_fx["balanced_accuracy"]) if not np.isnan(metrics_g_fx["balanced_accuracy"]) else None,
        "f1_g": float(metrics_g_fx["f1"]) if not np.isnan(metrics_g_fx["f1"]) else None,

        "fixed_t_cga": float(fixed_t_cga) if fixed_t_cga is not None else None,
        "auc_cga": float(metrics_c_fx["auc"]) if not np.isnan(metrics_c_fx["auc"]) else None,
        "sens_cga": float(metrics_c_fx["sensitivity"]) if not np.isnan(metrics_c_fx["sensitivity"]) else None,
        "spec_cga": float(metrics_c_fx["specificity"]) if not np.isnan(metrics_c_fx["specificity"]) else None,
        "ba_cga": float(metrics_c_fx["balanced_accuracy"]) if not np.isnan(metrics_c_fx["balanced_accuracy"]) else None,
        "f1_cga": float(metrics_c_fx["f1"]) if not np.isnan(metrics_c_fx["f1"]) else None,
    }

    if summary_fixed["auc_g"] is not None and summary_fixed["auc_cga"] is not None:
        summary_fixed["macro_auc"] = 0.5 * (summary_fixed["auc_g"] + summary_fixed["auc_cga"])
    else:
        summary_fixed["macro_auc"] = None

    print(f"[Saved] test fixed predictions: {pred_csv_fx}")
    print(f"[Saved] test fixed metrics: {os.path.join(out_subdir, 'metrics_fixedthr.txt')}")

    return summary_fixed


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", type=str, required=True)

    parser.add_argument("--data_dir_g", type=str, required=True)
    parser.add_argument("--data_dir_cga", type=str, required=True)
    parser.add_argument("--input_feature_size_g", type=int, default=768)
    parser.add_argument("--input_feature_size_cga", type=int, default=1536)

    parser.add_argument("--fold_ckpt", type=str, required=True)
    parser.add_argument("--full_ckpt", type=str, required=True)

    parser.add_argument("--out_dir", type=str, default="eval_outputs")
    parser.add_argument("--out_prefix", type=str, default="eval_twotask")

    parser.add_argument("--model_size", type=str, default="small")
    parser.add_argument("--p_dropout_fc", type=float, default=0.5)
    parser.add_argument("--p_dropout_atn", type=float, default=0.25)

    parser.add_argument("--t_min", type=float, default=0.1)
    parser.add_argument("--t_max", type=float, default=0.9)
    parser.add_argument("--t_steps", type=int, default=81)

    parser.add_argument(
        "--threshold_strategy",
        type=str,
        default="youden",
        choices=["youden", "balanced_accuracy", "f1"],
        help="How to choose threshold on validation / cv_overall."
    )

    parser.add_argument(
        "--fixed_from",
        type=str,
        default="cv_overall",
        choices=["cv_overall", "manual", "none"],
        help="How to choose fixed thresholds for TEST only."
    )
    parser.add_argument("--fixed_t_g", type=float, default=None)
    parser.add_argument("--fixed_t_cga", type=float, default=None)

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== Loading manifest ===")
    df = pd.read_csv(args.manifest)

    needed = {"slide_id", "label", "class"}
    if not needed.issubset(set(df.columns)):
        raise ValueError(f"Manifest must contain columns: {sorted(list(needed))}")

    df["slide_id"] = df["slide_id"].astype(str)
    df["label"] = df["label"].astype(int)

    fold_ids, _ = detect_fold_columns(df)
    if len(fold_ids) == 0:
        raise ValueError("No fold-* columns found. Expected: fold-0, fold-1, fold-2 ...")
    print("Detected folds:", fold_ids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # =========================
    # 1) Per-fold evaluation (validation only)
    # =========================
    fold_summaries = []
    all_fold_records_argmax = []
    all_fold_records_thr = []

    for fold in fold_ids:
        fold_tag = f"fold_{fold}"
        fold_col = f"fold-{fold}"

        df_fold = df[df[fold_col].astype(str).str.lower() == "validation"].copy()
        if len(df_fold) == 0:
            raise ValueError(f"No validation samples found for {fold_col}.")

        ckpt_path = resolve_ckpt(args.fold_ckpt, fold=fold)
        print(f"\n=== [{fold_tag}] checkpoint ===\n{ckpt_path}")
        print(f"[{fold_tag}] #validation samples = {len(df_fold)}")

        out_subdir = os.path.join(args.out_dir, f"{args.out_prefix}_{fold_tag}")
        summary, rec_df_arg, rec_df_thr, _, _ = eval_split_two_task(
            df_split=df_fold,
            fold_tag=fold_tag,
            ckpt_path=ckpt_path,
            args=args,
            device=device,
            out_subdir=out_subdir,
        )
        fold_summaries.append(summary)
        all_fold_records_argmax.append(rec_df_arg)
        all_fold_records_thr.append(rec_df_thr)

    fold_summary_csv = os.path.join(args.out_dir, f"{args.out_prefix}_fold_summary.csv")
    pd.DataFrame(fold_summaries).to_csv(fold_summary_csv, index=False)
    print("\n[Saved] fold summary:", fold_summary_csv)

    # =========================
    # 2) CV overall
    # =========================
    print("\n=== Building CV OVERALL (merge all folds' validation predictions) ===")
    overall_dir = os.path.join(args.out_dir, f"{args.out_prefix}_cv_overall")
    os.makedirs(overall_dir, exist_ok=True)

    all_pred_df = pd.concat(all_fold_records_argmax, axis=0, ignore_index=True)
    all_pred_thr_df = pd.concat(all_fold_records_thr, axis=0, ignore_index=True)

    all_pred_csv = os.path.join(overall_dir, "predictions_all_folds_argmax.csv")
    all_pred_df.to_csv(all_pred_csv, index=False)
    print("[Saved] merged predictions (argmax):", all_pred_csv)

    all_pred_thr_csv = os.path.join(overall_dir, "predictions_all_folds_chosenthr.csv")
    all_pred_thr_df.to_csv(all_pred_thr_csv, index=False)
    print("[Saved] merged predictions (chosen threshold):", all_pred_thr_csv)

    # argmax / threshold-free metrics
    y_g = all_pred_df["label_g"].astype(int).values
    prob_g = all_pred_df[["prob_g0", "prob_g1"]].values.astype(float)
    pred_g_argmax = all_pred_df["pred_g"].astype(int).values

    metrics_g_argmax, cm_g_argmax = compute_metrics_binary(y_g, prob_g, pred_g_argmax, ["G1", "G2"])
    save_confusion_matrix(cm_g_argmax, ["G1", "G2"], os.path.join(overall_dir, "confusion_matrix_g_argmax.png"))
    save_roc_binary(y_g, prob_g[:, 1], metrics_g_argmax["auc"], os.path.join(overall_dir, "roc_g.png"))

    valid_c = all_pred_df["label_cga"].astype(int).values >= 0
    if np.any(valid_c):
        y_c = all_pred_df.loc[valid_c, "label_cga"].astype(int).values
        prob_c = all_pred_df.loc[valid_c, ["prob_cga0", "prob_cga1"]].values.astype(float)
        pred_c_argmax = all_pred_df.loc[valid_c, "pred_cga"].astype(int).values

        metrics_c_argmax, cm_c_argmax = compute_metrics_binary(y_c, prob_c, pred_c_argmax, ["CgA-", "CgA+"])
        save_confusion_matrix(cm_c_argmax, ["CgA-", "CgA+"], os.path.join(overall_dir, "confusion_matrix_cga_argmax.png"))
        save_roc_binary(y_c, prob_c[:, 1], metrics_c_argmax["auc"], os.path.join(overall_dir, "roc_cga.png"))
    else:
        metrics_c_argmax = {
            "accuracy": float("nan"),
            "auc": float("nan"),
            "f1": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "npv": float("nan"),
            "youden": float("nan"),
            "report": "NO_CGA_LABELS",
        }
        cm_c_argmax = np.zeros((2, 2), dtype=int)
        y_c = None
        prob_c = None

    # choose threshold on cv_overall
    threshold_info_g_overall = choose_threshold_binary(
        y_true=y_g,
        prob_pos=prob_g[:, 1],
        class_names=["G1", "G2"],
        strategy=args.threshold_strategy,
        t_min=args.t_min,
        t_max=args.t_max,
        steps=args.t_steps,
    )

    if np.any(valid_c):
        threshold_info_c_overall = choose_threshold_binary(
            y_true=y_c,
            prob_pos=prob_c[:, 1],
            class_names=["CgA-", "CgA+"],
            strategy=args.threshold_strategy,
            t_min=args.t_min,
            t_max=args.t_max,
            steps=args.t_steps,
        )
    else:
        threshold_info_c_overall = None

    overall_metrics = {
        "split": "cv_overall",
        "n": int(len(all_pred_df)),
        "n_cga_labeled": int(np.sum(valid_c)),
        "threshold_strategy": args.threshold_strategy,

        "auc_g": float(metrics_g_argmax["auc"]) if not np.isnan(metrics_g_argmax["auc"]) else None,
        "auc_cga": float(metrics_c_argmax["auc"]) if not np.isnan(metrics_c_argmax["auc"]) else None,

        "chosen_t_g": float(threshold_info_g_overall["best_threshold"]),
        "sens_g": float(threshold_info_g_overall["metrics"]["sensitivity"]) if not np.isnan(threshold_info_g_overall["metrics"]["sensitivity"]) else None,
        "spec_g": float(threshold_info_g_overall["metrics"]["specificity"]) if not np.isnan(threshold_info_g_overall["metrics"]["specificity"]) else None,
        "ba_g": float(threshold_info_g_overall["metrics"]["balanced_accuracy"]) if not np.isnan(threshold_info_g_overall["metrics"]["balanced_accuracy"]) else None,

        "chosen_t_cga": float(threshold_info_c_overall["best_threshold"]) if threshold_info_c_overall else None,
        "sens_cga": float(threshold_info_c_overall["metrics"]["sensitivity"]) if threshold_info_c_overall and not np.isnan(threshold_info_c_overall["metrics"]["sensitivity"]) else None,
        "spec_cga": float(threshold_info_c_overall["metrics"]["specificity"]) if threshold_info_c_overall and not np.isnan(threshold_info_c_overall["metrics"]["specificity"]) else None,
        "ba_cga": float(threshold_info_c_overall["metrics"]["balanced_accuracy"]) if threshold_info_c_overall and not np.isnan(threshold_info_c_overall["metrics"]["balanced_accuracy"]) else None,
    }

    if overall_metrics["auc_g"] is not None and overall_metrics["auc_cga"] is not None:
        overall_metrics["macro_auc"] = 0.5 * (overall_metrics["auc_g"] + overall_metrics["auc_cga"])
    else:
        overall_metrics["macro_auc"] = None

    write_json(os.path.join(overall_dir, "summary.json"), overall_metrics)
    write_metrics_txt(
        os.path.join(overall_dir, "metrics.txt"),
        title="=== CV OVERALL (merged folds' validation) ===",
        ckpt_path="(fold ckpts merged)",
        metrics_g=metrics_g_argmax,
        cm_g=cm_g_argmax,
        metrics_c=metrics_c_argmax,
        cm_c=cm_c_argmax,
        threshold_strategy=args.threshold_strategy,
        threshold_info_g=threshold_info_g_overall,
        threshold_info_c=threshold_info_c_overall,
        fixed_info_g=None,
        fixed_info_c=None,
    )

    print("\n=== CV OVERALL summary ===")
    print(overall_metrics)

    # =========================
    # 3) TEST evaluation using FULL ckpt
    # =========================
    if "split" in df.columns:
        df_test = df[df["split"].astype(str).str.lower() == "test"].copy()
    else:
        df_test = df.iloc[0:0].copy()

    if len(df_test) > 0:
        print("\n=== Evaluating TEST split (split=test) using FULL model ===")
        full_ckpt_path = resolve_ckpt(args.full_ckpt, fold=None)
        print("FULL checkpoint:", full_ckpt_path)

        test_dir = os.path.join(args.out_dir, f"{args.out_prefix}_test")
        summary_test, _, _, _, _ = eval_split_two_task(
            df_split=df_test,
            fold_tag="test",
            ckpt_path=full_ckpt_path,
            args=args,
            device=device,
            out_subdir=test_dir,
        )

        test_summary_path = os.path.join(args.out_dir, f"{args.out_prefix}_test_summary.csv")
        pd.DataFrame([summary_test]).to_csv(test_summary_path, index=False)
        print("[Saved] test summary:", test_summary_path)
        print("TEST summary:", summary_test)

        # fixed threshold on test
        if args.fixed_from != "none":
            if args.fixed_from == "cv_overall":
                fixed_t_g = float(threshold_info_g_overall["best_threshold"])
                fixed_t_cga = (
                    float(threshold_info_c_overall["best_threshold"])
                    if threshold_info_c_overall is not None else None
                )
                if fixed_t_cga is None:
                    print("[Warn] CV overall has no CgA best threshold. Use fallback 0.5.")
                    fixed_t_cga = 0.5
                print(f"\n[TEST FIXED] using CV overall chosen thresholds: G={fixed_t_g:.4f}, CgA={fixed_t_cga:.4f}")
            elif args.fixed_from == "manual":
                if args.fixed_t_g is None or args.fixed_t_cga is None:
                    raise ValueError("fixed_from=manual requires --fixed_t_g and --fixed_t_cga")
                fixed_t_g = float(args.fixed_t_g)
                fixed_t_cga = float(args.fixed_t_cga)
                print(f"\n[TEST FIXED] using MANUAL thresholds: G={fixed_t_g:.4f}, CgA={fixed_t_cga:.4f}")
            else:
                raise ValueError(f"Unknown fixed_from: {args.fixed_from}")

            fixed_dir = os.path.join(
                test_dir,
                "fixedthr_from_cv_overall" if args.fixed_from == "cv_overall" else "fixedthr_manual"
            )
            summary_test_fixed = eval_test_fixed(
                df_test=df_test,
                ckpt_path=full_ckpt_path,
                args=args,
                device=device,
                out_subdir=fixed_dir,
                fixed_t_g=fixed_t_g,
                fixed_t_cga=fixed_t_cga,
            )

            test_fixed_summary_path = os.path.join(args.out_dir, f"{args.out_prefix}_test_fixed_summary.csv")
            pd.DataFrame([summary_test_fixed]).to_csv(test_fixed_summary_path, index=False)
            print("[Saved] test fixed summary:", test_fixed_summary_path)
            print("TEST FIXED summary:", summary_test_fixed)

    else:
        print("\n[Skip] No TEST rows found (split=test).")

    # =========================
    # 4) FULL model on trainval only
    # =========================
    if "split" in df.columns:
        df_trainval = df[df["split"].astype(str).str.lower() == "trainval"].copy()
        if len(df_trainval) > 0:
            print("\n=== Evaluating FULL model on TRAINVAL (split=trainval) ===")
            full_ckpt_path = resolve_ckpt(args.full_ckpt, fold=None)
            tv_dir = os.path.join(args.out_dir, f"{args.out_prefix}_full_on_trainval")
            summary_tv, _, _, _, _ = eval_split_two_task(
                df_split=df_trainval,
                fold_tag="trainval",
                ckpt_path=full_ckpt_path,
                args=args,
                device=device,
                out_subdir=tv_dir,
            )
            trainval_summary_path = os.path.join(args.out_dir, f"{args.out_prefix}_trainval_summary.csv")
            pd.DataFrame([summary_tv]).to_csv(trainval_summary_path, index=False)
            print("[Saved] trainval summary:", trainval_summary_path)
            print("TRAINVAL summary:", summary_tv)

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()