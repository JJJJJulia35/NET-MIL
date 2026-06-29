#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import random
import subprocess
import time
import argparse

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, SequentialSampler, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from model import MultiTaskTwoBranchMIL


# =========================
# Random seed
# =========================
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =========================
# collate（batch_size=1）
# =========================
def collate(batch):
    """
    batch element: (feat_g, feat_c, label_g, label_c, coords_g, coords_c)
    """
    feat_g = torch.cat([item[0] for item in batch], dim=0)  # (N_g, D_g)
    feat_c = torch.cat([item[1] for item in batch], dim=0)  # (N_c, D_c)
    label_g = torch.LongTensor([item[2] for item in batch])  # (1,)
    label_c = torch.LongTensor([item[3] for item in batch])  # (1,)
    return [feat_g, feat_c, label_g, label_c]


# =========================
# H5 path
# =========================
def get_feature_bag_path(data_dir, slide_id):
    sid = str(slide_id)
    return os.path.join(data_dir, sid, f"{sid}_features.h5")


class TwoFeatureBagsDataset(Dataset):
    """
    One slide -> two bags (features from two dirs)
    """

    def __init__(self, df, data_dir_g, data_dir_c):
        self.slide_df = df.copy().reset_index(drop=True)
        self.data_dir_g = data_dir_g
        self.data_dir_c = data_dir_c

        if "label_cga" not in self.slide_df.columns:
            raise ValueError("manifest must contain column: label_cga (0/1)")

        self.slide_df = self.slide_df.dropna(subset=["label", "label_cga"]).reset_index(drop=True)
        self.slide_df["label"] = self.slide_df["label"].astype(int)
        self.slide_df["label_cga"] = self.slide_df["label_cga"].astype(int)

        bad = ~self.slide_df["label_cga"].isin([0, 1])
        if bad.any():
            raise ValueError(
                f"label_cga has invalid values: {self.slide_df.loc[bad, 'label_cga'].unique()}"
            )

    def __len__(self):
        return len(self.slide_df)

    def __getitem__(self, idx):
        slide_id = str(self.slide_df.loc[idx, "slide_id"])
        label_g = int(self.slide_df.loc[idx, "label"])
        label_c = int(self.slide_df.loc[idx, "label_cga"])

        path_g = get_feature_bag_path(self.data_dir_g, slide_id)
        if not os.path.isfile(path_g):
            raise FileNotFoundError(f"[G] Feature file not found: {path_g}")
        with h5py.File(path_g, "r") as f:
            feat_g = f["features"][:]
            coords_g = f["coords"][:] if "coords" in f else None

        path_c = get_feature_bag_path(self.data_dir_c, slide_id)
        if not os.path.isfile(path_c):
            raise FileNotFoundError(f"[CgA] Feature file not found: {path_c}")
        with h5py.File(path_c, "r") as f:
            feat_c = f["features"][:]
            coords_c = f["coords"][:] if "coords" in f else None

        feat_g = torch.from_numpy(feat_g).float()
        feat_c = torch.from_numpy(feat_c).float()

        return feat_g, feat_c, label_g, label_c, coords_g, coords_c


# =========================
# AUC computation for binary classification
# =========================
def compute_auc_binary(labels, probs_2col):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs_2col)
    if len(labels) == 0:
        return float("nan")
    if len(np.unique(labels)) < 2:
        return float("nan")
    return roc_auc_score(labels, probs[:, 1])


# =========================
# Early stopping with relaxed default settings
# =========================
class EarlyStopping:
    def __init__(self, patience=20, min_epochs=20, verbose=False):
        self.patience = patience
        self.min_epochs = min_epochs
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, epoch, val_loss):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.counter = 0
            return

        if score < self.best_score:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} / {self.patience}")
            if self.counter >= self.patience and epoch >= self.min_epochs:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


# =========================
# Masked Consistency helpers
# =========================
def make_tile_drop(feats: torch.Tensor, drop_p: float, min_keep: int = 2):
    """
    feats: (N, D)
    Return randomly retained masked features: (K, D)
    """
    N = feats.size(0)
    if drop_p <= 0.0:
        return feats
    keep = int(round(N * (1.0 - drop_p)))
    keep = max(min_keep, keep)
    keep = min(N, keep)
    idx = torch.randperm(N, device=feats.device)[:keep]
    return feats.index_select(0, idx)


def kl_teacher_student(p_teacher: torch.Tensor, p_student: torch.Tensor, eps: float = 1e-6):
    """
    KL(teacher || student) = sum p_t * (log p_t - log p_s)
    Input shape: (C,) or (1,C)
    """
    pt = torch.clamp(p_teacher, eps, 1.0)
    ps = torch.clamp(p_student, eps, 1.0)
    return torch.sum(pt * (torch.log(pt) - torch.log(ps)))


# =========================
# Evaluate
# =========================
@torch.no_grad()
def evaluate_model(model, loader, loss_fn_g, loss_fn_c, device, lambda_cga=1.0):
    model.eval()

    n = len(loader)
    probs_g = np.zeros((n, 2), dtype=np.float32)
    preds_g = np.zeros(n, dtype=np.int64)
    labels_g = np.zeros(n, dtype=np.int64)

    probs_c = np.zeros((n, 2), dtype=np.float32)
    preds_c = np.zeros(n, dtype=np.int64)
    labels_c = np.zeros(n, dtype=np.int64)

    total_loss = 0.0
    n_batches = 0

    for i, (feat_g, feat_c, y_g, y_c) in enumerate(loader):
        feat_g = feat_g.to(device)
        feat_c = feat_c.to(device)
        y_g = y_g.to(device)
        y_c = y_c.to(device)

        logits_g, prob_g, hat_g, logits_c, prob_c, hat_c, _, _ = model(feat_g, feat_c)

        loss_g = loss_fn_g(logits_g, y_g)
        loss_c = loss_fn_c(logits_c, y_c)
        loss = loss_g + lambda_cga * loss_c

        total_loss += float(loss.item())
        n_batches += 1

        probs_g[i] = prob_g.cpu().numpy()
        preds_g[i] = int(hat_g.item())
        labels_g[i] = int(y_g.item())

        probs_c[i] = prob_c.cpu().numpy()
        preds_c[i] = int(hat_c.item())
        labels_c[i] = int(y_c.item())

    avg_loss = total_loss / max(1, n_batches)
    return (preds_g, probs_g, labels_g), (preds_c, probs_c, labels_c), avg_loss


# =========================
# DataLoader / sampling
# =========================
def define_data_sampling(train_split, val_split, method, workers, alpha_joint=0.5):
    """
    alpha_joint: [0,1]
      sample_weight = alpha * w_g[y_g] + (1-alpha) * w_c[y_c]
    """
    g = torch.Generator()
    g.manual_seed(0)

    if method == "random":
        print("Sampling method: random")
        train_loader = DataLoader(
            dataset=train_split,
            batch_size=1,
            shuffle=True,
            collate_fn=collate,
            num_workers=workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=g,
        )

    elif method == "balanced":
        print("Sampling method: balanced (joint G + C)")

        train_df = train_split.slide_df
        y_g = train_df["label"].astype(int).values
        y_c = train_df["label_cga"].astype(int).values

        w_g = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_g)
        w_c = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_c)

        alpha = float(alpha_joint)
        sample_weights = alpha * w_g[y_g] + (1.0 - alpha) * w_c[y_c]

        train_loader = DataLoader(
            dataset=train_split,
            batch_size=1,
            sampler=WeightedRandomSampler(sample_weights, len(sample_weights)),
            collate_fn=collate,
            num_workers=workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=g,
        )
    else:
        raise Exception(f"Sampling method '{method}' not implemented.")

    if (val_split is None) or (len(val_split) == 0):
        val_loader = None
    else:
        val_loader = DataLoader(
            dataset=val_split,
            batch_size=1,
            sampler=SequentialSampler(val_split),
            collate_fn=collate,
            num_workers=workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=g,
        )

    return train_loader, val_loader


def make_eval_loader(split_ds, workers):
    if (split_ds is None) or (len(split_ds) == 0):
        return None
    return DataLoader(
        dataset=split_ds,
        batch_size=1,
        sampler=SequentialSampler(split_ds),
        collate_fn=collate,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(0),
    )


# =========================
# Main train loop
# =========================
def run_train_eval_loop(
    train_loader,
    val_loader,
    test_loader,
    hparams,
    run_id,
    full_training,
    save_checkpoints,
    input_feature_size_g,
    input_feature_size_c,
):
    writer = SummaryWriter(os.path.join("./runs", run_id))
    device = torch.device("cuda")

    loss_fn_g = torch.nn.CrossEntropyLoss()
    loss_fn_c = torch.nn.CrossEntropyLoss()

    model = MultiTaskTwoBranchMIL(
        model_size=hparams["model_size"],
        input_feature_size_g=input_feature_size_g,
        input_feature_size_c=input_feature_size_c,
        dropout=True,
        p_dropout_fc=hparams["p_dropout_fc"],
        p_dropout_atn=hparams["p_dropout_atn"],
        n_classes_g=2,
        n_classes_c=2,
    ).to(device)

    n_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model has {n_trainable_params} trainable parameters")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=hparams["initial_lr"],
        weight_decay=hparams["weight_decay"],
    )

    milestones = [int(x) for x in hparams["milestones"].split(",")]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=hparams["gamma_lr"]
    )

    early_stop_tracker = EarlyStopping(
        patience=hparams["earlystop_patience"],
        min_epochs=hparams["earlystop_min_epochs"],
        verbose=True,
    )

    # ===== mask-consistency knobs: G =====
    use_mask_g = bool(hparams.get("mask_consistency_g", True))
    tile_drop_p_g = float(hparams.get("tile_drop_p_g", 0.35))
    lambda_cons_g = float(hparams.get("lambda_cons_g", 0.5))
    min_tiles_for_mask_g = int(hparams.get("min_tiles_for_mask_g", 8))
    min_keep_tiles_g = int(hparams.get("min_keep_tiles_g", 2))

    # ===== mask-consistency knobs: C =====
    use_mask_c = bool(hparams.get("mask_consistency_c", True))
    tile_drop_p_c = float(hparams.get("tile_drop_p_c", 0.15))
    lambda_cons_c = float(hparams.get("lambda_cons_c", 0.1))
    min_tiles_for_mask_c = int(hparams.get("min_tiles_for_mask_c", 8))
    min_keep_tiles_c = int(hparams.get("min_keep_tiles_c", 2))

    # multi-task weight
    lambda_cga = float(hparams.get("lambda_cga", 1.0))

    metric_history = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1

    for epoch in range(hparams["max_epochs"]):
        model.train()
        epoch_start_time = time.time()

        sup_g_meter, sup_c_meter = [], []
        cons_g_meter, cons_c_meter = [], []
        total_loss = 0.0

        n_tr = len(train_loader)
        probs_g = np.zeros((n_tr, 2), dtype=np.float32)
        labels_g = np.zeros(n_tr, dtype=np.int64)

        probs_c = np.zeros((n_tr, 2), dtype=np.float32)
        labels_c = np.zeros(n_tr, dtype=np.int64)

        batch_start_time = time.time()
        for batch_idx, (feat_g, feat_c, y_g, y_c) in enumerate(train_loader):
            data_load_duration = time.time() - batch_start_time

            feat_g = feat_g.to(device)
            feat_c = feat_c.to(device)
            y_g = y_g.to(device)
            y_c = y_c.to(device)

            logits_g, prob_g_t, hat_g, logits_c, prob_c_t, hat_c, _, _ = model(feat_g, feat_c)

            loss_g = loss_fn_g(logits_g, y_g)
            loss_c = loss_fn_c(logits_c, y_c)

            # =========================
            # Masked consistency: G
            # =========================
            loss_cons_g = torch.tensor(0.0, device=device)
            if (
                use_mask_g
                and feat_g.size(0) >= min_tiles_for_mask_g
                and tile_drop_p_g > 0.0
                and lambda_cons_g > 0.0
            ):
                with torch.no_grad():
                    _, t_prob_g, _, _, _, _, _, _ = model(feat_g, feat_c)
                    t_prob_g = t_prob_g.detach()

                feat_g_masked = make_tile_drop(feat_g, drop_p=tile_drop_p_g, min_keep=min_keep_tiles_g)
                _, s_prob_g, _, _, _, _, _, _ = model(feat_g_masked, feat_c)
                loss_cons_g = kl_teacher_student(t_prob_g.squeeze(0), s_prob_g.squeeze(0))

            # =========================
            # Masked consistency: C
            # =========================
            loss_cons_c = torch.tensor(0.0, device=device)
            if (
                use_mask_c
                and feat_c.size(0) >= min_tiles_for_mask_c
                and tile_drop_p_c > 0.0
                and lambda_cons_c > 0.0
            ):
                with torch.no_grad():
                    _, _, _, _, t_prob_c, _, _, _ = model(feat_g, feat_c)
                    t_prob_c = t_prob_c.detach()

                feat_c_masked = make_tile_drop(feat_c, drop_p=tile_drop_p_c, min_keep=min_keep_tiles_c)
                _, _, _, _, s_prob_c, _, _, _ = model(feat_g, feat_c_masked)
                loss_cons_c = kl_teacher_student(t_prob_c.squeeze(0), s_prob_c.squeeze(0))

            loss = (
                loss_g
                + (lambda_cga * loss_c)
                + (lambda_cons_g * loss_cons_g)
                + (lambda_cons_c * loss_cons_c)
            )

            total_loss += float(loss.item())
            sup_g_meter.append(float(loss_g.item()))
            sup_c_meter.append(float(loss_c.item()))
            cons_g_meter.append(float(loss_cons_g.item()))
            cons_c_meter.append(float(loss_cons_c.item()))

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            probs_g[batch_idx] = prob_g_t.detach().cpu().numpy()
            labels_g[batch_idx] = int(y_g.item())

            probs_c[batch_idx] = prob_c_t.detach().cpu().numpy()
            labels_c[batch_idx] = int(y_c.item())

            batch_duration = time.time() - batch_start_time
            batch_start_time = time.time()

            print(
                f"epoch {epoch}, batch {batch_idx}/{len(train_loader)}, "
                f"batch took: {batch_duration:.2f}s, data loading: {data_load_duration:.2f}s, "
                f"loss: {loss.item():.4f}, g: {loss_g.item():.4f}, cga: {loss_c.item():.4f}, "
                f"cons_g: {loss_cons_g.item():.4f}, cons_c: {loss_cons_c.item():.4f}, "
                f"y_g: {y_g.item()}, y_c: {y_c.item()}"
            )

            writer.add_scalar("data_load_duration", data_load_duration, epoch)
            writer.add_scalar("batch_duration", batch_duration, epoch)

        epoch_duration = time.time() - epoch_start_time
        avg_train_loss = total_loss / max(1, len(train_loader))

        train_auc_g = compute_auc_binary(labels_g, probs_g)
        train_auc_c = compute_auc_binary(labels_c, probs_c)

        writer.add_scalar("epoch_duration", epoch_duration, epoch)
        writer.add_scalar("LR", get_lr(optimizer), epoch)

        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/train_g", float(np.mean(sup_g_meter)), epoch)
        writer.add_scalar("Loss/train_cga", float(np.mean(sup_c_meter)), epoch)
        writer.add_scalar("Loss/train_cons_g", float(np.mean(cons_g_meter)), epoch)
        writer.add_scalar("Loss/train_cons_cga", float(np.mean(cons_c_meter)), epoch)

        writer.add_scalar("AUC/train_g", train_auc_g, epoch)
        writer.add_scalar("AUC/train_cga", train_auc_c, epoch)

        # Validation: run whenever val_loader is available
        if (val_loader is not None) and (len(val_loader) > 0):
            print("Evaluating model on validation set...")
            (preds_v_g, probs_v_g, labels_v_g), (preds_v_c, probs_v_c, labels_v_c), val_loss = evaluate_model(
                model, val_loader, loss_fn_g, loss_fn_c, device, lambda_cga=lambda_cga
            )

            val_auc_g = compute_auc_binary(labels_v_g, probs_v_g)
            val_auc_c = compute_auc_binary(labels_v_c, probs_v_c)

            writer.add_scalar("Loss/validation", val_loss, epoch)
            writer.add_scalar("AUC/validation_g", val_auc_g, epoch)
            writer.add_scalar("AUC/validation_cga", val_auc_c, epoch)

            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_epoch = int(epoch)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"[BEST] epoch={best_epoch} val_loss={best_val_loss:.6f} "
                      f"val_auc_g={val_auc_g:.4f} val_auc_cga={val_auc_c:.4f}")

                # Minimal change: save the best checkpoint for evaluation
                torch.save(
                    {"epoch": best_epoch, "state_dict": best_state, "val_loss": best_val_loss},
                    os.path.join(writer.log_dir, "best_checkpoint.pt")
                )

            metric_history.append(
                {"epoch": epoch, "val_loss": float(val_loss), "val_auc_g": float(val_auc_g), "val_auc_cga": float(val_auc_c)}
            )

            early_stop_tracker(epoch, val_loss)

        # Save epoch checkpoint and last checkpoint
        if save_checkpoints:
            torch.save(model.state_dict(), os.path.join(writer.log_dir, f"{epoch}_checkpoint.pt"))
            torch.save(
                {"epoch": epoch, "state_dict": model.state_dict()},
                os.path.join(writer.log_dir, "last_checkpoint.pt")
            )

        scheduler.step()

        # Apply early stopping only when validation data are available
        if (val_loader is not None) and early_stop_tracker.early_stop:
            print(f"Early stop criterion reached. Stop at epoch {epoch}.")
            break

    # Fallback for best_state
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epoch

    # Test: final evaluation if test_loader is available
    if (test_loader is not None) and (len(test_loader) > 0):
        print(f"[TEST] Evaluating best model (epoch={best_epoch}) on test set...")
        model.load_state_dict(best_state, strict=True)
        (preds_t_g, probs_t_g, labels_t_g), (preds_t_c, probs_t_c, labels_t_c), test_loss = evaluate_model(
            model, test_loader, loss_fn_g, loss_fn_c, device, lambda_cga=lambda_cga
        )

        test_auc_g = compute_auc_binary(labels_t_g, probs_t_g)
        test_auc_c = compute_auc_binary(labels_t_c, probs_t_c)

        print(f"[TEST] Loss={test_loss:.4f} | AUC_g={test_auc_g:.4f} | AUC_cga={test_auc_c:.4f}")
        writer.add_scalar("Loss/test", test_loss, 0)
        writer.add_scalar("AUC/test_g", test_auc_g, 0)
        writer.add_scalar("AUC/test_cga", test_auc_c, 0)

    # Log hparams only when validation metrics are available
    if (val_loader is not None) and metric_history:
        best = sorted(metric_history, key=lambda x: x["val_loss"])[0]
        writer.add_hparams(hparams, best)

    writer.close()


def main(args):
    set_seed(0)

    if not torch.cuda.is_available():
        raise Exception("No CUDA device available. Training without one is not feasible.")

    df_all = pd.read_csv(args.manifest).copy()
    df_all = df_all.dropna(subset=["label", "label_cga"]).copy()
    df_all["label"] = df_all["label"].astype(int)
    df_all["label_cga"] = df_all["label_cga"].astype(int)

    bad = ~df_all["label_cga"].isin([0, 1])
    if bad.any():
        raise ValueError(f"[Manifest] label_cga invalid values: {df_all.loc[bad,'label_cga'].unique()}")

    # Test split: prefer an existing split=test column in the manifest
    use_manifest_test = ("split" in df_all.columns) and df_all["split"].astype(str).str.lower().isin(["test"]).any()

    if use_manifest_test:
        df_all["split"] = df_all["split"].astype(str).str.lower()
        df = df_all[df_all["split"] != "test"].copy()
        df_test = df_all[df_all["split"] == "test"].copy()
        print("[Split] Using existing 'split' column from manifest.")
    else:
        idx_all = np.arange(len(df_all))
        _, test_idx = train_test_split(
            idx_all,
            test_size=0.10,
            random_state=0,
            stratify=df_all["label"].values,
        )
        df_all["split"] = "trainval"
        df_all.loc[test_idx, "split"] = "test"
        df = df_all[df_all["split"] != "test"].copy()
        df_test = df_all[df_all["split"] == "test"].copy()
        print("[Split] No 'split=test' in manifest, created 10% stratified test split.")

    print(f"[Split] total={len(df_all)} | trainval={len(df)} | test={len(df_test)}")
    print("[Split] G label dist (test):\n", df_test["label"].value_counts())
    print("[Split] G label dist (trainval):\n", df["label"].value_counts())
    print("[Split] C label dist (test):\n", df_test["label_cga"].value_counts())
    print("[Split] C label dist (trainval):\n", df["label_cga"].value_counts())

    # Fold / full-training logic
    val_split = None
    if args.full_training is not None:
        if args.fold is not None:
            raise Exception("Both --full_training and --fold provided (mutually exclusive).")

        training_set = df.copy()
        base_run_id = "full_dataset"
        print(f"Training on full trainval. hparam index={args.full_training}")

        # If full_val_ratio is provided, split out a validation set in full-training mode
        if args.full_val_ratio is not None and args.full_val_ratio > 0:
            tr_df, va_df = train_test_split(
                training_set,
                test_size=float(args.full_val_ratio),
                random_state=0,
                stratify=training_set["label"].values,  # Stratify by G label
            )
            training_set = tr_df.copy()
            val_split = TwoFeatureBagsDataset(va_df.copy(), args.data_dir_g, args.data_dir_cga)
            print(f"[Full-dev] full_val_ratio={args.full_val_ratio} -> train={len(training_set)} val={len(val_split)}")
        else:
            print("Training on full trainval (no validation).")

    else:
        if args.fold is None:
            raise Exception("Need either --fold or --full_training.")
        fold_index = str(args.fold)
        base_run_id = f"fold_{fold_index}"
        col = f"fold-{fold_index}"
        if col not in df.columns:
            raise Exception(f"Column {col} does not exist in manifest.")
        training_set = df[df[col] == "training"].copy()
        validation_set = df[df[col] == "validation"].copy()
        val_split = TwoFeatureBagsDataset(validation_set, args.data_dir_g, args.data_dir_cga)
        print(f"=> Fold {fold_index} | train={len(training_set)} val={len(validation_set)}")

    train_split = TwoFeatureBagsDataset(training_set, args.data_dir_g, args.data_dir_cga)
    test_split = TwoFeatureBagsDataset(df_test, args.data_dir_g, args.data_dir_cga) if len(df_test) > 0 else None

    # git sha
    try:
        git_sha = subprocess.check_output(["git", "describe", "--always"]).strip().decode("utf-8")
    except Exception:
        git_sha = "nogit"
    train_run_id = f"{git_sha}_{time.strftime('%Y%m%d-%H%M')}"
    print(f"=> Git SHA {git_sha}")
    print(f"=> Training on {len(train_split)} slides")
    print(f"=> Validating on {0 if val_split is None else len(val_split)} slides")
    print(f"=> Testing on {0 if test_split is None else len(test_split)} slides (held-out)")

    # -------------------------
    # hparams
    # -------------------------
    base_hparams = dict(
        sampling_method="balanced",
        max_epochs=100,

        # Relaxed early stopping to avoid degenerate best_epoch=0 cases
        earlystop_patience=20,
        earlystop_min_epochs=20,

        initial_lr=1e-3,
        milestones="2, 5, 15, 30",
        gamma_lr=0.1,
        weight_decay=1e-5,
        model_size="small",
        p_dropout_fc=0.5,
        p_dropout_atn=0.25,

        # multi-task weight
        lambda_cga=1.0,

        # joint sampler alpha
        alpha_joint=0.5,

        # ===== Masked consistency: G =====
        mask_consistency_g=True,
        tile_drop_p_g=0.35,
        lambda_cons_g=0.5,
        min_tiles_for_mask_g=8,
        min_keep_tiles_g=2,

        # ===== Masked consistency: C =====
        mask_consistency_c=True,
        tile_drop_p_c=0.15,
        lambda_cons_c=0.1,
        min_tiles_for_mask_c=8,
        min_keep_tiles_c=2,
    )

    # -------- override max_epochs from CLI (pure command line control) --------
    if args.max_epochs is not None:
        base_hparams["max_epochs"] = int(args.max_epochs)
        print(f"[CLI] Override max_epochs -> {base_hparams['max_epochs']}")

    hparam_sets = [
        base_hparams,  # hp0
        {**base_hparams, "initial_lr": 1e-4, "milestones": "5, 15, 30"},  # hp1
        {**base_hparams, "initial_lr": 1e-5, "milestones": "10, 30"},     # hp2
        {**base_hparams, "weight_decay": 1e-3},                           # hp3
    ]

    if args.full_training is not None:
        if args.full_training < 0 or args.full_training >= len(hparam_sets):
            raise ValueError(f"--full_training must be in [0, {len(hparam_sets)-1}]")
        hparams_to_use = [hparam_sets[args.full_training]]
    else:
        hparams_to_use = hparam_sets

    for i, hps in enumerate(hparams_to_use):
        hp_idx = (args.full_training if args.full_training is not None else i)
        run_id = f"{base_run_id}_{hps['model_size']}_{hps['sampling_method']}_hp{hp_idx}_{train_run_id}"
        print(f"\nRunning train-eval loop for {run_id}")
        print(hps)

        train_loader, val_loader = define_data_sampling(
            train_split,
            val_split,
            method=hps["sampling_method"],
            workers=args.workers,
            alpha_joint=float(hps.get("alpha_joint", 0.5)),
        )

        test_loader = make_eval_loader(test_split, workers=args.workers) if test_split is not None else None

        run_train_eval_loop(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            hparams=hps,
            run_id=run_id,
            full_training=(args.full_training is not None and (val_loader is None)),  # True full training has no validation set
            save_checkpoints=True,
            input_feature_size_g=args.input_feature_size_g,
            input_feature_size_c=args.input_feature_size_cga,
        )

    print("Finished training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Two-branch multi-task MIL training"
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="CSV must contain: slide_id,label,label_cga,fold-* and optional split=test",
    )
    parser.add_argument("--fold", type=int, help="k-fold index (0/1/2...)")
    parser.add_argument("--data_dir_g", type=str, required=True, help="G branch feature root dir")
    parser.add_argument("--data_dir_cga", type=str, required=True, help="CgA branch feature root dir")
    parser.add_argument("--input_feature_size_g", type=int, default=768, help="G branch feature dim")
    parser.add_argument("--input_feature_size_cga", type=int, default=1536, help="CgA branch feature dim")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader num_workers")

    parser.add_argument(
        "--full_training",
        type=int,
        help="Train on full trainval (choose hparam set index: 0/1/2/3).",
    )
    parser.add_argument(
        "--full_val_ratio",
        type=float,
        default=0.0,
        help="(optional) In full_training mode, split a dev validation set with this ratio (e.g., 0.10).",
    )

    # -------- NEW: max_epochs override from CLI --------
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=None,
        help="Override hparams['max_epochs']. Example: 20 means train epochs 0..19.",
    )

    args = parser.parse_args()
    main(args)
