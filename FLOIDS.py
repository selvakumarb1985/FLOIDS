# -*- coding: utf-8 -*-
"""
FLOIDS.py

Federated One-shot Learning IDS (FLOIDS) 
"""

import os
import time
import random
import json
import numpy as np
import pandas as pd
import seaborn as sns
from copy import deepcopy
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             precision_recall_curve, confusion_matrix, roc_curve)
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import accuracy_score
from itertools import cycle
from sklearn.metrics import RocCurveDisplay
# ===========================
# Config Section
# ===========================
CONFIG = {
    "dataset": "nsl",        # "nsl" or "cicids"    
    "iid": True,             # True = IID, False = Non-IID
    "clients": 3,            # number of clients
    "rounds": 50,            # global rounds
    "local_epochs": 50,      # local epochs per client
    "support_k": 20,          # support set size per class
    "seeds": [42, 123, 999], # random seeds for experiments
    "pairs_train": 30000,    # pairs for training (per manuscript)
    "pairs_test": 5000,      # pairs for testing
    "margin": 1.0,
    "batch_size": 128,
    "learning_rate": 3e-4,
    "results_dir": "results",
    "split_mode": "quantity",   # choose: "label", or "quantity"
    "show_plots": True  # or False
}
PREPROCESS_DIR_NSL = "preprocessed_nsl"
PREPROCESS_DIR_CICIDS = "preprocessed_cicids"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(DEVICE)
save_dir = os.path.join(CONFIG["results_dir"], CONFIG["dataset"].upper(), "IID" if CONFIG["iid"] else "NonIID")
os.makedirs(save_dir, exist_ok=True)
save_dir = os.path.join(CONFIG["results_dir"], CONFIG["dataset"].upper(), "NonIID")
os.makedirs(save_dir, exist_ok=True)
sns.set(style="whitegrid")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Preprocessing with separate train/test splits
# -----------------------------
def load_or_preprocess_nsl_kdd(train_path, test_path, save_dir=os.path.join(PREPROCESS_DIR_NSL, "nslkdd")):
    os.makedirs(save_dir, exist_ok=True)
    x_train_path = os.path.join(save_dir, "X_train.npy")
    y_train_path = os.path.join(save_dir, "y_train.npy")
    x_test_path  = os.path.join(save_dir, "X_test.npy")
    y_test_path  = os.path.join(save_dir, "y_test.npy")
    classes_path = os.path.join(save_dir, "classes.npy")

    # ------------------ If already processed ------------------
    if all(os.path.exists(p) for p in [x_train_path, y_train_path, x_test_path, y_test_path, classes_path]):
        X_train = np.load(x_train_path, allow_pickle=True)
        y_train = np.load(y_train_path, allow_pickle=True)
        X_test = np.load(x_test_path, allow_pickle=True)
        y_test = np.load(y_test_path, allow_pickle=True)
        classes = np.load(classes_path, allow_pickle=True)
        print(f"Loaded preprocessed NSL-KDD train/test from {save_dir}")
        return X_train, y_train, X_test, y_test, classes

    print("Preprocessing NSL-KDD (separate train/test)...")
    # Standard NSL-KDD has 41 features + label
    col_names = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent",
        "hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root",
        "num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
        "count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
        "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
        "dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
        "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
        "class"
    ]
    df_train = pd.read_csv(train_path, names=col_names,skiprows=1)
    df_test  = pd.read_csv(test_path, names=col_names, skiprows=1)

    categorical_cols = ["protocol_type", "service", "flag"]

    def preprocess_split(df):
        X_df = df.drop(columns=["class"]).copy()
        y_raw = df["class"].astype(str).copy()
        return X_df, y_raw

    X_train_df, y_train_raw = preprocess_split(df_train)
    X_test_df, y_test_raw   = preprocess_split(df_test)

    # ------------------ Encode categorical features ------------------
    for col in categorical_cols:
        le = LabelEncoder()
        le.fit(list(X_train_df[col].astype(str)) + list(X_test_df[col].astype(str)))
        X_train_df[col] = le.transform(X_train_df[col].astype(str))
        X_test_df[col]  = le.transform(X_test_df[col].astype(str))

    # ------------------ Attack labels ------------------
    y_train_mapped = y_train_raw.values   # Already "Normal", "DoS", etc.
    y_test_mapped  = y_test_raw.values

    # ------------------ Scale numeric features ------------------
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df.values)
    X_test  = scaler.transform(X_test_df.values)

    # ------------------ Encode labels ------------------
    le_y = LabelEncoder()
    y_all = np.concatenate([y_train_mapped, y_test_mapped])
    le_y.fit(y_all)

    y_train = le_y.transform(y_train_mapped)
    y_test  = le_y.transform(y_test_mapped)
    classes = le_y.classes_   # Should be: ["DoS","Normal","Probe","R2L","U2R"]

    print("Classes:", classes)

    # ------------------ Save ------------------
    np.save(x_train_path, X_train)
    np.save(y_train_path, y_train)
    np.save(x_test_path, X_test)
    np.save(y_test_path, y_test)
    np.save(classes_path, classes)

    print(f"Saved preprocessed NSL-KDD train/test to {save_dir}")
    return X_train, y_train, X_test, y_test, classes




def load_or_preprocess_cicids(train_path, test_path, save_dir=os.path.join(PREPROCESS_DIR_CICIDS, "cicids")):
    os.makedirs(save_dir, exist_ok=True)
    x_train_path = os.path.join(save_dir, "X_train.npy")
    y_train_path = os.path.join(save_dir, "y_train.npy")
    x_test_path = os.path.join(save_dir, "X_test.npy")
    y_test_path = os.path.join(save_dir, "y_test.npy")
    classes_path = os.path.join(save_dir, "classes.npy")

    if all(os.path.exists(p) for p in [x_train_path, y_train_path, x_test_path, y_test_path, classes_path]):
        X_train = np.load(x_train_path, allow_pickle=True)
        y_train = np.load(y_train_path, allow_pickle=True)
        X_test = np.load(x_test_path, allow_pickle=True)
        y_test = np.load(y_test_path, allow_pickle=True)
        classes = np.load(classes_path, allow_pickle=True)
        print(f"Loaded preprocessed CICIDS2017 from {save_dir}")
        return X_train, y_train, X_test, y_test, classes

    print("Preprocessing CICIDS2017...")

    def preprocess_df(df):
        for col in ["Flow ID", "Timestamp", "Src IP", "Dst IP", "Source IP", "Destination IP"]:
            if col in df.columns:
                df = df.drop(columns=[col])
        df = df.dropna()
        X_df = df.iloc[:, :-1].copy()
        y_raw = df.iloc[:, -1].astype(str).copy()

        for col in X_df.columns:
            if X_df[col].dtype == object:
                le = LabelEncoder()
                X_df[col] = le.fit_transform(X_df[col].astype(str))
        return X_df, y_raw

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    X_train_df, y_train_raw = preprocess_df(df_train)
    X_test_df, y_test_raw = preprocess_df(df_test)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df.values)
    X_test = scaler.transform(X_test_df.values)

    # Encode labels consistently (Benign, DoS, DDoS, Infiltration, Brute Force, Web Attack, Bot, Heartbleed)
    le_y = LabelEncoder()
    y_all = np.concatenate([y_train_raw, y_test_raw])
    le_y.fit(y_all)
    y_train = le_y.transform(y_train_raw)
    y_test = le_y.transform(y_test_raw)
    classes = le_y.classes_   # <-- attack names preserved
    print(classes)
    np.save(x_train_path, X_train)
    np.save(y_train_path, y_train)
    np.save(x_test_path, X_test)
    np.save(y_test_path, y_test)
    np.save(classes_path, classes)

    print(f"Saved preprocessed CICIDS2017 to {save_dir}")
    return X_train, y_train, X_test, y_test, classes



# ===========================
# Pair Generation
# ===========================

def generate_pairs(X, y, pairs_count, class_names=None, iid=True):
    pairs, labels = [], []
    classes = np.unique(y)
    idxs_by_class = {c: np.where(y == c)[0] for c in classes}

    half = pairs_count // 2  # half sim, half dissim

    # --- Similar pairs (diagonal) ---
    sim_counts = {c: 0 for c in classes}
    if iid:
        per_class = half // len(classes)
        for c in classes:
            for _ in range(per_class):
                if len(idxs_by_class[c]) < 2:
                    continue
                a, b = np.random.choice(idxs_by_class[c], 2, replace=False)
                pairs.append([X[a], X[b]])
                labels.append(1)
                sim_counts[c] += 1
    else:
        for _ in range(half):
            c = np.random.choice(classes)
            if len(idxs_by_class[c]) < 2:
                continue
            a, b = np.random.choice(idxs_by_class[c], 2, replace=False)
            pairs.append([X[a], X[b]])
            labels.append(1)
            sim_counts[c] += 1

    # --- Dissimilar pairs (off-diagonal) ---
    dissimilar_pairs = [(c1, c2) for i, c1 in enumerate(classes) for j, c2 in enumerate(classes) if j > i]
    dissim_counts = {(c1, c2): 0 for c1, c2 in dissimilar_pairs}

    if iid:
        per_combo = half // len(dissimilar_pairs)
        for (c1, c2) in dissimilar_pairs:
            for _ in range(per_combo):
                a = np.random.choice(idxs_by_class[c1])
                b = np.random.choice(idxs_by_class[c2])
                pairs.append([X[a], X[b]])
                labels.append(0)
                dissim_counts[(c1, c2)] += 1
    else:
        for _ in range(half):
            c1, c2 = dissimilar_pairs[np.random.randint(len(dissimilar_pairs))]
            a = np.random.choice(idxs_by_class[c1])
            b = np.random.choice(idxs_by_class[c2])
            pairs.append([X[a], X[b]])
            labels.append(0)
            dissim_counts[(c1, c2)] += 1

    # --- Build asymmetric distribution matrix ---
    if class_names is None:
        class_names = [str(c) for c in classes]

    dist_matrix = pd.DataFrame(0, index=class_names, columns=class_names)

    # Fill diagonals
    for c, count in sim_counts.items():
        cname = class_names[c] if isinstance(c, (int, np.integer)) else c
        dist_matrix.loc[cname, cname] = count

    # Fill off-diagonal (upper triangle only)
    for (c1, c2), count in dissim_counts.items():
        cname1 = class_names[c1] if isinstance(c1, (int, np.integer)) else c1
        cname2 = class_names[c2] if isinstance(c2, (int, np.integer)) else c2
        dist_matrix.loc[cname1, cname2] = count

    # --- Final check ---
    assert len(pairs) == pairs_count, f"Expected {pairs_count}, got {len(pairs)}"
    assert sum(sim_counts.values()) == half, f"Expected {half} similar, got {sum(sim_counts.values())}"
    assert sum(dissim_counts.values()) == half, f"Expected {half} dissimilar, got {sum(dissim_counts.values())}"

    return np.array(pairs), np.array(labels), dist_matrix


# ===========================
# Model
# ===========================
class SiameseEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim=2, dropout_rate=0.3):
        super().__init__()

        # --- Convolutional feature extractor ---
        self.conv = nn.Sequential(
            nn.Conv1d(1, 256, 1), nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(256, 128, 1), nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(128, 64, 1), nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Conv1d(64, 32, 1), nn.Tanh(),
            nn.MaxPool1d(1)
        )

        # --- Fully connected projection head ---
        self.fc = nn.Sequential(
            nn.Linear(32 * input_dim, 64),  # changed from 39→64 for smoother scaling
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, embed_dim)
        )

    def forward(self, x):
        # Input shape: [batch, input_dim]
        x = x.unsqueeze(1)              # -> [batch, 1, input_dim]
        z = self.conv(x)                # conv feature extraction
        z = z.view(z.size(0), -1)       # flatten

        emb = self.fc(z)                # raw embedding
        # --- PATCH: L2 normalization for stable geometry ---
        emb = F.normalize(emb, p=2, dim=1)
        return emb
    
    
def euclidean_distance(z1, z2):
    return torch.norm(z1 - z2, p=2, dim=1)


def contrastive_loss(output1, output2, label, margin=1.5, lambda_reg=0.01):
    """
    Contrastive loss with open-set regularization.
    label = 0 for similar (same class), 1 for dissimilar.
    """
    dist = F.pairwise_distance(output1, output2)

    # Base contrastive loss
    pos_loss = (1 - label) * torch.pow(dist, 2)
    neg_loss = label * torch.pow(torch.clamp(margin - dist, min=0.0), 2)
    base_loss = torch.mean(pos_loss + neg_loss)

    # Regularizer: penalize overconfident (too small) distances
    conf = torch.exp(-dist)
    reg_loss = torch.mean(torch.clamp(conf - 0.8, min=0.0))

    return base_loss + lambda_reg * reg_loss

# ===========================
# FedAvg
# ===========================
def fedavg(state_dicts,weights=None):
    if weights is None: weights = [1/len(state_dicts)]*len(state_dicts)
    agg = deepcopy(state_dicts[0])
    for k in agg.keys():
        agg[k] = sum(w*sd[k] for w,sd in zip(weights,state_dicts))
    return agg

# ===========================
# Inference
# ===========================
def build_support(X, y, classes_known, support_k=1, random_state=0):
    np.random.seed(random_state)
    support = []
    for c in classes_known:
        idxs = np.where(y == c)[0]
        chosen = np.random.choice(idxs, min(support_k, len(idxs)), replace=False)
        for ch in chosen:
            support.append((X[ch], int(c)))
    return support

from sklearn.linear_model import LogisticRegression

def one_shot_predict(model, support, X_test, delta=None):
    
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        z_test = model(torch.tensor(X_test, dtype=torch.float32).to(device))
        z_test = z_test.detach().cpu().numpy()   

    support_embeds = []
    for x_sup, c in support:
        z_sup = model(torch.tensor(x_sup, dtype=torch.float32).unsqueeze(0).to(device))
        z_sup = z_sup.detach().cpu().numpy()[0]   
        support_embeds.append((z_sup, c))

    preds, dmins = [], []
    for z in z_test:
        dmin, pred_c = float("inf"), -1
        for z_sup, c in support_embeds:
            d = np.linalg.norm(z - z_sup)
            if d < dmin:
                dmin, pred_c = d, c
        dmins.append(dmin)
        

        if delta is None:
            preds.append(pred_c)  # always assign
        else:
            preds.append(pred_c if dmin <= delta else -1)  # reject as unknown

    return np.array(preds), np.array(dmins)



# ---------------- Calibration ---------------- #

def align_lengths_keep_labels(dmin, conf, y_val):
    dmin = np.asarray(dmin).ravel()
    conf = np.asarray(conf).ravel()
    y_val = np.asarray(y_val).ravel()

    n = min(len(dmin), len(conf))
    if len(y_val) > n:
        # keep the last n elements of y_val so unknowns are retained if possible
        y_val = y_val[-n:]
    elif len(y_val) < n:
        n = len(y_val)
        dmin, conf = dmin[:n], conf[:n]
    return dmin[:n], conf[:n], y_val[:n]

def align_lengths(*arrays):
    """
    Trim all arrays to the same minimum length.
    Useful when one_shot_predict() or preprocessing drops samples.
    """
    arrays = [np.asarray(a).ravel() for a in arrays]
    n = min(len(a) for a in arrays)
    if len({len(a) for a in arrays}) != 1:
        print(f"[WARN] Mismatched lengths detected: {[len(a) for a in arrays]} -> trimming to {n}.")
    return [a[:n] for a in arrays]

def train_calibrator(dmin, conf, y_val, known_classes, save_path="results/calibrator.pkl"):
    
    dmin, conf, y_val = align_lengths_keep_labels(dmin, conf, y_val)
    
    # Binary labels: 0 = known, 1 = unknown
    labels = np.array([0 if y in known_classes else 1 for y in y_val])

    # Stack distance and confidence as features
    X_calib = np.column_stack([dmin, conf])

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_calib, labels)
    print(f"[CALIB] Trained on {len(y_val)} samples "
          f"({np.sum(labels)} unknown, {np.sum(labels==0)} known)")
    # Save for later inference
    joblib.dump(clf, save_path)
    print(f"[CALIBRATION] Logistic calibrator trained and saved to {save_path}")
    
    return clf


def calibrate_predict(clf, dmin_test, conf_test):    
    
    dmin_test, conf_test = align_lengths(dmin_test, conf_test)
    if not (len(dmin_test) == len(conf_test)):
        raise ValueError(
            f"Shape mismatch: dmin_test={dmin_test.shape}, conf_test={conf_test.shape}"
        )

    X_test = np.column_stack([dmin_test, conf_test])
    probs = clf.predict_proba(X_test)[:, 1]  # probability of being unknown
    pred_unknown = (probs >= 0.5).astype(int)

    return pred_unknown, probs

def tune_thresholds(model, support, X_val, y_val, known_classes,
                    percent=90, optimize_unknown=True, save_dir="results"):
    """
    Tune thresholds δ (distance) and τ (confidence) using validation data.

    Produces:
      - Per-class thresholds (δ_c, τ_c)
      - Global thresholds (δ, τ)
      - Optional AUROC-based optimized thresholds for Unknown detection
    """
    os.makedirs(save_dir, exist_ok=True)

    preds, dmin = one_shot_predict(model, support, X_val, delta=None)
    confidences = np.exp(-dmin)
    
    preds, dmin, confidences = align_lengths(preds, dmin, confidences)

    preds = preds.astype(int)
    
    delta_per_class, tau_per_class = {}, {}

    # --- Per-class thresholds ---
    for cls in known_classes:
        mask = (y_val == cls)
        if mask.sum() == 0:
            continue
        d_cls = dmin[mask]
        s_cls = confidences[mask]

        delta_c = np.percentile(d_cls, percent)
        tau_c   = np.percentile(s_cls, 100 - percent)

        delta_per_class[int(cls)] = delta_c
        tau_per_class[int(cls)] = tau_c

        # Per-class plots
        plt.figure(figsize=(6, 4))
        sns.histplot(d_cls, bins=40, kde=True, color="steelblue")
        plt.axvline(delta_c, color="red", linestyle="--", label=f"δ={delta_c:.3f}")
        plt.title(f"Class {cls} – Distance Distribution")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"delta_distribution_class{cls}.png")); plt.close()

        plt.figure(figsize=(6, 4))
        sns.histplot(s_cls, bins=40, kde=True, color="darkgreen")
        plt.axvline(tau_c, color="red", linestyle="--", label=f"τ={tau_c:.3f}")
        plt.title(f"Class {cls} – Confidence Distribution")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"tau_distribution_class{cls}.png")); plt.close()

    # --- Global thresholds ---
    mask_known = np.isin(y_val, known_classes)
    dmin_known = dmin[mask_known]
    s_known = confidences[mask_known]

    global_delta = np.percentile(dmin_known, percent)
    global_tau   = np.percentile(s_known, 100 - percent)

    # Global plots
    plt.figure(figsize=(7, 5))
    sns.histplot(dmin_known, bins=50, kde=True, color="steelblue")
    plt.axvline(global_delta, color="red", linestyle="--", label=f"δ={global_delta:.3f}")
    plt.title("Global Distance Distribution (Validation Known)"); plt.legend()
    plt.savefig(os.path.join(save_dir, "delta_distribution.png")); plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(s_known, bins=50, kde=True, color="darkgreen")
    plt.axvline(global_tau, color="red", linestyle="--", label=f"τ={global_tau:.3f}")
    plt.title("Global Confidence Distribution (Validation Known)"); plt.legend()
    plt.savefig(os.path.join(save_dir, "tau_distribution.png")); plt.close()

    # --- AUROC-based threshold optimization (optional) ---
    best_alpha, best_beta, best_auroc = None, None, -1
    if optimize_unknown:
        # Build ground truth for unknown detection
        true_unknown = np.array([0 if y in known_classes else 1 for y in y_val])

        # Grid search over candidate multipliers
        alphas = np.linspace(0.5, 3.0, 20)
        betas  = np.linspace(0.5, 3.0, 20)
        for a in alphas:
            for b in betas:
                d_th = global_delta * a
                t_th = global_tau * b
                pred_unknown = ((dmin > d_th) | (confidences < t_th)).astype(int)
                try:
                    auroc = roc_auc_score(true_unknown, -dmin)
                except ValueError:
                    auroc = np.nan
                if not np.isnan(auroc) and auroc > best_auroc:
                        best_alpha, best_beta, best_auroc = a, b, auroc
        
        
        if best_alpha is None or best_beta is None or best_auroc is None:
            print("[AUROC-OPT] No valid thresholds found, falling back to defaults.")
            best_alpha, best_beta, best_auroc = 1.0, 1.0, 0.0
            return delta_per_class, tau_per_class, global_delta, global_tau, best_alpha, best_beta, best_auroc  # fallback (percentiles)

        print(f"[AUROC-OPT] Best α={best_alpha:.2f}, β={best_beta:.2f}, AUROC={best_auroc:.3f}")
        print(delta_per_class,tau_per_class, global_delta, global_tau, best_alpha, best_beta, best_auroc)
        
    return delta_per_class,tau_per_class, global_delta, global_tau, best_alpha, best_beta, best_auroc



def tune_thresholds_auroc(
    model, support, X_val, y_val, known_classes,
    alphas = np.linspace(0.5, 3.0, 20),
    betas  = np.linspace(0.5, 3.0, 20),
    save_dir="results"
):
    """
    Grid search AUROC-based optimization for δ (distance) and τ (confidence).
    Returns per-class and global thresholds scaled by best (alpha, beta).
    """
    os.makedirs(save_dir, exist_ok=True)

    # baseline: percentile thresholds
    delta_per_class, tau_per_class, global_delta, global_tau, best_alpha, best_beta, best_auroc = tune_thresholds(
        model, support, X_val, y_val, known_classes, percent=95, save_dir=save_dir
    )

    # distances/confidences for validation
    preds_val, dmin_val = one_shot_predict(model, support, X_val, delta=None)
    conf_val = np.exp(-dmin_val)
    true_unknown_val = np.array([0 if y in known_classes else 1 for y in y_val])

    best_alpha, best_beta, best_auroc = 1.0, 1.0, -1

    for alpha in alphas:
        for beta in betas:
            y_pred_val = []
            for pcls, dist, conf in zip(preds_val, dmin_val, conf_val):
                if int(pcls) not in delta_per_class:
                    y_pred_val.append(-1)  # unknown
                    continue
                d_th = delta_per_class[int(pcls)] * alpha
                t_th = tau_per_class[int(pcls)] * beta
                if (dist > d_th) or (conf < t_th):
                    y_pred_val.append(-1)
                else:
                    y_pred_val.append(int(pcls))
            pred_unknown_val = np.array([1 if yp == -1 else 0 for yp in y_pred_val])
            try:
                auroc = roc_auc_score(true_unknown_val, -dmin_val)
            except Exception:
                auroc = 0.0
            if auroc > best_auroc:
                best_alpha, best_beta, best_auroc = alpha, beta, auroc

    # Recompute thresholds with best α, β
    delta_per_class_opt = {c: delta_per_class[c] * best_alpha for c in delta_per_class}
    tau_per_class_opt   = {c: tau_per_class[c] * best_beta for c in tau_per_class}
    global_delta_opt = global_delta * best_alpha
    global_tau_opt   = global_tau * best_beta
    
    if best_alpha is None or best_beta is None:
        print("[AUROC-OPT] No valid thresholds found, falling back to defaults.")
        return 95, 95, 0.0   # fallback (percentiles)

    print(f"[AUROC-OPT] best α={best_alpha:.2f}, β={best_beta:.2f}, AUROC={best_auroc:.3f}")

    return (
        delta_per_class_opt,
        tau_per_class_opt,
        global_delta_opt,
        global_tau_opt,
        best_alpha,
        best_beta,
        best_auroc
    )



def plot_classwise_summary(report_dict, title="Per-class Metrics Summary", save_path=None):
    """
    Generate a summary bar chart comparing Precision, Recall, and F1-score 
    for each class (including Unknown).

    Args:
        report_dict: dict from classification_report(output_dict=True) in sklearn
                     (supports both sklearn dict or df_report.to_dict())
        title: plot title
        save_path: if given, save to file
    """
    # Convert dict to DataFrame properly
    df = pd.DataFrame(report_dict).T  

    # Handle case when passed df_report.to_dict() (column-oriented)
    if "precision" not in df.columns and "precision" in df.index:
        df = df.T

    # Drop summary rows
    df = df.drop(["accuracy", "macro avg", "weighted avg"], errors="ignore")

    # Extract metrics
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(df.index))  # class labels on x-axis
    width = 0.25  # bar width

    plt.figure(figsize=(10, 6))

    for i, metric in enumerate(metrics):
        if metric in df.columns:
            plt.bar(x + i*width, df[metric].values, width=width, label=metric.capitalize())
        else:
            print(f"[WARN] Metric '{metric}' not found in classification report.")

    plt.xticks(x + width, df.index, rotation=45, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        if CONFIG.get("show_plots", True):
            plt.show()
        plt.close()
        print(f"Saved summary chart to {save_path}")
    else:
        plt.show()


def plot_multiclass_confusionmatrix(y_true, y_pred, class_names, save_dir=os.path.join("results",CONFIG["dataset"].upper(),"IID" if CONFIG["iid"] else "Non-IID")):
    """
    Plot confusion matrices (counts, normalized, overlay with counts & percentages).
    Returns all three confusion matrices.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_overlay = (cm, cm_norm)

    # ---- 1. Counts Confusion Matrix ----
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix (Counts)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix_counts.png"), dpi=300)
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    # ---- 2. Normalized Confusion Matrix ----
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix (Normalized)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix_normalized.png"), dpi=300)
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    # ---- 3. Overlay Confusion Matrix (counts + percentages) ----
    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(cm_norm, annot=False, cmap="Blues",
                     xticklabels=class_names, yticklabels=class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j + 0.5, i + 0.5,
                    f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                    ha="center", va="center", color="black", fontsize=8)
    plt.title("Confusion Matrix (Counts + Percentages)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix_overlay.png"), dpi=300)
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    return cm, cm_norm, cm_overlay


def plot_distribution_comparison(dist_iid, dist_noniid, save_path):
    """
    Compare class distributions between IID and Non-IID splits side by side.
    
    Args:
        dist_iid: DataFrame (classes × clients) for IID
        dist_noniid: DataFrame (classes × clients) for Non-IID
        save_path: output file path
    """
    n_classes = dist_iid.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # IID heatmap
    sns.heatmap(dist_iid.T, annot=True, fmt="d", cmap="Blues", cbar=True, ax=axes[0])
    axes[0].set_title("Class Distribution per Client (IID)")
    axes[0].set_xlabel("Clients")
    axes[0].set_ylabel("Classes")

    # Non-IID heatmap
    sns.heatmap(dist_noniid.T, annot=True, fmt="d", cmap="Oranges", cbar=True, ax=axes[1])
    axes[1].set_title("Class Distribution per Client (Non-IID)")
    axes[1].set_xlabel("Clients")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    print(f"[INFO] Saved class distribution comparison → {save_path}")



def plot_iid_vs_noniid_comparison(
    results,
    mode="binary",
    save_path=None
):
    
    if mode not in ["binary", "multiclass"]:
        raise ValueError("mode must be 'binary' or 'multiclass'")

    # --- Determine which metrics to plot ---
    if mode == "binary":
        metrics = ["precision", "recall", "f1", "ap", "roc"]
        iid_vals = [results["binary"]["IID"][m] for m in metrics]
        noniid_vals = [results["binary"]["Non-IID"][m] for m in metrics]
        title = "Binary Metrics: IID vs Non-IID"

    else:  # multiclass
        metrics = ["precision", "recall", "f1"]
        iid_vals = [results["multiclass"]["IID"]["macro"][m] for m in metrics]
        noniid_vals = [results["multiclass"]["Non-IID"]["macro"][m] for m in metrics]
        title = "Multiclass Metrics (Macro): IID vs Non-IID"

    # --- Create output directory ---
    if save_path is None:
        dataset_name = (
            results.get("dataset", "results")
            if isinstance(results, dict)
            else "results"
        )
        save_path = os.path.join("results", dataset_name.upper(), f"IID_vs_NonIID_{mode}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # --- Plot ---
    x = np.arange(len(metrics))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, iid_vals, width, label="IID")
    plt.bar(x + width / 2, noniid_vals, width, label="Non-IID")
    plt.xticks(x, [m.upper() for m in metrics])
    plt.ylabel("Score")
    plt.ylim(0, 1.0)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    print(f"[PLOT] Saved IID vs Non-IID comparison → {save_path}")



def plot_client_confidences(all_confidences, save_path=os.path.join("results",CONFIG["dataset"].upper(),"client_confidences.png")):
    
    all_confidences = np.array(all_confidences)  # shape: [rounds, clients]
    rounds = np.arange(1, all_confidences.shape[0] + 1)

    plt.figure(figsize=(7, 5))
    for client_id in range(all_confidences.shape[1]):
        plt.plot(rounds, all_confidences[:, client_id], marker='o', label=f"Client {client_id}")

    plt.xlabel("Federated Round")
    plt.ylabel("Normalized Confidence Weight")
    plt.title("Client Confidence Weights Across Rounds")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    print(f"Saved client confidence weights plot -> {save_path}")
    return save_path


def plot_confidence_boxplot(results_confidences, save_path=os.path.join("results",CONFIG["dataset"].upper(),"confidence_boxplot.png")):
    
    plt.figure(figsize=(8,6))
    data, labels = [], []
    
    for split_type, conf_rounds in results_confidences.items():
        conf_arr = np.array(conf_rounds)  # shape: [rounds, clients]
        for client_id in range(conf_arr.shape[1]):
            data.append(conf_arr[:, client_id])
            labels.append(f"{split_type.upper()}-C{client_id}")

    plt.boxplot(data, labels=labels, patch_artist=True)
    plt.xticks(rotation=45)
    plt.ylabel("Normalized Confidence Weight")
    plt.title("Client Confidence Weight Distribution: IID vs Non-IID")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    print(f"Saved confidence weight boxplot -> {save_path}")
    return save_path



def plot_merged_roc_pr(y_true_multi, y_pred_multi, class_names, save_dir):
    labels = np.arange(len(class_names))
    y_bin = label_binarize(y_true_multi, classes=labels)
    preds_bin = label_binarize(y_pred_multi, classes=labels)

    # --- ROC Curves ---
    plt.figure(figsize=(8, 6))
    for i, cname in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], preds_bin[:, i])
        auc = roc_auc_score(y_bin[:, i], preds_bin[:, i])
        plt.plot(fpr, tpr, lw=2, label=f"{cname} (AUC={auc:.2f})")

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (All Classes)")
    plt.legend()
    plt.savefig(os.path.join(save_dir, "ROC_all_classes.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    # --- PR Curves ---
    plt.figure(figsize=(8, 6))
    for i, cname in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        prec, rec, _ = precision_recall_curve(y_bin[:, i], preds_bin[:, i])
        ap = average_precision_score(y_bin[:, i], preds_bin[:, i])
        plt.plot(rec, prec, lw=2, label=f"{cname} (AP={ap:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curves (All Classes)")
    plt.legend()
    plt.savefig(os.path.join(save_dir, "PR_all_classes.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

def plot_epoch_metrics_per_client(client_histories, save_path):
    metrics = ["loss", "accuracy", "precision", "recall", "f1"]

    for m in metrics:
        plt.figure(figsize=(10, 6))
        for client_id, hist in client_histories:
            plt.plot(hist[m], label=f"Client {client_id}")
        plt.xlabel("Epochs")
        plt.ylabel(m.capitalize())
        plt.title(f"{m.capitalize()} per Epoch (per Client)")
        plt.legend()
        plt.savefig(os.path.join(save_path, f"{m}_per_client.png"), dpi=300, bbox_inches="tight")
        if CONFIG.get("show_plots", True):
            plt.show()
        plt.close()


def plot_epoch_metrics_grid(client_histories, save_path):
    metrics = ["loss", "accuracy", "precision", "recall", "f1"]
    nrows = len(metrics)
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 3*nrows), sharex=True)

    for i, m in enumerate(metrics):
        ax = axes[i]
        for client_id, hist in client_histories:
            ax.plot(hist[m], label=f"Client {client_id}")
        ax.set_ylabel(m.capitalize())
        ax.set_title(f"{m.capitalize()} per Epoch")
        ax.legend()

    axes[-1].set_xlabel("Epochs")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "metrics_per_epoch_grid.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

def plot_clientwise_grid(client_histories, save_path):
    metrics = ["loss", "accuracy", "precision", "recall", "f1"]
    nrows = len(client_histories)
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 3*nrows), sharex=True)

    for i, (client_id, hist) in enumerate(client_histories):
        ax = axes[i]
        for m in metrics:
            ax.plot(hist[m], label=m.capitalize())
        ax.set_ylabel("Score")
        ax.set_title(f"Client {client_id} Metrics")
        ax.legend()

    axes[-1].set_xlabel("Epochs")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "clients_metrics_grid.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()


def get_class_distribution_per_client(y_splits, classes):
    
    dist = []
    for i, y in enumerate(y_splits):
        counts = [np.sum(y == c) for c in classes]
        dist.append(counts)
    df = pd.DataFrame(dist, columns=classes)
    df.index = [f"Client {i+1}" for i in range(len(y_splits))]
    return df

def save_distribution_table(df, name="IID", save_dir="results"):
    csv_path = os.path.join(save_dir,CONFIG["dataset"], f"class_dist_{name}.csv")
    tex_path = os.path.join(save_dir,CONFIG["dataset"], f"class_dist_{name}.tex")
    df.to_csv(csv_path)
    with open(tex_path, "w") as f:
        f.write(df.to_latex(index=True, caption=f"Class-wise distribution for {name} split", label=f"tab:{name.lower()}_dist"))
    print(f"Saved class distribution ({name}) as CSV and LaTeX.")
    return csv_path, tex_path


# -----------------------------
# client_train + FedAvg (simplified)
# -----------------------------

def split_pairs(pairs, labels, train_frac=0.8):    
    n = len(pairs)
    idx = np.arange(n)
    np.random.shuffle(idx)
    split = int(train_frac * n)
    train_idx = idx[:split]
    val_idx = idx[split:]
    return pairs[train_idx], labels[train_idx], pairs[val_idx], labels[val_idx]



def client_train(client_id, X_client, y_client, global_state_dict,
                 pairs_count=30000, local_epochs=1, lr=1e-3,
                 device=DEVICE, batch_size=64, margin=1.0,
                 validation_fraction=0.1, class_names=None, iid=True):
    
    # Init model from global
    model = SiameseEncoder(input_dim=X_client.shape[1]).to(device)
    model.load_state_dict(global_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Generate local pairs
    pairs, labels, pair_dist = generate_pairs(X_client, y_client, pairs_count=pairs_count,class_names=class_names, iid=iid)
    print(pair_dist)
    # save distribution for reporting
    pair_dist.to_csv(f"results/client{client_id}_pair_distribution.csv")
    P_train, L_train, P_val, L_val = split_pairs(pairs, labels, train_frac=1 - validation_fraction)

    # Train set
    X1_train = torch.tensor(P_train[:, 0, :], dtype=torch.float32).to(device)
    X2_train = torch.tensor(P_train[:, 1, :], dtype=torch.float32).to(device)
    L_train = torch.tensor(L_train, dtype=torch.float32).to(device)
    train_loader = DataLoader(TensorDataset(X1_train, X2_train, L_train), batch_size=batch_size, shuffle=True)

    # Training loop
    t0 = time.time()
    total_loss = 0.0
    model.train()
    metrics_history = {"loss": [], "accuracy": [], "precision": [], "recall": [], "f1": []}
    for epoch in range(local_epochs):
        epoch_losses, epoch_preds, epoch_true = [], [], []
        for xb1, xb2, lb in train_loader:
            optimizer.zero_grad()
            z1 = model(xb1)
            z2 = model(xb2)
            
            loss = contrastive_loss(z1, z2, lb, margin=1.5, lambda_reg=0.01)
            loss.backward()
            optimizer.step()            
            epoch_losses.append(loss.item())
            
            # predictions for metrics
            d = euclidean_distance(z1, z2).detach().cpu().numpy()
            preds = (d < margin/2).astype(int)  # heuristic similarity rule
            epoch_preds.extend(preds)
            epoch_true.extend(lb.cpu().numpy())
    
    
    
        # record epoch metrics
        acc = accuracy_score(epoch_true, epoch_preds)
        prec = precision_score(epoch_true, epoch_preds, zero_division=0)
        rec = recall_score(epoch_true, epoch_preds, zero_division=0)
        f1 = f1_score(epoch_true, epoch_preds, zero_division=0)

        metrics_history["loss"].append(np.mean(epoch_losses))
        metrics_history["accuracy"].append(acc)
        metrics_history["precision"].append(prec)
        metrics_history["recall"].append(rec)
        metrics_history["f1"].append(f1)
    
    
    train_time = time.time() - t0    
    avg_loss = np.mean(metrics_history["loss"])
    # Validation confidence
    model.eval()
    with torch.no_grad():
        X1_val = torch.tensor(P_val[:, 0, :], dtype=torch.float32).to(device)
        X2_val = torch.tensor(P_val[:, 1, :], dtype=torch.float32).to(device)
        z1, z2 = model(X1_val), model(X2_val)
        d = euclidean_distance(z1, z2).cpu().numpy()
        scores = -d  # similarity score
        ap = average_precision_score(L_val, scores)
        f1 = f1_score(L_val, (scores > 0).astype(int), zero_division=0)

    # Confidence = AP (or you can combine AP & F1)
    confidence = float(ap)

    return model.state_dict(), confidence, train_time, avg_loss, metrics_history



def fedavg_aggregate(state_dicts, confidences=None):
    """
    Weighted FedAvg aggregation.
    """
    if confidences is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    else:
        conf = np.array(confidences)
        if conf.sum() == 0:
            weights = [1.0 / len(state_dicts)] * len(state_dicts)
        else:
            weights = (conf / conf.sum()).tolist()

    agg_state = deepcopy(state_dicts[0])
    for k in agg_state.keys():
        agg_state[k] = sum(w * sd[k].float() for w, sd in zip(weights, state_dicts))
    return agg_state


class EarlyStopping:
    def __init__(self, patience=5, tol=1e-3):
        self.patience = patience
        self.tol = tol
        self.best_val = -np.inf
        self.wait = 0
        self.best_state = None

    def step(self, val_metric, model_state):
        """
        Returns True if training should stop.
        """
        if val_metric > self.best_val + self.tol:
            self.best_val = val_metric
            self.best_state = {k: v.cpu().clone() for k, v in model_state.items()}
            self.wait = 0
            return False
        else:
            self.wait += 1
            if self.wait >= self.patience:
                return True
            return False

    def get_best_state(self):
        return self.best_state


def evaluate_global_model(model, X_val, y_val, support=None, delta=0.5, batch_size=64):
    
    if support is None:
        raise ValueError("Support set must be provided for evaluation")

    preds, _ = one_shot_predict(model, support, X_val, delta)
    return y_val, preds

# ===========================
# Evaluation
# ===========================
def plot_cm(y_true,y_pred,title, save_dir=save_dir):
    cm=confusion_matrix(y_true,y_pred)
    plt.figure(); sns.heatmap(cm,annot=True,fmt="d"); plt.title(title)
    p=os.path.join(save_dir,f"CM_{title}.png"); 
    plt.savefig(p); 
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close(); return p


def evaluate_multiclass(
                        model, support, X_test, y_test, known_classes, class_names, 
                        X_val=None, y_val=None, X_val_all=None, y_val_all=None,
                        save_dir=os.path.join("results", CONFIG["dataset"].upper(),
                                              "IID" if CONFIG["iid"] else "NonIID")):
    os.makedirs(save_dir, exist_ok=True)


    # Ensure Unknown present
    if "Unknown" not in class_names:
        class_names = list(class_names) + ["Unknown"]
    unknown_idx = len(class_names) - 1

    
    # ---- Step 1: Baseline predictions (distances & confidences) ----
    preds_val, dmin_val = one_shot_predict(model, support, X_val, delta=None)
    conf_val = np.exp(-dmin_val)

    preds_test, dmin_test = one_shot_predict(model, support, X_test, delta=None)
    conf_test = np.exp(-dmin_test)

    # Build binary ground truth: 0=known, 1=unknown
    true_unknown_val = np.array([0 if y in known_classes else 1 for y in y_val])
    true_unknown_test = np.array([0 if y in known_classes else 1 for y in y_test])
    
    # Choose validation set that includes both known and unknown samples
    X_val_input = X_val_all if X_val_all is not None else X_val
    y_val_input = y_val_all if y_val_all is not None else y_val
    
    # =====================================================================
    # STRATEGY 1: Percentile thresholds
    # =====================================================================
    delta_per_class, tau_per_class, global_delta, global_tau, best_alpha, best_beta, best_auroc = tune_thresholds(
        model, support, X_val_input, y_val_input, known_classes, percent=95, save_dir=save_dir
    )    
    
    preds, dmin = one_shot_predict(model, support, X_test, delta=None)
    confidences = np.exp(-dmin)

    y_true_multi = np.array([yt if yt in known_classes else unknown_idx for yt in y_test])
    y_pred_multi = []
    tight_alpha = 1.1  # distance multiplier
    tight_beta  = 0.9  # confidence multiplier
    # --- Adaptive Unknown Detection Rule (balanced version) ---
    for pcls, dist, conf in zip(preds, dmin, confidences):
        if int(pcls) not in delta_per_class:
            y_pred_multi.append(unknown_idx)
            continue
    
        # --- Determine threshold scaling ---
        if "best_alpha" in locals() and "best_beta" in locals():
            delta_thresh = best_alpha * delta_per_class[int(pcls)]
            tau_thresh   = best_beta  * tau_per_class[int(pcls)]
        else:
            # fallback: gentle tightening
            delta_thresh = 1.05 * delta_per_class[int(pcls)]
            tau_thresh   = 0.95 * tau_per_class[int(pcls)]
    
        # --- Final decision ---
        # Option C style: require both to indicate uncertainty
        if (dist > delta_thresh) and (conf < tau_thresh):
            y_pred_multi.append(unknown_idx)
        else:
            y_pred_multi.append(int(pcls))

    # --- Debug summary ---
    num_unknowns = np.sum(np.array(y_pred_multi) == unknown_idx)
    print(f"[OPEN-SET] Unknowns predicted: {num_unknowns}/{len(y_pred_multi)} "
      f"(α={best_alpha if 'best_alpha' in locals() else 1.05:.2f}, "
      f"β={best_beta if 'best_beta' in locals() else 0.95:.2f})")
    print(f"[DEBUG] Unknowns predicted: {sum(np.array(y_pred_multi)==unknown_idx)} / {len(y_pred_multi)}")

    y_pred_multi = np.array(y_pred_multi)

    true_unknown = np.array([0 if y in known_classes else 1 for y in y_test])
    pred_unknown = np.array([1 if p == unknown_idx else 0 for p in y_pred_multi])

    percentile_metrics = {
        "precision": precision_score(true_unknown, pred_unknown, zero_division=0),
        "recall":    recall_score(true_unknown, pred_unknown, zero_division=0),
        "f1":        f1_score(true_unknown, pred_unknown, zero_division=0),
        "ap":        average_precision_score(true_unknown, -dmin),
        "roc":       roc_auc_score(true_unknown, -dmin)
    }
    
    
    # =====================================================================
    # STRATEGY 2: AUROC-based optimization
    # =====================================================================
    delta_per_class_auroc, tau_per_class_auroc, global_delta_auroc, global_tau_auroc, best_alpha, best_beta, best_auroc = tune_thresholds_auroc(
        model, support, X_val_input, y_val_input, known_classes, save_dir=save_dir
    )

    print("[STRATEGY 2] AUROC-based threshold optimization")    
    alpha, beta = best_alpha,best_beta

    preds, dmin = one_shot_predict(model, support, X_test, delta=None)
    confidences = np.exp(-dmin)
    score = alpha * (-dmin) + beta * confidences

    y_pred_multi_auroc = np.where(score > 0, preds, unknown_idx)
    y_true_multi = np.array([yt if yt in known_classes else unknown_idx for yt in y_test])
    true_unknown = np.array([0 if y in known_classes else 1 for y in y_test])
    pred_unknown_auroc = np.array([1 if p == unknown_idx else 0 for p in y_pred_multi_auroc])

    auroc_metrics = {
        "precision": precision_score(true_unknown, pred_unknown_auroc, zero_division=0),
        "recall":    recall_score(true_unknown, pred_unknown_auroc, zero_division=0),
        "f1":        f1_score(true_unknown, pred_unknown_auroc, zero_division=0),
        "ap":        average_precision_score(true_unknown, score),
        "roc":       roc_auc_score(true_unknown, score)
    }
    
    
    # ---- Strategy 3: Logistic Calibration ----
    print("[STRATEGY 3] Logistic calibration")
    calib = train_calibrator(dmin_val, conf_val, y_val_input, known_classes)
    #calib = train_calibrator(model, support, X_val, y_val, known_classes)
    #y_pred_multi_calib = calibrate_predict(calib, model, support, X_test, known_classes)
    y_pred_multi_calib, probs = calibrate_predict(calib, dmin_test, conf_test)
    y_true_multi = np.array([yt if yt in known_classes else unknown_idx for yt in y_test])
    true_unknown = np.array([0 if y in known_classes else 1 for y in y_test])
    pred_unknown_calib = np.array([1 if p == unknown_idx else 0 for p in y_pred_multi_calib])

    try:
        X_test_feats = np.stack([
            np.exp(-one_shot_predict(model, support, X_test, delta=None)[1]),
            one_shot_predict(model, support, X_test, delta=None)[1]
        ], axis=1)
        roc_calib = roc_auc_score(true_unknown, calib.predict_proba(X_test_feats)[:, 1])
    except Exception:
        roc_calib = 0.0

    calib_metrics = {
        "precision": precision_score(true_unknown, pred_unknown_calib, zero_division=0),
        "recall":    recall_score(true_unknown, pred_unknown_calib, zero_division=0),
        "f1":        f1_score(true_unknown, pred_unknown_calib, zero_division=0),
        "ap":        None,
        "roc":       roc_calib
    }
    
    # =====================================================================
    # CHOOSE BEST STRATEGY
    # =====================================================================
    strategies = {
       "percentile": percentile_metrics,
       "auroc": auroc_metrics,
       "calibration": calib_metrics
       }
    
    # pick strategy with highest AUROC, break ties with F1
    best_strategy, best_metrics = max(strategies.items(), key=lambda kv: kv[1]["roc"] or 0.0)
    print(f"[BEST STRATEGY] {best_strategy.upper()} with ROC={best_metrics['roc']:.3f}")

    # === Common plots (using the chosen strategy predictions) ===
    if best_strategy == "percentile":
        final_preds = y_pred_multi
    elif best_strategy == "auroc":
        final_preds = y_pred_multi_auroc
    else:
        final_preds = y_pred_multi_calib



    # =====================================================================
    # FULL MULTICLASS REPORT (using best strategy)
    # =====================================================================
    y_true_multi = np.array([yt if yt in known_classes else unknown_idx for yt in y_test])
    y_pred_multi = final_preds
    
    cm_counts, cm_norm, cm_overlay = plot_multiclass_confusionmatrix(
        y_true_multi, y_pred_multi, class_names, save_dir=save_dir
    )
    
    labels = np.arange(len(class_names))
    report = classification_report(
        y_true_multi, y_pred_multi,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )
    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv(os.path.join(save_dir, f"classification_report_{final_preds}.csv"))
    print("\nPer-class metrics:\n", df_report)
    # ---- Per-class summary plot ----
    plot_classwise_summary(
        report,
        title="Attackwise Precision/Recall/F1",
        save_path=os.path.join(save_dir, "classwise_summary.png")
    )

    # Binary metrics
    true_unknown = np.array([0 if y in known_classes else 1 for y in y_test])
    pred_unknown = (y_pred_multi == unknown_idx).astype(int)
    binary_metrics = {
        "precision": precision_score(true_unknown, pred_unknown, zero_division=0),
        "recall":    recall_score(true_unknown, pred_unknown, zero_division=0),
        "f1":        f1_score(true_unknown, pred_unknown, zero_division=0),
        "ap":        average_precision_score(true_unknown, -dmin_test),
        "roc":       roc_auc_score(true_unknown, -dmin_test)
    }

    # Save confusion matrix
    plot_cm(true_unknown, pred_unknown, f"ZeroDay_{final_preds}", save_dir=save_dir)       


    # Per-class ROC & PR curves + merged plots
    y_bin = label_binarize(y_true_multi, classes=list(range(len(class_names))))
    preds_bin = label_binarize(y_pred_multi, classes=list(range(len(class_names))))

    for i, cname in enumerate(class_names):
        try:
            if len(np.unique(y_bin[:, i])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], preds_bin[:, i])
            prec, rec, _ = precision_recall_curve(y_bin[:, i], preds_bin[:, i])
            roc_auc = roc_auc_score(y_bin[:, i], preds_bin[:, i])
            pr_auc = average_precision_score(y_bin[:, i], preds_bin[:, i])

            # save class plots
            plt.figure(); plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}"); plt.plot([0,1],[0,1],"--",color="gray")
            plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC - {cname}"); plt.legend()
            plt.savefig(os.path.join(save_dir, f"ROC_{cname}.png")); 
            if CONFIG.get("show_plots", True):
                plt.show()
            plt.close()

            plt.figure(); plt.plot(rec, prec, label=f"AP={pr_auc:.3f}")
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR - {cname}"); plt.legend()
            plt.savefig(os.path.join(save_dir, f"PR_{cname}.png")); 
            if CONFIG.get("show_plots", True):
                plt.show()
            plt.close()
        except Exception as e:
            print(f"[WARN] Could not plot ROC/PR for {cname}: {e}")

    
        plot_merged_roc_pr(y_true_multi, y_pred_multi, class_names, save_dir)    

    return {
        "binary": best_metrics,
        "multiclass": {
            "report": df_report,
            "macro": {
                "precision": report["macro avg"]["precision"],
                "recall": report["macro avg"]["recall"],
                "f1": report["macro avg"]["f1-score"]
            },
            "micro": {
                "precision": report["weighted avg"]["precision"],
                "recall": report["weighted avg"]["recall"],
                "f1": report["weighted avg"]["f1-score"]
            },
            "confusion_matrices": {
                "counts": cm_counts,
                "normalized": cm_norm,
                "overlay": cm_overlay
            }
        },
        "strategy_used": best_strategy,
        "all_strategies": strategies
    }




# ===========================
# Run Experiment
# ===========================
def compare_iid_vs_noniid(dataset="nsl", train_path=None, test_path=None):
    results = {"binary": {}, "multiclass": {}}
    results_confidences = {}
    classdist = {}

    for iid_mode in [True, False]:
        split_name = "IID" if iid_mode else "Non-IID"
        print(f"\n===== Running FLOIDS with {'IID' if iid_mode else 'Non-IID'} split =====")
        out = run_experiment(dataset=dataset, train_path=train_path, test_path=test_path, iid=iid_mode)
        
        
       # Store results
        results["binary"][split_name] = out["metrics"]["binary"]
        results["multiclass"][split_name] = out["metrics"]["multiclass"]
        results_confidences[split_name] = out["allconfidences"]
        classdist[split_name] = out["class_distribution"]
        
        
    # ---------------- Binary Metrics ----------------
    metrics = ["precision", "recall", "f1", "ap", "roc"]
    iid_vals = [results["binary"]["IID"][m] for m in metrics]
    noniid_vals = [results["binary"]["Non-IID"][m] for m in metrics]

    # ---------------- Multiclass Macro Metrics ----------------
    metrics_multi = ["precision", "recall", "f1"]
    iid_vals_multi = [results["multiclass"]["IID"]["macro"][m] for m in metrics_multi]
    noniid_vals_multi = [results["multiclass"]["Non-IID"]["macro"][m] for m in metrics_multi]

    # ---------------- Per-Class F1 ----------------
    iid_report = results["multiclass"]["IID"]["report"]
    noniid_report = results["multiclass"]["Non-IID"]["report"]

    classes = [c for c in iid_report.index if c not in ["accuracy", "macro avg", "weighted avg"]]
    iid_f1 = [iid_report.loc[c, "f1-score"] for c in classes]
    noniid_f1 = [noniid_report.loc[c, "f1-score"] for c in classes]
    
    x = np.arange(len(metrics))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width/2, iid_vals, width, label="IID")
    plt.bar(x + width/2, noniid_vals, width, label="Non-IID")
    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title("Binary (Zero-Day) Metrics: IID vs Non-IID")
    plt.legend()
    plt.savefig(os.path.join(CONFIG["results_dir"], dataset.upper(),
                             "iid_vs_noniid_binary.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    x = np.arange(len(metrics_multi))
    plt.figure(figsize=(8, 5))
    plt.bar(x - width/2, iid_vals_multi, width, label="IID")
    plt.bar(x + width/2, noniid_vals_multi, width, label="Non-IID")
    plt.xticks(x, metrics_multi)
    plt.ylabel("Score")
    plt.title("Multiclass Macro Metrics: IID vs Non-IID")
    plt.legend()
    plt.savefig(os.path.join(CONFIG["results_dir"], dataset.upper(),
                             "iid_vs_noniid_multiclass.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    
    x = np.arange(len(classes))
    plt.figure(figsize=(12, 6))
    plt.bar(x - width/2, iid_f1, width, label="IID")
    plt.bar(x + width/2, noniid_f1, width, label="Non-IID")
    plt.xticks(x, classes, rotation=30)
    plt.ylabel("F1-score")
    plt.title("Per-Class F1: IID vs Non-IID")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["results_dir"], dataset.upper(),
                             "iid_vs_noniid_perclass_f1.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    
    
    # ---------------- Combined Plot ----------------
    width = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    def annotate_bars(ax, bars):
        """Helper to put text labels above bars"""
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points above bar
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    
    # Compute global max for y-axis
    y_max = max(
        max(iid_vals + noniid_vals),
        max(iid_vals_multi + noniid_vals_multi),
        max(iid_f1 + noniid_f1)
    ) * 1.1  # +10% headroom

    
    # (1) Binary
    x = np.arange(len(metrics))
    bars1 = axes[0].bar(x - width/2, iid_vals, width, label="IID")
    bars2 = axes[0].bar(x + width/2, noniid_vals, width, label="Non-IID")
    axes[0].set_xticks(x); axes[0].set_xticklabels(metrics)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Binary (Zero-Day) Metrics")
    axes[0].legend(); axes[0].grid(axis="y", linestyle="--", alpha=0.6)
    axes[0].set_ylim(0, y_max)
    annotate_bars(axes[0], bars1); annotate_bars(axes[0], bars2)

    # (2) Multiclass Macro
    x = np.arange(len(metrics_multi))
    bars3 = axes[1].bar(x - width/2, iid_vals_multi, width, label="IID")
    bars4 = axes[1].bar(x + width/2, noniid_vals_multi, width, label="Non-IID")
    axes[1].set_xticks(x); axes[1].set_xticklabels(metrics_multi)
    axes[1].set_title("Multiclass Macro Metrics")
    axes[1].legend(); axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    axes[1].set_ylim(0, y_max)
    annotate_bars(axes[1], bars3); annotate_bars(axes[1], bars4)

    # (3) Per-Class F1
    x = np.arange(len(classes))
    bars5 = axes[2].bar(x - width/2, iid_f1, width, label="IID")
    bars6 = axes[2].bar(x + width/2, noniid_f1, width, label="Non-IID")
    axes[2].set_xticks(x); axes[2].set_xticklabels(classes, rotation=30)
    axes[2].set_title("Per-Class F1")
    axes[2].legend(); axes[2].grid(axis="y", linestyle="--", alpha=0.6)
    axes[2].set_ylim(0, y_max)
    annotate_bars(axes[2], bars5); annotate_bars(axes[2], bars6)

    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["results_dir"], dataset.upper(), "iid_vs_noniid_all.png"),
                dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    return results, results_confidences, classdist


def get_class_names(dataset_key: str, encoder_classes):
    
    # canonical mapping dictionaries (lowercase -> pretty name)
    NSL_MAP = {
        "normal": "Normal",
        "dos": "DoS",
        "probe": "Probe",
        "r2l": "R2L",
        "u2r": "U2R"
    }

    CICIDS_MAP = {
        # common variants mapped to canonical display names
        "benign": "Benign",
        "normal": "Benign",        # sometimes labeled Normal
        "dos": "DoS",        
        "infiltration": "Infiltration",
        "brute force": "Brute Force",
        "bruteforce": "Brute Force",
        "web attack": "Web Attack",
        "web-attack": "Web Attack",
        "bot": "Bot",
        "heartbleed": "Heartbleed"
        
        # add other variants you encounter...
    }

    # choose mapping
    key = (dataset_key or "").strip().lower()
    if key.startswith("nsl"):
        mapping = NSL_MAP
    elif key.startswith("cic"):
        mapping = CICIDS_MAP
    else:
        mapping = {}  # fallback: do best effort normalization

    display_names = []
    for c in encoder_classes:
        cstr = str(c).strip()
        low = cstr.lower()
        if low in mapping:
            display = mapping[low]
        else:
            # fallback: try a few heuristic fixes, else keep original but title-cased
            # remove underscores, hyphens and title-case
            display = low.replace("_", " ").replace("-", " ").title()
        display_names.append(display)
    return display_names


def prettify_class_names(classes, dataset="nsl"):
    """
    Map encoded/dirty class labels to clean human-readable names.
    """
    if dataset.lower() == "nsl":
        mapping = {
            "dos": "DoS",
            "normal": "Normal",
            "probe": "Probe",
            "r2l": "R2L",
            "u2r": "U2R"
        }
        return [mapping.get(c.lower(), c) for c in classes]

    elif dataset.lower() == "cicids":
        # CICIDS classes are mostly fine, just standardize spacing/case
        mapping = {
            "benign": "Benign",
            "dos": "DoS",
            "ddos": "DDoS",
            "infiltration": "Infiltration",
            "brute force": "Brute Force",
            "web attack": "Web Attack",
            "bot": "Bot",
            "heartbleed": "Heartbleed"
        }
        return [mapping.get(c.lower(), c) for c in classes]

    else:
        return list(classes)

def run_experiment(dataset="nsl", train_path=None, test_path=None, iid=True):
    cfg = CONFIG
    # ---------------- Load dataset ----------------
    if cfg["dataset"] == "nsl":
        X_train, y_train, X_test, y_test, classes = load_or_preprocess_nsl_kdd(train_path, test_path)
        zero = "U2R"
        dataset_name = "nsl"
    else:
        X_train, y_train, X_test, y_test, classes = load_or_preprocess_cicids(train_path, test_path)
        zero = "Heartbleed"
        dataset_name = "cicids"
        
    
    # ---------------- Exclude zero-day ----------------
    le = LabelEncoder().fit(classes)
    if zero not in classes:
        zero_class = classes[-1]
    else:
        zero_class = zero
    zero_idx = np.where(classes == zero_class)[0][0]

    idx_zero = np.where(y_train == zero_idx)[0]
    idx_non = np.where(y_train != zero_idx)[0]

    X_train, y_train = X_train[idx_non], y_train[idx_non]
    X_zero, y_zero = X_test[y_test == zero_idx], y_test[y_test == zero_idx]
    
    print(f"[INFO] Known training samples: {len(X_train)} | Unknown samples: {len(X_zero)}")

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    # --- Merge unknowns into validation set ---
    if len(X_zero) > 0:
        X_val_all = np.vstack([X_val, X_zero])
        y_val_all = np.hstack([y_val, np.full(len(X_zero), zero_idx)])         
    else:
        print(f"[WARN] No zero-day samples found for '{zero_class}'. "
              "Validation will contain only known classes.")
        X_val_all, y_val_all = X_val, y_val

    
    # Known class indices (what model sees)
    known = np.unique(y_tr)
    
    print(f"[DEBUG] Validation composition: "
      f"{np.sum(np.isin(y_val_all, known))} known, "
      f"{np.sum(~np.isin(y_val_all, known))} unknown samples.")
    
    class_names = prettify_class_names(classes, dataset=dataset_name)

    # Exclude zero-day
    if zero in class_names:
        known_class_names = [c for c in class_names if c != zero]
    else:
        known_class_names = list(class_names)
    
    print("Known classes:", known_class_names)
    print("Zero-day class:", zero)
    
    # ---------------- Split into clients ----------------
    n = len(X_tr)
    idxs = np.arange(n)
    np.random.shuffle(idxs)

    split_mode = cfg.get("split_mode")   
    
    if iid:
        # IID: random uniform partition
        splits = np.array_split(idxs, cfg["clients"])
    
    elif split_mode == "label":
        # Non-IID: label skew (each client biased toward specific labels)
        splits = [[] for _ in range(cfg["clients"])]
        for c in np.unique(y_tr):
            idxs_c = np.where(y_tr == c)[0]
            np.random.shuffle(idxs_c)
            for i, idx in enumerate(idxs_c):
                splits[i % cfg["clients"]].append(idx)
        splits = [np.array(s) for s in splits]
    
    elif split_mode == "quantity":
        # Non-IID: quantity skew (clients get unequal dataset sizes)
        proportions = np.random.dirichlet(np.ones(cfg["clients"]), size=1)[0]
        sizes = (proportions * n).astype(int)
    
        # Ensure sum matches n
        sizes[-1] += n - sizes.sum()
    
        splits, start = [], 0
        for size in sizes:
            splits.append(idxs[start:start+size])
            start += size
    
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    # ---------------- Class distribution per client ----------------
    y_splits = [y_tr[idxs] for idxs in splits]
    # Map numeric indices to attack class names
    #known_class_names = [classes[i] for i in np.unique(y_tr)]
    dist_df = get_class_distribution_per_client(y_splits, np.unique(y_tr))
    dist_df.columns = known_class_names   # replace numeric 0,1,2,... with names
    dist_df.index = [f"Client {i}" for i in range(cfg["clients"])]
    
    # ---------------- Plot class distribution heatmap ----------------
    plt.figure(figsize=(10, 6))
    sns.heatmap(dist_df, annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.title(f"Class Distribution per Client ({'IID' if iid else 'Non-IID'})")
    plt.xlabel("Classes")
    plt.ylabel("Clients")
    heatmap_path = os.path.join(cfg["results_dir"], dataset.upper(), "IID" if iid else "NonIID", f"class_distribution_{'iid' if iid else 'noniid'}.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()

    
    
    # ---------------- Federated training ----------------
    global_model = SiameseEncoder(X_tr.shape[1]).to(DEVICE)
    global_state = global_model.state_dict()
    all_confidences = []  # log per-round confidence weights
    all_client_times = [] # log per-round training time
    round_history = {"loss": [], "f1": [], "acc": []}
    all_client_histories = {k: {"loss": [], "accuracy": [], "precision": [], "recall": [], "f1": []}
                        for k in range(cfg["clients"])}
    # --- Early stopping setup ---
    early_stopper = EarlyStopping(patience=5, tol=1e-3)
    support_val = build_support(X_val, y_val, known, cfg["support_k"])
    all_round_metrics = { "loss": [], "accuracy": [], "precision": [], "recall": [], "f1": [] }
    for r in range(cfg["rounds"]):
        client_states, client_confidences, client_times = [], [], []
        round_losses, round_metrics = [], []
        client_histories = []
        for k in range(cfg["clients"]):
            st, conf, t,loss_val, metrics_hist = client_train(k, X_tr, y_tr, global_state,
                                       pairs_count=cfg["pairs_train"],
                                       local_epochs=cfg["local_epochs"],
                                       lr=cfg["learning_rate"],
                                       margin=cfg["margin"],
                                       batch_size=cfg["batch_size"], class_names=known_class_names,
                                       iid=iid
                                       )
            client_states.append(st)
            client_confidences.append(conf)
            client_times.append(t)
            round_losses.append(loss_val)
            round_metrics.append(metrics_hist)
            for m in metrics_hist:
                all_client_histories[k][m].extend(metrics_hist[m])
        
            
        all_client_times.append(client_times)      
        
        
        # Normalize confidences into weights
        conf = np.array(client_confidences)
        if conf.sum() == 0:
            weights = [1.0 / len(conf)] * len(conf)
        else:
            weights = (conf / conf.sum()).tolist()
        all_confidences.append(weights)
        # Weighted FedAvg
        global_state = fedavg_aggregate(client_states, client_confidences)
        global_model.load_state_dict(global_state)
        print(f"Round {r+1} weights: {weights}")
        print(f"Round {r+1}: mean client time={np.mean(client_times):.2f}s")
        
        # --- Global validation check ---
        y_true, y_pred = evaluate_global_model(global_model, X_val, y_val, support=support_val, delta=1.0)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        val_acc = accuracy_score(y_true, y_pred)
        # log round stats
        round_history["loss"].append(np.mean(round_losses))
        round_history["f1"].append(val_f1)
        round_history["acc"].append(val_acc)
        
        # store per-round metrics (avg across clients)
        for m in all_round_metrics.keys():
            vals = [np.mean(hist[m]) for hist in round_metrics if m in hist]
            if vals:
                all_round_metrics[m].append(np.mean(vals))
                
        print(f"Round {r+1}: Loss={np.mean(round_losses):.4f}, "
              f"F1={val_f1:.4f}, Acc={val_acc:.4f}, "
              f"mean client time={np.mean(client_times):.2f}s")
        
        if early_stopper.step(val_f1, global_model.state_dict()):
            print(f"Early stopping at round {r+1} (best F1 = {early_stopper.best_val:.4f})")
            global_state = early_stopper.get_best_state()
            global_model.load_state_dict(global_state)
            break   
    
        
    
    # ---------------- Global Aggregated Epochwise Plots ----------------
    global_save = os.path.join(cfg["results_dir"], dataset.upper(),
                               "IID" if iid else "NonIID", "epochwise_global")
    os.makedirs(global_save, exist_ok=True)
    
    # Aggregate metrics across all rounds
    aggregated_histories = []
    for k in range(cfg["clients"]):
        agg_hist = {m: [] for m in ["loss", "accuracy", "precision", "recall", "f1"]}
        for r in range(len(all_round_metrics["loss"])):  # number of rounds
            for m in agg_hist:
                agg_hist[m].extend(all_client_histories[k][m])  # concatenate per-round
        aggregated_histories.append((k, agg_hist))
    
    # Plot aggregated epochwise results
    plot_epoch_metrics_per_client(aggregated_histories, global_save)
    plot_epoch_metrics_grid(aggregated_histories, global_save)
    plot_clientwise_grid(aggregated_histories, global_save)
    
    
    
    # ---------------- Epochwise Plots per Round ----------------
    save_dir = os.path.join(cfg["results_dir"], dataset.upper(),
                            "IID" if iid else "NonIID", f"round_{r+1}")
    os.makedirs(save_dir, exist_ok=True)
    client_histories = [(k, metrics_hist) for k, metrics_hist in enumerate(round_metrics)]
    plot_epoch_metrics_per_client(client_histories, save_dir)
    plot_epoch_metrics_grid(client_histories, save_dir)
    plot_clientwise_grid(client_histories, save_dir)


    # ---------------- Plot training times per client ----------------
    time_matrix = np.array(all_client_times)  # shape: (rounds, clients)
    
    
    
    # after training → plot curves
    plt.figure(figsize=(10,6))
    for m, vals in all_round_metrics.items():
        if len(vals) == 0:
            continue
        plt.plot(range(1, len(vals)+1), vals, label=m)
    plt.xlabel("Round")
    plt.ylabel("Score")
    plt.title("Round-wise Metrics")
    plt.legend()
    plt.savefig(os.path.join(cfg["results_dir"], dataset.upper(), 
                             "IID" if iid else "NonIID", 
                             "roundwise_metrics.png"), dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
        
    # Line plot across rounds
    plt.figure(figsize=(10,6))
    for k in range(time_matrix.shape[1]):
        plt.plot(range(1, time_matrix.shape[0]+1), time_matrix[:,k], 
                 marker='o', label=f"Client {k}")
    plt.xlabel("Federated Round")
    plt.ylabel("Training Time (s)")
    plt.title("Per-Client Training Time Across Rounds")
    plt.legend()
    time_plot_path = os.path.join(cfg["results_dir"], dataset.upper(), 
                                  "IID" if iid else "NonIID", 
                                  "client_training_times.png")
    plt.savefig(time_plot_path, dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    
    # Bar plot of average times
    avg_times = time_matrix.mean(axis=0)
    
    plt.figure(figsize=(8,6))
    sns.barplot(x=[f"Client {k}" for k in range(len(avg_times))],
                y=avg_times, palette="Set2")
    plt.ylabel("Average Training Time (s)")
    plt.title("Average Training Time per Client")
    bar_plot_path = os.path.join(cfg["results_dir"], dataset.upper(), 
                                 "IID" if iid else "NonIID", 
                                 "client_avg_training_times.png")
    plt.savefig(bar_plot_path, dpi=300, bbox_inches="tight")
    if CONFIG.get("show_plots", True):
        plt.show()
    plt.close()
    
    conf_plot = plot_client_confidences(all_confidences, save_path=os.path.join(cfg["results_dir"], dataset.upper(), "IID" if iid else "NonIID", "client_confidences.png"))

   # ---------------- Inference ----------------
    support = build_support(X_val_all, y_val_all, known, cfg["support_k"])
    
    print("[INFO] Evaluating with automatic δ/τ tuning...")
    
    # Evaluate multiclass performance (handles δ/τ auto-tuning inside)
    multiclass_metrics = evaluate_multiclass(
        model=global_model,
        support=support,
        X_test=X_val_all,
        y_test=y_val_all,
        known_classes=known,
        class_names=known_class_names + ["Unknown"],
        X_val=X_val,
        y_val=y_val,
        X_val_all=X_val_all,   # Combined validation (known + unknown)
        y_val_all=y_val_all,   # Needed for AUROC threshold tuning
        save_dir=os.path.join(cfg["results_dir"], dataset.upper(), "IID" if iid else "NonIID")
    )
    
    # --- Save tuned thresholds (δ, τ) for reproducibility ---
    delta_tau_path = os.path.join(cfg["results_dir"], dataset.upper(),
                                  "IID" if iid else "NonIID", "delta_tau.json")
    chosen_thresholds = {
        "delta": float(multiclass_metrics.get("best_delta", -1)),
        "tau": float(multiclass_metrics.get("best_tau", -1))
    }
    with open(delta_tau_path, "w") as f:
        json.dump(chosen_thresholds, f, indent=4)
    print(f"[INFO] Saved chosen thresholds to {delta_tau_path}")
    
    # Return metrics and other useful objects
   
    return {
    "metrics": multiclass_metrics,
    "allconfidences": all_confidences,
    "class_distribution": dist_df
    }




# ===========================
if __name__=="__main__":
    if(CONFIG["dataset"]=="nsl"):
        TRAIN_PATH = "nsl-train.csv"   # NSL-KDD train file
        TEST_PATH  = "nsl-test.csv"    # NSL-KDD test file
    if(CONFIG["dataset"]=="cicids"):
        TRAIN_PATH = "cicids-train-new.csv"  
        TEST_PATH  = "cicids-test-new.csv"
    else:
        print("Please provide valid dataset name")
    results,results_confidences,classdist = compare_iid_vs_noniid(dataset=CONFIG["dataset"], train_path=TRAIN_PATH, test_path=TEST_PATH)
    plot_iid_vs_noniid_comparison(results, mode="binary", save_path=None)
    plot_iid_vs_noniid_comparison(results, mode="multiclass", save_path=None)
    # Now plot comparison
    plot_distribution_comparison(
    classdist["IID"],
    classdist["Non-IID"],
    save_path=os.path.join(CONFIG["results_dir"], CONFIG["dataset"].upper(), "iid_vs_noniid_distribution.png")
    )