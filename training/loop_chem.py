from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import train_test_split

from datasets.chem_only_dataset import ChemOnlyDataset
from models.chem_mlp import ChemMLP
from training.metrics import multilabel_auc, multilabel_aupr
from utils.seed import set_seed


@dataclass
class TrainConfig:
    # Fichiers : val_path peut être None -> on splittra depuis train
    train_path: Optional[str] = None
    val_path: Optional[str] = None
    test_path: Optional[str] = None
    sep: str = "\t"

    smiles_col: Optional[str] = None
    label_cols: Optional[list] = None

    featurizer: str = "maccs"   # ou "ecfp" ; ignoré si features FP1..FP166 déjà présentes
    fp_bits: int = 2048
    fp_radius: int = 2

    # Split si pas de val_path
    val_frac: float = 0.15
    stratify_val: bool = True

    batch_size: int = 256
    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.2
    hidden: tuple = (1024, 512, 256)
    num_workers: int = 0  # 0 = plus simple sous Windows
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _make_loader_from_ds(ds: ChemOnlyDataset, cfg: TrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers)

def _make_loader(path: str, cfg: TrainConfig, shuffle: bool) -> Tuple[DataLoader, ChemOnlyDataset]:
    ds = ChemOnlyDataset(
        path=path,
        sep=cfg.sep,
        smiles_col=cfg.smiles_col,
        label_cols=cfg.label_cols,
        featurizer=cfg.featurizer,
        fp_kwargs={"n_bits": cfg.fp_bits, "radius": cfg.fp_radius},
    )
    return _make_loader_from_ds(ds, cfg, shuffle), ds


def train_eval(cfg: TrainConfig):
    assert cfg.train_path and cfg.test_path, "train_path et test_path sont requis."
    set_seed(cfg.seed)

    # --- Train / Val ---
    if cfg.val_path:
        tr_loader, tr_ds = _make_loader(cfg.train_path, cfg, True)
        va_loader, _ = _make_loader(cfg.val_path, cfg, False)
    else:
        # charger tout le train puis faire un split
        full_ds = ChemOnlyDataset(
            path=cfg.train_path,
            sep=cfg.sep,
            smiles_col=cfg.smiles_col,
            label_cols=cfg.label_cols,
            featurizer=cfg.featurizer,
            fp_kwargs={"n_bits": cfg.fp_bits, "radius": cfg.fp_radius},
        )

        n = len(full_ds.df)
        idx_all = np.arange(n)

        # vecteur de stratification (si possible)
        strat = None
        if cfg.stratify_val:
            y_mat = full_ds.df[full_ds.label_cols].astype(float).values
            if y_mat.ndim == 2 and y_mat.shape[1] > 1:
                strat = (y_mat.sum(axis=1) > 0).astype(int)
            else:
                strat = y_mat.reshape(-1)

            # Si une des classes n'apparaît qu'une fois, on désactive la stratification
            try:
                _ = np.unique(strat)
            except Exception:
                strat = None

        tr_idx, va_idx = train_test_split(
            idx_all, test_size=cfg.val_frac, random_state=cfg.seed, shuffle=True, stratify=strat
        )
        tr_ds = Subset(full_ds, tr_idx)
        va_ds = Subset(full_ds, va_idx)
        tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
        va_loader = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # --- Test ---
    te_loader, _ = _make_loader(cfg.test_path, cfg, False)

    # Dimension d'entrée
    if hasattr(tr_ds, "dataset"):  # si Subset
        base_ds = tr_ds.dataset
    else:
        base_ds = tr_ds
    in_dim = base_ds.in_dim if getattr(base_ds, "in_dim", None) is not None else (166 if cfg.featurizer == "maccs" else cfg.fp_bits)
    num_tasks = len(base_ds.label_cols)

    print(f"[Info] in_dim={in_dim} | num_tasks={num_tasks}")

    # Modèle
    model = ChemMLP(in_dim=in_dim, hidden_dims=cfg.hidden, num_tasks=num_tasks, dropout=cfg.dropout)
    model.to(cfg.device)

    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=cfg.epochs)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_val = -np.inf
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        # Train
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            loss = criterion(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            y_true, y_prob = [], []
            for xb, yb in va_loader:
                xb = xb.to(cfg.device)
                prob = torch.sigmoid(model(xb)).cpu().numpy()
                y_true.append(yb.numpy())
                y_prob.append(prob)
            y_true = np.concatenate(y_true, axis=0)
            y_prob = np.concatenate(y_prob, axis=0)
            auc = multilabel_auc(y_true, y_prob)
            aupr = multilabel_aupr(y_true, y_prob)

        if auc > best_val:
            best_val = auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:03d} | val ROC-AUC={auc:.4f} | val AUPR={aupr:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Test final
    model.eval()
    with torch.no_grad():
        y_true, y_prob = [], []
        for xb, yb in te_loader:
            xb = xb.to(cfg.device)
            prob = torch.sigmoid(model(xb)).cpu().numpy()
            y_true.append(yb.numpy())
            y_prob.append(prob)
        y_true = np.concatenate(y_true, axis=0)
        y_prob = np.concatenate(y_prob, axis=0)
        test_auc = multilabel_auc(y_true, y_prob)
        test_aupr = multilabel_aupr(y_true, y_prob)

    print(f"TEST | ROC-AUC={test_auc:.4f} | AUPR={test_aupr:.4f}")
    return model, (test_auc, test_aupr)
