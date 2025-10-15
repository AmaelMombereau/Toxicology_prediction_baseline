from typing import Sequence, Optional, Tuple, List
import re
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.featurizers.ecfp import ecfp_bits, maccs_bits


POSSIBLE_SMILES = ["SMILES", "smiles", "canonical_smiles", "smiles_canon"]


def _resolve_smiles_col(df: pd.DataFrame, smiles_col: Optional[str]) -> Optional[str]:
    """Returns the exact name of the SMILES column if it exists, otherwise None."""
    if smiles_col is not None:
        if smiles_col in df.columns:
            return smiles_col
 
        norm_lookup = {c.strip().lower(): c for c in df.columns}
        key = smiles_col.strip().lower()
        if key in norm_lookup:
            return norm_lookup[key]

        return None

    for c in POSSIBLE_SMILES:
        if c in df.columns:
            return c

    return None


def _fp_columns(df: pd.DataFrame) -> List[str]:
    """Detects columns of type FP1..FP166 (numeric order)"""
    fps = [c for c in df.columns if c.upper().startswith("FP")]

    def fp_key(c):
        m = re.match(r"^[Ff][Pp](\d+)$", c)
        return int(m.group(1)) if m else float("inf")
    return sorted(fps, key=fp_key)


class ChemOnlyDataset(Dataset):
    """Generic chemistry-only dataset.

    Case 1 (SMILES present): SMILES -> (ECFP/MACCS) via RDKit.
    Case 2 (no SMILES, mitotox style): FP1..FP166 are read directly as features.

    Args:
        path: file path
        sep: separator (“\t” for mitotox)
        smiles_col: exact name of the SMILES column, or None if there is none
        label_cols: label columns. If None -> all non-feature/ID columns
        featurizer: {“ecfp”,“maccs”} (ignored if no SMILES)
        fp_kwargs: ECFP parameters (radius, n_bits)
        drop_cols: columns to explicitly exclude from labels
        encoding: encoding (utf-8-sig swallows any BOM)
    """
    def __init__(
        self,
        path: str,
        sep: str = "\t",
        smiles_col: Optional[str] = None,
        label_cols: Optional[Sequence[str]] = None,
        featurizer: str = "ecfp",
        fp_kwargs: Optional[dict] = None,
        drop_cols: Optional[List[str]] = None,
        encoding: str = "utf-8-sig",
    ):
        self.df = pd.read_csv(path, sep=sep, encoding=encoding)
        # 1) SMILES 
        self.smiles_col = _resolve_smiles_col(self.df, smiles_col)

        # 2) Determines the feature columns
        if self.smiles_col is None:
     
            self.feature_cols = _fp_columns(self.df)
            if len(self.feature_cols) == 0:
                raise ValueError(
                    "No features column found.”
                    "No SMILES detected and no FP* column."
                    "Check your file."
                )
            self.in_dim = len(self.feature_cols)
        else:

            self.feature_cols = None
            self.in_dim = None

        # 3) Columns to exclude from labels
        drop = set(drop_cols or [])
        if self.smiles_col is not None:
            drop.add(self.smiles_col)
    
        drop.update({"cid", "compound_id", "Drug", "Name", "ID", "id", "Compound", "compound"})
       
        if self.feature_cols is not None:
            drop.update(self.feature_cols)

        # normalise
        lower_map = {c.lower(): c for c in self.df.columns}
        norm_drop = set()
        for k in drop:
            if isinstance(k, str) and k.lower() in lower_map:
                norm_drop.add(lower_map[k.lower()])
        drop = norm_drop or drop

        # 4) Determination of labels
        if label_cols is None:
            self.label_cols = [c for c in self.df.columns if c not in drop]
        else:
       
            norm_lookup = {c.strip().lower(): c for c in self.df.columns}
            resolved = []
            for lc in label_cols:
                key = lc.strip().lower()
                if key not in norm_lookup:
                    raise KeyError(f"Label column '{lc}' not found. Available: {list(self.df.columns)}")
                resolved.append(norm_lookup[key])
            self.label_cols = resolved

        if len(self.label_cols) == 0:
            raise ValueError("No label columns found. Fournis label_cols explicitement.")

        self.featurizer = featurizer.lower()
        self.fp_kwargs = fp_kwargs or {}

    def __len__(self):
        return len(self.df)

    def _featurize(self, smiles: str):
        if self.featurizer == "maccs":
            return maccs_bits(smiles)
        return ecfp_bits(smiles, **self.fp_kwargs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        if self.smiles_col is None:
            x = row[self.feature_cols].astype(float).values
        else:
            x = self._featurize(row[self.smiles_col])

        y = row[self.label_cols].astype(float).values
        return torch.from_numpy(x).float(), torch.tensor(y, dtype=torch.float32)
