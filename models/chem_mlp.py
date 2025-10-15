import torch
import torch.nn as nn


class ChemMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dims=(1024, 512, 256),
        num_tasks: int = 1,
        dropout: float = 0.2,
        batchnorm: bool = True,
        activation: str = "gelu",
    ):
        super().__init__()
        acts = {"relu": nn.ReLU, "gelu": nn.GELU, "elu": nn.ELU}
        Act = acts.get(activation.lower(), nn.GELU)

        dims = [in_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if batchnorm:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(Act())
            layers.append(nn.Dropout(dropout))
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(dims[-1], num_tasks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        logits = self.head(z)
        return logits
