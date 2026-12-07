"""
FedSOL: Orthogonal Learning with Proximal Restriction
Target: Client Drift (divergence between local model updates and global objective)
Mechanism:
  - Local Client: Computes proximal penalty gradient against global weights,
    introduces controlled perturbation, and updates local parameters orthogonally
    to the proximal restriction direction.
  - Server: Standard FedAvg aggregation across all model parameters.
"""

import copy
import torch
import torch.nn as nn
from flwr.server.strategy import FedAvg


class FedSOLOptimizer:
    """
    Client-side optimizer helper for Orthogonal Step & Proximal Restriction.
    """
    def __init__(self, model: nn.Module, global_model: nn.Module, lr: float = 0.001,
                 mu: float = 0.01, rho: float = 0.05):
        self.model = model
        self.global_model = global_model
        self.lr = lr
        self.mu = mu      # dipertahankan untuk kompatibilitas konfigurasi (penalti proksimal L2)
        self.rho = rho    # radius perturbasi
        self.base_optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def step(self, x, y, criterion):
        """Persamaan (2.10)-(2.11): geser bobot sejauh rho searah gradien penalti proksimal
        (w - w_g), hitung gradien loss lokal di titik tergeser, kembalikan bobot, lalu step optimizer."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        gparams = [g for g in self.global_model.parameters()]
        with torch.no_grad():
            d = [p - g for p, g in zip(params, gparams)]        # g_p untuk penalti L2
            norm = torch.sqrt(sum((t ** 2).sum() for t in d)) + 1e-12
            eps = [self.rho * t / norm for t in d]              # p* = rho * g_p / ||g_p||
            for p, e in zip(params, eps):
                p.add_(e)                                       # w + p*
        self.base_optimizer.zero_grad()
        loss = criterion(self.model(x), y)
        loss.backward()                                         # grad L_local(w + p*)
        with torch.no_grad():
            for p, e in zip(params, eps):
                p.sub_(e)                                       # kembali ke w
        self.base_optimizer.step()
        return loss


class FedSOLStrategy(FedAvg):
    """
    Server strategy for FedSOL. Uses FedAvg aggregation over all model parameters.
    """
    def __init__(self, mu: float = 0.01, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mu = mu
