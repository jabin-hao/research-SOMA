"""Exponential Moving Average (EMA) helper with zero inference overhead."""
from contextlib import contextmanager
import copy
import torch


class ModelEMA:
    """Maintain shadow EMA weights for trainable floating-point parameters."""

    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {}
        self.backup = {}
        self._init_shadow(model)

    def _init_shadow(self, model):
        for name, param in model.named_parameters():
            if param.is_floating_point():
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model):
        if self.decay <= 0.0:
            return
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)
            elif param.is_floating_point():
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def apply_shadow(self, model):
        self.backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].data)

    @torch.no_grad()
    def restore(self, model):
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name].data)
        self.backup = {}

    @contextmanager
    def average_parameters(self, model):
        """Temporarily swap model parameters to EMA weights for validation/export."""
        if self.decay <= 0.0 or not self.shadow:
            yield
            return
        self.apply_shadow(model)
        try:
            yield
        finally:
            self.restore(model)

    def state_dict(self):
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state, device=None):
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        loaded = state.get("shadow", {})
        for k, v in loaded.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device if device is None else device))
            else:
                self.shadow[k] = copy.deepcopy(v if device is None else v.to(device))
