"""Small convolutional network for MNIST (PyTorch). Optional dependency: ``pip install torch``."""
from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as e:  # pragma: no cover
    raise ImportError("visionlab.cnn needs PyTorch: pip install torch") from e


class DigitCNN(nn.Module):
    """conv(1->32)-BN-ReLU-pool, conv(32->64)-BN-ReLU-pool, FC(3136->128)-dropout-FC(10)."""

    def __init__(self, p_drop: float = 0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(p_drop), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N,28,28) uint8 -> (N,1,28,28) float, normalised with the MNIST mean/std."""
    x = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)
    return (x - 0.1307) / 0.3081


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, batch: int = 1000) -> np.ndarray:
    model.eval()
    out = [model(to_tensor(images[i:i + batch])).argmax(1).numpy() for i in range(0, len(images), batch)]
    return np.concatenate(out)


def fit(model, images, labels, epochs=5, lr=2e-3, batch=128, augment=True, seed=0, on_epoch=None):
    """Train with AdamW + one-cycle LR. Light augmentation: random +-2 px shifts."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_all, y_all = to_tensor(images), torch.from_numpy(np.asarray(labels)).long()
    n = len(x_all)
    steps = epochs * ((n + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    lossf = nn.CrossEntropyLoss()
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(n))
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = x_all[idx], y_all[idx]
            if augment:
                dx, dy = rng.integers(-2, 3, 2)
                xb = torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        history.append(total / n)
        if on_epoch:
            on_epoch(ep + 1, history[-1])
    return history
