

import torch
import torch.nn as nn
import torch.nn.functional as F




class ResBlock(nn.Module):
    """
    Pre-activation residual block (He et al. 2016).
    Two 3×3 conv layers with skip connection.
    """
    def __init__(self, channels: int, dropout_p: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)
        self.drop  = nn.Dropout2d(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual, inplace=False)


class ConvBnRelu(nn.Sequential):
    """Convenience wrapper: Conv2d → BatchNorm2d → ReLU."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )




class HistoCNN(nn.Module):
    """
    Histopathology CNN for binary CE classification.

    Architecture:
        Stem     : 3→32→64 conv (stride 2 each)      112×112 → 28×28
        Layer1   : ResBlock(64)  + MaxPool            28×28  → 14×14
        Layer2   : Conv(64→128) + ResBlock(128) + MP  14×14  →  7×7
        Layer3   : Conv(128→256) + ResBlock(256) + GAP 7×7  →  1×1
        Head     : Dropout → Linear(256→128) → BN → ReLU → Dropout → Linear(128→1)

    Output: raw logit (apply sigmoid externally for probability).

    Args:
        img_size (int): Expected input spatial size (default 112).
        dropout_head (float): Dropout before first FC layer.
        dropout_head2 (float): Dropout before output layer.
    """

    def __init__(self,
                 img_size: int = 112,
                 dropout_head: float = 0.5,
                 dropout_head2: float = 0.3):
        super().__init__()

        self.img_size = img_size

        # Encoder stem — always frozen in Phase 1
        self.stem = nn.Sequential(
            ConvBnRelu(3,  32, 3, stride=2),   # 112 → 56
            ConvBnRelu(32, 64, 3, stride=2),   # 56  → 28
        )

        # Shallow feature extraction — frozen in Phase 1
        self.layer1 = nn.Sequential(
            ResBlock(64),
            nn.MaxPool2d(2),                   # 28 → 14
        )
        self.layer2 = nn.Sequential(
            ConvBnRelu(64, 128),
            ResBlock(128),
            nn.MaxPool2d(2),                   # 14 → 7
        )

        # Deep semantic features — unfrozen in Phase 2
        self.layer3 = nn.Sequential(
            ConvBnRelu(128, 256),
            ResBlock(256),
            nn.AdaptiveAvgPool2d(1),           # 7 → 1×1
        )

        # Classification head — always trained
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_head),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout_head2),
            nn.Linear(128, 1),
        )

        self._init_weights()

    # ── Weight Initialisation ─────────────────────────────────────────────────
    def _init_weights(self):
        """Kaiming init for conv, Xavier for linear, constant for BN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias,   0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.head(x)

    # ── Transfer-Learning Helpers ─────────────────────────────────────────────
    def freeze_backbone(self):
        """Phase 1: freeze stem + layer1 + layer2; keep layer3 + head trainable."""
        for module in (self.stem, self.layer1, self.layer2):
            for p in module.parameters():
                p.requires_grad = False
        for module in (self.layer3, self.head):
            for p in module.parameters():
                p.requires_grad = True

    def unfreeze_layer3(self):
        """Phase 2: additionally unfreeze layer3 for fine-tuning."""
        for p in self.layer3.parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        """Full fine-tune — use with very small LR."""
        for p in self.parameters():
            p.requires_grad = True

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_summary(self) -> str:
        total   = self.total_params()
        trainable = self.trainable_params()
        return (f"Total parameters  : {total:>10,}\n"
                f"Trainable         : {trainable:>10,}\n"
                f"Frozen            : {total - trainable:>10,}")

    # ── GradCAM Access ────────────────────────────────────────────────────────
    def get_gradcam_layer(self) -> nn.Module:
        """Returns the recommended layer for Grad-CAM visualisation."""
        return self.layer3[0]   # first Conv in layer3




class GradCAM:
    """

    def __init__(self, model: HistoCNN, target_layer: nn.Module):
        self.model = model
        self._acts: torch.Tensor = None
        self._grads: torch.Tensor = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _, __, output):
        self._acts = output.detach().clone()

    def _save_gradient(self, _, __, grad_output):
        self._grads = grad_output[0].detach().clone()

    def generate(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_tensor: (1, C, H, W) tensor, normalised, requires_grad irrelevant.
        Returns:
            cam: (H_feat, W_feat) tensor, values in [0, 1].
        """
        self.model.zero_grad()
        logit = self.model(img_tensor).squeeze()
        logit.backward()

        weights = self._grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self._acts).sum(dim=1, keepdim=True)   # (1, 1, H, W)
        cam = F.relu(cam).squeeze()                              # (H, W)

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam.cpu()


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_model(phase: int = 1, **kwargs) -> HistoCNN:
    """
    Convenience factory.

    Args:
        phase: 1 → freeze backbone for feature extraction
               2 → backbone partially unfrozen for fine-tuning
               3 → all layers trainable
    """
    model = HistoCNN(**kwargs)
    if phase == 1:
        model.freeze_backbone()
    elif phase == 2:
        model.freeze_backbone()
        model.unfreeze_layer3()
    elif phase == 3:
        model.unfreeze_all()
    return model


if __name__ == "__main__":
    model = build_model(phase=1)
    print(model.param_summary())
    x = torch.randn(4, 3, 112, 112)
    out = model(x)
    print(f"Input shape : {x.shape}")
    print(f"Output shape: {out.shape}  (raw logits)")
    print(f"CE prob (batch): {torch.sigmoid(out).squeeze().tolist()}")
