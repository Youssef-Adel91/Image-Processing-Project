"""
ml_model.py — MNAD v3 Dual-Memory Autoencoder
Extracted from: MNAD_v3_84_85pct(1).ipynb

Model Architecture:
  EncoderStage1 → MemoryModule(128-dim) → EncoderStage2 → MemoryModule(256-dim) → Decoder
  Input: (B, 2T, H, W)  where T=5 (raw grayscale + optical-flow channels)
  AUC: ~81% on CUHK Avenue Dataset
"""

import logging
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Hyper-parameters (match training notebook exactly) ────────────────────────
IMG_SIZE       = 128
CLIP_LEN       = 5
STRIDE         = 2
IN_CH          = CLIP_LEN * 2      # 10: 5 raw + 5 flow
MEM_SIZE       = 100
MOTION_LOSS_W  = 0.3
ENTROPY_W      = 0.0002

# ── Preprocessing ─────────────────────────────────────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_frame(frame_bgr: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """BGR frame → grayscale → resize → GaussianBlur → CLAHE → float32 [0,1]"""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = _clahe.apply(gray)
    return gray.astype(np.float32) / 255.0


def compute_flow_mag(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """
    Dense Farneback optical flow magnitude, normalised to [0,1].
    f1, f2: float32 frames in [0,1] at the same (H, W) resolution.
    """
    f1_u8 = (f1 * 255).astype(np.uint8)
    f2_u8 = (f2 * 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(
        f1_u8, f2_u8, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mx = mag.max()
    if mx > 0:
        mag = mag / mx
    return np.clip(mag, 0, 1).astype(np.float32)


# ── Model Architecture ────────────────────────────────────────────────────────

class EncoderStage1(nn.Module):
    """First two down-sampling stages: in_ch → 128-dim feature map."""

    def __init__(self, in_ch: int = IN_CH):
        super().__init__()
        layers, ch = [], in_ch
        for f in [32, 64]:
            layers += [
                nn.Conv2d(ch, f, 3, padding=1), nn.BatchNorm2d(f), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(f, f, 3, stride=2, padding=1), nn.BatchNorm2d(f), nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = f
        # Extra 1×1 to 128 channels (no spatial stride)
        layers += [nn.Conv2d(64, 128, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class EncoderStage2(nn.Module):
    """Last two down-sampling stages: 128 → 256-dim bottleneck."""

    def __init__(self):
        super().__init__()
        layers, ch = [], 128
        for f in [128, 256]:
            layers += [
                nn.Conv2d(ch, f, 3, padding=1), nn.BatchNorm2d(f), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(f, f, 3, stride=2, padding=1), nn.BatchNorm2d(f), nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = f
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_ch: int = IN_CH, features=None):
        super().__init__()
        if features is None:
            features = [256, 128, 64, 32]
        layers, ch = [], features[0]
        for f in features[1:] + [out_ch]:
            layers += [
                nn.ConvTranspose2d(ch, f, 4, stride=2, padding=1),
                nn.BatchNorm2d(f) if f != out_ch else nn.Identity(),
                nn.LeakyReLU(0.2, inplace=True) if f != out_ch else nn.Sigmoid(),
            ]
            ch = f
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MemoryModule(nn.Module):
    """Learnable temperature for self-calibrating attention sharpness."""

    def __init__(self, mem_size: int = MEM_SIZE, feat_dim: int = 256):
        super().__init__()
        self.memory      = nn.Parameter(torch.randn(mem_size, feat_dim) * 0.01)
        self.temperature = nn.Parameter(torch.tensor(10.0))

    def forward(self, z):
        B, C, H, W = z.shape
        z_flat = z.permute(0, 2, 3, 1).reshape(-1, C)
        mem    = F.normalize(self.memory, dim=1)
        z_norm = F.normalize(z_flat, dim=1)
        attn   = F.softmax(torch.matmul(z_norm, mem.T) * self.temperature, dim=1)
        z_hat  = torch.matmul(attn, self.memory).reshape(B, H, W, C).permute(0, 3, 1, 2)
        entropy = (
            -torch.sum(attn * torch.log(attn + 1e-8), dim=1)
            .reshape(B, H, W).mean(dim=(1, 2))
        )
        return z_hat, entropy


class MNAD(nn.Module):
    """Dual-memory MNAD: mid-level (128-dim) + bottleneck (256-dim)."""

    def __init__(self, in_ch: int = IN_CH, mem_size: int = MEM_SIZE):
        super().__init__()
        self.encoder1   = EncoderStage1(in_ch=in_ch)
        self.memory_mid = MemoryModule(mem_size=mem_size, feat_dim=128)
        self.encoder2   = EncoderStage2()
        self.memory     = MemoryModule(mem_size=mem_size, feat_dim=256)
        self.decoder    = Decoder(out_ch=in_ch)

    def forward(self, x):
        z1           = self.encoder1(x)
        z1_hat, e1   = self.memory_mid(z1)
        z2           = self.encoder2(z1_hat)
        z2_hat, e2   = self.memory(z2)
        recon        = self.decoder(z2_hat)
        entropy      = e1 + e2          # combined entropy from both memories
        return recon, entropy


# ── Model Loading ─────────────────────────────────────────────────────────────

def load_model(weights_path: str, device: torch.device) -> MNAD:
    """
    Instantiate MNAD and load weights if available.
    Returns model in eval mode.
    """
    model = MNAD().to(device)
    wp = Path(weights_path)
    if wp.exists():
        try:
            state = torch.load(str(wp), map_location=device)
            model.load_state_dict(state)
            logger.info(f"✅ Loaded MNAD weights from: {wp}")
        except Exception as exc:
            logger.warning(f"⚠️  Could not load weights ({exc}). Using random init.")
    else:
        logger.warning(f"⚠️  Weights not found at '{wp}'. Model uses random initialisation.")
    model.eval()
    return model


# ── Inference Helpers ─────────────────────────────────────────────────────────

def score_clip(
    clip_np: np.ndarray,
    model: MNAD,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """
    Run one clip through MNAD and return (anomaly_score, recon_raw_frames).

    Args:
        clip_np: float32 array (2*CLIP_LEN, H, W) — raw channels first, then flow
        model:   MNAD model in eval mode
        device:  torch device

    Returns:
        anomaly_score : float (higher → more anomalous)
        recon_raw     : float32 array (CLIP_LEN, H, W) — reconstructed raw frames
    """
    clip_t = torch.from_numpy(clip_np).unsqueeze(0).to(device)

    use_amp = device.type == "cuda"
    dtype   = torch.float16 if use_amp else torch.float32

    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=dtype):
            recon, entropy = model(clip_t)

        mse_raw  = ((clip_t[:, :CLIP_LEN] - recon[:, :CLIP_LEN]) ** 2).mean().item()
        mse_flow = ((clip_t[:, CLIP_LEN:] - recon[:, CLIP_LEN:]) ** 2).mean().item()
        score    = mse_raw + MOTION_LOSS_W * mse_flow + ENTROPY_W * entropy.mean().item()

        recon_raw = recon[:, :CLIP_LEN].squeeze(0).float().cpu().numpy()  # (CLIP_LEN, H, W)

    return score, recon_raw


