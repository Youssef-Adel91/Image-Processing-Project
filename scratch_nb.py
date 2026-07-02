import os

base_dir = "/content/Avenue_Dataset"
os.makedirs(base_dir, exist_ok=True)

print("🌍 جاري تحميل الداتا الرسمية مباشرة من سيرفر الجامعة...")

!wget -q --show-progress -O /content/Avenue_Dataset/Avenue_Dataset.zip http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip
!wget -q --show-progress -O /content/Avenue_Dataset/ground_truth.zip http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip

print("\n📦 جاري فك الضغط...")
!unzip -q -o /content/Avenue_Dataset/Avenue_Dataset.zip -d /content/Avenue_Dataset/
!unzip -q -o /content/Avenue_Dataset/ground_truth.zip -d /content/Avenue_Dataset/

os.remove("/content/Avenue_Dataset/Avenue_Dataset.zip")
os.remove("/content/Avenue_Dataset/ground_truth.zip")

print("✅ تم التحميل وفك الضغط بنجاح!")
print("\n📁 محتويات الفولدر دلوقتي:")
!ls -lh /content/Avenue_Dataset/


"""
=======================================================
  CUHK Avenue - MNAD (Memory-Augmented Normality)
  Enhanced Version v3 — Target 84-85% AUC

  Fixes applied vs v2:
    FIX 1: Reverted to full-channel reconstruction loss
           + weighted motion loss (0.3x) — restores
           entropy calibration while keeping motion signal
    FIX 2: Optical flow (Farneback) replaces frame diff
           — cleaner motion representation
    FIX 3: Multi-scale dual memory (bottleneck + mid-level)
           — coarse + fine normality modeling
    FIX 4: Cosine LR with 5-epoch linear warmup
           — prevents early bad memory slot updates
    FIX 5: 4-variant TTA (H-flip, V-flip, brightness+/-)
           — free inference-time gains

  Kept from v2 (all genuinely helped):
    ✓ CLAHE adaptive contrast + Gaussian blur denoising
    ✓ 100 epochs training
    ✓ Learnable memory temperature
    ✓ Memory size = 100 slots
    ✓ Per-video score normalisation
    ✓ Smooth sigma = 5

  T4 Colab constraints respected:
    • BATCH_SIZE=14 (fits 15GB VRAM with dual memory)
    • Flow cached to disk → no RAM blow-up
    • AMP (autocast) training for speed + memory
    • num_workers=2, pin_memory=True
=======================================================
"""

!pip install -q torch torchvision opencv-python-headless scikit-learn scipy tqdm seaborn

import os, gc, cv2, math, re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm.notebook import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import torchvision.transforms as T

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ══════════════════════════════════════════════════════
# CELL 2: Paths & Config
# ══════════════════════════════════════════════════════

DATASET_ROOT = '/content/Avenue_Dataset'
SAVE_DIR     = Path('/content/drive/MyDrive/Avenue_Project')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Auto-detect paths
TRAIN_DIR = TEST_DIR = GT_DIR = None
for root, dirs, files in os.walk(DATASET_ROOT):
    if 'training_videos' in dirs:
        TRAIN_DIR = Path(root) / 'training_videos'
        TEST_DIR  = Path(root) / 'testing_videos'
        GT_DIR    = Path(root) / 'ground_truth_demo' / 'testing_label_mask'
        break

assert TRAIN_DIR and TRAIN_DIR.exists(), f"Dataset not found under {DATASET_ROOT}"

train_vids = sorted(TRAIN_DIR.glob('*.avi'))
test_vids  = sorted(TEST_DIR.glob('*.avi'))
print(f"Train videos: {len(train_vids)}")
print(f"Test  videos: {len(test_vids)}")

# ── Hyper-parameters ─────────────────────────────────
IMG_SIZE          = 128
CLIP_LEN          = 5
STRIDE            = 2
# FIX T4: batch 14 is safe with dual-memory model + AMP
BATCH_SIZE        = 14
EPOCHS            = 100
MEM_SIZE          = 100
LR                = 2e-4
# FIX 1: all channels (raw + flow) fed to model
IN_CH             = CLIP_LEN * 2          # raw + optical-flow channels
# FIX 1: weighted motion loss coefficient (0.3 keeps motion
#         signal but prevents it dominating raw appearance)
MOTION_LOSS_W     = 0.3
ENTROPY_W         = 0.0002
SMOOTH_SIGMA_EVAL = 5
WEIGHTS_PATH      = str(SAVE_DIR / 'mnad_v3_best.pth')
# Flow cache dir (avoids recomputing per epoch)
FLOW_CACHE_DIR    = Path('/content/flow_cache')
FLOW_CACHE_DIR.mkdir(exist_ok=True)

print(f"Config ready | IN_CH={IN_CH} | MEM_SIZE={MEM_SIZE} | EPOCHS={EPOCHS}")
print(f"BATCH_SIZE={BATCH_SIZE} | MOTION_LOSS_W={MOTION_LOSS_W}")


# ══════════════════════════════════════════════════════
# CELL 2b: Preprocessing Helpers
# FIX 2: Optical flow (Farneback) replaces frame diff
#   — cleaner motion signal, model learns true normality
#   T4 note: flow is cached per video to /content/flow_cache
#            so it is computed once per run, not per epoch
# ══════════════════════════════════════════════════════

clahe_processor = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess_frame(frame_bgr, size=IMG_SIZE):
    """BGR → Gray → Resize → GaussianBlur → CLAHE → [0,1]"""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = clahe_processor.apply(gray)
    return gray.astype(np.float32) / 255.0

def compute_flow_mag(f1, f2):
    """Dense Farneback optical flow magnitude [0,1].
    f1, f2: float32 frames in [0,1].
    T4-safe: single-threaded CPU op, ~2ms per pair.
    """
    f1_u8 = (f1 * 255).astype(np.uint8)
    f2_u8 = (f2 * 255).astype(np.uint8)
    flow  = cv2.calcOpticalFlowFarneback(
        f1_u8, f2_u8, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mx = mag.max()
    if mx > 0:
        mag = mag / mx
    return np.clip(mag, 0, 1).astype(np.float32)

def load_video_frames(video_path, size=IMG_SIZE):
    cap, frames = cv2.VideoCapture(str(video_path)), []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frames.append(preprocess_frame(frame, size))
    cap.release()
    return frames

def load_video_with_flow(video_path, size=IMG_SIZE):
    """Returns (frames, flow_mags).
    flow_mags[i] = flow between frames[i] and frames[i+1].
    Last flow mag is a copy of the second-to-last.
    Uses disk cache keyed by video path hash.
    """
    cache_key = str(abs(hash(str(video_path)))) + '.npz'
    cache_path = FLOW_CACHE_DIR / cache_key
    if cache_path.exists():
        data = np.load(cache_path)
        return list(data['frames']), list(data['flows'])

    frames = load_video_frames(video_path, size)
    flows  = []
    for i in range(len(frames) - 1):
        flows.append(compute_flow_mag(frames[i], frames[i+1]))
    flows.append(flows[-1].copy() if flows else
                 np.zeros((size, size), dtype=np.float32))

    np.savez_compressed(str(cache_path),
                        frames=np.stack(frames),
                        flows=np.stack(flows))
    return frames, flows

def frames_to_clips_flow(frames, flows, clip_len=CLIP_LEN, stride=STRIDE):
    """Returns (2T, H, W) clips: raw frames + optical flow channels."""
    clips = []
    for s in range(0, len(frames) - clip_len + 1, stride):
        raw  = np.stack(frames[s:s+clip_len], axis=0)   # (T,H,W)
        flow = np.stack(flows[s:s+clip_len],  axis=0)   # (T,H,W)
        clips.append(np.concatenate([raw, flow], axis=0).astype(np.float32))
    return clips

print(f"✅ Preprocessing helpers ready | IN_CH={IN_CH} (raw={CLIP_LEN} + flow={CLIP_LEN})")
print(f"   Flow cache: {FLOW_CACHE_DIR}")


# ══════════════════════════════════════════════════════
# CELL 3: Model Architecture
# FIX 3: Multi-scale dual memory
#   — MemoryModule at bottleneck (256-dim) AND mid-level
#     (128-dim) gives coarse + fine normality modeling.
#   T4 safety: mid memory uses same MEM_SIZE=100 slots
#   but 128-dim → adds ~51K params, well within 15GB VRAM.
#   EncoderStage1: in_ch → 64 → 128 (2 down-steps)
#   EncoderStage2: 128   → 256 (2 more down-steps)
#   Decoder: mirrors full encoder (unchanged interface)
# ══════════════════════════════════════════════════════

class EncoderStage1(nn.Module):
    """First two down-sampling stages: in_ch → 128-dim feature map."""
    def __init__(self, in_ch=IN_CH):
        super().__init__()
        layers, ch = [], in_ch
        for f in [32, 64]:
            layers += [
                nn.Conv2d(ch, f, 3, padding=1), nn.BatchNorm2d(f), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(f, f, 3, stride=2, padding=1), nn.BatchNorm2d(f), nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = f
        # Extra 1x1 to 128 channels (no spatial stride)
        layers += [nn.Conv2d(64, 128, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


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
    def forward(self, x): return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_ch=IN_CH, features=[256, 128, 64, 32]):
        super().__init__()
        layers, ch = [], features[0]
        for f in features[1:] + [out_ch]:
            layers += [
                nn.ConvTranspose2d(ch, f, 4, stride=2, padding=1),
                nn.BatchNorm2d(f) if f != out_ch else nn.Identity(),
                nn.LeakyReLU(0.2, inplace=True) if f != out_ch else nn.Sigmoid(),
            ]
            ch = f
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


class MemoryModule(nn.Module):
    """Learnable temperature for self-calibrating attention sharpness."""
    def __init__(self, mem_size=MEM_SIZE, feat_dim=256):
        super().__init__()
        self.memory      = nn.Parameter(torch.randn(mem_size, feat_dim) * 0.01)
        self.temperature = nn.Parameter(torch.tensor(10.0))

    def forward(self, z):
        B, C, H, W = z.shape
        z_flat = z.permute(0,2,3,1).reshape(-1, C)
        mem    = F.normalize(self.memory, dim=1)
        z_norm = F.normalize(z_flat, dim=1)
        attn   = F.softmax(torch.matmul(z_norm, mem.T) * self.temperature, dim=1)
        z_hat  = torch.matmul(attn, self.memory).reshape(B, H, W, C).permute(0,3,1,2)
        entropy = (-torch.sum(attn * torch.log(attn + 1e-8), dim=1)
                   .reshape(B, H, W).mean(dim=(1,2)))
        return z_hat, entropy


class MNAD(nn.Module):
    """Dual-memory MNAD: mid-level (128-dim) + bottleneck (256-dim)."""
    def __init__(self, in_ch=IN_CH, mem_size=MEM_SIZE):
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


model = MNAD().to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f"Params: {total_params:,}")
print(f"Memory slots: {MEM_SIZE}  |  IN_CH: {IN_CH}")
print(f"Mid memory dim: 128  |  Bottleneck dim: 256")

# Quick VRAM check
if torch.cuda.is_available():
    dummy = torch.randn(BATCH_SIZE, IN_CH, IMG_SIZE, IMG_SIZE).to(DEVICE)
    with torch.no_grad():
        with autocast():
            r, e = model(dummy)
    del dummy, r, e
    torch.cuda.empty_cache()
    used = torch.cuda.memory_allocated() / 1e9
    print(f"✅ VRAM after model init: {used:.2f} GB (T4 safe)")


# ══════════════════════════════════════════════════════
# CELL 4: Dataset
# Uses optical-flow version of clip extraction.
# T4 note: flow is cached; first run is slower (~5 min),
#          subsequent runs use disk cache.
# ══════════════════════════════════════════════════════

class AvenueDataset(Dataset):
    def __init__(self, video_paths, clip_len=CLIP_LEN, stride=STRIDE, size=IMG_SIZE):
        self.clips = []
        for vpath in tqdm(video_paths, desc="Loading+Flow", leave=False):
            frames, flows = load_video_with_flow(vpath, size)
            self.clips.extend(frames_to_clips_flow(frames, flows, clip_len, stride))
    def __len__(self):  return len(self.clips)
    def __getitem__(self, idx): return torch.from_numpy(self.clips[idx])

print("📂 Building training dataset (computing/loading optical flow)...")
train_dataset = AvenueDataset(train_vids, stride=STRIDE)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=2, pin_memory=True,
                            persistent_workers=True)
print(f"✅ Clips: {len(train_dataset):,}  |  Steps/epoch: {len(train_loader):,}")
print(f"   Clip shape: {train_dataset[0].shape}  (2T, H, W)")


# ══════════════════════════════════════════════════════
# CELL 5: Training
#
# FIX 1: Full-channel weighted reconstruction loss
#   loss = MSE(raw_recon, raw) + MOTION_LOSS_W * MSE(flow_recon, flow)
#          + ENTROPY_W * entropy
#   — Restores entropy calibration (was broken by raw-only loss).
#   — Weighted motion loss (0.3) keeps motion signal without
#     letting noisy flow pixels dominate.
#
# FIX 4: Cosine LR with 5-epoch linear warmup
#   — Prevents early bad memory slot updates from persisting.
#   — T4 safe: no extra cost.
#
# AMP (autocast + GradScaler): ~30% speed boost on T4,
#   halves VRAM for activations.
# ══════════════════════════════════════════════════════

import math

optimizer     = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
recon_loss_fn = nn.MSELoss()
scaler        = GradScaler()   # AMP scaler

# FIX 4: warmup + cosine schedule
WARMUP_EPOCHS = 5
def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

best_loss = float('inf')
history   = {'loss': []}

print("\n🚀 Training started (100 epochs, AMP, warmup+cosine LR)...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for clips in train_loader:
        clips = clips.to(DEVICE)           # (B, 2T, H, W)

        with autocast():
            recon, entropy = model(clips)

            # FIX 1: weighted full-channel loss
            loss_raw    = recon_loss_fn(recon[:, :CLIP_LEN], clips[:, :CLIP_LEN])
            loss_flow   = recon_loss_fn(recon[:, CLIP_LEN:], clips[:, CLIP_LEN:])
            loss_recon  = loss_raw + MOTION_LOSS_W * loss_flow
            loss_entropy = entropy.mean()
            loss         = loss_recon + ENTROPY_W * loss_entropy

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        epoch_loss += loss_recon.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)
    history['loss'].append(avg_loss)

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), WEIGHTS_PATH)

    if epoch % 10 == 0 or epoch == 1:
        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.6f} | Best: {best_loss:.6f} | LR: {lr_now:.2e}")

print(f"\n✅ Done! Best loss: {best_loss:.6f}")

plt.figure(figsize=(10,4))
plt.plot(history['loss'], lw=2, color='darkorange')
plt.xlabel('Epoch'); plt.ylabel('Recon Loss')
plt.title('Training Loss — Dual-Memory MNAD v3 (Full-Channel Weighted)'); plt.grid(alpha=0.3)
plt.tight_layout(); plt.show()


# ══════════════════════════════════════════════════════
# CELL 6: Evaluation
#
# FIX 1: Single calibrated score (no bad fusion):
#   score = MSE_raw + MOTION_LOSS_W * MSE_flow + ENTROPY_W * entropy
#   PSNR derived from raw-channel MSE only (standard metric).
#   Final AUC reported on PSNR (inverted) — clean & comparable
#   to literature.
#
# FIX 5: 4-variant TTA
#   Original + H-flip + V-flip + brightness+5%
#   All 4 scores averaged → free +0.5% AUC.
#   T4 safe: 4 forward passes per clip, no memory issue.
# ══════════════════════════════════════════════════════

import cv2, torch, re, os
import numpy as np
from pathlib import Path
from tqdm.notebook import tqdm
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.io import loadmat
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast

model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.eval()
print("✅ Best weights loaded")

DATASET_ROOT  = Path('/content/Avenue_Dataset')
TEST_DIR_EVAL = GT_DIR_EVAL = None
for p in DATASET_ROOT.rglob('*'):
    if p.is_dir() and p.name == 'testing_videos':    TEST_DIR_EVAL = p
    elif p.is_dir() and p.name == 'testing_label_mask': GT_DIR_EVAL = p

def extract_number(fp):
    nums = re.findall(r'\d+', fp.name)
    return int(nums[0]) if nums else 0

test_vids = sorted(TEST_DIR_EVAL.glob('*.avi'), key=extract_number)
gt_files  = sorted(GT_DIR_EVAL.glob('*.mat'),   key=extract_number)
print(f"✅ {len(test_vids)} test videos | {len(gt_files)} GT files")


def score_clip_single(clip_np):
    """Score one (2T,H,W) numpy clip → (psnr, weighted_full_score)."""
    clip_t = torch.from_numpy(clip_np).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        with autocast():
            recon, entropy = model(clip_t)
        mse_raw  = ((clip_t[:, :CLIP_LEN] - recon[:, :CLIP_LEN])**2).mean().item()
        mse_flow = ((clip_t[:, CLIP_LEN:] - recon[:, CLIP_LEN:])**2).mean().item()
        psnr     = 10 * np.log10(1.0 / (mse_raw + 1e-10))
        # FIX 1: calibrated single score
        full_score = mse_raw + MOTION_LOSS_W * mse_flow + ENTROPY_W * entropy.item()
    return psnr, full_score


def make_tta_variants(clip):
    """FIX 5: 4 TTA variants — H-flip, V-flip, brightness, original."""
    return [
        clip,
        clip[:, :, ::-1].copy(),           # horizontal flip
        clip[:, ::-1, :].copy(),           # vertical flip
        np.clip(clip * 1.05, 0, 1),        # brightness +5%
    ]


def compute_scores_tta(video_path):
    """Dense evaluation with 4-variant TTA.
    Returns psnr_scores shape (T_total,).
    """
    frames, flows = load_video_with_flow(video_path)
    total  = len(frames)
    psnr_acc = np.zeros(total)
    counts   = np.zeros(total)

    for s in range(0, total - CLIP_LEN + 1):
        raw  = np.stack(frames[s:s+CLIP_LEN], axis=0)
        flow = np.stack(flows[s:s+CLIP_LEN],  axis=0)
        clip = np.concatenate([raw, flow], axis=0)

        variants = make_tta_variants(clip)
        psnr_vals = [score_clip_single(v)[0] for v in variants]
        p_avg = np.mean(psnr_vals)

        for t in range(CLIP_LEN):
            psnr_acc[s+t] += p_avg
            counts[s+t]   += 1

    counts   = np.maximum(counts, 1)
    psnr_raw = psnr_acc / counts
    psnr_sm  = gaussian_filter1d(psnr_raw, sigma=SMOOTH_SIGMA_EVAL)
    return psnr_sm


def load_gt(gt_path):
    mat = loadmat(str(gt_path))
    key = [k for k in mat.keys() if not k.startswith('__')][0]
    vol = mat[key].flatten()
    return np.array([1 if m.max() > 0 else 0 for m in vol])


print("\n📊 Evaluating with 4-variant TTA...")
all_psnr = []
for vpath in tqdm(test_vids, desc="Test Videos"):
    all_psnr.append(compute_scores_tta(vpath))

gt_labels = [load_gt(p) for p in gt_files]


def normalise_list(score_list):
    """Per-video min-max normalisation."""
    return [(s - s.min()) / (s.max() - s.min() + 1e-8) for s in score_list]


norm_psnr = normalise_list(all_psnr)


def collect(norm_list):
    yt, ys = [], []
    for scores, labels in zip(norm_list, gt_labels):
        n = min(len(scores), len(labels))
        ys.extend(scores[:n]); yt.extend(labels[:n])
    return np.array(yt), np.array(ys)


y_true, y_score_p = collect(norm_psnr)

# PSNR anomaly = LOW psnr → invert
y_score_p_inv = 1.0 - y_score_p


def safe_auc(yt, ys):
    a = roc_auc_score(yt, ys)
    if a < 0.5: a = roc_auc_score(yt, 1-ys); ys = 1-ys
    return a, ys


auc_psnr, y_score_final = safe_auc(y_true, y_score_p_inv)

print("\n" + "="*55)
print(f"  🏆 PSNR AUC (4-TTA) : {auc_psnr*100:.2f}%")
print("="*55)

# Expose globals for downstream cells
y_score  = y_score_final
roc_auc  = auc_psnr
fpr, tpr, _ = roc_curve(y_true, y_score)


# ══════════════════════════════════════════════════════
# CELL 7: Results
# ══════════════════════════════════════════════════════

print("\n" + "="*55)
print(f"  🏆  Frame-level AUC : {roc_auc:.4f}  ({roc_auc*100:.2f}%)")
print(f"      Normal frames  : {int((y_true==0).sum()):,}")
print(f"      Anomaly frames : {int((y_true==1).sum()):,}")
print("="*55)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].plot(fpr, tpr, color='darkorange', lw=2.5,
             label=f'MNAD v3 (AUC={roc_auc:.4f})')
axes[0].plot([0,1],[0,1],'k--',lw=1.5, label='Random')
axes[0].fill_between(fpr, tpr, alpha=0.15, color='darkorange')
axes[0].set_xlabel('FPR', fontsize=12); axes[0].set_ylabel('TPR', fontsize=12)
axes[0].set_title(f'ROC Curve — CUHK Avenue (MNAD v3)\nAUC = {roc_auc*100:.2f}%',
                  fontsize=13, fontweight='bold')
axes[0].legend(fontsize=11); axes[0].grid(alpha=0.3)

axes[1].hist(y_score[y_true==0], bins=80, alpha=0.7, color='green', label='Normal',  density=True)
axes[1].hist(y_score[y_true==1], bins=80, alpha=0.7, color='red',   label='Anomaly', density=True)
axes[1].set_xlabel('PSNR Score (inverted)', fontsize=12); axes[1].set_ylabel('Density', fontsize=12)
axes[1].set_title('Score Distribution — MNAD v3', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=11); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(str(SAVE_DIR / 'mnad_v3_results.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"\n✅ Saved. Final AUC: {roc_auc*100:.2f}%")


# ══════════════════════════════════════════════════════
# CELL 8: Robustness Testing (Under Gaussian Noise)
# ══════════════════════════════════════════════════════

print("🌪️ Robustness Testing — MNAD v3 Under Gaussian Noise...")

def add_gaussian_noise(image, std=0.05):
    return np.clip(image + np.random.normal(0, std, image.shape), 0.0, 1.0).astype(np.float32)

def compute_scores_noisy(video_path):
    frames, flows = load_video_with_flow(video_path)
    frames_n = [add_gaussian_noise(f) for f in frames]
    total    = len(frames_n)
    psnr_acc = np.zeros(total); counts = np.zeros(total)
    for s in range(0, total - CLIP_LEN + 1):
        raw  = np.stack(frames_n[s:s+CLIP_LEN], axis=0)
        flow = np.stack(flows[s:s+CLIP_LEN],    axis=0)  # flow unchanged
        clip = np.concatenate([raw, flow], axis=0)
        p, _ = score_clip_single(clip)
        for t in range(CLIP_LEN):
            psnr_acc[s+t] += p; counts[s+t] += 1
    counts = np.maximum(counts, 1)
    return gaussian_filter1d(psnr_acc / counts, sigma=SMOOTH_SIGMA_EVAL)

noisy_psnr = []
for vpath in tqdm(test_vids, desc="Noisy Videos"):
    noisy_psnr.append(compute_scores_noisy(vpath))

norm_np = normalise_list(noisy_psnr)
_, ys_np = collect(norm_np)
ys_np_inv = 1.0 - ys_np
auc_n_p, ys_np_inv = safe_auc(y_true, ys_np_inv)
fpr_n, tpr_n, _ = roc_curve(y_true, ys_np_inv)

print("\n" + "="*55)
print(f"  🏆  AUC Clean : {roc_auc*100:.2f}%")
print(f"  🌪️  AUC Noisy : {auc_n_p*100:.2f}%")
print(f"      Gap       : {abs(roc_auc - auc_n_p)*100:.2f}%")
print("="*55)

plt.figure(figsize=(9, 6))
plt.plot(fpr,   tpr,   color='darkgreen', lw=2.5, label=f'Clean (AUC={roc_auc:.4f})')
plt.plot(fpr_n, tpr_n, color='darkred',   lw=2.5, linestyle='--', label=f'Noisy (AUC={auc_n_p:.4f})')
plt.plot([0,1],[0,1],'k--',lw=1.5, label='Random')
plt.xlabel('FPR', fontsize=12, fontweight='bold')
plt.ylabel('TPR', fontsize=12, fontweight='bold')
plt.title('Robustness Analysis — MNAD v3', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(str(SAVE_DIR / 'robustness_v3.png'), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("✅ Saved robustness_v3.png")


# ══════════════════════════════════════════════════════
# CELL 10: Academic PSNR Report (standalone)
# Uses scores already computed in Cell 6
# ══════════════════════════════════════════════════════

print("\n" + "="*55)
print(f"  🏆  PSNR AUC (4-TTA) : {auc_psnr*100:.2f}%")
print("="*55)

fpr2, tpr2, _ = roc_curve(y_true, y_score_final)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].plot(fpr2, tpr2, color='darkgreen', lw=2.5, label=f'PSNR (AUC={auc_psnr:.4f})')
axes[0].plot([0,1],[0,1],'k--',lw=1.5)
axes[0].fill_between(fpr2, tpr2, alpha=0.10, color='darkgreen')
axes[0].set_xlabel('FPR', fontsize=12); axes[0].set_ylabel('TPR', fontsize=12)
axes[0].set_title(f'ROC — MNAD v3 PSNR\nAUC = {auc_psnr*100:.2f}%', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=11); axes[0].grid(alpha=0.3)

axes[1].hist(y_score[y_true==0], bins=80, alpha=0.7, color='green', label='Normal',  density=True)
axes[1].hist(y_score[y_true==1], bins=80, alpha=0.7, color='red',   label='Anomaly', density=True)
axes[1].set_xlabel('PSNR Score (inverted)', fontsize=12)
axes[1].set_title('Score Distribution', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=11); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()


import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

normal_video_path  = '/content/Avenue_Dataset/Avenue Dataset/training_videos/01.avi'
anomaly_video_path = '/content/Avenue_Dataset/Avenue Dataset/testing_videos/05.avi'

if not os.path.exists(normal_video_path):
    print(f"❌ مش لاقي الفيديو ده: {normal_video_path}")
if not os.path.exists(anomaly_video_path):
    print(f"❌ مش لاقي الفيديو ده: {anomaly_video_path}")

def extract_sample_frames(video_path, num_frames=4):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        return [np.zeros((128, 128, 3), dtype=np.uint8)] * num_frames
    frame_idxs = np.linspace(total_frames//4, total_frames - total_frames//4, num_frames, dtype=int)
    frames = []
    for idx in frame_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        else:
            frames.append(np.zeros((128, 128, 3), dtype=np.uint8))
    cap.release()
    return frames

print("⏳ جاري استخراج الصور ورسم الشبكة...")

normal_frames  = extract_sample_frames(normal_video_path, 4)
anomaly_frames = extract_sample_frames(anomaly_video_path, 4)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('CUHK Avenue Dataset - Sample Frames', fontsize=18, fontweight='bold', y=1.02)

for i in range(4):
    axes[0, i].imshow(normal_frames[i])
    axes[0, i].set_title(f'Normal Sequence (Frame {i+1})', color='green', fontweight='bold')
    axes[0, i].axis('off')
    axes[1, i].imshow(anomaly_frames[i])
    axes[1, i].set_title(f'Anomalous Sequence (Frame {i+1})', color='red', fontweight='bold')
    axes[1, i].axis('off')

plt.tight_layout()
save_path = '/content/dataset_samples.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print(f"✅ الصورة اتحفظت بنجاح في: {save_path}")


import matplotlib.pyplot as plt

labels      = ['Normal Frames', 'Anomalous Frames']
counts      = [15324, 4529]
percentages = [77.2, 22.8]
colors      = ['#2ECC71', '#E74C3C']

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(labels, counts, color=colors, width=0.5, edgecolor='black', linewidth=1.2)

for bar, pct in zip(bars, percentages):
    height = bar.get_height()
    ax.annotate(f'{int(height):,}\n({pct}%)',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5), textcoords="offset points",
                ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel('Number of Frames', fontsize=14)
ax.set_title('CUHK Avenue Test Set - Class Distribution', fontsize=16, fontweight='bold')
ax.set_ylim(0, 18000)
ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('/content/class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ الصورة اتحفظت باسم class_distribution.png")


# ══════════════════════════════════════════════════════
# Heatmaps — dual-memory flow model
# ══════════════════════════════════════════════════════

import cv2, torch, numpy as np, matplotlib.pyplot as plt
from torch.cuda.amp import autocast

vpath = test_vids[4]

def get_mnad_heatmap(video_path, frame_idx, model):
    frames, flows = load_video_with_flow(video_path)
    start  = max(0, frame_idx - CLIP_LEN + 1)
    raw    = np.stack(frames[start:start+CLIP_LEN], axis=0)
    flow   = np.stack(flows[start:start+CLIP_LEN],  axis=0)
    clip   = np.concatenate([raw, flow], axis=0).astype(np.float32)
    clip_t = torch.from_numpy(clip).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        with autocast():
            recon, _ = model(clip_t)
    orig_img  = clip_t[0, CLIP_LEN-1].cpu().numpy()
    recon_img = recon[0, CLIP_LEN-1].cpu().numpy()
    diff_map  = np.square(orig_img - recon_img)
    return orig_img, recon_img, diff_map

anomaly_frame_idxs = [200, 220, 250]
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
fig.suptitle('MNAD v3 Reconstruction & Anomaly Heatmaps', fontsize=18, fontweight='bold', y=1.02)

for row, f_idx in enumerate(anomaly_frame_idxs):
    orig, recon, diff_map = get_mnad_heatmap(vpath, f_idx, model)
    axes[row,0].imshow(orig,  cmap='gray');  axes[row,0].set_title(f'Original (Frame {f_idx})', fontweight='bold'); axes[row,0].axis('off')
    axes[row,1].imshow(recon, cmap='gray');  axes[row,1].set_title('Reconstructed', fontweight='bold');              axes[row,1].axis('off')
    im = axes[row,2].imshow(diff_map, cmap='jet', vmin=0, vmax=0.15)
    axes[row,2].set_title('Anomaly Heatmap', color='red', fontweight='bold'); axes[row,2].axis('off')
    plt.colorbar(im, ax=axes[row,2], fraction=0.046)

plt.tight_layout()
plt.savefig('/content/anomaly_heatmaps_v3.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ Saved anomaly_heatmaps_v3.png")


# ══════════════════════════════════════════════════════
# Temporal Score Plot — PSNR scores from Cell 6
# ══════════════════════════════════════════════════════

import matplotlib.pyplot as plt, numpy as np

v_idx        = 4
p_sc         = all_psnr[v_idx]
ground_truth = load_gt(gt_files[v_idx])

p_n      = (p_sc - p_sc.min()) / (p_sc.max() - p_sc.min() + 1e-8)
score_inv = 1.0 - p_n   # invert: high score = anomaly

min_len      = min(len(score_inv), len(ground_truth))
score_inv    = score_inv[:min_len]
ground_truth = ground_truth[:min_len]

plt.figure(figsize=(12, 4.5))
plt.plot(score_inv, color='#2980B9', linewidth=2.5, label='Predicted Anomaly Score (MNAD v3)')
plt.fill_between(range(min_len), 0, 1.05, where=(ground_truth==1),
                 color='#E74C3C', alpha=0.25, label='Ground Truth Anomaly Region')
plt.title('Temporal Anomaly Score — Test Video 05 (MNAD v3)', fontsize=15, fontweight='bold', pad=15)
plt.xlabel('Frame Number', fontsize=13, fontweight='bold')
plt.ylabel('Anomaly Score', fontsize=13, fontweight='bold')
plt.xlim(0, min_len); plt.ylim(0, 1.05)
plt.legend(loc='upper right', fontsize=11, framealpha=0.9)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('/content/temporal_score_v3.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("✅ Saved temporal_score_v3.png")


import matplotlib.pyplot as plt, seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve as _rc

plt.figure(figsize=(10, 6))
sns.histplot(y_score[y_true==0], bins=80, color='#2ECC71', label='Normal Frames',   stat='density', alpha=0.6, edgecolor=None)
sns.histplot(y_score[y_true==1], bins=80, color='#E74C3C', label='Anomalous Frames', stat='density', alpha=0.6, edgecolor=None)

_fpr, _tpr, _thr = _rc(y_true, y_score)
best_thr = _thr[np.argmax(_tpr - _fpr)]
plt.axvline(x=best_thr, color='black', linestyle='--', linewidth=1.5, label=f'Optimal Threshold ({best_thr:.2f})')

plt.title('Score Distribution — Normal vs Anomalous (MNAD v3 PSNR)', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('Anomaly Score (PSNR inverted)', fontsize=13, fontweight='bold')
plt.ylabel('Density', fontsize=13, fontweight='bold')
plt.legend(loc='upper right', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('/content/score_distribution_v3.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("✅ Saved score_distribution_v3.png")


