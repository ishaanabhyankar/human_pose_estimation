# python train.py
# whole dataset sits on the gpu as uint8 and augmentation is done on the gpu,
# so there is no dataloader and the gpu never waits for the cpu
import os
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from data import load, FLIP
from model import DeepPose
from evaluate import prep, predict, pck, norm_kp

EPOCHS = int(os.environ.get("EPOCHS", 100))
BS = 64      # drop to 32 if the gpu runs out of memory
LR = 5e-4
WD = 1e-4
WARMUP = 5
PRETRAINED = True   # imagenet resnet50, falls back to scratch if not downloadable
COMPILE = os.name != "nt"   # torch.compile needs triton, usually not there on windows
SEED = 0

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name() if device == "cuda" else "")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# bf16 on rtx 30xx and newer, fp16 + grad scaling on older cards
AMP = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler(enabled=device == "cuda" and AMP == torch.float16)
os.makedirs("outputs", exist_ok=True)

Xtr, Ytr, Wtr = load("train")
Xva, Yva, Wva = load("val")
Wva = Wva * ((Wva[:, [2]] > 0) & (Wva[:, [9]] > 0))  # pck needs the torso labelled
print("train", Xtr.shape, "val", Xva.shape)

Xtr = torch.as_tensor(Xtr)                             # uint8 N,H,W,3
if device == "cuda":  # on the gpu if it fits (~1.3GB), else pinned cpu memory copied per batch
    Xtr = Xtr.to(device) if torch.cuda.get_device_properties(0).total_memory > 8e9 else Xtr.pin_memory()
Ytr = torch.as_tensor(norm_kp(Ytr), device=device)     # in [-0.5, 0.5]
Wtr = torch.as_tensor(Wtr, device=device)
flip_idx = torch.tensor(FLIP, device=device)


def augment(x, y, w):
    # random scale / rotate / shift / flip with one affine_grid call
    B = x.shape[0]
    r = lambda: torch.rand(B, device=device) * 2 - 1
    ang = r() * math.radians(30)
    sc = 1 + r() * 0.25
    t = torch.stack([r(), r()], 1) * 0.1
    flip = torch.rand(B, device=device) < 0.5
    fx = 1 - 2 * flip.float()
    A = torch.zeros(B, 2, 2, device=device)
    A[:, 0, 0] = sc * torch.cos(ang) * fx
    A[:, 0, 1] = -sc * torch.sin(ang) * fx
    A[:, 1, 0] = sc * torch.sin(ang)
    A[:, 1, 1] = sc * torch.cos(ang)
    t[:, 0] *= fx
    # keypoints go forward (in grid units = 2 * y), image needs the inverse map
    y = (torch.einsum("bij,bkj->bki", A, 2 * y) + t[:, None]) / 2
    Ai = torch.linalg.inv(A)
    theta = torch.cat([Ai, -(Ai @ t[:, :, None])], 2)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    # mirrored images need left/right joints swapped
    y = torch.where(flip[:, None, None], y[:, flip_idx], y)
    w = torch.where(flip[:, None], w[:, flip_idx], w)
    # simple color jitter
    x = x * (1 + r()[:, None, None, None] * 0.3) + r()[:, None, None, None] * 0.3
    return x, y, w


model = DeepPose(pretrained=PRETRAINED).to(device).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
steps = EPOCHS * math.ceil(len(Xtr) / BS)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, s / (WARMUP * len(Xtr) / BS)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
fmodel = torch.compile(model) if COMPILE and device == "cuda" else model


def train_step(x, y, w):
    x, y, w = augment(x, y, w)
    with torch.autocast("cuda", dtype=AMP, enabled=device == "cuda"):
        p = fmodel(x)
    # deeppose L2 loss on normalized coords, unlabelled joints masked out
    loss = (((p.float() - y) ** 2).sum(2) * w).sum(1).mean()
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    sched.step()
    return loss


best, hist = 0, []
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr), device=Xtr.device)
    tot = 0
    for i in range(0, len(Xtr) - BS + 1, BS):   # drop last so compile sees one shape
        idx = perm[i:i + BS]
        x = prep(Xtr[idx].to(device, non_blocking=True), device)
        idx = idx.to(device)
        tot += train_step(x, Ytr[idx], Wtr[idx]).detach()
    tl = tot.item() / (len(Xtr) // BS)

    if ep % 5 == 4 or ep == EPOCHS - 1:
        P = predict(model, Xva, device, flip=False)
        v = pck(P, Yva, Wva).mean()
        hist.append((ep + 1, tl, v))
        tag = ""
        if v > best:
            best = v
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_pck": float(v)}, "outputs/deeppose.pt")
            tag = " *saved"
        print(f"ep {ep + 1:3d} loss {tl:.4f} val PCK@0.2 {v:.3f} lr {sched.get_last_lr()[0]:.2e} "
              f"{time.time() - t0:.0f}s{tag}", flush=True)

np.savetxt("outputs/history.csv", np.array(hist), delimiter=",", header="epoch,train_loss,val_pck", comments="")
print(f"done in {(time.time() - t0) / 60:.1f} min, best val PCK@0.2 {best:.3f}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
h = np.array(hist)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(h[:, 0], h[:, 1]); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
ax[1].plot(h[:, 0], h[:, 2]); ax[1].set_title("val PCK@0.2"); ax[1].set_xlabel("epoch")
plt.savefig("outputs/training_curves.png", dpi=150, bbox_inches="tight")
