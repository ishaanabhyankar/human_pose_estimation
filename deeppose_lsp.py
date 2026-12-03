# %% [markdown]
# # DeepPose on Leeds Sports Pose (Extended)
#
# Human pose estimation by **direct regression of joint coordinates** (Toshev & Szegedy, CVPR 2014).
# A CNN (ResNet-50 backbone, ImageNet-pretrained) looks at a 220x220 crop of a person and outputs the (x, y) of 14 joints.
#
# - **data:** LSP Extended, 10k sports images with 14 joints each (from https://github.com/axelcarlier/lsp)
# - **split:** images 1-8500 train, 8501-9000 val, 9001-10000 test
# - **metrics:** PCK@0.2 (torso-normalised), strict PCP, and the PDJ curve from the paper
#
# Runs on a GPU if one is available, otherwise on CPU with fewer epochs.

# %%
import os
import time
import math
import glob
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from scipy.io import loadmat

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name() if device == "cuda" else "")
torch.manual_seed(0)
np.random.seed(0)

# %% [markdown]
# ## Data

# %%
if not os.path.exists("lsp/joints.mat"):
    os.system("git clone --depth 1 https://github.com/axelcarlier/lsp")

joints = loadmat("lsp/joints.mat")["joints"].transpose(2, 0, 1)  # (10000, 14, 3): x, y, visible
files = sorted(glob.glob("lsp/images/*.jpg"))
print(len(files), "images", joints.shape)

JOINTS = ["r_ankle", "r_knee", "r_hip", "l_hip", "l_knee", "l_ankle",
          "r_wrist", "r_elbow", "r_shoulder", "l_shoulder", "l_elbow", "l_wrist", "neck", "head_top"]
FLIP = [5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 12, 13]  # left <-> right swap for mirrored images
BONES = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11),
         (12, 13), (2, 3), (8, 9), (2, 8), (3, 9), (8, 12), (9, 12)]

vis = joints[:, :, 2]
print("visible joints per image:", vis.sum(1).mean().round(2), "/ 14")
print("visibility per joint:", dict(zip(JOINTS, vis.mean(0).round(2))))
sizes = np.array([cv2.imread(f).shape[:2] for f in files[:500]])
print("image size (h, w) mean:", sizes.mean(0).round(), "min:", sizes.min(0), "max:", sizes.max(0))


# %%
def draw(ax, img, kp, w=None, title=None):
    ax.imshow(img)
    for a, b in BONES:
        if w is None or (w[a] > 0 and w[b] > 0):
            c = "r" if a in [0, 1, 6, 7] else "c" if a in [2, 8, 12] else "y"
            ax.plot([kp[a, 0], kp[b, 0]], [kp[a, 1], kp[b, 1]], lw=3, color=c)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


fig, axs = plt.subplots(1, 6, figsize=(16, 3.5))
for ax, i in zip(axs, np.random.choice(len(files), 6, replace=False)):
    img = cv2.cvtColor(cv2.imread(files[i]), cv2.COLOR_BGR2RGB)
    draw(ax, img, joints[i, :, :2], vis[i], f"im{i + 1:05d}")
plt.show()

# %% [markdown]
# ### Preprocessing
# DeepPose works on a person box. Each image is cropped to a square around the visible joints (1.3x margin)
# and resized to 220x220. Joints are then normalised to [-0.5, 0.5] relative to the box, as in the paper.
# Images are kept as uint8 to save memory.

# %%
IMG = 220


def crop(img, c, s):
    k = IMG / s
    M = np.array([[k, 0, IMG / 2 - c[0] * k], [0, k, IMG / 2 - c[1] * k]], np.float32)
    return cv2.warpAffine(img, M, (IMG, IMG), borderValue=(124, 116, 104)), M  # pad with imagenet mean


X, Y, W, ids = [], [], [], []
for i, f in enumerate(files):
    w = vis[i]
    if w.sum() < 4:
        continue
    p = joints[i, w > 0, :2]
    c = (p.min(0) + p.max(0)) / 2
    s = max(max(p.max(0) - p.min(0)) * 1.3, 40)
    img, M = crop(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), c, s)
    X.append(img)
    Y.append(joints[i, :, :2] @ M[:, :2].T + M[:, 2])
    W.append(w)
    ids.append(i)
X, Y, W, ids = np.stack(X), np.stack(Y).astype(np.float32), np.stack(W).astype(np.float32), np.array(ids)

tr, va, te = ids < 8500, (ids >= 8500) & (ids < 9000), ids >= 9000
# torso (r_hip to l_shoulder) has to be visible to normalise PCK on test images
te = te & (W[:, 2] > 0) & (W[:, 9] > 0)
print("kept", len(X), "| train", tr.sum(), "val", va.sum(), "test", te.sum())


def norm_kp(kp):
    return (kp + 0.5) / IMG - 0.5


def denorm_kp(y):
    return (y + 0.5) * IMG - 0.5


# %% [markdown]
# ## Model
# DeepPose regression with a **ResNet-50** backbone in place of the paper's AlexNet.
# The ImageNet-pretrained ResNet-50 runs up to global average pooling (2048 features). Dropout and one linear layer
# then output 28 numbers (14 joints x 2). Everything else (normalised targets, L2 loss) follows DeepPose.

# %%
class DeepPose(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.backbone = torchvision.models.resnet50(weights="IMAGENET1K_V2")
            print("using imagenet resnet50 weights")
        except Exception as e:
            print("couldnt download imagenet weights, training from scratch:", e)
            self.backbone = torchvision.models.resnet50()
        self.backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 28))

    def forward(self, x):
        return self.backbone(x).view(-1, 14, 2)


model = DeepPose().to(device).to(memory_format=torch.channels_last)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")

# %% [markdown]
# ## Training
# - L2 loss on normalised coordinates, summed over joints; invisible joints are masked out
# - augmentation on the fly: rotation ±30°, scale ±25%, shift, horizontal flip (with left/right swap), brightness/contrast.
#   All of it is done with one `affine_grid` + `grid_sample` call on the batch.
# - AdamW + warmup + cosine LR
# - for speed: no DataLoader, uint8 images (in GPU memory if it fits, else pinned RAM), augmentation on the GPU,
#   mixed precision and channels_last

# %%
EPOCHS = 100 if device == "cuda" else 10
BS = 64      # drop to 32 if the gpu runs out of memory
LR = 5e-4

MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
AMP = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler(enabled=device == "cuda" and AMP == torch.float16)
torch.backends.cudnn.benchmark = True


def prep(x):
    x = torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() / 255
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


# images go on the gpu if it has room (~1.3GB), otherwise stay in pinned cpu memory and get copied per batch
Xtr = torch.as_tensor(X[tr])
if device == "cuda":
    Xtr = Xtr.to(device) if torch.cuda.get_device_properties(0).total_memory > 8e9 else Xtr.pin_memory()
Ytr = torch.as_tensor(norm_kp(Y[tr]), device=device)
Wtr = torch.as_tensor(W[tr], device=device)
flip_idx = torch.tensor(FLIP, device=device)


def augment(x, y, w):
    B = x.shape[0]
    r = lambda: torch.rand(B, device=device) * 2 - 1
    ang, sc = r() * math.radians(30), 1 + r() * 0.25
    t = torch.stack([r(), r()], 1) * 0.1
    flip = torch.rand(B, device=device) < 0.5
    fx = 1 - 2 * flip.float()
    A = torch.stack([torch.stack([sc * torch.cos(ang) * fx, -sc * torch.sin(ang) * fx], 1),
                     torch.stack([sc * torch.sin(ang), sc * torch.cos(ang)], 1)], 1)
    t[:, 0] *= fx
    y = (torch.einsum("bij,bkj->bki", A, 2 * y) + t[:, None]) / 2   # joints move forward
    Ai = torch.linalg.inv(A)                                          # image is sampled with the inverse
    grid = F.affine_grid(torch.cat([Ai, -(Ai @ t[:, :, None])], 2), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    y = torch.where(flip[:, None, None], y[:, flip_idx], y)
    w = torch.where(flip[:, None], w[:, flip_idx], w)
    x = x * (1 + r()[:, None, None, None] * 0.3) + r()[:, None, None, None] * 0.3
    return x, y, w


@torch.no_grad()
def predict(X, flip=True, bs=128):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = prep(X[i:i + bs])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            p = model(x).float()
            if flip:  # test-time flip averaging
                pf = model(x.flip(3)).float()[:, FLIP]
                pf[..., 0] = -pf[..., 0]
                p = (p + pf) / 2
        out.append(p.cpu().numpy())
    return denorm_kp(np.concatenate(out))


def pck(pred, gt, w, a=0.2):
    torso = np.linalg.norm(gt[:, 9] - gt[:, 2], axis=1) + 1e-6
    ok = (np.linalg.norm(pred - gt, axis=2) / torso[:, None] <= a)
    return (ok * w).sum(0) / w.sum(0)


opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
spe = len(Xtr) // BS
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, s / (3 * spe)) * 0.5 * (1 + math.cos(math.pi * s / (EPOCHS * spe))))
Xva, Yva, Wva = X[va], Y[va], W[va]
Wva_t = Wva * (Wva[:, [2]] > 0) * (Wva[:, [9]] > 0)  # need torso for pck

hist, best, t0 = [], 0, time.time()
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr), device=Xtr.device)
    tot = 0
    for i in range(spe):
        idx = perm[i * BS:(i + 1) * BS]
        x = prep(Xtr[idx].to(device, non_blocking=True))
        idx = idx.to(device)
        x, y, w = augment(x, Ytr[idx], Wtr[idx])
        with torch.autocast("cuda", dtype=AMP, enabled=device == "cuda"):
            p = model(x)
        loss = (((p.float() - y) ** 2).sum(2) * w).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item()
    v = pck(predict(Xva, flip=False), Yva, Wva_t).mean()
    hist.append((ep + 1, tot / spe, v))
    if v > best:
        best = v
        torch.save(model.state_dict(), "deeppose.pt")
    if ep % 5 == 4 or ep == 0 or ep == EPOCHS - 1:
        print(f"ep {ep + 1:3d}  loss {tot / spe:.4f}  val PCK@0.2 {v:.3f}  {time.time() - t0:.0f}s")
print(f"training took {(time.time() - t0) / 60:.1f} min, best val PCK@0.2 {best:.3f}")

# %%
h = np.array(hist)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(h[:, 0], h[:, 1]); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
ax[1].plot(h[:, 0], h[:, 2]); ax[1].set_title("val PCK@0.2"); ax[1].set_xlabel("epoch")
plt.show()

# %% [markdown]
# ## Evaluation on the test set (images 9001-10000)

# %%
model.load_state_dict(torch.load("deeppose.pt", map_location=device))
Xte, Yte, Wte = X[te], Y[te], W[te]
P = predict(Xte)

per_joint = pck(P, Yte, Wte)
for n, v in zip(JOINTS, per_joint):
    print(f"{n:12s} {v:.3f}")
print(f"\nPCK@0.2 mean: {per_joint.mean():.3f}")

LIMBS = {"upper legs": [(2, 1), (3, 4)], "lower legs": [(1, 0), (4, 5)], "upper arms": [(8, 7), (9, 10)],
         "lower arms": [(7, 6), (10, 11)], "head": [(12, 13)]}
pcp = {}
for name, limbs in LIMBS.items():
    ok, n = 0, 0
    for a, b in limbs:
        m = (Wte[:, a] > 0) & (Wte[:, b] > 0)
        L = np.linalg.norm(Yte[m, a] - Yte[m, b], axis=1)
        good = (np.linalg.norm(P[m, a] - Yte[m, a], axis=1) <= L / 2) & (np.linalg.norm(P[m, b] - Yte[m, b], axis=1) <= L / 2)
        ok, n = ok + good.sum(), n + m.sum()
    pcp[name] = ok / n
    print(f"PCP {name:12s} {pcp[name]:.3f}")
print(f"PCP mean: {np.mean(list(pcp.values())):.3f}")

# %%
alphas = np.linspace(0, 0.5, 51)
plt.figure(figsize=(5, 4))
plt.plot(alphas, [pck(P, Yte, Wte, a).mean() for a in alphas])
plt.xlabel("normalized distance to true joint"); plt.ylabel("detection rate")
plt.title("PDJ curve, test set"); plt.grid(alpha=0.3)
plt.show()

# %% [markdown]
# ## Predictions on test images
# Top row of each pair: prediction. Bottom row: ground truth (only visible joints drawn).
# The error is the mean joint error divided by torso length.

# %%
err = (np.linalg.norm(P - Yte, axis=2) * Wte).sum(1) / Wte.sum(1) / np.linalg.norm(Yte[:, 9] - Yte[:, 2], axis=1)


def show(idx, title):
    fig, axs = plt.subplots(2, len(idx), figsize=(2.6 * len(idx), 5.6))
    for j, i in enumerate(idx):
        draw(axs[0, j], Xte[i], P[i], title=f"test #{i}  err {err[i]:.2f}")
        draw(axs[1, j], Xte[i], Yte[i], Wte[i], title="ground truth")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


show(np.random.RandomState(1).choice(len(Xte), 6, replace=False), "random test images")
show(np.random.RandomState(2).choice(len(Xte), 6, replace=False), "more random test images")
show(np.argsort(err)[:6], "best predictions")
show(np.argsort(err)[-6:], "worst predictions")
