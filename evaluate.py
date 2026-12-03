# python evaluate.py  -> metrics on the lsp test set + pdj curve
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load, JOINTS, FLIP, IMG
from model import DeepPose

CKPT = "outputs/deeppose.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# limbs for pcp
LIMBS = {"upper legs": [(2, 1), (3, 4)], "lower legs": [(1, 0), (4, 5)],
         "upper arms": [(8, 7), (9, 10)], "lower arms": [(7, 6), (10, 11)],
         "head": [(12, 13)]}


def norm_kp(kp):
    return (kp + 0.5) / IMG - 0.5


def denorm_kp(y):
    return (y + 0.5) * IMG - 0.5


def prep(x, device):
    # uint8 NHWC -> normalized float NCHW
    x = torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() / 255
    return ((x - MEAN.to(device)) / STD.to(device)).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, X, device, flip=True, bs=128):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = prep(X[i:i + bs], device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            y = model(x).float()
            if flip:  # test time flip: predict on mirrored image and average
                yf = model(x.flip(3)).float()[:, FLIP]
                yf[..., 0] = -yf[..., 0]
                y = (y + yf) / 2
        out.append(y.cpu().numpy())
    return denorm_kp(np.concatenate(out))


def torso(gt):
    return np.linalg.norm(gt[:, 9] - gt[:, 2], axis=1) + 1e-6  # l_shoulder to r_hip


def pck(pred, gt, w=None, a=0.2):
    d = np.linalg.norm(pred - gt, axis=2) / torso(gt)[:, None]
    ok = (d <= a).astype(float)
    if w is None:
        w = np.ones_like(ok)
    return (ok * w).sum(0) / w.sum(0).clip(1)  # per joint


def pcp(pred, gt, w):
    res = {}
    for name, limbs in LIMBS.items():
        ok, n = 0, 0
        for a, b in limbs:
            m = (w[:, a] > 0) & (w[:, b] > 0)  # only limbs with both ends labelled
            L = np.linalg.norm(gt[m, a] - gt[m, b], axis=1)
            da = np.linalg.norm(pred[m, a] - gt[m, a], axis=1)
            db = np.linalg.norm(pred[m, b] - gt[m, b], axis=1)
            ok += ((da <= 0.5 * L) & (db <= 0.5 * L)).sum()  # strict pcp
            n += m.sum()
        res[name] = float(ok / max(n, 1))
    return res


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, W = load("test")
    m = (W[:, 2] > 0) & (W[:, 9] > 0)  # torso has to be labelled to normalise pck
    X, Y, W = X[m], Y[m], W[m]
    print("test images:", len(X))
    model = DeepPose().to(device).to(memory_format=torch.channels_last)
    sd = torch.load(CKPT, map_location=device)
    model.load_state_dict(sd.get("model", sd))  # scripts save a dict, the notebook saves the bare state_dict
    P = predict(model, X, device)
    np.save("outputs/test_pred.npy", P)

    per_joint = pck(P, Y, W)
    print("PCK@0.2 per joint")
    for n, v in zip(JOINTS, per_joint):
        print(f"  {n:12s} {v:.3f}")
    print(f"PCK@0.2 mean: {per_joint.mean():.3f}")

    p = pcp(P, Y, W)
    print("strict PCP:")
    for k, v in p.items():
        print(f"  {k:12s} {v:.3f}")
    print(f"PCP mean: {np.mean(list(p.values())):.3f}")

    err = (np.linalg.norm(P - Y, axis=2) * W).sum() / W.sum()
    print(f"mean pixel error (220px crop): {err:.2f}")

    # pdj curve like fig 4/5 of the deeppose paper
    alphas = np.linspace(0, 0.5, 51)
    curve = [pck(P, Y, W, a=a).mean() for a in alphas]
    plt.figure(figsize=(5, 4))
    plt.plot(alphas, curve)
    plt.xlabel("normalized distance to true joint")
    plt.ylabel("detection rate")
    plt.title("PDJ on LSP test")
    plt.grid(alpha=0.3)
    plt.savefig("outputs/pdj_curve.png", dpi=150, bbox_inches="tight")

    json.dump({"pck@0.2": dict(zip(JOINTS, per_joint.round(4).tolist())),
               "pck@0.2_mean": float(per_joint.mean()), "pcp": p,
               "pcp_mean": float(np.mean(list(p.values()))), "mean_px_err": float(err)},
              open("outputs/metrics.json", "w"), indent=2)
    print("saved outputs/metrics.json, outputs/pdj_curve.png")
