# python infer.py                -> grid of test predictions vs ground truth
# python infer.py my_photo.jpg   -> prediction on any image (padded to square)
import sys
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load, draw, pad_square
from model import DeepPose
from evaluate import predict, CKPT, torso

device = "cuda" if torch.cuda.is_available() else "cpu"
model = DeepPose().to(device).to(memory_format=torch.channels_last)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict(sd.get("model", sd))  # scripts save a dict, the notebook saves the bare state_dict

if len(sys.argv) > 1:
    for f in sys.argv[1:]:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        x, M = pad_square(img)
        p = predict(model, x[None], device)[0]
        # map back to the original image
        Mi = cv2.invertAffineTransform(M)
        p = p @ Mi[:, :2].T + Mi[:, 2]
        fig, ax = plt.subplots(figsize=(6, 6))
        draw(ax, img, p)
        out = "outputs/pred_" + f.split("/")[-1].rsplit(".", 1)[0] + ".png"
        plt.savefig(out, dpi=120, bbox_inches="tight")
        print("saved", out)
    sys.exit()

X, Y, W = load("test")
m = (W[:, 2] > 0) & (W[:, 9] > 0)
X, Y, W = X[m], Y[m], W[m]
P = predict(model, X, device)
err = (np.linalg.norm(P - Y, axis=2) * W).sum(1) / W.sum(1) / torso(Y)

# random samples, best and worst
rng = np.random.default_rng(0)
sets = {"random": rng.choice(len(X), 12, replace=False),
        "best": np.argsort(err)[:6], "worst": np.argsort(err)[-6:]}
for name, ids in sets.items():
    # rows go pred, gt, pred, gt with 6 columns
    rows = len(ids) // 6
    fig, axs = plt.subplots(2 * rows, 6, figsize=(15, 5.2 * rows))
    axs = axs.reshape(rows, 2, 6).transpose(1, 0, 2).reshape(2, -1)
    for j, i in enumerate(ids):
        draw(axs[0, j], X[i], P[i], title=f"pred #{i} err {err[i]:.2f}")
        draw(axs[1, j], X[i], Y[i], w=W[i], title="ground truth")
    plt.tight_layout()
    plt.savefig(f"outputs/test_{name}.png", dpi=110, bbox_inches="tight")
    plt.close()
    print(f"saved outputs/test_{name}.png")
