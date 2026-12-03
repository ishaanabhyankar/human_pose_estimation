# data loading + preprocessing for LSP / LSP-extended
# run once:  python data.py   -> makes data/lsp_220.npz
import os
import glob
import zipfile
import numpy as np
import cv2
from scipy.io import loadmat

DATA_DIR = "data"
CACHE = "data/lsp_220.npz"
IMG = 220          # deeppose input size
MARGIN = 1.3       # box = 1.3 x joint extent

JOINTS = ["r_ankle", "r_knee", "r_hip", "l_hip", "l_knee", "l_ankle",
          "r_wrist", "r_elbow", "r_shoulder", "l_shoulder", "l_elbow", "l_wrist",
          "neck", "head_top"]
FLIP = [5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 12, 13]  # left <-> right
BONES = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11),
         (12, 13), (2, 3), (8, 9), (2, 8), (3, 9), (8, 12), (9, 12)]


def unzip(name):
    z = os.path.join(DATA_DIR, name + ".zip")
    d = os.path.join(DATA_DIR, name)
    if not os.path.exists(d) and os.path.exists(z):
        print("unzipping", z)
        zipfile.ZipFile(z).extractall(d)
    if not os.path.exists(d):
        return None
    # the zips are not consistent about having a top folder
    m = glob.glob(d + "/**/joints.mat", recursive=True)
    return os.path.dirname(m[0]) if m else None


def read_folder(folder):
    j = loadmat(folder + "/joints.mat")["joints"]
    if j.shape[0] == 3:            # lsp: 3 x 14 x N
        j = j.transpose(2, 1, 0).copy()
        j[:, :, 2] = 1             # all 14 joints are annotated in lsp (even occluded ones)
    else:                          # lspet: 14 x 3 x N, 3rd col = 1 means visible
        j = j.transpose(2, 0, 1).copy()
    files = sorted(glob.glob(folder + "/images/*.jpg"))
    assert len(files) == len(j), (len(files), j.shape)
    return files, j.astype(np.float32)


def get_box(kp, w):
    # square box around the annotated joints (deeppose uses the person box)
    p = kp[w > 0]
    lo, hi = p.min(0), p.max(0)
    c = (lo + hi) / 2
    s = max(hi - lo) * MARGIN
    return c, max(s, 40)


def crop(img, c, s, size=IMG):
    k = size / s
    M = np.array([[k, 0, size / 2 - c[0] * k], [0, k, size / 2 - c[1] * k]], np.float32)
    out = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(124, 116, 104))  # imagenet mean, same as zero padding after normalising
    return out, M


def pad_square(img, size=IMG):
    # for random images with no box: just pad to square and resize
    h, w = img.shape[:2]
    return crop(img, np.array([w / 2, h / 2]), max(h, w), size)


def make_cache():
    rows = []
    lsp = unzip("lsp_dataset")
    lspet = unzip("lspet_dataset") or unzip("lsp")  # github.com/axelcarlier/lsp is actually lspet
    if lsp is not None:
        files, j = read_folder(lsp)
        # standard split: first 1000 train, last 1000 test. keep 100 of train for val
        rows.append((files, j, np.array(["train"] * 900 + ["val"] * 100 + ["test"] * 1000)))
        if lspet is not None:
            f2, j2 = read_folder(lspet)
            rows.append((f2, j2, np.array(["train"] * len(f2))))
            print("using lsp extended too:", len(f2))
    elif lspet is not None:
        # only lspet: images 1-8500 train, 8501-9000 val, 9001-10000 test
        f2, j2 = read_folder(lspet)
        rows.append((f2, j2, np.array(["train"] * 8500 + ["val"] * 500 + ["test"] * (len(f2) - 9000))))
        print("only lsp extended found, splitting it 8500/500/rest")
    else:
        raise SystemExit("put lsp_dataset.zip / lspet_dataset.zip in data/, or git clone https://github.com/axelcarlier/lsp data/lsp")

    X, Y, W, S = [], [], [], []
    for files, j, split in rows:
        for i, f in enumerate(files):
            w = j[i, :, 2]
            if (w > 0).sum() < 4:   # a few lspet images are basically empty
                continue
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            c, s = get_box(j[i, :, :2], w)
            img, M = crop(img, c, s)
            kp = j[i, :, :2] @ M[:, :2].T + M[:, 2]
            X.append(img)
            Y.append(kp)
            W.append(w)
            S.append(split[i])
        print("done", len(X))

    X = np.stack(X).astype(np.uint8)
    Y = np.stack(Y).astype(np.float32)
    W = np.stack(W).astype(np.float32)
    S = np.array(S)
    np.savez(CACHE, X=X, Y=Y, W=W, S=S)
    for s in ["train", "val", "test"]:
        print(s, (S == s).sum())
    print("saved", CACHE, X.shape)


def load(split):
    d = np.load(CACHE)
    m = d["S"] == split
    return d["X"][m], d["Y"][m], d["W"][m]


def draw(ax, img, kp, color=None, title=None, w=None):
    ax.imshow(img)
    for a, b in BONES:
        if w is not None and (w[a] == 0 or w[b] == 0):
            continue
        ax.plot([kp[a, 0], kp[b, 0]], [kp[a, 1], kp[b, 1]], lw=3,
                color=color or ("r" if a in [0, 1, 6, 7] else "c" if a in [2, 8, 12] else "y"))
    m = np.ones(len(kp), bool) if w is None else w > 0
    ax.scatter(kp[m, 0], kp[m, 1], s=12, c="w", zorder=3)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


if __name__ == "__main__":
    make_cache()
