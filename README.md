# DeepPose (ResNet-50) on LSP

Single-person 2D human pose estimation by **direct regression of 14 joint coordinates**, following DeepPose
(Toshev & Szegedy, CVPR 2014), with an ImageNet-pretrained **ResNet-50** in place of the paper's AlexNet. Written in PyTorch
and trained on LSP Extended (10k sports images).

**Test PCK@0.2 = 0.591, strict PCP = 0.627** on 737 held-out images.

![random test images: prediction (top) vs ground truth (bottom)](assets/test_random.png)

```
deeppose_lsp.ipynb  everything in one notebook (data, model, training, evaluation, test image outputs)
data.py             read lsp / lspet, crop people, cache as uint8 npz
model.py            resnet50 backbone -> dropout -> linear(2048, 28)
train.py            training + validation (data and augmentation on the gpu)
evaluate.py         PCK@0.2, strict PCP, PDJ curve on the test set
infer.py            prediction images (test set or your own photos)
```

The notebook and the scripts do the same thing. Use whichever is easier.

## setup

Install the CUDA build of torch for your GPU (pytorch.org has the command), then:

```
pip install -r requirements.txt
```

## data

`git clone https://github.com/axelcarlier/lsp`. Despite the name, this is **LSP Extended** (10k images, 14 joints + visibility).
- notebook: clones it automatically into `./lsp`
- scripts: clone it into `data/lsp`

Split (by image number): 1-8500 train, 8501-9000 val, 9001-10000 test. Test images without a labelled torso are skipped
(the torso is needed to normalise PCK), which leaves 737 test images.

If you also get the original `lsp_dataset.zip` (2k images) into `data/`, the scripts switch to the standard
LSP protocol: LSP 1-900 train, 901-1000 val, 1001-2000 test, with all of LSPET added to train.

## run (scripts)

```
python data.py        # ~1-2 min, writes data/lsp_220.npz (~1.5GB)
python train.py       # EPOCHS=150 python train.py to change epochs (set EPOCHS=150 on windows cmd)
python evaluate.py
python infer.py
python infer.py some_photo.jpg
```

Everything gets written to `outputs/`.


## results (notebook run, RTX 3050 Ti Laptop 4GB, 100 epochs, 138 min)

Test set = LSPET images 9001-10000 with a labelled torso (737 images), test-time flip averaging.

| metric | value |
|---|---|
| PCK@0.2 mean | **0.591** (best val 0.568) |
| strict PCP mean | **0.627** |
| PCK@0.2 head / neck | 0.795 / 0.836 |
| PCK@0.2 wrists / ankles | 0.537 / 0.477 (avg of l, r) |
| PCP upper legs / lower legs / upper arms / lower arms / head | 0.643 / 0.607 / 0.614 / 0.528 / 0.744 |

![training curves](assets/training_curves.png)

| best test predictions | PDJ curve |
|---|---|
| ![best](assets/test_best.png) | ![pdj](assets/pdj_curve.png) |

![worst test predictions](assets/test_worst.png)

### observations

- Head and neck are easy (~0.8 PCK), wrists and ankles are hardest (~0.5). The extremities move the most and are
  small, which matches what the DeepPose paper and later work report.
- Most of the worst cases are upside-down or very unusual poses (flips, handstands), and left/right limb swaps.
  A single global regression has no spatial reasoning to fall back on when the whole-body pose is rare.
- Val PCK was still creeping up at epoch 100, so 150 epochs would probably add a little.
- LSPET labels are noisier than the original LSP, so these numbers are not directly comparable to the paper's LSP results.

## trained weights

The trained model (`deeppose.pt`, 95MB) is attached to the GitHub release, not committed. Put it in `outputs/` and run
`python infer.py your_photo.jpg`. Photos work best when they are roughly cropped around one person, as in training.

## credits

- DeepPose: A. Toshev and C. Szegedy, *DeepPose: Human Pose Estimation via Deep Neural Networks*, CVPR 2014.
- Dataset: S. Johnson and M. Everingham, *Learning Effective Human Pose Estimation from Inaccurate Annotation*
  (LSP Extended), CVPR 2011, via the [axelcarlier/lsp](https://github.com/axelcarlier/lsp) mirror. The images come from Flickr
  and are for research use, so they are not included here; the notebook downloads them.
- ResNet-50 ImageNet weights from torchvision.

## license

Code is MIT licensed (see [LICENSE](LICENSE)). The dataset has its own terms.
