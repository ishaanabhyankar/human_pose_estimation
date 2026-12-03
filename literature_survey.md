# Literature survey: 2D human pose estimation and DeepPose

## 1. Problem

2D human pose estimation means finding the image coordinates of a fixed set of body
joints (ankles, knees, hips, wrists, elbows, shoulders, neck, head). There are two settings:

* **Single person.** A crop with one roughly centred person (LSP, FLIC, MPII single-person).
* **Multi person.** Any number of people (COCO, MPII multi-person, CrowdPose), handled
  *top-down* (detect each person, then run a single-person model) or *bottom-up* (find all
  joints, then group them into people).

It is hard because limbs are thin, often occluded or foreshortened, left and right look
alike, clothing and backgrounds vary a lot, and the body has many degrees of freedom.

## 2. Before deep learning: part-based models

* **Pictorial structures.** Fischler & Elschlager, 1973; made efficient by
  Felzenszwalb & Huttenlocher, IJCV 2005. The body is a tree of parts. Each part has
  an appearance term (unary), and each pair of connected parts has a spring-like
  deformation term (pairwise). Exact inference on the tree uses dynamic programming
  with distance transforms.
* **Pictorial Structures Revisited.** Andriluka, Roth & Schiele, CVPR 2009. Stronger
  part detectors built on shape context and AdaBoost.
* **Flexible Mixtures of Parts.** Yang & Ramanan, CVPR 2011 / TPAMI 2013. Each part is a
  mixture of small HOG templates, so it can handle foreshortening and rotation. This
  was the main baseline on LSP before CNNs. The same paper introduced PCK.
* **LSP and LSP Extended datasets.** Johnson & Everingham, BMVC 2010 and CVPR 2011.

The weakness of these models is that each part is scored locally with hand-made
features, and the tree only links neighbouring parts. So they miss holistic, long-range
context such as "the person is mid-kick, so the leg is up".

## 3. DeepPose (Toshev & Szegedy, CVPR 2014)

DeepPose was the first method to apply a deep CNN to pose estimation. It treats pose as
**direct regression of the joint coordinates**.

**Formulation.** A pose is a vector y = (y_1 … y_k) of k joints. Coordinates are
normalised by a bounding box b (centre b_c, width b_w, height b_h):

    N(y_i; b) = ( (x_i - b_cx) / b_w , (y_i - b_cy) / b_h )

so the targets lie roughly in [-0.5, 0.5] whatever the image size.

**Network.** AlexNet on a 220×220 input: five conv layers (with LRN and max-pooling)
and two FC-4096 layers with dropout. The last linear layer outputs 2k numbers. All
layers are learned (the paper trains from scratch).

**Loss.** L2 between the normalised predicted and true joint positions, summed over
joints: Σ_i ||N(y_i) − ψ_i(x; θ)||². Training uses SGD with data augmentation
(random translation crops and left/right flips).

**Cascade of pose regressors.** This is the paper's main idea for precision. Stage 1
sees the whole person at low resolution, so its predictions are coarse. For each later
stage s and each joint i, the method crops a sub-image around the stage-(s−1)
prediction (box size σ·diam(y), where diam is the torso size). A network with the same
architecture predicts the *displacement* y_i^s − y_i^(s−1) inside that crop. That
higher-resolution crop fixes local errors. To get enough training data for the
refiners, the paper simulates stage-(s−1) predictions by sampling displacements from
the empirical error distribution of the previous stage. The paper uses 3 stages.

**Datasets and metrics.** FLIC (upper body) and LSP (full body, 1k train + 1k test
images; for LSP the training set adds the 10k LSP-Extended images). The paper reports
PCP (Percentage of Correct Parts) and introduces **PDJ** (Percentage of Detected Joints):
a joint counts as detected if its error is within a fraction of the torso diameter,
plotted as a curve over that fraction. On LSP the cascade gives a mean PCP of about 0.61
over arms and legs. Lower arms (~0.38) are the hardest part.

**Why it mattered.**
1. Holistic reasoning. Every joint is predicted from the whole image, so no explicit
   graphical model is needed.
2. A simple formulation that generalises to any number of joints.
3. It showed that a generic classification CNN transfers to geometric regression.

**Known limitations.**
1. Regressing a 2k vector from a fully connected layer throws away spatial structure,
   and the mapping is highly non-linear. That makes learning hard and lowers precision.
2. It struggles with multi-modal uncertainty, such as an occluded joint with two
   plausible positions; the L2 loss averages the modes.
3. It needs a person box and handles one person per crop.
4. The cascade adds k extra networks per stage, which is expensive at inference.

## 4. After DeepPose: heatmaps take over

* **Tompson et al., NeurIPS 2014.** "Joint Training of a CNN and a Graphical Model".
  A fully convolutional net predicts a **heatmap** per joint (a Gaussian at the joint),
  combined with an MRF-like spatial model. Heatmaps keep spatial layout and handle
  multiple modes; this became the dominant paradigm for years.
* **Tompson et al., CVPR 2015.** Multi-resolution heatmaps plus a coarse-to-fine
  refinement, and SpatialDropout.
* **Carreira et al., CVPR 2016.** Iterative Error Feedback. Like DeepPose's cascade it
  refines step by step, but it feeds back corrections on the whole image.
* **Convolutional Pose Machines (Wei et al., CVPR 2016).** Sequential stages of heatmap
  prediction with large receptive fields, plus intermediate supervision.
* **Stacked Hourglass (Newell et al., ECCV 2016).** Repeated bottom-up/top-down
  encoder-decoders with intermediate supervision. Long the standard single-person
  backbone on MPII and LSP.
* **DeepCut / DeeperCut (Pishchulin 2016; Insafutdinov 2016).** Multi-person grouping
  posed as integer linear programming.
* **OpenPose (Cao et al., CVPR 2017).** Bottom-up multi-person pose with Part Affinity
  Fields; real time.
* **Mask R-CNN (He et al., ICCV 2017).** Top-down keypoints as one-hot masks per box.
* **Simple Baselines (Xiao et al., ECCV 2018).** ResNet plus a few deconvolution layers.
  Shows a simple heatmap head on a strong backbone is enough.
* **HRNet (Sun et al., CVPR 2019).** Keeps a high-resolution branch through the whole
  network, giving state-of-the-art heatmaps on COCO and MPII.
* **DARK (Zhang et al., CVPR 2020).** Better heatmap encoding and decoding (sub-pixel)
  to reduce quantisation error.

## 5. Regression comes back

Heatmaps have their own costs: memory and compute at high resolution, quantisation
error, and non-differentiable argmax post-processing. Several later works revisit
DeepPose-style regression:

* **Integral Pose Regression (Sun et al., ECCV 2018).** A soft-argmax (expectation) over
  the heatmap gives differentiable coordinate regression.
* **RLE (Li et al., ICCV 2021).** Residual Log-likelihood Estimation. Regression with a
  learned error distribution (normalising flow); closes most of the gap to heatmaps.
* **SimCC (Li et al., ECCV 2022).** Classifies x and y separately over sub-pixel bins.
* **Poseur (Mao et al., ECCV 2022)** and other transformer decoders regress keypoints
  directly with query-based attention.
* **ViTPose (Xu et al., NeurIPS 2022).** A plain ViT backbone with a simple decoder;
  strong scaling results.
* **RTMPose (Jiang et al., 2023), BlazePose (Bazarevsky et al., 2020), MoveNet.** Real-time
  models for mobile, often regression- or SimCC-based.

## 6. Datasets and metrics

| dataset | people | joints | size | notes |
|---|---|---|---|---|
| LSP (Johnson & Everingham 2010) | single | 14 | 1k train / 1k test | sports, person-centred, ~150 px tall |
| LSP Extended (2011) | single | 14 | 10k train | noisier AMT labels, some missing joints |
| FLIC (Sapp & Taskar 2013) | single | 10 (upper) | 5k | movie frames |
| MPII (Andriluka et al. 2014) | single and multi | 16 | 25k images / 40k people | activities, PCKh |
| COCO keypoints (Lin et al. 2014) | multi | 17 | 250k people | OKS-based AP |

* **PCP.** A limb is correct if both of its endpoints are within 50% of the limb
  length of the ground truth ("strict" PCP).
* **PCK@α.** A joint is correct if its error is ≤ α × reference size: the torso for LSP
  (α=0.2), the head segment for MPII (PCKh@0.5).
* **PDJ.** DeepPose's curve of detection rate against the normalised distance threshold.
* **OKS / AP.** COCO's object keypoint similarity with per-joint falloff, averaged over
  thresholds.

## 7. Takeaways for this project

* DeepPose is the natural baseline for this course project: simple, historically important,
  and easy to explain. Direct regression is expected to trail heatmap methods (HRNet, ViTPose)
  on PCK.
* This project keeps DeepPose's formulation (box-normalised targets, L2 regression of all joints
  from the whole crop). It swaps the AlexNet for an **ImageNet-pretrained ResNet-50**: residual
  connections (He et al., CVPR 2016) make the deeper network trainable, and its features transfer
  much better. Most modern regression baselines (Integral regression, RLE) also use ResNet
  backbones.
* What helps most in practice: pretrained features, more training data (the 10k LSP-Extended
  images), and geometric augmentation (rotation, scale, flip with left/right swap). Test-time flip
  averaging and the cascade refinement stage help less.
* The cascade stage of DeepPose is not implemented; it is the obvious next step.

## References

1. A. Toshev, C. Szegedy. *DeepPose: Human Pose Estimation via Deep Neural Networks.* CVPR 2014.
2. M. Fischler, R. Elschlager. *The Representation and Matching of Pictorial Structures.* IEEE Trans. Computers 1973.
3. P. Felzenszwalb, D. Huttenlocher. *Pictorial Structures for Object Recognition.* IJCV 2005.
4. M. Andriluka, S. Roth, B. Schiele. *Pictorial Structures Revisited.* CVPR 2009.
5. Y. Yang, D. Ramanan. *Articulated Pose Estimation with Flexible Mixtures-of-Parts.* CVPR 2011; TPAMI 2013.
6. S. Johnson, M. Everingham. *Clustered Pose and Nonlinear Appearance Models for Human Pose Estimation.* BMVC 2010.
7. S. Johnson, M. Everingham. *Learning Effective Human Pose Estimation from Inaccurate Annotation.* CVPR 2011.
8. J. Tompson, A. Jain, Y. LeCun, C. Bregler. *Joint Training of a Convolutional Network and a Graphical Model for Human Pose Estimation.* NeurIPS 2014.
9. J. Tompson et al. *Efficient Object Localization Using Convolutional Networks.* CVPR 2015.
10. J. Carreira et al. *Human Pose Estimation with Iterative Error Feedback.* CVPR 2016.
11. S.-E. Wei et al. *Convolutional Pose Machines.* CVPR 2016.
12. A. Newell, K. Yang, J. Deng. *Stacked Hourglass Networks for Human Pose Estimation.* ECCV 2016.
13. L. Pishchulin et al. *DeepCut.* CVPR 2016; E. Insafutdinov et al. *DeeperCut.* ECCV 2016.
14. Z. Cao et al. *Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields.* CVPR 2017.
15. K. He et al. *Mask R-CNN.* ICCV 2017.
16. B. Xiao, H. Wu, Y. Wei. *Simple Baselines for Human Pose Estimation and Tracking.* ECCV 2018.
17. K. Sun et al. *Deep High-Resolution Representation Learning for Human Pose Estimation.* CVPR 2019.
18. F. Zhang et al. *Distribution-Aware Coordinate Representation for Human Pose Estimation.* CVPR 2020.
19. X. Sun et al. *Integral Human Pose Regression.* ECCV 2018.
20. J. Li et al. *Human Pose Regression with Residual Log-likelihood Estimation.* ICCV 2021.
21. Y. Li et al. *SimCC: a Simple Coordinate Classification Perspective for Human Pose Estimation.* ECCV 2022.
22. W. Mao et al. *Poseur: Direct Human Pose Regression with Transformers.* ECCV 2022.
23. Y. Xu et al. *ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation.* NeurIPS 2022.
24. T. Jiang et al. *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose.* 2023.
25. M. Andriluka et al. *2D Human Pose Estimation: New Benchmark and State of the Art Analysis (MPII).* CVPR 2014.
26. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
27. B. Sapp, B. Taskar. *MODEC: Multimodal Decomposable Models for Human Pose Estimation (FLIC).* CVPR 2013.
28. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
