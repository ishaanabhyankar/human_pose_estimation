import torch
import torch.nn as nn
import torchvision


class DeepPose(nn.Module):
    # deeppose regression, resnet50 backbone instead of the paper's alexnet
    # global pooled 2048 features -> dropout -> linear -> 14 (x, y)
    def __init__(self, n_joints=14, pretrained=False):
        super().__init__()
        self.backbone = torchvision.models.resnet50()
        if pretrained:
            try:
                self.backbone = torchvision.models.resnet50(weights="IMAGENET1K_V2")
                print("using imagenet resnet50 weights")
            except Exception as e:
                print("couldnt download imagenet weights, training from scratch:", e)
        self.backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n_joints * 2))
        self.n = n_joints

    def forward(self, x):
        return self.backbone(x).view(-1, self.n, 2)


if __name__ == "__main__":
    m = DeepPose()
    print(m(torch.zeros(2, 3, 220, 220)).shape)
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")
