import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class RCML(nn.Module):
    def __init__(self, num_views, dims, num_classes):
        super(RCML, self).__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.EvidenceCollectors = nn.ModuleList([EvidenceCollector(dims[i], self.num_classes) for i in range(self.num_views)])

    def forward(self, X):
        # get evidence
        evidences = dict()
        for v in range(self.num_views):
            evidences[v] = self.EvidenceCollectors[v](X[v])
        # average belief fusion
        evidence_a = evidences[0]
        for i in range(1, self.num_views):
            evidence_a = (evidences[i] + evidence_a) / 2
        return evidences, evidence_a


class EvidenceCollector(nn.Module):
    def __init__(self, dims, num_classes):
        super(EvidenceCollector, self).__init__()
        self.num_layers = len(dims)
        self.net = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.net.append(nn.Linear(dims[i], dims[i + 1]))
            self.net.append(nn.ReLU())
            self.net.append(nn.Dropout(0.1))
        self.net.append(nn.Linear(dims[self.num_layers - 1], num_classes))
        self.net.append(nn.Softplus())

    def forward(self, x):
        h = self.net[0](x)
        for i in range(1, len(self.net)):
            h = self.net[i](h)
        return h


class ImageEncoder(nn.Module):
    """ResNet18-based image encoder for RGB-D views."""
    def __init__(self, img_hidden_sz=512, pool_type="avg", num_embeds=1):
        super(ImageEncoder, self).__init__()
        model = torchvision.models.resnet18(pretrained=True)
        modules = list(model.children())[:-1]  # remove final FC
        self.model = nn.Sequential(*modules)
        pool_func = nn.AdaptiveAvgPool2d if pool_type == "avg" else nn.AdaptiveMaxPool2d
        self.pool = pool_func((num_embeds, 1))

    def forward(self, x):
        out = self.model(x)
        out = self.pool(out)
        out = torch.flatten(out, start_dim=1)
        return out


class RCML_RGBD(nn.Module):
    """RCML model for RGB-D datasets using ResNet18 backbone.

    Two views: RGB and Depth, each with its own ResNet18 encoder + classifier head.
    Uses average belief fusion consistent with the original RCML.
    """
    def __init__(self, num_classes, img_hidden_sz=512, dropout=0.1, hidden=None):
        super(RCML_RGBD, self).__init__()
        self.num_views = 2
        self.num_classes = num_classes

        self.rgb_enc = ImageEncoder(img_hidden_sz)
        self.depth_enc = ImageEncoder(img_hidden_sz)

        # classifier heads
        self.clf_rgb = self._make_head(img_hidden_sz, num_classes, hidden, dropout)
        self.clf_depth = self._make_head(img_hidden_sz, num_classes, hidden, dropout)

    @staticmethod
    def _make_head(in_dim, num_classes, hidden, dropout):
        layers = nn.ModuleList()
        last = in_dim
        if hidden:
            for h in hidden:
                layers.append(nn.Linear(last, h))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                last = h
        layers.append(nn.Linear(last, num_classes))
        layers.append(nn.Softplus())
        return layers

    def _forward_head(self, x, head):
        for layer in head:
            x = layer(x)
        return x

    def forward(self, rgb, depth):
        rgb_feat = self.rgb_enc(rgb)
        depth_feat = self.depth_enc(depth)

        evidence_rgb = self._forward_head(rgb_feat, self.clf_rgb)
        evidence_depth = self._forward_head(depth_feat, self.clf_depth)

        evidences = {0: evidence_rgb, 1: evidence_depth}
        evidence_a = (evidence_rgb + evidence_depth) / 2
        return evidences, evidence_a
