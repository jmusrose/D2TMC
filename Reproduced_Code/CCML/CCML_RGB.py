import torch
import torch.nn as nn
import torchvision


class CCML(nn.Module):
    def __init__(self, num_views, dims, num_classes, device):
        super(CCML, self).__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.EvidenceCollectors = nn.ModuleList(
            [EvidenceCollector(dims[i], self.num_classes) for i in range(self.num_views)]
        )
        self.device = device

    def Evidence_DC(self, alpha, beta):
        E = dict()
        for v in range(len(alpha)):
            E[v] = alpha[v] - 1
            E[v] = torch.nan_to_num(E[v], 0)

        E_con = E[0]
        for v in range(1, len(alpha)):
            E_con = torch.min(E_con, E[v])
        for v in range(len(alpha)):
            E[v] = torch.sub(E[v], E_con)
        alpha_con = E_con + 1

        E_div = E[0]
        for v in range(1, len(alpha)):
            E_div = torch.add(E_div, E[v])
        E_div = torch.div(E_div, len(alpha))

        S_con = torch.sum(alpha_con, dim=1, keepdim=True)
        b_con = torch.div(E_con, S_con)
        S_b = torch.sum(b_con, dim=1, keepdim=True)
        b_con2 = torch.pow(b_con, beta)
        S_b2 = torch.sum(b_con2, dim=1, keepdim=True)
        b_cona = torch.mul(b_con2, torch.div(S_b, S_b2))

        E_con = torch.mul(b_cona, S_con)
        E_con = torch.mul(E_con, len(alpha))
        E_a = torch.add(E_con, E_div)

        alpha_a = E_a + 1
        alpha_con = E_con + 1

        alpha_a = torch.nan_to_num(alpha_a, 0)
        alpha_con = torch.nan_to_num(alpha_con, 0)
        alpha_div = torch.nan_to_num(E_div + 1, 0)

        return alpha_a, alpha_con, alpha_div

    def forward(self, X, beta):
        evidences = dict()
        for v in range(self.num_views):
            evidences[v] = self.EvidenceCollectors[v](X[v])
        alpha = dict()
        for v_num in range(len(X)):
            alpha[v_num] = evidences[v_num] + 1
        alpha_a, alpha_con, alpha_div = self.Evidence_DC(alpha, beta)
        evidence_a = alpha_a - 1
        evidence_con = alpha_con - 1
        evidence_div = alpha_div - 1
        return evidences, evidence_a, evidence_con, evidence_div


class EvidenceCollector(nn.Module):
    def __init__(self, dims, num_classes):
        super(EvidenceCollector, self).__init__()
        self.num_layers = len(dims)
        self.net = nn.ModuleList()
        self.net.append(nn.Linear(dims[self.num_layers - 1], num_classes))
        self.net.append(nn.Softplus())

    def forward(self, x):
        h = self.net[0](x)
        for i in range(1, len(self.net)):
            h = self.net[i](h)
        return h


class ImageEncoder(nn.Module):
    """ResNet18 backbone for image feature extraction."""

    def __init__(self, pretrained=True):
        super(ImageEncoder, self).__init__()
        model = torchvision.models.resnet18(pretrained=pretrained)
        # Remove the final FC layer, keep up to avgpool -> output is 512-dim
        modules = list(model.children())[:-1]
        self.model = nn.Sequential(*modules)

    def forward(self, x):
        out = self.model(x)  # Bx512x1x1
        out = torch.flatten(out, start_dim=1)  # Bx512
        return out


class CCML_RGBD(nn.Module):
    """CCML model for RGB-D datasets using ResNet18 as backbone."""

    def __init__(self, num_classes, dropout=0.1, device='cpu'):
        super(CCML_RGBD, self).__init__()
        self.num_views = 2  # RGB + Depth
        self.num_classes = num_classes
        self.device = device

        self.rgb_encoder = ImageEncoder(pretrained=True)
        self.depth_encoder = ImageEncoder(pretrained=True)

        feat_dim = 512  # ResNet18 output dim

        self.rgb_classifier = nn.Sequential(
            nn.Linear(feat_dim, num_classes),
            nn.Softplus()
        )
        self.depth_classifier = nn.Sequential(
            nn.Linear(feat_dim, num_classes),
            nn.Softplus()
        )

    def Evidence_DC(self, alpha, beta):
        E = dict()
        for v in range(len(alpha)):
            E[v] = alpha[v] - 1
            E[v] = torch.nan_to_num(E[v], 0)

        E_con = E[0]
        for v in range(1, len(alpha)):
            E_con = torch.min(E_con, E[v])
        for v in range(len(alpha)):
            E[v] = torch.sub(E[v], E_con)
        alpha_con = E_con + 1

        E_div = E[0]
        for v in range(1, len(alpha)):
            E_div = torch.add(E_div, E[v])
        E_div = torch.div(E_div, len(alpha))

        S_con = torch.sum(alpha_con, dim=1, keepdim=True)
        b_con = torch.div(E_con, S_con)
        S_b = torch.sum(b_con, dim=1, keepdim=True)
        b_con2 = torch.pow(b_con, beta)
        S_b2 = torch.sum(b_con2, dim=1, keepdim=True)
        b_cona = torch.mul(b_con2, torch.div(S_b, S_b2))

        E_con = torch.mul(b_cona, S_con)
        E_con = torch.mul(E_con, len(alpha))
        E_a = torch.add(E_con, E_div)

        alpha_a = E_a + 1
        alpha_con = E_con + 1

        alpha_a = torch.nan_to_num(alpha_a, 0)
        alpha_con = torch.nan_to_num(alpha_con, 0)
        alpha_div = torch.nan_to_num(E_div + 1, 0)

        return alpha_a, alpha_con, alpha_div

    def forward(self, rgb, depth, beta):
        rgb_feat = self.rgb_encoder(rgb)
        depth_feat = self.depth_encoder(depth)

        evidences = dict()
        evidences[0] = self.rgb_classifier(rgb_feat)
        evidences[1] = self.depth_classifier(depth_feat)

        alpha = {0: evidences[0] + 1, 1: evidences[1] + 1}
        alpha_a, alpha_con, alpha_div = self.Evidence_DC(alpha, beta)
        evidence_a = alpha_a - 1
        evidence_con = alpha_con - 1
        evidence_div = alpha_div - 1

        return evidences, evidence_a, evidence_con, evidence_div
