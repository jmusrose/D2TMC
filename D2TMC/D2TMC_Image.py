import torch
import torch.nn as nn
import torch.nn.functional as F
from image import ImageEncoder


def calculate_diss(b, num_classes, sigma=1.0, epsilon=1e-7):
    b_i = b.unsqueeze(2)
    b_j = b.unsqueeze(1)
    diff = torch.abs(b_i - b_j)
    D_ij = torch.exp(-diff / (2 * sigma ** 2))
    d_J = torch.sqrt(torch.clamp(1 - D_ij, min=0))
    diss_matrix = b_i * b_j * d_J
    diss = torch.sum(diss_matrix, dim=[1, 2])
    return diss

def calculate_dynamic_coefficients(u, d, num_views):
    weights = dict()
    total_weight = 0
    epsilon = 1e-8
    
    for v in range(num_views):
        curr_u = u[v]
        curr_d = d[v]
        
        if curr_u.dim() == 1:
            curr_u = curr_u.unsqueeze(1)
        if curr_d.dim() == 1:
            curr_d = curr_d.unsqueeze(1)
        
        raw_weight = (1 - curr_u)
        weights[v] = raw_weight
        
        if isinstance(total_weight, int):
            total_weight = raw_weight
        else:
            total_weight = total_weight + raw_weight

    lambdas = dict()
    for v in range(num_views):
        lambdas[v] = weights[v] / (total_weight + epsilon)
        
    return lambdas


class MODEL_RD(nn.Module):
    def __init__(self, args):
        super(MODEL_RD, self).__init__()
        self.args = args
        self.rgbenc = ImageEncoder(args)
        self.depthenc = ImageEncoder(args)
        depth_last_size = args.img_hidden_sz * args.num_image_embeds
        rgb_last_size = args.img_hidden_sz * args.num_image_embeds
        self.clf_depth = nn.ModuleList()
        self.clf_rgb = nn.ModuleList()
        for hidden in args.hidden:
            self.clf_depth.append(nn.Linear(depth_last_size, hidden))
            self.clf_depth.append(nn.ReLU())
            self.clf_depth.append(nn.Dropout(args.dropout))
            depth_last_size = hidden
        self.clf_depth.append(nn.Linear(depth_last_size, args.n_classes))

        for hidden in args.hidden:
            self.clf_rgb.append(nn.Linear(rgb_last_size, hidden))
            self.clf_rgb.append(nn.ReLU())
            self.clf_rgb.append(nn.Dropout(args.dropout))
            rgb_last_size = hidden
        self.clf_rgb.append(nn.Linear(rgb_last_size, args.n_classes))

    def forward(self, rgb, depth):
        depth = self.depthenc(depth)
        depth = torch.flatten(depth, start_dim=1)
        rgb = self.rgbenc(rgb)
        rgb = torch.flatten(rgb, start_dim=1)
        depth_out = depth
        for layer in self.clf_depth:
            depth_out = layer(depth_out)
        rgb_out = rgb
        for layer in self.clf_rgb:
            rgb_out = layer(rgb_out)

        depth_evidence, rgb_evidence = F.softplus(depth_out), F.softplus(rgb_out)
        depth_alpha, rgb_alpha = depth_evidence+1, rgb_evidence+1
        alpha = dict()
        alpha[0], alpha[1] = rgb_alpha, depth_alpha
        b, S, E, u, d = dict(), dict(), dict(), dict(), dict()
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = self.args.n_classes / S[v]
            d[v] = calculate_diss(b[v], self.args.n_classes)
        lambdas = calculate_dynamic_coefficients(u, d, 2)
        evidence_fused = torch.zeros_like(E[0])
        for v_num in range(2):
            evidence_fused += lambdas[v_num] * E[v_num]
        alpha_fused = evidence_fused + 1
        return alpha, alpha_fused, d, lambdas


class MODEL_RD_P(nn.Module):
    def __init__(self, args):
        super(MODEL_RD_P, self).__init__()
        self.args = args
        self.rgbenc = ImageEncoder(args)
        self.depthenc = ImageEncoder(args)
        depth_last_size = args.img_hidden_sz * args.num_image_embeds
        rgb_last_size = args.img_hidden_sz * args.num_image_embeds
        last_size = args.img_hidden_sz * args.num_image_embeds + args.img_hidden_sz * args.num_image_embeds
        self.clf_depth = nn.ModuleList()
        self.clf_rgb = nn.ModuleList()
        for hidden in args.hidden:
            self.clf_depth.append(nn.Linear(depth_last_size, hidden))
            self.clf_depth.append(nn.ReLU())
            self.clf_depth.append(nn.Dropout(args.dropout))
            depth_last_size = hidden
        self.clf_depth.append(nn.Linear(depth_last_size, args.n_classes))

        for hidden in args.hidden:
            self.clf_rgb.append(nn.Linear(rgb_last_size, hidden))
            self.clf_rgb.append(nn.ReLU())
            self.clf_rgb.append(nn.Dropout(args.dropout))
            rgb_last_size = hidden
        self.clf_rgb.append(nn.Linear(rgb_last_size, args.n_classes))

        self.clf_pseudo = nn.ModuleList()
        for hidden in args.hidden:
            self.clf_pseudo.append(nn.Linear(last_size, hidden))
            self.clf_pseudo.append(nn.ReLU())
            self.clf_pseudo.append(nn.Dropout(args.dropout))
            last_size = hidden
        self.clf_pseudo.append(nn.Linear(last_size, args.n_classes))

    def forward(self, rgb, depth):
        depth = self.depthenc(depth)
        depth = torch.flatten(depth, start_dim=1)
        rgb = self.rgbenc(rgb)
        rgb = torch.flatten(rgb, start_dim=1)
        depth_out = depth
        for layer in self.clf_depth:
            depth_out = layer(depth_out)
        rgb_out = rgb
        for layer in self.clf_rgb:
            rgb_out = layer(rgb_out)

        pseudo_out = torch.cat([rgb, depth], -1)
        for layer in self.clf_pseudo:
            pseudo_out = layer(pseudo_out)

        depth_evidence, rgb_evidence, pseudo_evidence = F.softplus(depth_out), F.softplus(rgb_out), F.softplus(pseudo_out)
        depth_alpha, rgb_alpha, pseudo_alpha = depth_evidence+1, rgb_evidence+1, pseudo_evidence + 1
        alpha = dict()
        alpha[0], alpha[1], alpha[2] = rgb_alpha, depth_alpha, pseudo_alpha
        b, S, E, u, d = dict(), dict(), dict(), dict(), dict()
        for v in range(3):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = self.args.n_classes / S[v]
            d[v] = calculate_diss(b[v], self.args.n_classes)
        lambdas = calculate_dynamic_coefficients(u, d, 3)
        evidence_fused = torch.zeros_like(E[0])
        for v_num in range(3):
            evidence_fused += lambdas[v_num] * E[v_num]
        alpha_fused = evidence_fused + 1
        return alpha, alpha_fused, d, lambdas
