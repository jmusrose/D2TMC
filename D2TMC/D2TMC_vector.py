import torch
import torch.nn as nn
import torch.nn.functional as F

class MODEL_V(nn.Module):

    def __init__(self, classes, views, classifier_dims):
        super(MODEL_V, self).__init__()
        self.views = views
        self.classes = classes
        self.Classifiers = nn.ModuleList([Classifier(classifier_dims[i], self.classes) for i in range(self.views)])


    def forward(self, X, y, global_step):
        evidence = self.infer(X)
        alpha, b, S, u, d = dict(), dict(), dict(), dict(), dict()
        for v_num in range(len(X)):
            alpha[v_num] = evidence[v_num] + 1
            S[v_num] = torch.sum(alpha[v_num], dim=1, keepdim=True)
            b[v_num] = evidence[v_num] / (S[v_num].expand(evidence[v_num].shape))
            u[v_num] = self.classes / S[v_num]
            d[v_num] = self.calculate_diss(b[v_num], self.classes)

        lambdas = self.calculate_dynamic_coefficients(u, d, len(X))
        evidence_fused = torch.zeros_like(evidence[0])
        
        for v_num in range(len(X)):
            evidence_fused += lambdas[v_num] * evidence[v_num]
        return evidence, evidence_fused, d
    
    def calculate_diss(self, b, num_classes, sigma=1.0, epsilon=1e-7):
        b_i = b.unsqueeze(2)
        b_j = b.unsqueeze(1)
        diff = torch.abs(b_i - b_j)
        D_ij = torch.exp(-diff / (2 * sigma ** 2))
        d_J = torch.sqrt(torch.clamp(1 - D_ij, min=0))
        diss_matrix = b_i * b_j * d_J
        diss = torch.sum(diss_matrix, dim=[1, 2])
        return diss

    def calculate_dynamic_coefficients(self, u, d, num_views):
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
                
            raw_weight = (1 - curr_u) * (1 - curr_d)
            weights[v] = raw_weight
            
            if isinstance(total_weight, int):
                total_weight = raw_weight
            else:
                total_weight = total_weight + raw_weight

        lambdas = dict()
        for v in range(num_views):
            lambdas[v] = weights[v] / (total_weight + epsilon)
            
        return lambdas

    def infer(self, input):
        evidence = dict()
        for v_num in range(self.views):
            evidence[v_num] = self.Classifiers[v_num](input[v_num])
        return evidence


class Classifier(nn.Module):
    def __init__(self, classifier_dims, classes):
        super(Classifier, self).__init__()
        self.num_layers = len(classifier_dims)
        self.fc = nn.ModuleList()
        for i in range(self.num_layers-1):
            self.fc.append(nn.Linear(classifier_dims[i], classifier_dims[i+1]))
        self.fc.append(nn.Linear(classifier_dims[self.num_layers-1], classes))
        self.fc.append(nn.Softplus())

    def forward(self, x):
        h = self.fc[0](x)
        for i in range(1, len(self.fc)):
            h = self.fc[i](h)
        return h
