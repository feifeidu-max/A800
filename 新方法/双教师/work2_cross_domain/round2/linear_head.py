"""Frozen HOP3D source path plus an independent linear target-novel classifier."""
from __future__ import annotations
import copy
import math
import torch
from torch import nn


class LinearNovelHead(nn.Module):
    def __init__(self, source_head, seed, feature_space='full'):
        super().__init__()
        if feature_space not in ('full', 'residual'):
            raise ValueError('Unknown feature space')
        self.feature_space = feature_space
        self.seed = int(seed)
        self.base_proto = nn.Parameter(source_head.base_proto.detach().clone(), requires_grad=False)
        self.classifier = copy.deepcopy(source_head.classifier).requires_grad_(False).eval()
        generator = torch.Generator(device='cpu').manual_seed(self.seed)
        weights = torch.empty(18,256,dtype=torch.float32).uniform_(-1/math.sqrt(256),1/math.sqrt(256),generator=generator)
        bias = torch.empty(18,dtype=torch.float32).uniform_(-1/math.sqrt(256),1/math.sqrt(256),generator=generator)
        self.novel_classifier = nn.Linear(256,18,bias=True,device='meta')
        self.novel_classifier.weight = nn.Parameter(weights.to(self.base_proto.device))
        self.novel_classifier.bias = nn.Parameter(bias.to(self.base_proto.device))

    def train(self, mode=True):
        super().train(mode)
        self.classifier.eval()
        return self

    def source_logits(self, features):
        q = features.detach().float()
        with torch.no_grad():
            bases = nn.functional.normalize(self.base_proto,dim=-1)
            projected = (q@bases.t()).unsqueeze(2)*bases.unsqueeze(0)
            return self.classifier(projected.reshape(-1,256)).reshape(len(q),12)

    def forward(self, features):
        q = features.detach().float()
        base_logits = self.source_logits(q)
        if self.feature_space == 'residual':
            with torch.no_grad():
                bases = nn.functional.normalize(self.base_proto,dim=-1)
                q = q - (q@bases.t())@bases
        return torch.cat((base_logits,self.novel_classifier(q)),dim=-1)
