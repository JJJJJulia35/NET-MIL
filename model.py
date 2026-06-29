# model.py
# Two-branch multi-task MIL:
#   - Branch-G: uses ConvNeXt-Small features -> predicts G1/G2
#   - Branch-CgA: uses EffB3 features      -> predicts CgA neg/pos
#
# Keeps your original single-task AttentionNet intact, and adds a new multitask model.

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attn_Net_Gated(nn.Module):
    """
    Attention Network with Sigmoid Gating (3 fc layers)
    args:
        L: input feature dimension
        D: hidden layer dimension
        dropout: whether to use dropout
        n_classes: number of attention branches
    """

    def __init__(self, L=1024, D=256, dropout=False, p_dropout_atn=0.25, n_classes=1):
        super().__init__()

        att_a = [nn.Linear(L, D), nn.Tanh()]
        att_b = [nn.Linear(L, D), nn.Sigmoid()]

        if dropout:
            att_a.append(nn.Dropout(p_dropout_atn))
            att_b.append(nn.Dropout(p_dropout_atn))

        self.attention_a = nn.Sequential(*att_a)
        self.attention_b = nn.Sequential(*att_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        # x: (N, L)
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)              # (N, D)
        A = self.attention_c(A)   # (N, n_classes)
        return A, x               # A: raw scores, x: features


class AttentionNet(nn.Module):
    """
    Your original single-task AttentionNet (kept unchanged).
    Return: logits, Y_prob, Y_hat, A_raw, M
    """

    def __init__(
        self,
        model_size="small",
        input_feature_size=2048,
        dropout=True,
        p_dropout_fc=0.25,
        p_dropout_atn=0.25,
        n_classes=2,
    ):
        super().__init__()

        size_dict = {
            "micro": [input_feature_size, 384, 128],
            "tiny":  [input_feature_size, 384, 256],
            "small": [input_feature_size, 512, 256],
            "big":   [input_feature_size, 512, 384],
        }
        size = size_dict[model_size]

        fc = [nn.Linear(size[0], size[1]), nn.ReLU(inplace=True)]
        if dropout:
            fc.append(nn.Dropout(p_dropout_fc))

        fc.append(
            Attn_Net_Gated(
                L=size[1],
                D=size[2],
                dropout=dropout,
                p_dropout_atn=p_dropout_atn,
                n_classes=n_classes,
            )
        )
        self.attention_net = nn.Sequential(*fc)

        self.classifiers = nn.ModuleList([nn.Linear(size[1], 1) for _ in range(n_classes)])
        self.n_classes = n_classes

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, h):
        # A_: (N, n_classes), h: (N, size[1])
        A_, h = self.attention_net(h)
        A_raw = torch.transpose(A_, 1, 0)       # (n_classes, N)
        A = F.softmax(A_raw, dim=1)             # (n_classes, N)
        M = torch.mm(A, h)                      # (n_classes, size[1])

        logits = torch.empty(1, self.n_classes, dtype=torch.float32, device=h.device)
        for c in range(self.n_classes):
            logits[0, c] = self.classifiers[c](M[c])

        Y_hat = torch.topk(logits, 1, dim=1)[1]   # (1,1)
        Y_prob = F.softmax(logits, dim=1)         # (1, n_classes)

        return logits, Y_prob, Y_hat, A_raw, M


# =============================================================================
# Multi-task two-branch MIL (task-specific features)
# =============================================================================
class MILBranch(nn.Module):
    """
    One MIL branch:
      input feats (N, Din) -> FC -> gated attn (single) -> bag embedding (1, Demb) -> head logits (1, C)
    Returns: logits, prob, hat, A_raw(1,N), M(1,Demb)
    """

    def __init__(
        self,
        model_size="small",
        input_feature_size=768,
        dropout=True,
        p_dropout_fc=0.5,
        p_dropout_atn=0.25,
        n_classes=2,
    ):
        super().__init__()

        size_dict = {
            "micro": [input_feature_size, 384, 128],
            "tiny":  [input_feature_size, 384, 256],
            "small": [input_feature_size, 512, 256],
            "big":   [input_feature_size, 512, 384],
        }
        size = size_dict[model_size]
        self.embed_dim = size[1]
        self.n_classes = n_classes

        fc = [nn.Linear(size[0], size[1]), nn.ReLU(inplace=True)]
        if dropout:
            fc.append(nn.Dropout(p_dropout_fc))

        fc.append(
            Attn_Net_Gated(
                L=size[1],
                D=size[2],
                dropout=dropout,
                p_dropout_atn=p_dropout_atn,
                n_classes=1,  # single attention branch
            )
        )
        self.attention_net = nn.Sequential(*fc)
        self.head = nn.Linear(self.embed_dim, n_classes)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, h):
        # h: (N, Din)
        A_, h_proj = self.attention_net(h)  # A_: (N,1), h_proj: (N, Demb)
        A_raw = torch.transpose(A_, 1, 0)   # (1,N)
        A = F.softmax(A_raw, dim=1)         # (1,N)
        M = torch.mm(A, h_proj)             # (1, Demb)

        logits = self.head(M)               # (1,C)
        prob = F.softmax(logits, dim=1)     # (1,C)
        hat = torch.topk(logits, 1, dim=1)[1]  # (1,1)
        return logits, prob, hat, A_raw, M


class MultiTaskTwoBranchMIL(nn.Module):
    def __init__(
        self,
        model_size="small",
        input_feature_size_g=768,
        input_feature_size_c=384,      # Kept for backward compatibility
        input_feature_size_cga=None,   # Added for backward compatibility with the old argument name
        dropout=True,
        p_dropout_fc=0.5,
        p_dropout_atn=0.25,
        n_classes_g=2,
        n_classes_c=2,
    ):
        super().__init__()

        # Compatibility: if input_feature_size_cga is provided, override input_feature_size_c
        if input_feature_size_cga is not None:
            input_feature_size_c = input_feature_size_cga

        self.branch_g = MILBranch(
            model_size=model_size,
            input_feature_size=input_feature_size_g,
            dropout=dropout,
            p_dropout_fc=p_dropout_fc,
            p_dropout_atn=p_dropout_atn,
            n_classes=n_classes_g,
        )
        self.branch_c = MILBranch(
            model_size=model_size,
            input_feature_size=input_feature_size_c,
            dropout=dropout,
            p_dropout_fc=p_dropout_fc,
            p_dropout_atn=p_dropout_atn,
            n_classes=n_classes_c,
        )


    def forward(self, h_g, h_c):
        logits_g, prob_g, hat_g, Araw_g, M_g = self.branch_g(h_g)
        logits_c, prob_c, hat_c, Araw_c, M_c = self.branch_c(h_c)
        return logits_g, prob_g, hat_g, logits_c, prob_c, hat_c, (Araw_g, Araw_c), (M_g, M_c)

