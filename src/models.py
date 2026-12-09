"""CTR models. All are single neural networks (challenge rule for Task 2).

Inputs (dict of tensors, see `make_inputs`):
  hist  (B, L)  history item ids, 0 = padding (left padded)
  item  (B,)    target item id
  likes, views  (B,)  row categorical features
Item side tables (registered buffers, frozen): tags (N, 5), emb (N, 128).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


# ----------------------------------------------------------------------------- helpers
def mlp(dims, dropout=0.0, bn=False, act=nn.ReLU, last_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            if bn:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(act())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ItemTables(nn.Module):
    def __init__(self, tags, emb):
        super().__init__()
        self.register_buffer("tags", tags.long(), persistent=False)
        self.register_buffer("emb", emb.float(), persistent=False)


class FuxiEmbeddingMixin:
    """Regulariser identical in spirit to FuxiCTR: L2 on embedding tables, scaled lambda/2 * ||W||^2 per batch."""

    def reg_loss(self, emb_reg=0.0, net_reg=0.0):
        r = 0.0
        for m in self.modules():
            if isinstance(m, nn.Embedding) and emb_reg:
                r = r + emb_reg / 2 * m.weight.pow(2).sum()
            elif isinstance(m, nn.Linear) and net_reg:
                r = r + net_reg / 2 * m.weight.pow(2).sum()
        return r


# ----------------------------------------------------------------------------- official DIN replica (Task 1 evaluator)
class DINAttention(nn.Module):
    """FuxiCTR DIN_Attention: MLP([q, k, q-k, q*k]) -> score; masked softmax or masked weights."""

    def __init__(self, dim, units=(512, 256), dropout=0.1, use_softmax=True):
        super().__init__()
        self.net = mlp([4 * dim, *units], dropout=dropout, last_act=True)
        self.out = nn.Linear(units[-1], 1)
        self.use_softmax = use_softmax

    def forward(self, q, seq, mask):
        L = seq.size(1)
        qq = q.unsqueeze(1).expand(-1, L, -1)
        x = torch.cat([qq, seq, qq - seq, qq * seq], -1)
        s = self.out(self.net(x)).squeeze(-1)
        if self.use_softmax:
            s = s.masked_fill(mask == 0, torch.finfo(s.dtype).min)
            w = torch.softmax(s, -1) * mask  # rows with empty history -> 0
        else:
            w = s * mask
        return torch.bmm(w.unsqueeze(1), seq).squeeze(1)


class DIN(nn.Module, FuxiEmbeddingMixin):
    """Faithful re-implementation of the challenge baseline (FuxiCTR DIN + MMCTR collator).

    item vector = [Emb(item_id) | MeanPool(Emb(tags)) | Linear(item_emb_d128)]  (3*D)
    output      = MLP([likes, views, target, DIN-pool(history)])
    """

    def __init__(self, tags, emb, embedding_dim=64, dnn_hidden_units=(1024, 512, 256),
                 attention_hidden_units=(512, 256), attention_dropout=0.1, net_dropout=0.1,
                 din_use_softmax=True, batch_norm=True, n_items=91718, n_tags=11740, **_):
        super().__init__()
        D = embedding_dim
        self.t = ItemTables(tags, emb)
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        self.tag_emb = nn.Embedding(n_tags, D, padding_idx=0)
        self.likes_emb = nn.Embedding(11, D)
        self.views_emb = nn.Embedding(11, D)
        self.mm_proj = nn.Linear(emb.shape[1], D, bias=False)  # FuxiCTR 'embedding' type feature
        self.att = DINAttention(3 * D, attention_hidden_units, attention_dropout, din_use_softmax)
        self.dnn = mlp([8 * D, *dnn_hidden_units, 1], dropout=net_dropout, bn=batch_norm)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=1e-4)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def item_vec(self, ids):
        tags = self.t.tags[ids]
        tmask = (tags > 0).float()
        tag = (self.tag_emb(tags) * tmask.unsqueeze(-1)).sum(-2) / tmask.sum(-1, keepdim=True).clamp(min=1)
        return torch.cat([self.item_emb(ids), tag, self.mm_proj(self.t.emb[ids])], -1)

    def forward(self, x):
        mask = (x["hist"] > 0).float()
        seq = self.item_vec(x["hist"])
        tgt = self.item_vec(x["item"])
        pooled = self.att(tgt, seq, mask)
        h = torch.cat([self.likes_emb(x["likes"]), self.views_emb(x["views"]), tgt, pooled], -1)
        return self.dnn(h).squeeze(-1)


# ----------------------------------------------------------------------------- improved models (Task 2)
class ItemEncoder(nn.Module):
    """Richer item representation: id + tags + frozen multimodal embedding through a small MLP + LayerNorm."""

    def __init__(self, tags, emb, D=64, mm_hidden=256, n_items=91718, n_tags=11740, dropout=0.0):
        super().__init__()
        self.t = ItemTables(tags, emb)
        self.item_emb = nn.Embedding(n_items, D, padding_idx=0)
        self.tag_emb = nn.Embedding(n_tags, D, padding_idx=0)
        self.mm = nn.Sequential(nn.LayerNorm(emb.shape[1]), nn.Linear(emb.shape[1], mm_hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(mm_hidden, D))
        self.out_dim = 3 * D
        nn.init.normal_(self.item_emb.weight, std=1e-3)
        nn.init.normal_(self.tag_emb.weight, std=1e-3)

    def forward(self, ids):
        tags = self.t.tags[ids]
        tmask = (tags > 0).float()
        tag = (self.tag_emb(tags) * tmask.unsqueeze(-1)).sum(-2) / tmask.sum(-1, keepdim=True).clamp(min=1)
        return torch.cat([self.item_emb(ids), tag, self.mm(self.t.emb[ids])], -1)

    def raw(self, ids):
        return F.normalize(self.t.emb[ids], dim=-1)


class CrossNetV2(nn.Module):
    def __init__(self, dim, layers=3, low_rank=None):
        super().__init__()
        self.w = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])

    def forward(self, x0):
        x = x0
        for w in self.w:
            x = x0 * w(x) + x
        return x


class SimFeatures(nn.Module):
    """Parameter-free target/history similarities on the frozen multimodal embedding (computed inside the network)."""

    out_dim = 6

    def forward(self, tgt_raw, seq_raw, mask):
        sim = torch.einsum("bd,bld->bl", tgt_raw, seq_raw)
        neg = sim.masked_fill(mask == 0, -2.0)
        n = mask.sum(-1).clamp(min=1)
        mean = (sim * mask).sum(-1) / n
        mx = neg.max(-1).values
        last = sim[:, -1]
        top3 = neg.topk(3, -1).values.clamp(min=-1).mean(-1)
        soft = torch.logsumexp(neg * 10, -1) / 10
        return torch.stack([mean, mx, last, top3, soft, torch.log1p(n) / 4], -1)


class TransformerCTR(nn.Module, FuxiEmbeddingMixin):
    """Sequence model for Task 2.

    1. ItemEncoder for history and target (shared).
    2. Transformer encoder over history (+ learned positions, causal-free, padding masked).
    3. Target-aware pooling: DIN attention over encoded history  +  multi-head target attention.
    4. Similarity statistics between target and history on the frozen multimodal embeddings.
    5. DCNv2 cross network in parallel with a deep MLP, then a logit.
    """

    def __init__(self, tags, emb, embedding_dim=64, n_layers=2, n_heads=4, ff_mult=2, seq_dropout=0.1,
                 dnn_hidden_units=(1024, 512, 256), net_dropout=0.2, cross_layers=3, use_cross=True,
                 use_sim=True, use_transformer=True, use_mha=True, use_din=True, last_k=5, max_len=50,
                 mm_hidden=256, attention_hidden_units=(256, 128), **_):
        super().__init__()
        D = embedding_dim
        self.enc = ItemEncoder(tags, emb, D, mm_hidden)
        H = self.enc.out_dim
        self.likes_emb = nn.Embedding(11, D)
        self.views_emb = nn.Embedding(11, D)
        self.use_transformer, self.use_mha, self.use_din, self.use_sim, self.use_cross = (
            use_transformer, use_mha, use_din, use_sim, use_cross)
        self.last_k = last_k
        if use_transformer:
            self.pos = nn.Parameter(torch.zeros(1, max_len, H))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(H, n_heads, ff_mult * H, seq_dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.tr = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        if use_din:
            self.din = DINAttention(H, attention_hidden_units, 0.1, True)
        if use_mha:
            self.mha = nn.MultiheadAttention(H, n_heads, dropout=seq_dropout, batch_first=True)
        self.sim = SimFeatures() if use_sim else None
        in_dim = 2 * D + H  # likes, views, target
        in_dim += H if use_din else 0
        in_dim += H if use_mha else 0
        in_dim += H  # mean of last-k encoded items
        in_dim += H  # target * mean history (explicit interaction)
        in_dim += SimFeatures.out_dim if use_sim else 0
        self.in_norm = nn.LayerNorm(in_dim)
        self.cross = CrossNetV2(in_dim, cross_layers) if use_cross else None
        self.deep = mlp([in_dim, *dnn_hidden_units], dropout=net_dropout, bn=True, last_act=True)
        self.head = nn.Linear(dnn_hidden_units[-1] + (in_dim if use_cross else 0), 1)

    def forward(self, x):
        hist = x["hist"]
        mask = (hist > 0).float()
        seq = self.enc(hist)
        tgt = self.enc(x["item"])
        if self.use_transformer:
            pad = hist == 0
            all_pad = pad.all(-1, keepdim=True)
            seq = self.tr(seq + self.pos[:, -seq.size(1):], src_key_padding_mask=pad & ~all_pad)
            seq = seq * mask.unsqueeze(-1)
        n = mask.sum(-1, keepdim=True).clamp(min=1)
        mean_hist = seq.sum(1) / n
        feats = [self.likes_emb(x["likes"]), self.views_emb(x["views"]), tgt]
        if self.use_din:
            feats.append(self.din(tgt, seq, mask))
        if self.use_mha:
            o, _ = self.mha(tgt.unsqueeze(1), seq, seq, key_padding_mask=(hist == 0) & ~(hist == 0).all(-1, keepdim=True))
            feats.append(o.squeeze(1))
        k = self.last_k
        lk = mask[:, -k:]
        feats.append((seq[:, -k:] * lk.unsqueeze(-1)).sum(1) / lk.sum(-1, keepdim=True).clamp(min=1))
        feats.append(tgt * mean_hist)
        if self.use_sim:
            feats.append(self.sim(self.enc.raw(x["item"]), self.enc.raw(hist), mask))
        h = self.in_norm(torch.cat(feats, -1))
        out = self.deep(h)
        if self.use_cross:
            out = torch.cat([out, self.cross(h)], -1)
        return self.head(out).squeeze(-1)


class MeanPoolMLP(nn.Module, FuxiEmbeddingMixin):
    """Simplest baseline: mean-pooled history + target + row features -> MLP."""

    def __init__(self, tags, emb, embedding_dim=64, dnn_hidden_units=(512, 256), net_dropout=0.1, **_):
        super().__init__()
        D = embedding_dim
        self.enc = ItemEncoder(tags, emb, D)
        H = self.enc.out_dim
        self.likes_emb = nn.Embedding(11, D)
        self.views_emb = nn.Embedding(11, D)
        self.dnn = mlp([2 * D + 2 * H, *dnn_hidden_units, 1], dropout=net_dropout, bn=True)

    def forward(self, x):
        mask = (x["hist"] > 0).float().unsqueeze(-1)
        seq = self.enc(x["hist"])
        pooled = (seq * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.dnn(torch.cat([self.likes_emb(x["likes"]), self.views_emb(x["views"]), self.enc(x["item"]), pooled], -1)).squeeze(-1)


class DeepFM(nn.Module, FuxiEmbeddingMixin):
    """DeepFM over 6 fields: likes, views, target id, target tags, target mm, mean history."""

    def __init__(self, tags, emb, embedding_dim=64, dnn_hidden_units=(512, 256), net_dropout=0.1, **_):
        super().__init__()
        D = embedding_dim
        self.enc = ItemEncoder(tags, emb, D)
        self.D = D
        self.likes_emb = nn.Embedding(11, D)
        self.views_emb = nn.Embedding(11, D)
        self.hist_proj = nn.Linear(3 * D, D)
        self.dnn = mlp([6 * D, *dnn_hidden_units, 1], dropout=net_dropout, bn=True)

    def forward(self, x):
        mask = (x["hist"] > 0).float().unsqueeze(-1)
        seq = self.enc(x["hist"])
        pooled = self.hist_proj((seq * mask).sum(1) / mask.sum(1).clamp(min=1))
        tgt = self.enc(x["item"]).view(-1, 3, self.D)
        f = torch.cat([self.likes_emb(x["likes"]).unsqueeze(1), self.views_emb(x["views"]).unsqueeze(1), tgt, pooled.unsqueeze(1)], 1)
        fm = 0.5 * (f.sum(1).pow(2) - f.pow(2).sum(1)).sum(-1)
        return fm + self.dnn(f.flatten(1)).squeeze(-1)


MODELS = {"DIN": DIN, "TransformerCTR": TransformerCTR, "MLP": MeanPoolMLP, "DeepFM": DeepFM}


def build_model(model_name, tags, emb, **kw):
    kw = {k: v for k, v in kw.items() if k not in ("name", "model")}
    return MODELS[model_name](tags, emb, **kw)
