"""RSG-FR 召回模型 | 多模态编码 → DCI → RA → RotatE。

阅读顺序：forward → _entity_modalities → _dual_evidence → _relation_attention → _calc。
同一个编码器分别处理头、尾实体。Top-K 筛选和 HMPR 在本文件之外。
保留原工程的 Model 基类、参数名和初始化顺序，方便核对已有权重。
DIRF_DIM 只设置 DCI 的交互维度 g，默认 200。若主实验指定了 400，请沿用。
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .Model import Model


class AdvMixRotatE(Model):
    def __init__(self, ent_tot, rel_tot, dim=100, margin=6.0, epsilon=2.0,
                 img_emb=None, text_emb=None, tokens=None):
        super().__init__(ent_tot, rel_tot)
        # tokens 仅接收旧构造器的参数，不创建任何额外层。
        if img_emb is None or text_emb is None:
            raise ValueError("需要传入图像和文本特征矩阵")
        self.epsilon = epsilon
        self.dim_e, self.dim_r = 2 * dim, dim
        self.img_dim, self.text_dim = img_emb.shape[1], text_emb.shape[1]
        g = self.dirf_dim = int(os.environ.get("DIRF_DIM", "200"))
        if g <= 0:
            raise ValueError("DIRF_DIM 必须为正整数")

        # 结构与关系查表。图像和文本均从预训练特征初始化，允许微调。
        self.ent_embeddings = nn.Embedding(self.ent_tot, self.dim_e)
        self.rel_embeddings = nn.Embedding(self.rel_tot, self.dim_r)
        self.ent_embedding_range = nn.Parameter(
            torch.Tensor([(margin + epsilon) / self.dim_e]), requires_grad=False
        )
        self.img_proj = nn.Linear(self.img_dim, self.dim_e)
        self.img_embeddings = nn.Embedding.from_pretrained(img_emb, freeze=False)
        self.text_proj = nn.Linear(self.text_dim, self.dim_e)
        self.text_embeddings = nn.Embedding.from_pretrained(text_emb, freeze=False)

        # RA 的参数先初始化以保持原随机数顺序。实际前向先执行 DCI。
        self.rel_query = nn.Linear(self.dim_r, self.dim_e, bias=False)
        self.modal_key = nn.Linear(self.dim_e, self.dim_e, bias=False)
        self.rel_attn_score = nn.Linear(self.dim_e, 1, bias=False)
        bound = self.ent_embedding_range.item()
        nn.init.uniform_(self.ent_embeddings.weight, -bound, bound)
        self.rel_embedding_range = nn.Parameter(
            torch.Tensor([(margin + epsilon) / self.dim_r]), requires_grad=False
        )
        bound = self.rel_embedding_range.item()
        nn.init.uniform_(self.rel_embeddings.weight, -bound, bound)
        self.margin = nn.Parameter(torch.Tensor([margin]), requires_grad=False)

        # DCI 的参数沿用旧权重文件中的 dirf_ 前缀。
        with torch.random.fork_rng(devices=[]):
            self.dirf_img_proj = nn.Linear(self.dim_e, g, bias=False)
            self.dirf_text_proj = nn.Linear(self.dim_e, g, bias=False)
            self.dirf_common = nn.Linear(g, g)
            self.dirf_diff = nn.Linear(g, g)
            self.dirf_gate = nn.Linear(2 * g, 4)
            self.dirf_img_out = nn.Linear(g, self.dim_e, bias=False)
            self.dirf_text_out = nn.Linear(g, self.dim_e, bias=False)
            # 两条残差支路从零开始，初始增强量为零。
            nn.init.zeros_(self.dirf_img_out.weight)
            nn.init.zeros_(self.dirf_text_out.weight)

    def forward(self, data):
        """头尾共享参数。关系 r 同时用于 RA 和 RotatE。分数越大越好。"""
        r = self.rel_embeddings(data["batch_r"])
        h = self.get_joint_embeddings(*self._entity_modalities(data["batch_h"]), r)
        t = self.get_joint_embeddings(*self._entity_modalities(data["batch_t"]), r)
        return self.margin - self._calc(h, t, r, data["mode"])

    def _entity_modalities(self, ids):
        """1. 编码得到结构、图像、文本表示，每种均为 [N, 2*dim]。"""
        es = self.ent_embeddings(ids)
        ev = self.img_proj(self.img_embeddings(ids))
        et = self.text_proj(self.text_embeddings(ids))
        return es, ev, et

    def _dual_evidence(self, ev, et):
        """2. DCI 只用同一实体的图像和文本，分别输出增强后的图像和文本。"""
        shape = (self.dirf_dim,)
        v = torch.tanh(F.layer_norm(self.dirf_img_proj(ev), shape))
        t = torch.tanh(F.layer_norm(self.dirf_text_proj(et), shape))

        # 两条并行证据。逐元素乘积表示关联，绝对差表示差异。
        c = torch.tanh(self.dirf_common(v * t))
        d = torch.tanh(self.dirf_diff((v - t).abs()))

        # 同一个线性层生成四个标量，每个实体一组，互不做 softmax 归一化。
        gates = torch.sigmoid(self.dirf_gate(torch.cat((c, d), dim=-1)))
        gic, gid, gtc, gtd = torch.chunk(gates, 4, dim=-1)
        ev_plus = ev + self.dirf_img_out(gic * c + gid * d)
        et_plus = et + self.dirf_text_out(gtc * c + gtd * d)
        return ev_plus, et_plus

    def _relation_attention(self, es, ev_plus, et_plus, r):
        """3. RA 用关系作查询，对结构、增强图像、增强文本做加性注意力。"""
        modalities = torch.stack((es, ev_plus, et_plus), dim=1)
        q = self._match_relation_batch(self.rel_query(r), es.shape[0])
        keys = self.modal_key(modalities)
        scores = self.rel_attn_score(torch.tanh(keys + q.unsqueeze(1))).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)  # [N, 3]，每行和为 1
        fused = torch.sum(weights.unsqueeze(-1) * modalities, dim=1)
        return fused, weights, modalities

    def _relation_fusion(self, es, ev, et, r, role=None):
        # role 仅兼容旧调用。头尾实体始终执行相同的两步。
        ev_plus, et_plus = self._dual_evidence(ev, et)
        return self._relation_attention(es, ev_plus, et_plus, r)

    def get_joint_embeddings(self, es, ev, et, r, role=None):
        fused, _, _ = self._relation_fusion(es, ev, et, r, role)
        return fused

    def _calc(self, h, t, r, mode):
        """4. RotatE 距离。head_batch 是预测方向，头尾共用同一个模型。"""
        re_h, im_h = torch.chunk(h, 2, dim=-1)
        re_t, im_t = torch.chunk(t, 2, dim=-1)
        phase = r / (self.rel_embedding_range.item() / self.pi_const)
        re_r, im_r = torch.cos(phase), torch.sin(phase)
        batch_size = re_r.shape[0]

        def as_batch(x):
            return x.view(-1, batch_size, x.shape[-1]).permute(1, 0, 2)

        re_h, im_h = as_batch(re_h), as_batch(im_h)
        re_t, im_t = as_batch(re_t), as_batch(im_t)
        re_r, im_r = as_batch(re_r), as_batch(im_r)
        if mode == "head_batch":
            real = re_r * re_t + im_r * im_t - re_h
            imag = re_r * im_t - im_r * re_t - im_h
        else:
            real = re_h * re_r - im_h * im_r - re_t
            imag = re_h * im_r + im_h * re_r - im_t
        delta = torch.stack((real, imag), dim=0)
        return delta.norm(dim=0).sum(dim=-1).permute(1, 0).flatten()

    def _match_relation_batch(self, r, batch_size):
        """在负采样和候选打分时，按原顺序对齐关系与实体批次。"""
        if r.shape[0] == batch_size:
            return r
        if r.shape[0] == 1:
            return r.expand(batch_size, -1)
        if batch_size % r.shape[0] == 0:
            return r.repeat(batch_size // r.shape[0], 1)
        raise RuntimeError("关系批次和实体批次无法对齐")

    def get_attention(self, es, ev, et, r, role=None):
        _, weights, _ = self._relation_fusion(es, ev, et, r, role)
        return {"relation_attention": weights, "weights": weights}

    def get_batch_ent_embs(self, data):
        return self.ent_embeddings(data)

    def predict(self, data):
        # 原评估接口按从小到大排序，取 forward 得分的相反数。
        return (-self.forward(data)).detach().cpu().numpy()

    def regularization(self, data):
        h = self.ent_embeddings(data["batch_h"])
        t = self.ent_embeddings(data["batch_t"])
        r = self.rel_embeddings(data["batch_r"])
        return (torch.mean(h ** 2) + torch.mean(t ** 2) + torch.mean(r ** 2)) / 3
