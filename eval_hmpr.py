import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from tqdm import tqdm

from train_backbone_feature_reranker import (
    load_backbone_embeddings,
    load_pack,
    BackboneFeatureReranker,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_train_triples(dataset):
    path = Path("benchmarks") / dataset / "train2id.txt"
    with open(path, "r") as f:
        lines = [x.strip() for x in f if x.strip()]
    triples = []
    for line in lines[1:]:
        h, t, r = map(int, line.split()[:3])
        triples.append((h, t, r))
    return triples


def build_memory_and_prototypes(dataset, ent_w, rel_tot):
    ent_norm = F.normalize(ent_w.float(), dim=1)

    head_sum = torch.zeros(rel_tot, ent_norm.shape[1])
    tail_sum = torch.zeros(rel_tot, ent_norm.shape[1])
    head_cnt = torch.zeros(rel_tot)
    tail_cnt = torch.zeros(rel_tot)

    tail_anchors = [[] for _ in range(rel_tot)]
    tail_targets = [[] for _ in range(rel_tot)]
    head_anchors = [[] for _ in range(rel_tot)]
    head_targets = [[] for _ in range(rel_tot)]

    for h, t, r in read_train_triples(dataset):
        if r >= rel_tot:
            continue

        head_sum[r] += ent_norm[h]
        tail_sum[r] += ent_norm[t]
        head_cnt[r] += 1
        tail_cnt[r] += 1

        tail_anchors[r].append(h)
        tail_targets[r].append(t)
        head_anchors[r].append(t)
        head_targets[r].append(h)

    head_proto = F.normalize(head_sum / head_cnt.clamp_min(1).unsqueeze(1), dim=1)
    tail_proto = F.normalize(tail_sum / tail_cnt.clamp_min(1).unsqueeze(1), dim=1)

    memory = {"tail": {}, "head": {}}
    for r in range(rel_tot):
        if tail_anchors[r]:
            a = torch.tensor(tail_anchors[r], dtype=torch.long)
            y = torch.tensor(tail_targets[r], dtype=torch.long)
            memory["tail"][r] = {"anchor_emb": ent_norm[a], "target_ids": y}
        if head_anchors[r]:
            a = torch.tensor(head_anchors[r], dtype=torch.long)
            y = torch.tensor(head_targets[r], dtype=torch.long)
            memory["head"][r] = {"anchor_emb": ent_norm[a], "target_ids": y}

    print("prototype relations:", int((head_cnt > 0).sum().item()), int((tail_cnt > 0).sum().item()))
    print("memory relations:", len(memory["head"]), len(memory["tail"]))
    return ent_norm, head_proto, tail_proto, memory


@torch.no_grad()
def memory_score(row, direction, ent_norm, memory, top_m=64, temp=0.2):
    cand_ids = row["candidate_ids"].long()
    r = int(row["r"])
    anchor = int(row["h"]) if direction == "tail" else int(row["t"])

    mem = memory[direction].get(r)
    if mem is None:
        return torch.zeros(cand_ids.numel())

    anchor_embs = mem["anchor_emb"]
    target_ids = mem["target_ids"]

    q = ent_norm[anchor]
    sims = anchor_embs @ q

    m = min(top_m, sims.numel())
    vals, idx = torch.topk(sims, k=m)

    retrieved_targets = target_ids[idx]
    weights = torch.softmax(vals / temp, dim=0)

    target_embs = ent_norm[retrieved_targets]
    proto = (weights.unsqueeze(1) * target_embs).sum(dim=0)
    proto = F.normalize(proto, dim=0)

    score = ent_norm[cand_ids] @ proto
    return (score - score.mean()) / (score.std() + 1e-6)


@torch.no_grad()
def proto_score(row, direction, ent_norm, head_proto, tail_proto):
    cand_ids = row["candidate_ids"].long()
    r = int(row["r"])
    proto = tail_proto[r] if direction == "tail" else head_proto[r]
    score = ent_norm[cand_ids] @ proto
    return (score - score.mean()) / (score.std() + 1e-6)


@torch.no_grad()
def compute_cache(model, rows, direction, ent_norm, head_proto, tail_proto, memory, top_m, temp):
    cache = []

    for row in tqdm(rows, desc=f"cache {direction}"):
        cand_ids = row["candidate_ids"].long()
        scores = row["candidate_scores"].float()
        target = int(row["target"])
        r = int(row["r"])
        k = cand_ids.numel()
        anchor = int(row["h"]) if direction == "tail" else int(row["t"])

        batch = {
            "relation": torch.tensor([r], dtype=torch.long, device=DEVICE),
            "anchor": torch.tensor([anchor], dtype=torch.long, device=DEVICE),
            "candidate_ids": cand_ids.unsqueeze(0).to(DEVICE),
            "scores": scores.unsqueeze(0).to(DEVICE),
            "ranks": torch.arange(k, dtype=torch.float, device=DEVICE).unsqueeze(0),
        }

        correction = model(batch).squeeze(0).detach().cpu()
        mem = memory_score(row, direction, ent_norm, memory, top_m=top_m, temp=temp)
        proto = proto_score(row, direction, ent_norm, head_proto, tail_proto)

        pos = (cand_ids == target).nonzero(as_tuple=False)
        pos_idx = None if pos.numel() == 0 else int(pos[0].item())

        cache.append({
            "r": r,
            "scores": scores,
            "corr": correction,
            "mem": mem,
            "proto": proto,
            "pos_idx": pos_idx,
            "k": k,
        })

    return cache


def rank_item(item, combo):
    lam, beta_mem, beta_proto = combo
    pos_idx = item["pos_idx"]
    if pos_idx is None:
        return item["k"] + 1

    final = item["scores"] + lam * item["corr"] + beta_mem * item["mem"] + beta_proto * item["proto"]
    target_score = final[pos_idx]
    return int((final > target_score).sum().item()) + 1


def metric_from_ranks(ranks):
    n = len(ranks)
    return {
        "MRR": sum(1.0 / r for r in ranks) / n,
        "Hit@1": sum(r <= 1 for r in ranks) / n,
        "Hit@3": sum(r <= 3 for r in ranks) / n,
        "Hit@10": sum(r <= 10 for r in ranks) / n,
    }


def select_combos(cache, min_count):
    lambdas = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
    mem_betas = [-4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
    proto_betas = [-4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]

    # Stage 1: lambda + memory, no prototype
    stage1 = [(l, bm, 0.0) for l in lambdas for bm in mem_betas]
    scores = []

    for combo in tqdm(stage1, desc="stage1 global sweep"):
        ranks = [rank_item(x, combo) for x in cache]
        m = metric_from_ranks(ranks)
        scores.append((m["MRR"], combo, m))

    scores.sort(reverse=True, key=lambda x: x[0])
    top_stage1 = [x[1] for x in scores[:8]]
    print("Top stage1:", scores[:3])

    # Stage 2: add prototype beta around best memory combos
    stage2 = []
    for l, bm, _ in top_stage1:
        for bp in proto_betas:
            stage2.append((l, bm, bp))

    global_scores = []
    rel_ranks = {combo: defaultdict(list) for combo in stage2}

    for combo in tqdm(stage2, desc="stage2 prototype sweep"):
        ranks = []
        for x in cache:
            rank = rank_item(x, combo)
            ranks.append(rank)
            rel_ranks[combo][x["r"]].append(rank)
        m = metric_from_ranks(ranks)
        global_scores.append((m["MRR"], combo, m))

    global_scores.sort(reverse=True, key=lambda x: x[0])
    global_combo = global_scores[0][1]
    global_metric = global_scores[0][2]
    print("Global best:", global_combo, global_metric)

    all_rels = set(x["r"] for x in cache)
    rel_to_combo = {}

    for r in all_rels:
        count = sum(1 for x in cache if x["r"] == r)
        if count < min_count:
            rel_to_combo[r] = global_combo
            continue

        best_combo = global_combo
        best_mrr = -1.0
        for combo in stage2:
            ranks = rel_ranks[combo].get(r, [])
            if len(ranks) < min_count:
                continue
            mrr = metric_from_ranks(ranks)["MRR"]
            if mrr > best_mrr:
                best_mrr = mrr
                best_combo = combo

        rel_to_combo[r] = best_combo

    return global_combo, global_metric, rel_to_combo


def eval_cache(cache, global_combo, rel_to_combo):
    ranks = []
    usage = defaultdict(int)

    for x in cache:
        combo = rel_to_combo.get(x["r"], global_combo)
        usage[combo] += 1
        ranks.append(rank_item(x, combo))

    metric = metric_from_ranks(ranks)
    return metric, usage


def avg_metrics(a, b):
    return {k: (a[k] + b[k]) / 2.0 for k in ["MRR", "Hit@1", "Hit@3", "Hit@10"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--backbone_ckpt", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--result", default="results/reranker_v12_hybrid_fusion_results.tsv")
    parser.add_argument("--min_count", type=int, default=20)
    parser.add_argument("--top_m", type=int, default=64)
    parser.add_argument("--temp", type=float, default=0.2)
    args = parser.parse_args()

    ent_w, rel_w = load_backbone_embeddings(args.backbone_ckpt)
    rel_tot = rel_w.shape[0]
    ent_norm, head_proto, tail_proto, memory = build_memory_and_prototypes(args.dataset, ent_w, rel_tot)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    tail_model = BackboneFeatureReranker(ent_w, rel_w).to(DEVICE)
    head_model = BackboneFeatureReranker(ent_w, rel_w).to(DEVICE)
    tail_model.load_state_dict(ckpt["tail_model"])
    head_model.load_state_dict(ckpt["head_model"])
    tail_model.eval()
    head_model.eval()

    valid_pack = load_pack(args.valid)
    test_pack = load_pack(args.test)

    valid_tail = compute_cache(tail_model, valid_pack["tail_candidates"], "tail", ent_norm, head_proto, tail_proto, memory, args.top_m, args.temp)
    valid_head = compute_cache(head_model, valid_pack["head_candidates"], "head", ent_norm, head_proto, tail_proto, memory, args.top_m, args.temp)

    print("\nSelecting tail combos...")
    tail_global, tail_valid_metric, tail_rel = select_combos(valid_tail, args.min_count)

    print("\nSelecting head combos...")
    head_global, head_valid_metric, head_rel = select_combos(valid_head, args.min_count)

    test_tail_cache = compute_cache(tail_model, test_pack["tail_candidates"], "tail", ent_norm, head_proto, tail_proto, memory, args.top_m, args.temp)
    test_head_cache = compute_cache(head_model, test_pack["head_candidates"], "head", ent_norm, head_proto, tail_proto, memory, args.top_m, args.temp)

    test_tail, tail_usage = eval_cache(test_tail_cache, tail_global, tail_rel)
    test_head, head_usage = eval_cache(test_head_cache, head_global, head_rel)
    final = avg_metrics(test_tail, test_head)

    print("\nSelected tail global:", tail_global, tail_valid_metric)
    print("Selected head global:", head_global, head_valid_metric)
    print("test tail:", test_tail)
    print("test head:", test_head)
    print("Final test metrics:", final)

    Path(args.result).parent.mkdir(exist_ok=True)
    with open(args.result, "a") as f:
        f.write(
            f"{args.dataset}\tRerankerV12HybridFusion\t"
            f"{final['MRR']:.6f}\t"
            f"{final['Hit@10']:.6f}\t"
            f"{final['Hit@3']:.6f}\t"
            f"{final['Hit@1']:.6f}\t"
            f"tail_global={tail_global}\t"
            f"head_global={head_global}\t"
            f"min_count={args.min_count}\t"
            f"top_m={args.top_m}\t"
            f"temp={args.temp}\n"
        )


if __name__ == "__main__":
    main()
