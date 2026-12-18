import argparse
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mmkgc.module.model import AdvMixRotatE


def read_triples(path):
    triples = []
    with open(path, "r") as f:
        lines = [x.strip() for x in f if x.strip()]
    for line in lines[1:]:
        h, t, r = map(int, line.split()[:3])
        triples.append((h, r, t))
    return triples


def build_true_sets(all_triples):
    true_tail = {}
    true_head = {}
    for h, r, t in all_triples:
        true_tail.setdefault((h, r), set()).add(t)
        true_head.setdefault((r, t), set()).add(h)
    return true_head, true_tail


def build_relation_path_neighbors(data_path, ent_tot, max_hop=2, max_neighbors=16):
    train_file = os.path.join(data_path, "train2id.txt")
    adjacency = [[] for _ in range(ent_tot)]

    with open(train_file, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in lines[1:]:
        h, t, r = map(int, line.split()[:3])
        if 0 <= h < ent_tot and 0 <= t < ent_tot:
            adjacency[h].append((t, r))
            adjacency[t].append((h, r))

    neighbor_ids = torch.zeros(ent_tot, max_hop, max_neighbors, dtype=torch.long)
    neighbor_mask = torch.zeros(ent_tot, max_hop, max_neighbors, dtype=torch.float)
    neighbor_rels = torch.full((ent_tot, max_hop, max_neighbors, 2), -1, dtype=torch.long)

    for e in range(ent_tot):
        one_hop = []
        seen = {e}

        for n1, r1 in adjacency[e]:
            if n1 == e:
                continue
            one_hop.append((n1, r1, -1))
            seen.add(n1)

        two_hop = []
        two_seen = set()
        for n1, r1 in adjacency[e]:
            for n2, r2 in adjacency[n1]:
                if n2 in seen or n2 == e:
                    continue
                if n2 in two_seen:
                    continue
                two_hop.append((n2, r1, r2))
                two_seen.add(n2)

        for hop, candidates in enumerate([one_hop, two_hop]):
            chosen = candidates[:max_neighbors]
            for j, (nid, r1, r2) in enumerate(chosen):
                neighbor_ids[e, hop, j] = nid
                neighbor_mask[e, hop, j] = 1.0
                neighbor_rels[e, hop, j, 0] = r1
                neighbor_rels[e, hop, j, 1] = r2

    return neighbor_ids, neighbor_mask, neighbor_rels


@torch.no_grad()
def score_tail(model, h, r, ent_tot, device, chunk_size):
    scores = []
    for st in range(0, ent_tot, chunk_size):
        ed = min(st + chunk_size, ent_tot)
        cand = torch.arange(st, ed, dtype=torch.long, device=device)
        data = {
            "batch_h": torch.full((ed - st,), h, dtype=torch.long, device=device),
            "batch_t": cand,
            "batch_r": torch.full((ed - st,), r, dtype=torch.long, device=device),
            "mode": "normal",
        }
        scores.append(model(data).detach().cpu())
    return torch.cat(scores, dim=0)


@torch.no_grad()
def score_head(model, r, t, ent_tot, device, chunk_size):
    scores = []
    for st in range(0, ent_tot, chunk_size):
        ed = min(st + chunk_size, ent_tot)
        cand = torch.arange(st, ed, dtype=torch.long, device=device)
        data = {
            "batch_h": cand,
            "batch_t": torch.full((ed - st,), t, dtype=torch.long, device=device),
            "batch_r": torch.full((ed - st,), r, dtype=torch.long, device=device),
            "mode": "normal",
        }
        scores.append(model(data).detach().cpu())
    return torch.cat(scores, dim=0)


def filtered_topk(scores, forbidden, target, topk):
    scores = scores.clone()

    # filtered evaluation: remove other known true answers, but keep the target itself
    for x in forbidden:
        if x != target and 0 <= x < scores.numel():
            scores[x] = -1e9

    vals, ids = torch.topk(scores, k=min(topk, scores.numel()), largest=True)
    return ids.long(), vals.float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="DB15K")
    parser.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model_type", choices=["rhmcp", "adamf"], default="rhmcp")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--chunk_size", type=int, default=4096)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dim", type=int, default=250)
    parser.add_argument("--margin", type=float, default=12.0)
    args = parser.parse_args()

    data_dir = Path("benchmarks") / args.dataset
    emb_dir = Path("embeddings")

    train_triples = read_triples(data_dir / "train2id.txt")
    valid_triples = read_triples(data_dir / "valid2id.txt")
    test_triples = read_triples(data_dir / "test2id.txt")

    split_map = {
        "train": train_triples,
        "valid": valid_triples,
        "test": test_triples,
    }
    triples = split_map[args.split]

    # For standard filtered evaluation, use all known triples for filtering.
    all_known = train_triples + valid_triples + test_triples
    true_head, true_tail = build_true_sets(all_known)

    img_emb = torch.load(emb_dir / f"{args.dataset}-visual.pth", map_location="cpu")
    text_emb = torch.load(emb_dir / f"{args.dataset}-textual.pth", map_location="cpu")

    ent_tot = img_emb.shape[0]
    rel_tot = max([r for _, r, _ in all_known]) + 1

    print("Building relation-path neighbors...")
    neighbor_ids, neighbor_mask, neighbor_rels = build_relation_path_neighbors(
        data_path=str(data_dir),
        ent_tot=ent_tot,
        max_hop=2,
        max_neighbors=16,
    )

    if args.model_type == "adamf":
        print("Using AdaMF-MAT / AdvMixRotatE model.")
        model = AdvMixRotatE(
            ent_tot=ent_tot,
            rel_tot=rel_tot,
            dim=args.dim,
            margin=args.margin,
            epsilon=2.0,
            img_emb=img_emb,
            text_emb=text_emb,
        )
    else:
        print("Using RHMCPRotatE model.")
        model = RHMCPRotatE(
            ent_tot=ent_tot,
            rel_tot=rel_tot,
            dim=args.dim,
            margin=args.margin,
            epsilon=2.0,
            img_emb=img_emb,
            text_emb=text_emb,
            neighbor_ids=neighbor_ids,
            neighbor_mask=neighbor_mask,
            neighbor_rels=neighbor_rels,
            context_alpha=0.10,
            max_residual_weight=1.00,
        )

    model.load_checkpoint(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    tail_candidates = []
    head_candidates = []

    tail_hit = 0
    head_hit = 0

    print(f"Generating top-{args.topk} candidates for {args.dataset}/{args.split}")
    print("Triples:", len(triples))

    for h, r, t in tqdm(triples):
        tail_scores = score_tail(model, h, r, ent_tot, device, args.chunk_size)
        tail_ids, tail_vals = filtered_topk(
            tail_scores,
            true_tail.get((h, r), set()),
            target=t,
            topk=args.topk,
        )
        if int(t) in set(tail_ids.tolist()):
            tail_hit += 1

        head_scores = score_head(model, r, t, ent_tot, device, args.chunk_size)
        head_ids, head_vals = filtered_topk(
            head_scores,
            true_head.get((r, t), set()),
            target=h,
            topk=args.topk,
        )
        if int(h) in set(head_ids.tolist()):
            head_hit += 1

        tail_candidates.append({
            "h": h, "r": r, "t": t,
            "target": t,
            "candidate_ids": tail_ids,
            "candidate_scores": tail_vals,
        })
        head_candidates.append({
            "h": h, "r": r, "t": t,
            "target": h,
            "candidate_ids": head_ids,
            "candidate_scores": head_vals,
        })

    out = {
        "dataset": args.dataset,
        "split": args.split,
        "topk": args.topk,
        "num_triples": len(triples),
        "tail_oracle_hit_at_k": tail_hit / len(triples),
        "head_oracle_hit_at_k": head_hit / len(triples),
        "average_oracle_hit_at_k": (tail_hit + head_hit) / (2 * len(triples)),
        "tail_candidates": tail_candidates,
        "head_candidates": head_candidates,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)

    print("Saved:", args.out)
    print("Tail oracle Hit@K:", out["tail_oracle_hit_at_k"])
    print("Head oracle Hit@K:", out["head_oracle_hit_at_k"])
    print("Avg oracle Hit@K:", out["average_oracle_hit_at_k"])


if __name__ == "__main__":
    main()
