import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_pack(path):
    print("Loading", path)
    return torch.load(path, map_location="cpu")


def find_weight(state_dict, suffix):
    for k, v in state_dict.items():
        if k == suffix or k.endswith("." + suffix):
            return v
    raise KeyError(f"Could not find {suffix} in checkpoint keys.")


def load_backbone_embeddings(path):
    print("Loading backbone checkpoint:", path)
    sd = torch.load(path, map_location="cpu")

    ent_w = find_weight(sd, "ent_embeddings.weight").float()
    rel_w = find_weight(sd, "rel_embeddings.weight").float()

    print("ent_embeddings:", tuple(ent_w.shape))
    print("rel_embeddings:", tuple(rel_w.shape))

    return ent_w, rel_w


class DirectionDataset(torch.utils.data.Dataset):
    def __init__(self, pack, direction):
        assert direction in ["tail", "head"]
        self.direction = direction
        self.items = []

        for row in pack[f"{direction}_candidates"]:
            cand_ids = row["candidate_ids"].long()
            scores = row["candidate_scores"].float()
            target = int(row["target"])

            pos = (cand_ids == target).nonzero(as_tuple=False)
            if pos.numel() == 0:
                continue

            pos_idx = int(pos[0].item())
            anchor = int(row["h"]) if direction == "tail" else int(row["t"])

            self.items.append({
                "relation": int(row["r"]),
                "anchor": anchor,
                "candidate_ids": cand_ids,
                "scores": scores,
                "pos_idx": pos_idx,
            })

        print(f"{direction} usable queries:", len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        k = item["candidate_ids"].numel()

        return {
            "relation": torch.tensor(item["relation"], dtype=torch.long),
            "anchor": torch.tensor(item["anchor"], dtype=torch.long),
            "candidate_ids": item["candidate_ids"],
            "scores": item["scores"],
            "ranks": torch.arange(k, dtype=torch.float),
            "pos_idx": torch.tensor(item["pos_idx"], dtype=torch.long),
        }


def collate(batch):
    return {
        "relation": torch.stack([b["relation"] for b in batch]),
        "anchor": torch.stack([b["anchor"] for b in batch]),
        "candidate_ids": torch.stack([b["candidate_ids"] for b in batch]),
        "scores": torch.stack([b["scores"] for b in batch]),
        "ranks": torch.stack([b["ranks"] for b in batch]),
        "pos_idx": torch.stack([b["pos_idx"] for b in batch]),
    }


class BackboneFeatureReranker(nn.Module):
    def __init__(self, ent_w, rel_w, proj_dim=128, hidden=384):
        super().__init__()

        self.ent_emb = nn.Embedding.from_pretrained(ent_w, freeze=True)
        self.rel_emb = nn.Embedding.from_pretrained(rel_w, freeze=True)

        ent_dim = ent_w.shape[1]
        rel_dim = rel_w.shape[1]

        self.ent_proj = nn.Linear(ent_dim, proj_dim)
        self.rel_proj = nn.Linear(rel_dim, proj_dim)

        # anchor, candidate, abs diff, product, relation, numeric features
        in_dim = proj_dim * 5 + 7

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, 1),
        )

        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        relation = batch["relation"]            # [B]
        anchor = batch["anchor"]                # [B]
        candidate_ids = batch["candidate_ids"]  # [B, K]
        scores = batch["scores"]                # [B, K]
        ranks = batch["ranks"]                  # [B, K]

        bsz, k = candidate_ids.shape

        anchor_e = self.ent_proj(self.ent_emb(anchor)).unsqueeze(1).expand(-1, k, -1)
        cand_e = self.ent_proj(self.ent_emb(candidate_ids))
        rel_e = self.rel_proj(self.rel_emb(relation)).unsqueeze(1).expand(-1, k, -1)

        diff_e = torch.abs(anchor_e - cand_e)
        prod_e = anchor_e * cand_e

        score_z = (scores - scores.mean(dim=1, keepdim=True)) / (scores.std(dim=1, keepdim=True) + 1e-6)
        score_abs = scores / (scores.abs().mean(dim=1, keepdim=True) + 1e-6)
        rank_norm = ranks / max(k, 1)
        log_rank = torch.log1p(ranks) / torch.log(torch.tensor(float(k + 1), device=ranks.device))

        gap_top1 = scores[:, :1] - scores
        gap_top5 = scores[:, :5].mean(dim=1, keepdim=True) - scores
        gap_top10 = scores[:, :10].mean(dim=1, keepdim=True) - scores

        numeric = torch.stack([
            score_z,
            score_abs,
            rank_norm,
            log_rank,
            gap_top1,
            gap_top5,
            gap_top10,
        ], dim=-1)

        x = torch.cat([anchor_e, cand_e, diff_e, prod_e, rel_e, numeric], dim=-1)
        raw = self.mlp(x).squeeze(-1)

        # bounded correction, final strength selected by valid lambda sweep
        correction = self.scale * torch.tanh(raw)
        return correction


def train_direction(model, dataset, epochs, batch_size, lr, hard_weight, correction_reg):
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-5,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"train {dataset.direction} epoch {epoch}"):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            correction = model(batch)
            final_score = batch["scores"] + correction

            loss_vec = F.cross_entropy(final_score, batch["pos_idx"], reduction="none")

            pos_rank = batch["pos_idx"].float()
            weights = 1.0 + hard_weight * torch.clamp(pos_rank / 100.0, max=1.0)

            loss = (loss_vec * weights).mean()
            loss = loss + correction_reg * correction.pow(2).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            total_loss += float(loss.item())

        print(f"{dataset.direction} epoch {epoch} loss: {total_loss / max(1, len(loader)):.6f}")


@torch.no_grad()
def evaluate_direction(model, rows, direction, lam):
    model.eval()

    mrr = 0.0
    hit1 = 0
    hit3 = 0
    hit10 = 0
    total = 0

    for row in tqdm(rows, desc=f"eval {direction} lam={lam}"):
        cand_ids = row["candidate_ids"].long()
        scores = row["candidate_scores"].float()
        target = int(row["target"])
        k = cand_ids.numel()

        anchor = int(row["h"]) if direction == "tail" else int(row["t"])

        if lam == 0.0:
            final_score = scores
        else:
            batch = {
                "relation": torch.tensor([int(row["r"])], dtype=torch.long, device=DEVICE),
                "anchor": torch.tensor([anchor], dtype=torch.long, device=DEVICE),
                "candidate_ids": cand_ids.unsqueeze(0).to(DEVICE),
                "scores": scores.unsqueeze(0).to(DEVICE),
                "ranks": torch.arange(k, dtype=torch.float, device=DEVICE).unsqueeze(0),
            }

            correction = model(batch).squeeze(0).detach().cpu()
            final_score = scores + lam * correction

        order = torch.argsort(final_score, descending=True)
        ranked_ids = cand_ids[order]

        pos = (ranked_ids == target).nonzero(as_tuple=False)
        rank = k + 1 if pos.numel() == 0 else int(pos[0].item()) + 1

        mrr += 1.0 / rank
        hit1 += int(rank <= 1)
        hit3 += int(rank <= 3)
        hit10 += int(rank <= 10)
        total += 1

    return {
        "MRR": mrr / total,
        "Hit@1": hit1 / total,
        "Hit@3": hit3 / total,
        "Hit@10": hit10 / total,
    }


def avg_metrics(a, b):
    return {
        k: (a[k] + b[k]) / 2.0
        for k in ["MRR", "Hit@1", "Hit@3", "Hit@10"]
    }


def sweep_lambda(model, rows, direction, lambdas):
    best_lam = None
    best_m = None

    for lam in lambdas:
        m = evaluate_direction(model, rows, direction, lam)
        print(f"{direction} lambda={lam} metrics={m}")

        if best_m is None or m["MRR"] > best_m["MRR"]:
            best_lam = lam
            best_m = m

    return best_lam, best_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone_ckpt", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--save", required=True)
    parser.add_argument("--result", default="results/reranker_v5_backbone_features_results.tsv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hard_weight", type=float, default=1.5)
    parser.add_argument("--correction_reg", type=float, default=1e-4)
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)

    ent_w, rel_w = load_backbone_embeddings(args.backbone_ckpt)

    train_pack = load_pack(args.train)
    valid_pack = load_pack(args.valid)
    test_pack = load_pack(args.test)

    tail_train = DirectionDataset(train_pack, "tail")
    head_train = DirectionDataset(train_pack, "head")

    tail_model = BackboneFeatureReranker(ent_w, rel_w).to(DEVICE)
    head_model = BackboneFeatureReranker(ent_w, rel_w).to(DEVICE)

    print("Training tail v5...")
    train_direction(
        tail_model,
        tail_train,
        args.epochs,
        args.batch_size,
        args.lr,
        args.hard_weight,
        args.correction_reg,
    )

    print("Training head v5...")
    train_direction(
        head_model,
        head_train,
        args.epochs,
        args.batch_size,
        args.lr,
        args.hard_weight,
        args.correction_reg,
    )

    lambdas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    print("Sweeping tail lambda on valid...")
    lam_tail, valid_tail = sweep_lambda(tail_model, valid_pack["tail_candidates"], "tail", lambdas)

    print("Sweeping head lambda on valid...")
    lam_head, valid_head = sweep_lambda(head_model, valid_pack["head_candidates"], "head", lambdas)

    valid_avg = avg_metrics(valid_tail, valid_head)

    print("Selected lambda_tail:", lam_tail)
    print("Selected lambda_head:", lam_head)
    print("valid tail:", valid_tail)
    print("valid head:", valid_head)
    print("valid avg:", valid_avg)

    Path(args.save).parent.mkdir(exist_ok=True)
    torch.save({
        "dataset": args.dataset,
        "tail_model": tail_model.state_dict(),
        "head_model": head_model.state_dict(),
        "lambda_tail": lam_tail,
        "lambda_head": lam_head,
        "backbone_ckpt": args.backbone_ckpt,
    }, args.save)

    print("Saved checkpoint:", args.save)

    print("Evaluating test...")
    test_tail = evaluate_direction(tail_model, test_pack["tail_candidates"], "tail", lam_tail)
    test_head = evaluate_direction(head_model, test_pack["head_candidates"], "head", lam_head)
    test_avg = avg_metrics(test_tail, test_head)

    print("test tail metrics:", test_tail)
    print("test head metrics:", test_head)
    print("Final test metrics:", test_avg)

    Path(args.result).parent.mkdir(exist_ok=True)
    with open(args.result, "a") as f:
        f.write(
            f"{args.dataset}\tRerankerV5BackboneFeatures\t"
            f"{test_avg['MRR']:.6f}\t"
            f"{test_avg['Hit@10']:.6f}\t"
            f"{test_avg['Hit@3']:.6f}\t"
            f"{test_avg['Hit@1']:.6f}\t"
            f"lambda_tail={lam_tail}\t"
            f"lambda_head={lam_head}\t"
            f"backbone={args.backbone_ckpt}\n"
        )


if __name__ == "__main__":
    main()
