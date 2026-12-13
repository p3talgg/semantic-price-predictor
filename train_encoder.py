"""Joint distribution over exact buyer strings and NONE."""

import argparse
import math
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import ModernBertModel

from src.common import (
    MODELS,
    NONE,
    RUN,
    batches,
    dump,
    identity,
    init,
    rows,
    save_predictions,
)
from src.features import dataset


def pool(x, groups, size, counts=None):
    """Segmented logsumexp with optional division by occurrence count."""
    m = x.new_full((size,), -torch.inf).scatter_reduce_(0, groups, x.detach(), "amax")
    z = x.new_zeros(size).scatter_add_(0, groups, (x - m[groups]).exp())
    if counts is not None:
        z = z / counts
    return m + z.log()


def pack(examples):
    windows = [w for ex in examples for w in ex.windows]
    width = 8 * math.ceil(max(map(len, windows)) / 8)
    ids = np.full((len(windows), width), 50283, dtype=np.int64)
    mask = np.zeros_like(ids)
    for i, w in enumerate(windows):
        ids[i, : len(w)] = w
        mask[i, : len(w)] = 1
    win_counts = np.array([len(e.windows) for e in examples])
    n = np.array([e.nstrings for e in examples])
    base = n.cumsum() - n
    wbase = win_counts.cumsum() - win_counts
    spans = np.concatenate([e.spans + [w, 0, 0, k] for w, k, e in zip(wbase, base, examples)])
    wi, a, b, g = spans.T
    chat = np.arange(len(examples))
    groups = np.concatenate([g, base])
    counts = np.bincount(groups, minlength=n.sum())
    assert counts.min() > 0
    items = [
        ids,
        mask,
        np.repeat(chat, win_counts),
        win_counts,
        wi * width + a,
        wi * width + b,
        b - a,
        groups,
        counts,
        np.repeat(chat, n),
        base,
        np.array([e.target for e in examples]),
    ]
    return [torch.as_tensor(x, device="cuda") for x in items]


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = ModernBertModel.from_pretrained(
            MODELS / "modern",
            attn_implementation="sdpa",
            reference_compile=False,
            local_files_only=True,
        )
        self.dropout = nn.Dropout(0.1)
        self.endpoints = nn.Linear(768, 130)
        self.cls = nn.Linear(768, 2)
        for layer in (self.endpoints, self.cls):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        self.length = nn.Parameter(torch.zeros(12))

    def forward(self, examples):
        ids, mask, wchat, wcnt, a, b, length, group, count, chat, base, target = pack(examples)
        checkpoint = self.training and ids.numel() > 2304
        if checkpoint:
            self.bert.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.dropout(self.bert(input_ids=ids, attention_mask=mask).last_hidden_state)
            features = self.endpoints(h.flatten(0, 1))
            null, has = self.cls(h[:, 0]).float().unbind(-1)
        if checkpoint:
            self.bert.gradient_checkpointing_disable()
        start, end, q, k = features.split([1, 1, 64, 64], dim=-1)
        z = start[a, 0].float() + end[b, 0].float() + self.length[length]
        z = z + (q[a].float() * k[b].float()).sum(1) / 8
        null = pool(null, wchat, len(examples), wcnt)
        has = pool(has, wchat, len(examples), wcnt)
        logits = pool(torch.cat([z, null]), group, count.numel(), count)
        logp = logits - pool(logits, chat, len(examples))[chat]
        if self.training:
            joint = -logp[base + target.clamp_min(0)] * (target >= 0)
            aux = F.binary_cross_entropy_with_logits(has, (target != 0).float(), reduction="none")
            return (joint + 0.2 * aux).sum()
        return logp.cpu().numpy(), has.sigmoid().cpu().numpy()


def train(args):
    start = time.monotonic()
    model = Reader().cuda().train()
    ds, coverage = dataset("full")
    lengths = [e.cost for e in ds]
    groups = []
    for backbone in (True, False):
        for decay in (True, False):
            weights = [
                p
                for name, p in model.named_parameters()
                if name.startswith("bert.") == backbone and (p.ndim > 1) == decay
            ]
            lr = 2e-5 if backbone else 2e-4
            groups.append(
                dict(params=weights, weight_decay=0.01 if decay else 0.0, lr=lr, initial=lr)
            )
    opt = torch.optim.AdamW(groups, fused=True)
    schedule = [batches(lengths, 16, args.tokens, True) for _ in range(args.epochs)]
    total = sum(len(g) for g in schedule)
    dump(RUN / "reader_config.json", dict(args=vars(args), coverage=coverage, steps=total))
    step = 0
    t0 = time.monotonic()
    print("training", total, "steps after preprocessing", round(t0 - start, 2), flush=True)
    for epoch, batch_list in enumerate(schedule, 1):
        total_loss = torch.zeros((), device="cuda")
        samples = 0
        for ix in batch_list:
            step += 1
            scale = min(step / (0.06 * total), (total - step + 1) / (0.94 * total))
            for param in opt.param_groups:
                param["lr"] = param["initial"] * scale
            opt.zero_grad(set_to_none=True)
            loss = model([ds[i] for i in ix]) / len(ix)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total_loss += loss.detach() * len(ix)
            samples += len(ix)
            if step in (1, 10, 50) or step % 100 == 0 or ix is batch_list[-1]:
                avg = float(total_loss) / samples
                elapsed = time.monotonic() - t0
                print(
                    time.strftime("%T"),
                    "epoch",
                    epoch,
                    "step",
                    step,
                    "/",
                    total,
                    "loss %.4f grad %.3f" % (avg, float(grad)),
                    "sec %.1f eta %.1f min" % (elapsed, elapsed * (total - step) / step / 60),
                    "peak MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
        path = RUN / "reader.safetensors"
        tmp = path.with_suffix(".tmp")
        save_file(model.state_dict(), str(tmp), metadata={"epoch": str(epoch)})
        tmp.replace(path)
        dump(
            RUN / "reader_state.json",
            dict(epoch=epoch, steps=step, loss=avg, seconds=time.monotonic() - start),
        )


@torch.inference_mode()
def predict(args):
    model = Reader()
    model.load_state_dict(load_file(str(RUN / "reader.safetensors")))
    model.eval().cuda()
    ds, _ = dataset(args.split)
    source = list(rows(args.split))
    results = []
    for ix in batches([e.cost for e in ds], 24, 3072, False):
        probs, aux = model([ds[i] for i in ix])
        pos = 0
        for i, has in zip(ix, aux):
            row, e = source[i], ds[i]
            lp = probs[pos : pos + e.nstrings]
            pos += e.nstrings
            p = np.exp(lp.astype(np.float64))
            assert abs(sum(p) - 1) < 1e-4
            order = np.argsort(-p[1:], kind="stable") + 1
            top = [dict(text=e.strings[j], p=float(p[j]), at=e.origins[j]) for j in order[:5]]
            answer = NONE
            if len(order) and p[order[0]] >= 0.4 and p[order[0]] > p[0]:
                answer = e.strings[order[0]]
            results.append(
                dict(
                    **identity(row),
                    answer=answer,
                    top=top,
                    p_none=float(p[0]),
                    has=float(has),
                )
            )
    save_predictions("reader_" + args.split, results)
    print("saved", len(results), "predictions, GPU MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=2304)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    init(args.seed)
    (train if args.mode == "train" else predict)(args)
