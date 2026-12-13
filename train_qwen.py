"""One supervised pass per Qwen. Keep only the requested next-token logits."""

import argparse
import math
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from src.common import (
    MODELS,
    NONE,
    RUN,
    batches,
    dump,
    identity,
    init,
    locate,
    save_predictions,
)
from src.dialogs import LETTERS, Dialogs


def load_model(name, train):
    model = AutoModelForCausalLM.from_pretrained(
        MODELS / name,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if train:
        layers = model.config.num_hidden_layers
        depth = 20 if name == "qwen" else 10
        config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.03,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(layers - depth, layers)),
            bias="none",
            task_type="CAUSAL_LM",
        )
        adapted = get_peft_model(model, config)
        adapted.print_trainable_parameters()
        adapted.train()
        return adapted
    adapted = PeftModel.from_pretrained(model, RUN / (name + "_adapter"), local_files_only=True)
    return adapted.merge_and_unload().eval()


def padded(sequences, pad, left=False):
    size = 8 * math.ceil(max(map(len, sequences)) / 8)
    matrix = np.full((len(sequences), size), pad, dtype=np.int64)
    for i, seq in enumerate(sequences):
        offset = size - len(seq) if left else 0
        matrix[i, offset : offset + len(seq)] = seq
    return torch.as_tensor(matrix, device="cuda")


def judge_logits(model, hidden, dialog, items):
    # The last position predicts one of A-L, N (no offer), Z (off-list).
    codes = LETTERS + "NZ"
    ids = torch.tensor([dialog.codes[c] for c in codes], device="cuda")
    weights = model.lm_head.weight.index_select(0, ids)
    logits = F.linear(hidden, weights).float()
    counts = torch.tensor([len(r[3]) for r in items], device="cuda")
    indexes = torch.arange(len(codes), device="cuda")
    invalid = (indexes[None, :] >= counts[:, None]) & (indexes[None, :] < len(LETTERS))
    return logits.masked_fill(invalid, -torch.inf)


def objective(model, dialog, items):
    # Right padding cannot affect preceding tokens in a causal model.
    ids = padded([p + y[:-1] for p, y, _, _ in items], dialog.pad)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    if dialog.name == "judge":
        col = torch.tensor([len(p) - 1 for p, _, _, _ in items], device="cuda")
        logits = judge_logits(
            model, hidden[torch.arange(len(items), device="cuda"), col], dialog, items
        )
        labels = list(dialog.codes.values())
        targets = torch.tensor([labels.index(y[0]) for _, y, _, _ in items], device="cuda")
        return F.cross_entropy(logits, targets, reduction="sum")
    batch, idx, labels, weight = [], [], [], []
    for i, (prompt, y, _, _) in enumerate(items):
        batch.extend([i] * len(y))
        idx.extend(range(len(prompt) - 1, len(prompt) - 1 + len(y)))
        labels.extend(y)
        weight.extend([1 / len(y)] * len(y))
    active = hidden[torch.tensor(batch, device="cuda"), torch.tensor(idx, device="cuda")]
    logits = model.lm_head(active).float()
    loss = F.cross_entropy(logits, torch.tensor(labels, device="cuda"), reduction="none")
    return (loss * torch.tensor(weight, device="cuda")).sum()


def train(args):
    started = time.monotonic()
    dialog = Dialogs(args.name, args.limit)
    data, stats = dialog.prepared_training()
    lengths = [(len(p) + len(y), 1) for p, y, _, _ in data]
    schedule = batches(lengths, 24, args.tokens, True)
    print("training", args.name, stats, "batches", len(schedule), flush=True)
    dump(
        RUN / (args.name + "_config.json"),
        dict(args=vars(args), features=stats, batches=len(schedule)),
    )
    adapter = load_model(args.name, True)
    net = adapter.get_base_model()
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    optimizer.zero_grad(set_to_none=True)
    t0 = time.monotonic()
    accumulated = seen = steps = 0
    loss_sum = torch.zeros((), device="cuda")
    for step, ix in enumerate(schedule, 1):
        items = [data[i] for i in ix]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(net, dialog, items)
        loss.backward()
        loss_sum += loss.detach()
        accumulated += len(items)
        seen += len(items)
        if accumulated >= 16 or step == len(schedule):
            steps += 1
            for p in params:
                if p.grad is not None:
                    p.grad.div_(accumulated)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            ratio = seen / len(data)
            scale = min(1.0, ratio / 0.05) * (
                0.1 + 0.9 * (1 + math.cos(math.pi * max(0.0, ratio - 0.05) / 0.95)) / 2
            )
            optimizer.param_groups[0]["lr"] = args.lr * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0
        if step in (1, 10, 30) or step % 100 == 0 or step == len(schedule):
            avg = float(loss_sum) / seen
            dt = time.monotonic() - t0
            print(
                time.strftime("%T"),
                args.name,
                "batch",
                step,
                "/",
                len(schedule),
                "dialogs",
                seen,
                "loss %.4f sec %.1f eta %.1f min"
                % (avg, dt, dt * (len(schedule) - step) / step / 60),
                "peak MiB",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    assert seen == 23497
    adapter.save_pretrained(
        RUN / (args.name + "_adapter"), safe_serialization=True, save_embedding_layers=False
    )
    dump(
        RUN / (args.name + "_state.json"),
        dict(dialogs=seen, steps=steps, loss=avg, seconds=time.monotonic() - started),
    )


def judge(model, dialog, items):
    ids = padded([r[0] for r in items], dialog.pad)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    col = torch.tensor([len(r[0]) - 1 for r in items], device="cuda")
    logits = judge_logits(
        model, hidden[torch.arange(len(items), device="cuda"), col], dialog, items
    )
    probs = logits.softmax(dim=1).cpu().tolist()
    for (_, _, r, options), p in zip(items, probs):
        names = options + [NONE, "OFF_LIST"]
        prob = p[: len(options)] + p[-2:]
        win = int(np.argmax(prob))
        yield dict(
            **identity(r),
            answer=names[win],
            p=float(prob[win]),
            p_none=p[-2],
            p_other=p[-1],
            options=dict(zip(options, prob[: len(options)])),
        )


def generate(model, dialog, items):
    ids = padded([r[0] for r in items], dialog.pad, left=True)
    out = model.generate(
        input_ids=ids,
        attention_mask=ids.ne(dialog.pad).long(),
        max_new_tokens=20,
        do_sample=False,
        top_p=1.0,
        top_k=0,
        temperature=1.0,
        pad_token_id=dialog.pad,
        eos_token_id=dialog.eos,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=True,
    )
    none_prob = out.scores[0].float().softmax(-1)[:, dialog.none].cpu().tolist()
    tokens = out.sequences[:, ids.size(1) :].tolist()
    for (_, _, r, _), p, generated in zip(items, none_prob, tokens):
        if dialog.eos in generated:
            generated = generated[: generated.index(dialog.eos)]
        text = dialog.tokenizer.decode(generated, skip_special_tokens=False).strip()
        origin = locate(r["turns"], text)
        valid = text == NONE or origin is not None
        yield dict(**identity(r), answer=text if valid else None, p_none=p, at=origin, valid=valid)


@torch.inference_mode()
def predict(args):
    dialog = Dialogs(args.name, args.limit)
    data, stats = dialog.prepare(args.split)
    print("predict", args.name, stats, flush=True)
    model = load_model(args.name, False)
    fn = generate if args.name == "qwen" else judge
    results = []
    for ix in batches([(len(r[0]), 1) for r in data], 24, 3072, False):
        results.extend(fn(model, dialog, [data[i] for i in ix]))
    save_predictions(args.name + "_" + args.split, results, partial=args.name == "judge")
    print("saved", len(results), "peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["qwen", "judge"])
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--limit", type=int, default=896)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if not args.tokens:
        args.tokens = 2048 if args.name == "qwen" else 1536
    init(args.seed)
    (train if args.mode == "train" else predict)(args)
