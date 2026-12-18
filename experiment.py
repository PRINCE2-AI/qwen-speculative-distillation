"""Single-GPU speculative decoding and draft distillation experiment."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def probabilities(logits, temperature):
    return (logits.float() / temperature).softmax(-1)


def draw(probs, rng):
    return torch.multinomial(probs, 1, generator=rng)


def divergence(student, teacher, objective, temperature):
    log_q = (student.float() / temperature).log_softmax(-1)
    log_p = (teacher.float() / temperature).log_softmax(-1)
    if objective == "forward_kl":
        terms = log_p.exp() * (log_p - log_q)
    elif objective == "reverse_kl":
        terms = log_q.exp() * (log_q - log_p)
    else:
        log_m = torch.logaddexp(log_p, log_q) - math.log(2)
        terms = (log_p.exp() * (log_p - log_m) + log_q.exp() * (log_q - log_m)) / 2
    return terms.sum(-1).mean()


def advance(model, tokens, cache=None):
    result = model(tokens, past_key_values=cache, use_cache=True)
    return result.logits, result.past_key_values


@torch.inference_mode()
def generate(target, prompt, limit, stop, temperature, rng, draft=None, gamma=0,
             *, defer_last_draft=False):
    """Sample from the target, optionally using speculative rejection sampling."""
    prefix_length = prompt.shape[1]
    target_logits, target_cache = advance(target, prompt)
    target_next = target_logits[:, -1]
    output = []
    drafted = accepted = rounds = 0
    pending = None
    if draft is not None:
        draft_logits, draft_cache = advance(draft, prompt)
        draft_next = draft_logits[:, -1]

    while len(output) < limit:
        rounds += 1
        remaining = limit - len(output)
        if draft is None:
            token = draw(probabilities(target_next, temperature), rng)
            output.append(token.item())
            if output[-1] in stop or remaining == 1:
                break
            target_logits, target_cache = advance(target, token, target_cache)
            target_next = target_logits[:, -1]
            continue

        # The draft cache covers the committed prefix. The target can be one
        # token behind, so it processes that token with the next proposal block.
        prefix_end = prefix_length + len(output)
        proposals, draft_probs, proposal_ids = [], [], []
        proposal_count = min(gamma, remaining)
        for position in range(proposal_count):
            q = probabilities(draft_next, temperature)
            token = draw(q, rng)
            proposals.append(token)
            draft_probs.append(q)
            proposal_ids.append(token.item())
            if proposal_ids[-1] in stop or (defer_last_draft and position + 1 == proposal_count):
                break
            draft_logits, draft_cache = advance(draft, token, draft_cache)
            draft_next = draft_logits[:, -1]

        drafted += len(proposals)
        verification_input = proposals if pending is None else [pending, *proposals]
        verified, target_cache = advance(target, torch.cat(verification_input, dim=1), target_cache)
        if pending is not None:
            target_next, verified = verified[:, 0], verified[:, 1:]
        for index, (token, q, token_id) in enumerate(zip(proposals, draft_probs, proposal_ids)):
            logits = target_next if index == 0 else verified[:, index - 1]
            p = probabilities(logits, temperature)
            if bool(torch.rand((), device=prompt.device, generator=rng) * q[0, token_id] < p[0, token_id]):
                output.append(token_id)
                accepted += 1
                if token_id in stop or len(output) == limit:
                    return output, drafted, accepted, rounds
                continue

            # The replacement is sampled from the residual target distribution.
            next_token = draw((p - q).clamp_min(0), rng)
            draft_input = next_token
            target_cache.crop(prefix_end + index)
            draft_cache.crop(prefix_end + index)
            break
        else:
            next_token = draw(probabilities(verified[:, -1], temperature), rng)
            # An accepted EOS or a full token budget has already returned above.
            # A full block therefore has one uncached draft token to process.
            draft_input = torch.cat([proposals[-1], next_token], dim=1) if defer_last_draft else next_token

        output.append(next_token.item())
        if output[-1] in stop or len(output) == limit:
            break
        pending = next_token
        draft_logits, draft_cache = advance(draft, draft_input, draft_cache)
        draft_next = draft_logits[:, -1]

    return output, drafted, accepted, rounds


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def encode(tokenizer, question, domain):
    instruction = {
        "math": "Solve the problem. End with the numeric answer on a line beginning with ####.",
        "code": "Write a Python solution for the task. Return the code in a Python code block.",
    }[domain]
    messages = [{"role": "system", "content": instruction},
                {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                         return_tensors="pt").to("cuda")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def math_answer(text):
    match = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", text)
    return match[1].replace(",", "") if match else None


def load_experiment(args):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target_tokenizer = AutoTokenizer.from_pretrained(args.target, revision=args.target_revision)
    tokenizer = AutoTokenizer.from_pretrained(args.draft, revision=args.draft_revision)
    if (tokenizer.get_vocab() != target_tokenizer.get_vocab()
            or tokenizer.eos_token_id != target_tokenizer.eos_token_id
            or tokenizer.chat_template != target_tokenizer.chat_template):
        raise ValueError("The target and draft must share a vocabulary, EOS and chat template.")

    def load_model(model_id, revision):
        return AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.float16,
            attn_implementation="sdpa",
        ).to("cuda").eval().requires_grad_(False)

    target = load_model(args.target, args.target_revision)
    draft = load_model(args.draft, args.draft_revision)
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("The target and draft must expose the same logit vocabulary.")
    stop = target.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])
    draft_stop = draft.generation_config.eos_token_id
    if stop != set(draft_stop if isinstance(draft_stop, list) else [draft_stop]):
        raise ValueError("The target and draft must agree on termination tokens.")

    dataset = (load_dataset("openai/gsm8k", "main", revision=args.dataset_revision)
               if args.domain == "math" else
               load_dataset("google-research-datasets/mbpp", "sanitized", revision=args.dataset_revision))
    question_key = "question" if args.domain == "math" else "prompt"
    train = dataset["train"].shuffle(seed=args.seed)
    test = dataset["test"].shuffle(seed=args.seed)
    train_rows = [row[question_key] for row in train.select(range(min(args.train, len(train))))]
    test_rows = [(row[question_key], row.get("answer"))
                 for row in test.select(range(min(args.evaluate, len(test))))]
    return target, draft, tokenizer, stop, train_rows, test_rows


def collect(args, draft, tokenizer, stop, rows, path):
    trajectories = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    for index in range(len(trajectories), len(rows)):
        prompt = encode(tokenizer, rows[index], args.domain)
        continuation, *_ = generate(draft, prompt, args.train_tokens, stop,
                                    args.temperature, generator(args.seed + index))
        trajectories.append({"prompt": prompt[0].tolist(), "completion": continuation})
        atomic_json(path, trajectories)
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"Rollouts {index + 1}/{len(rows)}", flush=True)
    return trajectories


def train(args, target, draft, trajectories, objective, path):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)
    model = get_peft_model(draft, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ), adapter_name=objective)
    model.train()
    model.base_model.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr)
    progress = []
    for epoch in range(args.epochs):
        order = list(range(len(trajectories)))
        random.Random(args.seed + epoch).shuffle(order)
        for count, index in enumerate(order, 1):
            row = trajectories[index]
            tokens = torch.tensor([row["prompt"] + row["completion"]],
                                  device="cuda", dtype=torch.long)
            start = len(row["prompt"]) - 1
            with torch.no_grad():
                teacher = target(tokens[:, :-1], use_cache=False).logits[:, start:].contiguous()
            student = model(tokens[:, :-1], use_cache=False).logits[:, start:]
            loss = divergence(student, teacher, objective, args.temperature)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {objective} loss at example {count}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            progress.append({"epoch": epoch + 1, "example": index, "loss": loss.item()})
            if count % 25 == 0 or count == len(order):
                print(f"{objective} epoch {epoch + 1} {count}/{len(order)} loss {loss.item():.4f}",
                      flush=True)
    model.save_pretrained(path, selected_adapters=[objective])
    atomic_json(path / "training.json", progress)
    model.base_model.model.gradient_checkpointing_disable()
    draft = model.unload().eval().requires_grad_(False)
    return draft


def benchmark(args, target, draft, tokenizer, stop, rows, name, gamma):
    prompts = [encode(tokenizer, question, args.domain) for question, _ in rows]
    defer_last_draft = args.defer_last_draft and draft is not None
    generate(target, prompts[0], min(8, args.eval_tokens), stop, args.temperature,
             generator(args.seed), draft, gamma, defer_last_draft=defer_last_draft)
    seconds = drafted = accepted = rounds = generated = correct = parsed = 0
    timings, samples = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(args.repeats):
        for index, (prompt, (_, answer)) in enumerate(zip(prompts, rows)):
            rng = generator(args.seed + repeat * len(rows) + index)
            torch.cuda.synchronize()
            start = time.perf_counter()
            output, proposed, kept, passes = generate(
                target, prompt, args.eval_tokens, stop, args.temperature, rng, draft, gamma,
                defer_last_draft=defer_last_draft)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            seconds += elapsed
            timings.append(elapsed)
            generated += len(output)
            drafted += proposed
            accepted += kept
            rounds += passes
            decoded = tokenizer.decode(output, skip_special_tokens=True)
            if args.domain == "math":
                prediction, expected = math_answer(decoded), math_answer(answer)
                parsed += prediction is not None
                correct += prediction is not None and prediction == expected
            samples.append({"repeat": repeat, "prompt_index": index, "text": decoded,
                            "seconds": elapsed, "tokens": len(output), "proposed": proposed,
                            "accepted": kept, "rounds": passes})
    metrics = {"variant": name, "gamma": gamma, "requests": len(timings),
               "generated_tokens": generated, "drafted_tokens": drafted,
               "accepted_tokens": accepted, "rounds": rounds,
               "acceptance_rate": accepted / drafted if drafted else None,
               "accepted_per_round": accepted / rounds if drafted else None,
               "tokens_per_second": generated / seconds,
               "median_latency_ms": statistics.median(timings) * 1e3,
               "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "math_answer_accuracy": correct / len(timings) if args.domain == "math" else None,
               "math_answer_parse_rate": parsed / len(timings) if args.domain == "math" else None}
    return metrics, samples


def report(path, results):
    baseline = results[0]["tokens_per_second"]
    for row in results:
        row["speedup_vs_target"] = row["tokens_per_second"] / baseline
    with (path / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    def percent(value):
        return f"{100 * value:.1f}%" if value is not None else "—"

    lines = ["# Measured benchmark", "",
             "| Variant | Draft length | Acceptance | tok/s | Speedup | Peak GiB | Math accuracy |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['variant']} | {row['gamma']} | {percent(row['acceptance_rate'])} | "
                     f"{row['tokens_per_second']:.2f} | {row['speedup_vs_target']:.3f}× | "
                     f"{row['peak_allocated_gib']:.2f} | {percent(row['math_answer_accuracy'])} |")
    (path / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for name in dict.fromkeys(row["variant"] for row in results[1:]):
        variants = sorted((row for row in results if row["variant"] == name),
                          key=lambda row: row["gamma"])
        for axis, field, label in zip(
            axes, ["tokens_per_second", "acceptance_rate", "peak_allocated_gib"],
            ["Generated tokens/s", "Accepted / proposed", "Peak allocated GiB"],
        ):
            axis.plot([row["gamma"] for row in variants], [row[field] for row in variants],
                      marker="o", label=name)
            axis.set(xlabel="Draft length", ylabel=label)
    axes[0].axhline(baseline, linestyle="--", color="gray", label="Target only")
    axes[0].legend(fontsize=8)
    figure.savefig(path / "benchmark.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/math"))
    parser.add_argument("--domain", choices=["math", "code"], default="math")
    parser.add_argument("--target", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    for component in ("target", "draft", "dataset"):
        parser.add_argument(f"--{component}-revision", default="main")
    for field, count in (("train", 256), ("evaluate", 64), ("train-tokens", 64),
                         ("eval-tokens", 128), ("epochs", 1), ("repeats", 1)):
        parser.add_argument(f"--{field}", type=int, default=count)
    parser.add_argument("--gamma", nargs="+", type=int, default=[3, 5, 8])
    parser.add_argument("--defer-last-draft", action=argparse.BooleanOptionalAction, default=True,
                        help="Defer the last draft forward during speculative benchmarks (default: on).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if min(args.train, args.evaluate, args.train_tokens, args.eval_tokens,
           args.epochs, args.repeats, *args.gamma) < 1:
        parser.error("Counts and draft lengths must be positive.")
    if not all(math.isfinite(x) and x > 0 for x in (args.temperature, args.lr)):
        parser.error("Temperature and learning rate must be positive and finite.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. In Kaggle, enable a GPU accelerator.")
    args.out.mkdir(parents=True, exist_ok=True)
    target, draft, tokenizer, stop, train_rows, test_rows = load_experiment(args)
    config = {key: value for key, value in vars(args).items() if key != "out"}
    config.update({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "target_commit": target.config._commit_hash, "draft_commit": draft.config._commit_hash,
                   "prompts_sha256": hashlib.sha256(
                       json.dumps([train_rows, test_rows]).encode()).hexdigest(),
                   "train_examples": len(train_rows), "eval_examples": len(test_rows)})
    manifest = args.out / "config.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        previous.setdefault("defer_last_draft", False)
        if previous != config:
            raise SystemExit("Output contains a different experiment. Choose a new --out directory.")
    atomic_json(manifest, config)

    results = []
    baseline_metrics = args.out / "target_only_metrics.json"
    if baseline_metrics.exists():
        results.append(json.loads(baseline_metrics.read_text(encoding="utf-8")))
    else:
        # Target-only memory must exclude the resident draft.
        draft.to("cpu")
        torch.cuda.empty_cache()
        metrics, samples = benchmark(args, target, None, tokenizer, stop, test_rows, "target_only", 0)
        atomic_json(args.out / "target_only_samples.json", samples)
        atomic_json(baseline_metrics, metrics)
        results.append(metrics)
        draft.to("cuda")
    trajectories = collect(args, draft, tokenizer, stop, train_rows, args.out / "rollouts.json")
    from peft import PeftModel

    def measure(current_draft, variant):
        for gamma in args.gamma:
            key = f"{variant}_g{gamma}"
            metrics_path = args.out / f"{key}_metrics.json"
            if metrics_path.exists():
                results.append(json.loads(metrics_path.read_text(encoding="utf-8")))
                continue
            print(f"Benchmark {variant}, gamma={gamma}", flush=True)
            metrics, samples = benchmark(
                args, target, current_draft, tokenizer, stop, test_rows, variant, gamma)
            atomic_json(args.out / f"{key}_samples.json", samples)
            atomic_json(metrics_path, metrics)
            results.append(metrics)
        report(args.out, results)

    measure(draft, "stock")
    for objective in ("forward_kl", "reverse_kl", "jsd"):
        path = args.out / "adapters" / objective
        if not (path / "training.json").exists():
            draft = train(args, target, draft, trajectories, objective, path)
        adapter = PeftModel.from_pretrained(draft, path / objective)
        merged = adapter.eval().merge_and_unload(safe_merge=True)
        measure(merged, objective)
        del merged, adapter, draft
        if objective != "jsd":
            # Reload the base weights to avoid FP16 merge/unmerge rounding drift.
            from transformers import AutoModelForCausalLM
            draft = AutoModelForCausalLM.from_pretrained(
                args.draft, revision=args.draft_revision, torch_dtype=torch.float16,
                attn_implementation="sdpa",
            ).to("cuda").eval().requires_grad_(False)
    print((args.out / "benchmark.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
