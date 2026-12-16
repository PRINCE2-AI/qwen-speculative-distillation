"""Profile the existing GSM8K adapters without retraining."""
import argparse
import csv
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

import experiment as exp


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timed_generate(target, draft, prompt, stop, seed, args, *, optimized=False, count_calls=False):
    rng = exp.generator(seed)
    draft_calls = 0
    advance = exp.advance

    def counted(model, tokens, cache=None):
        nonlocal draft_calls
        if model is draft:
            draft_calls += 1
        return advance(model, tokens, cache)

    def decode():
        return exp.generate(target, prompt, args.tokens, stop, args.temperature, rng,
                            draft, args.gamma if draft is not None else 0,
                            defer_last_draft=optimized)

    torch.cuda.synchronize()
    start = time.perf_counter()
    if count_calls:
        with patch.object(exp, "advance", counted):
            output, proposed, accepted, rounds = decode()
    else:
        output, proposed, accepted, rounds = decode()
    torch.cuda.synchronize()
    return {"seconds": time.perf_counter() - start, "tokens": len(output),
            "proposed": proposed, "accepted": accepted, "rounds": rounds,
            "draft_forward_calls": draft_calls if count_calls else None}


def stage_profile(target, draft, prompt, stop, seed, args):
    """Measure CUDA stream intervals in model calls and in gaps between calls."""
    advance = exp.advance
    events = []

    def event():
        result = torch.cuda.Event(enable_timing=True)
        result.record()
        return result

    def instrumented(model, tokens, cache=None):
        if cache is None:
            stage = "draft_prefill" if model is draft else "target_prefill"
        elif model is draft:
            stage = "draft_generation"
        else:
            stage = "target_verification" if draft is not None else "target_decode"
        before = event()
        result = advance(model, tokens, cache)
        events.append((stage, before, event()))
        return result

    rng = exp.generator(seed)
    start = event()
    with patch.object(exp, "advance", instrumented):
        exp.generate(target, prompt, args.tokens, stop, args.temperature, rng,
                     draft, args.gamma if draft is not None else 0)
    end = event()
    end.synchronize()

    durations = defaultdict(float)
    previous = start
    for stage, before, after in events:
        durations["sampling_cache_and_host_gaps"] += previous.elapsed_time(before)
        durations[stage] += before.elapsed_time(after)
        previous = after
    durations["sampling_cache_and_host_gaps"] += previous.elapsed_time(end)
    return durations


def capture_trace(target, draft, prompt, stop, seed, args):
    advance = exp.advance

    def labelled(model, tokens, cache=None):
        stage = "draft_forward" if model is draft else "target_forward"
        with torch.profiler.record_function(stage):
            return advance(model, tokens, cache)

    with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as trace:
        with patch.object(exp, "advance", labelled):
            timed_generate(target, draft, prompt, stop, seed, args)
    trace.export_chrome_trace(str(args.out / "reverse_kl_trace.json"))
    (args.out / "reverse_kl_operators.txt").write_text(
        trace.key_averages().table(sort_by="self_cpu_time_total", row_limit=35), encoding="utf-8")


def summarize(timings, stages, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = []
    variants = ["target_only", "reverse_kl", "reverse_kl_optimized"] if args.compare_optimization else [
        "target_only", "stock", "reverse_kl"]
    for name in variants:
        rows = [row for row in timings if row["variant"] == name]
        throughputs = []
        for repeat in range(args.repeats):
            group = [row for row in rows if row["repeat"] == repeat]
            throughputs.append(sum(x["tokens"] for x in group) / sum(x["seconds"] for x in group))
        proposed = sum(x["proposed"] for x in rows)
        accepted = sum(x["accepted"] for x in rows)
        summary.append({"variant": name,
                        "median_tokens_per_second": statistics.median(throughputs),
                        "repeat_tokens_per_second": ";".join(f"{x:.4f}" for x in throughputs),
                        "median_request_ms": 1000 * statistics.median(x["seconds"] for x in rows),
                        "acceptance_rate": accepted / proposed if proposed else "",
                        "accepted_per_round": accepted / sum(x["rounds"] for x in rows) if proposed else "",
                        "draft_calls_per_token": (sum(x["draft_forward_calls"] for x in rows)
                                                  / sum(x["tokens"] for x in rows))
                        if args.compare_optimization else ""})
    csv_write(args.out / "profile_summary.csv", summary)
    labels = ["target_prefill", "draft_prefill", "target_decode", "target_verification",
              "draft_generation", "sampling_cache_and_host_gaps"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    axes[0].bar(variants, [x["median_tokens_per_second"] for x in summary], color="#267786")
    axes[0].set_ylabel("Median throughput across repeats (tokens/s)")
    bottom = [0.0] * len(variants)
    if args.compare_optimization:
        axes[1].bar(variants, [row["draft_calls_per_token"] for row in summary], color="#267786")
        axes[1].set_ylabel("Draft forward calls per output token")
        for axis in axes:
            axis.tick_params(axis="x", labelrotation=12)
    else:
        for stage in labels:
            averages = [statistics.mean(r[stage] for r in stages if r["variant"] == name)
                        for name in variants]
            if any(averages):
                axes[1].bar(variants, averages, bottom=bottom, label=stage.replace("_", " "))
                bottom = [a + b for a, b in zip(averages, bottom)]
        axes[1].set_ylabel("Mean profiled CUDA stream time per prompt (ms)")
        axes[1].legend(fontsize=8)
    fig.savefig(args.out / "latency_breakdown.png", dpi=160)
    plt.close(fig)

    lines = ["# GSM8K latency profile", "",
             "| Variant | Median tok/s | Median request ms | Acceptance | Accepted per verification round | Draft calls / token |",
             "|---|---:|---:|---:|---:|---:|"]
    baseline = summary[0]["median_tokens_per_second"]
    for row in summary:
        acceptance = f"{100 * row['acceptance_rate']:.1f}%" if row["acceptance_rate"] != "" else "—"
        rounds = f"{row['accepted_per_round']:.2f}" if row["accepted_per_round"] != "" else "—"
        calls = f"{row['draft_calls_per_token']:.3f}" if row["draft_calls_per_token"] != "" else "—"
        lines.append(f"| {row['variant']} | {row['median_tokens_per_second']:.2f} | "
                     f"{row['median_request_ms']:.1f} | {acceptance} | {rounds} | {calls} |")
    final_throughput = summary[-1]["median_tokens_per_second"]
    lines += ["", f"{summary[-1]['variant']} / target-only throughput: {final_throughput / baseline:.3f}×."]
    if args.compare_optimization:
        lines += [f"Optimized / original Reverse KL throughput: "
                  f"{final_throughput / summary[1]['median_tokens_per_second']:.3f}×."]
    else:
        lines += ["", "The stage totals use CUDA events in a separate pass. The sampling/cache category "
                  "also contains host dispatch and idle gaps between model calls. It is not a kernel-time estimate.",
                  "The Chrome trace and operator table provide a separate view of synchronization and dispatch."]
    report = "\n".join(lines) + "\n"
    (args.out / "profile_summary.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


def main():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("profile_results"))
    parser.add_argument("--prompts", type=int, default=16)
    parser.add_argument("--profile-prompts", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--gamma", type=int, default=5)
    parser.add_argument("--compare-optimization", action="store_true")
    args = parser.parse_args()
    if min(args.prompts, args.profile_prompts, args.repeats, args.tokens, args.gamma) < 1:
        parser.error("Counts and token limits must be positive.")
    args.profile_prompts = min(args.profile_prompts, args.prompts)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.temperature = config["temperature"]
    args.seed = config["seed"]
    args.out.mkdir(parents=True, exist_ok=True)
    model_settings = {"torch_dtype": torch.float16, "attn_implementation": "sdpa"}
    target = AutoModelForCausalLM.from_pretrained(
        config["target"], revision=config["target_commit"], **model_settings).cuda().eval()
    reverse = AutoModelForCausalLM.from_pretrained(
        config["draft"], revision=config["draft_commit"], **model_settings)
    reverse = PeftModel.from_pretrained(reverse, args.adapter).eval().merge_and_unload(safe_merge=True)
    tokenizer = AutoTokenizer.from_pretrained(config["draft"], revision=config["draft_commit"])
    from datasets import load_dataset
    test = load_dataset("openai/gsm8k", "main", split="test", revision=config["dataset_revision"])
    picked = test.shuffle(seed=args.seed).select(range(args.prompts))
    prompts = [exp.encode(tokenizer, row["question"], "math") for row in picked]
    stop = set(target.generation_config.eos_token_id)
    if args.compare_optimization:
        variants = {"target_only": None, "reverse_kl": reverse, "reverse_kl_optimized": reverse}
    else:
        stock = AutoModelForCausalLM.from_pretrained(
            config["draft"], revision=config["draft_commit"], **model_settings).eval()
        variants = {"target_only": None, "stock": stock, "reverse_kl": reverse}
    exp.atomic_json(args.out / "profile_config.json", {
        "original_run": config, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "prompts": args.prompts, "profile_prompts": args.profile_prompts, "repeats": args.repeats,
        "tokens": args.tokens, "gamma": args.gamma, "questions": picked["question"],
        "compare_optimization": args.compare_optimization,
    })

    timings = []
    for repeat in range(args.repeats):
        order = list(variants)
        random.Random(args.seed + repeat).shuffle(order)
        for name in order:
            draft = variants[name]
            optimized = name == "reverse_kl_optimized"
            if draft is not None:
                draft.cuda()
            exp.generate(target, prompts[0], 8, stop, args.temperature,
                         exp.generator(args.seed), draft, args.gamma if draft is not None else 0,
                         defer_last_draft=optimized)
            for index, prompt in enumerate(prompts):
                row = timed_generate(target, draft, prompt, stop,
                                     args.seed + repeat * len(prompts) + index, args,
                                     optimized=optimized, count_calls=args.compare_optimization)
                timings.append({"variant": name, "repeat": repeat, "prompt": index, **row})
            if draft is not None:
                draft.cpu()
            csv_write(args.out / "request_timings.csv", timings)
            print(f"Timing repeat {repeat + 1}/{args.repeats}: {name} finished", flush=True)

    stages = []
    if args.compare_optimization:
        summarize(timings, stages, args)
        return
    keys = ["target_prefill", "draft_prefill", "target_decode", "target_verification",
            "draft_generation", "sampling_cache_and_host_gaps"]
    for name, draft in variants.items():
        if draft is not None:
            draft.cuda()
        for index, prompt in enumerate(prompts[:args.profile_prompts]):
            durations = stage_profile(target, draft, prompt, stop, args.seed + index, args)
            stages.append({"variant": name, "prompt": index,
                           **{key: durations.get(key, 0.0) for key in keys}})
        if name == "reverse_kl":
            capture_trace(target, draft, prompts[0], stop, args.seed, args)
        if draft is not None:
            draft.cpu()
        print(f"Stage profiling: {name} finished", flush=True)
    csv_write(args.out / "stage_timings.csv", stages)
    summarize(timings, stages, args)


if __name__ == "__main__":
    main()
