import argparse
import json
import os
import statistics
import time
from pathlib import Path

CKPT = "/mnt/user-ssd/tomorin/xc/models/anybcq_expert_wiki"
SHAREGPT_JSON = "/mnt/user-ssd/tomorin/xc/moe-optimal/data/sharegpt-qwen3-512.json"
REPRO_DIR = Path("/home/nolan/lyw/results/moe-optimal-repro-20261127")
OUT_DIR = Path("/home/nolan/lyw/tmp_tests/mpmoe_speed_bench")


def measure_one(llm, input_ids, output_tokens=15):
    """Measure TTFT, decode TPOT, and E2E using streaming=True on sgl.Engine."""
    t0 = time.perf_counter()
    first_t = None
    last_out = None
    for chunk in llm.generate(
        input_ids=[input_ids],
        sampling_params={"temperature": 0.0, "max_new_tokens": output_tokens, "ignore_eos": True},
        stream=True,
        return_logprob=True,
    ):
        if first_t is None and chunk.get("meta_info", {}).get("completion_tokens", 0) >= 1:
            first_t = time.perf_counter()
        last_out = chunk
    t_end = time.perf_counter()
    if first_t is None:
        first_t = t_end
    meta = last_out.get("meta_info", {})
    tlps = meta.get("output_token_logprobs", [])
    gen_ids = [int(x[1]) for x in tlps]
    ttft_ms = (first_t - t0) * 1000.0
    decode_ms = (t_end - first_t) * 1000.0
    e2e_ms = (t_end - t0) * 1000.0
    decode_steps = max(len(gen_ids) - 1, 1)
    tpot_ms = decode_ms / decode_steps
    return {
        "generated_token_ids": gen_ids,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "tpot_ms": tpot_ms,
        "decode_tps": 1000.0 / tpot_ms if tpot_ms > 0 else 0.0,
        "e2e_ms": e2e_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demand", "mpmoe_off", "mpmoe_on"], required=True)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--disable-overlap", action="store_true")
    parser.add_argument("--enable-profile", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["SGLANG_ANYBCQ_CACHE_MODE"] = args.mode
    os.environ["SGLANG_ANYBCQ_ENABLE_STATS"] = "0"
    os.environ.pop("SGLANG_ANYBCQ_METRICS_OUT", None)
    if args.enable_profile:
        os.environ["SGLANG_ANYBCQ_PROFILE_OUT"] = str(OUT_DIR / f"{args.mode}_{args.tag}_profile.json")
    else:
        os.environ.pop("SGLANG_ANYBCQ_PROFILE_OUT", None)

    import sglang as sgl

    t_init0 = time.perf_counter()
    llm = sgl.Engine(
        model_path=CKPT,
        dtype="float16",
        tp_size=1,
        max_total_tokens=4096,
        context_length=2048,
        disable_cuda_graph=True,
        disable_radix_cache=True,
        disable_overlap_schedule=args.disable_overlap,
        max_running_requests=1,
        log_level="warning",
    )
    t_init = time.perf_counter() - t_init0

    sg = json.loads(Path(SHAREGPT_JSON).read_text())
    # Warmup (matches moe-optimal bench/run.py exactly)
    _ = measure_one(llm, sg["warmup"]["input_ids"], 15)

    results = []
    for row in sg["samples"]:
        res = measure_one(llm, row["input_ids"], 15)
        res["source_index"] = row["source_index"]
        results.append(res)

    llm.shutdown()

    # Load original moe-optimal reference for comparison
    orig_path = REPRO_DIR / f"{args.mode}.jsonl"
    orig_rows = [json.loads(l) for l in orig_path.read_text().splitlines() if l.strip()]

    m_tok = t_tok = exact = first_ok = 0
    for cur, ref in zip(results, orig_rows):
        a, b = cur["generated_token_ids"], ref["generated_token_ids"]
        m_tok += sum(x == y for x, y in zip(a, b))
        t_tok += max(len(a), len(b))
        exact += int(a == b)
        first_ok += int(a[:1] == b[:1])

    def stat(vals):
        return f"mean={statistics.mean(vals):.2f} (med={statistics.median(vals):.2f})"

    orig_ttft = [r["ttft_ms"] for r in orig_rows]
    orig_tpot = [r["decode_ms_per_token"] for r in orig_rows]
    orig_e2e = [r["e2e_ms"] for r in orig_rows]
    cur_ttft = [r["ttft_ms"] for r in results]
    cur_tpot = [r["tpot_ms"] for r in results]
    cur_e2e = [r["e2e_ms"] for r in results]

    print(f"\n===== [{args.mode} / {args.tag}] init={t_init:.1f}s (overlap_off={args.disable_overlap}) =====", flush=True)
    print(f"  TTFT (ms):  SGLang {stat(cur_ttft)}  |  orig {stat(orig_ttft)}", flush=True)
    print(f"  TPOT (ms):  SGLang {stat(cur_tpot)}  |  orig {stat(orig_tpot)}", flush=True)
    print(f"  E2E  (ms):  SGLang {stat(cur_e2e)}   |  orig {stat(orig_e2e)}", flush=True)
    print(f"  Decode TPS: SGLang {1000/statistics.mean(cur_tpot):.2f} tok/s  |  orig {1000/statistics.mean(orig_tpot):.2f} tok/s", flush=True)
    print(f"  Accuracy vs orig {args.mode}: {m_tok}/{t_tok} ({100*m_tok/t_tok:.2f}%), first={first_ok}/10, exact_seqs={exact}/10", flush=True)

    out_path = OUT_DIR / f"{args.mode}_{args.tag}.json"
    out_path.write_text(json.dumps({
        "mode": args.mode, "tag": args.tag, "init_s": t_init,
        "sglang": {"ttft_mean": statistics.mean(cur_ttft), "ttft_med": statistics.median(cur_ttft),
                   "tpot_mean": statistics.mean(cur_tpot), "tpot_med": statistics.median(cur_tpot),
                   "e2e_mean": statistics.mean(cur_e2e), "e2e_med": statistics.median(cur_e2e)},
        "orig": {"ttft_mean": statistics.mean(orig_ttft), "tpot_mean": statistics.mean(orig_tpot),
                 "e2e_mean": statistics.mean(orig_e2e)},
        "accuracy": {"matched": m_tok, "total": t_tok, "exact_seqs": exact, "first_ok": first_ok},
        "samples": results,
    }, indent=2))


if __name__ == "__main__":
    main()
