"""Validate and summarize edge and paper results from a combined run."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from jetson_awq.runtime import ROOT
from scripts.reproduce import validate_edge, validate_paper

REF = {"fp16": 14.62, "rtn": 119.47, "official": 16.32}  # MLSys 2024, Table 3 only


def read(path):
    return json.loads(path.read_text())


def check_layers(record):
    if record["status"] != "complete" or [x.get("index") for x in record["layers"]] != list(
        range(24)
    ):
        raise ValueError("Missing or unordered 24-layer run")


def match_historical(record, ref):
    check_layers(record)
    expected = [[x["baseline_index"] for x in row["searches"]] for row in ref["layers"]]
    found = [row["scale_indices"] for row in record["layers"]]
    if (
        record["input_sha256"] != ref["calibration"]["tokens_sha256"]
        or found != expected
        or sum(map(len, found)) != 72
    ):
        raise ValueError("Qwen scales or input tokens do not match the seed 42 reference")
    return 72


def check_ppl(e):
    n = e["blocks"]
    values = e["block_mean_nll"]
    if not (
        n == e["available_blocks"] == len(values) > 0
        and e["full_test"]
        and e["seqlen"] == 2048
        and n * 2047 == e["predicted_tokens"]
        and divmod(e["total_tokens"], 2048) == (n, e["tail_tokens"])
        and math.isclose(math.exp(mean(values)), e["ppl"], rel_tol=2e-6)
    ):
        raise ValueError("Incomplete blocks or PPL inconsistent with raw NLLs")


def scale_reference(edge):
    reference = edge.parent / "full/test_paired_seed42.json"
    if not reference.is_file():
        raise FileNotFoundError(
            f"Need the same run’s full/ reference: {reference}. Use --mode all."
        )
    return reference


def qwen_summary(edge):
    validate_edge(edge)
    hist = read(scale_reference(edge))
    data = {}
    for backend in ("broadcast", "grouped"):
        r = read(edge / f"qwen_{backend}.json")
        if (r["device"], r["dtype"], r["bits"], r["group_size"], r["seed"]) != (
            "cuda",
            "torch.float16",
            4,
            128,
            42,
        ):
            raise ValueError("Qwen protocol mismatch")
        matched = match_historical(r, hist)
        budget = read(edge / f"budget_{backend}.json")
        expected_weight = read(ROOT / "data/hashes.json")["data/model/model.safetensors"]
        for field in (
            "model",
            "weight_sha256",
            "device",
            "dtype",
            "bits",
            "group_size",
            "zero_point",
            "seed",
            "threads",
            "torch",
            "transformers",
            "hardware",
            "input_sha256",
        ):
            if r[field] != budget[field] or r[field] != read(edge / "qwen_grouped.json")[field]:
                raise ValueError(f"Qwen protocol mismatch: {field}")
        if r["weight_sha256"] != expected_weight:
            raise ValueError("Unrecognized Qwen model")
        if budget["status"] == "complete":
            match_historical(budget, hist)
            if [v["threshold_sha256"] for v in budget["layers"]] != [
                v["threshold_sha256"] for v in r["layers"]
            ]:
                raise ValueError("Thresholds changed under allocator budget")
        data[backend] = dict(
            started=r["started"],
            seconds=r["wall_seconds"],
            clipping_s=r["clip_seconds"],
            peak_allocated_mib=r["memory"]["cuda_allocated_peak_mib"],
            peak_reserved_mib=r["memory"]["cuda_reserved_peak_mib"],
            peak_rss_mib=r["memory"]["process_hwm_mib"],
            min_available_mib=r["memory"]["min_available_mib"],
            matching_scales=matched,
            budget_mib=budget["budget_mib"],
            budget_status=budget["status"],
            budget_layers=len(budget["layers"]),
            budget_stage=budget.get("failed_stage"),
            budget_peak_allocated_mib=budget["memory"]["cuda_allocated_peak_mib"],
            budget_peak_reserved_mib=budget["memory"]["cuda_reserved_peak_mib"],
            budget_context=budget.get("clip_context"),
        )
    a, b = data["broadcast"], data["grouped"]
    data.update(
        wall_speedup=a["seconds"] / b["seconds"],
        clip_speedup=a["clipping_s"] / b["clipping_s"],
        allocated_reduction_pct=100 * (1 - b["peak_allocated_mib"] / a["peak_allocated_mib"]),
        rss_reduction_pct=100 * (1 - b["peak_rss_mib"] / a["peak_rss_mib"]),
    )
    return data


def check_opt_provenance(local):
    from jetson_awq.assets.opt import OPT_SHA256
    from jetson_awq.assets.pile import OUTPUT_SHA256, REVISION

    expected = dict(
        model="facebook/opt-1.3b",
        weight_sha256=OPT_SHA256["pytorch_model.bin"],
        device="cuda",
        dtype="torch.float16",
        bits=3,
        group_size=128,
        zero_point=True,
        input_shape=[60, 512],
        batch=4,
        seed=42,
        search_grid=20,
        clip_grid=10,
        source_revision=REVISION,
        pile_file_sha256=OUTPUT_SHA256,
        cache_used=False,
    )
    for key, value in expected.items():
        if local.get(key) != value:
            raise ValueError(f"Unexpected OPT calibration setting: {key}")


def check_same_evaluation(first, other):
    fields = (
        "model",
        "model_sha256",
        "split",
        "dataset",
        "test_sha256",
        "tokens_sha256",
        "tokenizer",
        "precision",
        "device",
        "torch",
        "transformers",
        "eval_script_sha256",
        "total_tokens",
        "seqlen",
        "blocks",
        "predicted_tokens",
    )
    for field in fields:
        if not first.get(field) or first[field] != other.get(field):
            raise ValueError(f"Incompatible OPT evaluation: {field}")


def paper_summary(paper):
    validate_paper(paper)
    local = read(paper / "opt_calibration.json")
    check_layers(local)
    check_opt_provenance(local)
    if not all(
        len(row["searches"]) == 4
        and len(row["rows_per_clip"]) == 4
        and set(row["rows_per_clip"].values()) == {512}
        and all(
            len(g["mse"]) == 20 and g["index"] == min(range(20), key=g["mse"].__getitem__)
            for g in row["searches"]
        )
        for row in local["layers"]
    ):
        raise ValueError("Inconsistent local scale or clipping grids")
    table = {}
    base = read(paper / "opt_fp16.json")
    if (
        base["test_sha256"] != read(ROOT / "data/hashes.json")["data/test.parquet"]
        or base["split"] != "test"
        or base["dataset"] != "wikitext-2-raw-v1"
    ):
        raise ValueError("Expected the pinned WikiText test data")
    for method in (*REF, "grouped"):
        e = read(paper / f"opt_{method}.json")
        check_ppl(e)
        check_same_evaluation(base, e)
        quant = None if method == "fp16" else "W3A16-g128 asymmetric, simulated"
        if e.get("quantization") != quant:
            raise ValueError("Incorrect evaluation quantization")
        if e["model_sha256"] != local["weight_sha256"] or e["device"] != "cuda":
            raise ValueError("Unexpected evaluation setup")
        if method == "grouped" and e["calibration_input_sha256"] != local["input_sha256"]:
            raise ValueError("Local evaluation does not correspond to calibration")
        ref = REF.get(method)
        table[method] = dict(
            ppl=e["ppl"],
            paper_ppl=ref,
            relative_error_pct=100 * (e["ppl"] / ref - 1) if ref else None,
        )
    table.update(
        blocks=e["blocks"],
        predicted_tokens=e["predicted_tokens"],
        total_tokens=e["total_tokens"],
        tail_tokens=e["tail_tokens"],
        calibration_seconds=local["wall_seconds"],
        peak_allocated_mib=local["memory"]["cuda_allocated_peak_mib"],
        peak_rss_mib=local["memory"]["process_hwm_mib"],
        grouped_vs_official_pct=(table["grouped"]["ppl"] / table["official"]["ppl"] - 1) * 100,
    )
    official = read(paper / "opt_official.json")["block_mean_nll"]
    grouped = read(paper / "opt_grouped.json")["block_mean_nll"]
    deltas = [a - b for a, b in zip(grouped, official)]
    table.update(
        grouped_lower_nll_blocks=sum(d < 0 for d in deltas), mean_paired_delta_nll=mean(deltas)
    )
    return table


def summary(edge, paper):
    paths = (
        [scale_reference(edge)]
        + [
            edge / f"{prefix}_{b}.json"
            for prefix in ("qwen", "budget")
            for b in ("grouped", "broadcast")
        ]
        + [paper / f"opt_{name}.json" for name in (*REF, "grouped", "calibration")]
    )
    return dict(
        qwen=qwen_summary(edge),
        opt=paper_summary(paper),
        input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", type=Path, required=True)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Only write to a fresh file")
    args = parser.parse_args()
    body = json.dumps(summary(args.edge, args.paper), ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            f.write(body + "\n")
    print(body)
