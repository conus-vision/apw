"""Stage the English APW documentation and export the recorded v0.2 results."""
import csv
import json
from pathlib import Path

from speculative_full_model import ROOT, OUT

PACKAGE = ROOT.parent / "APW"


def stage_docs(source, package):
    """Keep the Markdown in the source tree as the single editable copy."""
    repo = package / "github"
    repo.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "THIRD_PARTY.md"):
        (repo / name).write_bytes((source / name).read_bytes())
    for folder in ("docs", "outputs"):
        (repo / folder).mkdir(parents=True, exist_ok=True)
        for path in (source / folder).glob("*.md"):
            if not path.name.lower().endswith("_ru.md"):
                (repo / folder / path.name).write_bytes(path.read_bytes())

    prompt = "CONTINUE_RESEARCH_VSCODE.md"
    (package / "prompts").mkdir(parents=True, exist_ok=True)
    (package / "prompts" / prompt).write_bytes((repo / "docs" / prompt).read_bytes())
    (package / "00_START_HERE.md").write_text(
        "# Adaptive Packed Weights\n\n"
        "Start with the [overview](github/README.md), [results](github/docs/RESULTS.md) "
        "and [setup instructions](github/docs/REPRODUCIBILITY.md). "
        "The private package keeps the model in `models/`, adapters in `data/profiles/`, "
        "binaries in `runtime/` and the full research snapshot in `research/snapshot/`. "
        "Only `github/` contains the source distribution.\n",
        encoding="utf-8",
    )


def main():
    def read(name):
        return json.loads((OUT / name).read_text(encoding="utf-8"))

    benchmark = read("llama_vram_v2_final_bench_summary.json")
    quality = read("llama_vram_v2_quality_summary.json")
    original = read("llama_vram_v2_original_quality_summary.json")
    checks = read("llama_vram_v2_final_checks.json")
    assert set(benchmark) == {"original", "fast", "exact", "budget3"}
    summary = dict(
        version="0.2.0-experimental",
        date="2026-12-27",
        benchmark=benchmark,
        quality={k: v["summary"] for k, v in quality.items()},
        original_quality=original["summary"],
        checks=checks,
        all_three_targets_met=False,
    )
    # The accompanying narrative and tables describe this specific benchmark.
    recorded = OUT / "apw_v2_summary.json"
    if recorded.exists() and read(recorded.name) != summary:
        raise ValueError("Measurements differ from the v0.2 report. Review the report before replacing its data.")

    report = (ROOT.parent / "docs" / "RESULTS.md").read_bytes()
    (OUT / "llama_cpp_vram_v2_report.md").write_bytes(report)
    stage_docs(ROOT.parent, PACKAGE)
    with (OUT / "apw_v2_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "median_tokens_s", "local_vram_bytes", "saving_pct", "ttft_ms"])
        for name, row in benchmark.items():
            writer.writerow([name, row["median_tps"], row["max_observed_vram"],
                             row["vram_saving_pct"], row["median_ttft_ms"]])
    recorded.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("APW_DOCS_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
