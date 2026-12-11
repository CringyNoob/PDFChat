"""Automated 25-question benchmark runner (offline retrieval & live API modes)."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT, get_settings
from app.retrieval.hybrid_retriever import HybridRetriever


def _check_answer_keywords(answer_text: str, must_contain_any: list[list[str]]) -> bool:
    """Return True if every group in must_contain_any has at least one substring match."""
    lowered = answer_text.lower()
    for group in must_contain_any:
        if not any(variant.lower() in lowered for variant in group):
            return False
    return True


def run_retrieval_eval(questions: list[dict[str, Any]], top_k: int) -> int:
    """Evaluate offline hybrid retrieval recall without calling Gemini."""
    settings = get_settings()
    retriever = HybridRetriever.from_disk(
        chunks_path=settings.chunks_path,
        faiss_index_path=settings.faiss_index_path,
        embedding_model=settings.embedding_model,
    )

    by_cat: dict[str, list[bool]] = defaultdict(list)
    print(f"=== OFFLINE RETRIEVAL BENCHMARK (top_k={top_k}) ===")
    for item in questions:
        if item["expect_unanswerable"]:
            continue
        hits = retriever.retrieve(item["question"], top_k=top_k)
        exp_pages = set(item["expected_pages"])
        exp_label = item.get("expected_label")

        matched = False
        for h in hits:
            page_ok = h.chunk.page in exp_pages
            label_ok = True if exp_label is None else (h.chunk.label == exp_label)
            if page_ok and label_ok:
                matched = True
                break

        by_cat[item["category"]].append(matched)
        status_str = "PASS" if matched else "MISS"
        got_preview = [(h.chunk.page, h.chunk.type, h.chunk.label) for h in hits[:4]]
        print(
            f"  [{status_str}] {item['id']:4s} ({item['category']:11s}) | "
            f"expected p.{sorted(exp_pages)} {exp_label!r} | top4={got_preview}"
        )

    total_ok = sum(sum(v) for v in by_cat.values())
    total_n = sum(len(v) for v in by_cat.values())
    print("\nSummary by category:")
    for cat, flags in by_cat.items():
        print(f"  {cat:12s}: {sum(flags)}/{len(flags)}")
    print(f"Total answerable retrieval recall@{top_k}: {total_ok}/{total_n}")
    return 0 if total_ok == total_n else 1


def run_live_eval(
    questions: list[dict[str, Any]],
    delay_seconds: float,
    output_path: Path,
) -> int:
    """Run all 25 benchmark questions end-to-end against POST /ask via TestClient."""
    from fastapi.testclient import TestClient
    from app.main import create_app

    settings = get_settings()
    if not settings.gemini_api_key:
        print("ERROR: GEMINI_API_KEY is not set in .env or environment.")
        return 2

    app = create_app(settings)
    results: list[dict[str, Any]] = []
    by_cat: dict[str, list[bool]] = defaultdict(list)

    with TestClient(app) as client:
        for idx, item in enumerate(questions):
            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            resp = client.post("/ask", json={"question": item["question"]})
            if resp.status_code != 200:
                row = {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "status_code": resp.status_code,
                    "passed": False,
                    "answer": resp.text,
                    "sources": [],
                    "citation_ok": False,
                    "answer_ok": False,
                }
                results.append(row)
                by_cat[item["category"]].append(False)
                print(f"  [FAIL HTTP {resp.status_code}] {item['id']}: {resp.text[:120]}", flush=True)
                continue

            body = resp.json()
            answer = body.get("answer", "")
            sources = body.get("sources", [])
            answer_ok = _check_answer_keywords(answer, item["must_contain_any"])

            if item["expect_unanswerable"]:
                citation_ok = len(sources) == 0
            else:
                exp_pages = set(item["expected_pages"])
                exp_label = item.get("expected_label")
                citation_ok = any(
                    (s.get("page") in exp_pages)
                    and (exp_label is None or s.get("label") == exp_label)
                    for s in sources
                )

            passed = answer_ok and citation_ok
            by_cat[item["category"]].append(passed)
            row = {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "status_code": 200,
                "passed": passed,
                "answer_ok": answer_ok,
                "citation_ok": citation_ok,
                "answer": answer,
                "sources": sources,
                "latency_ms": resp.headers.get("X-Latency-Ms"),
                "prompt_tokens": resp.headers.get("X-Prompt-Tokens"),
                "completion_tokens": resp.headers.get("X-Completion-Tokens"),
                "estimated_cost_usd": resp.headers.get("X-Estimated-Cost-USD"),
            }
            results.append(row)
            tag = "PASS" if passed else f"FAIL(ans={answer_ok},cit={citation_ok})"
            print(f"  [{tag}] {item['id']:4s} ({item['category']:11s}) | sources={sources}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    total_ok = sum(sum(v) for v in by_cat.values())
    total_n = sum(len(v) for v in by_cat.values())
    print("\n=== LIVE EVALUATION SUMMARY ===")
    for cat, flags in by_cat.items():
        print(f"  {cat:12s}: {sum(flags)}/{len(flags)}")
    print(f"Total passed: {total_ok}/{total_n} -> saved to {output_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NidusLab PDF Chatbot.")
    parser.add_argument(
        "--mode",
        choices=["retrieval", "live"],
        default="retrieval",
        help="Run offline retrieval recall check or full live POST /ask benchmark.",
    )
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--delay", type=float, default=4.5)
    args = parser.parse_args()

    bench_path = PROJECT_ROOT / "tests" / "benchmark_questions.json"
    questions = json.loads(bench_path.read_text(encoding="utf-8"))

    if args.mode == "retrieval":
        raise SystemExit(run_retrieval_eval(questions, top_k=args.top_k))
    else:
        out_path = PROJECT_ROOT / "data" / "processed" / "eval_results.json"
        raise SystemExit(run_live_eval(questions, delay_seconds=args.delay, output_path=out_path))


if __name__ == "__main__":
    main()
