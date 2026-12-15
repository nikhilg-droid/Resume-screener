"""Compare the fine-tuned BERT (ONNX, exactly as the app runs it) with a zero-shot LLM baseline
on the hand-checked holdout set. Writes docs/evaluation.md.

Metrics: span-level entity F1 (seqeval, macro and micro, per label with precision and recall),
token accuracy, and latency per text chunk and per whole resume.

  python ml/evaluate.py                                  # BERT vs Bedrock Nova Lite (AWS credentials)
  python ml/evaluate.py --llm-provider groq              # BERT vs Groq (GROQ_API_KEY)
  python ml/evaluate.py --skip-llm                       # BERT only

LLM answers are cached in data/llm_zero_shot_cache.jsonl, so a re-run does not call the LLM again.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

from seqeval.metrics import classification_report, f1_score

from datautils import ROOT, align_entities, read_jsonl, write_jsonl

sys.path.insert(0, str(ROOT / "backend"))
from resume_screener.bedrock import BedrockClient  # noqa: E402
from resume_screener.llm import GroqClient, LLMError  # noqa: E402
from resume_screener.ner import OnnxTagger  # noqa: E402
from resume_screener.text import LABELS, spans_to_bio  # noqa: E402

ZERO_SHOT_SYSTEM = """Extract named entities from a piece of a resume or job description.
Labels: SKILL (skills, tools, languages, methods), DEGREE (degrees and qualifications),
COLLEGE (universities, colleges, institutes, schools), COMPANY (organisations the person worked at),
YEARS_EXP (phrases giving an amount of work experience, e.g. "3 years").
Copy each entity text exactly from the input, list every mention in order, repeats included.
Reply with JSON only: {"entities": [{"text": "...", "label": "..."}]}"""


def score(true: list[list[str]], pred: list[list[str]]) -> dict:
    tokens = [(t, p) for ts, ps in zip(true, pred) for t, p in zip(ts, ps)]
    per_label = classification_report(true, pred, output_dict=True, zero_division=0)
    return {
        "token_accuracy": sum(t == p for t, p in tokens) / len(tokens) if tokens else 0.0,
        "macro_f1": f1_score(true, pred, average="macro", zero_division=0),
        "micro_f1": f1_score(true, pred, average="micro", zero_division=0),
        "per_label": {lab: per_label.get(lab, {}).get("f1-score", 0.0) for lab in LABELS},
        "per_label_pr": {lab: (per_label.get(lab, {}).get("precision", 0.0), per_label.get(lab, {}).get("recall", 0.0))
                         for lab in LABELS},
    }


def per_resume(rows, times):
    """Sum chunk times by document: the latency a recruiter waits for one resume."""
    by_doc: dict[str, float] = {}
    for r, t in zip(rows, times):
        if t is not None:
            by_doc[r.get("doc_id", r["id"])] = by_doc.get(r.get("doc_id", r["id"]), 0.0) + t
    return list(by_doc.values())


def run_bert(rows, model_dir):
    tagger = OnnxTagger(model_dir)
    tagger.tag(["warm", "up"])
    preds, times = [], []
    for r in rows:
        t0 = time.perf_counter()
        preds.append(tagger.tag(r["words"]))
        times.append(time.perf_counter() - t0)
    return preds, times


def make_client(provider, model):
    if provider == "bedrock":
        return BedrockClient(model, os.environ.get("AWS_REGION", "ap-south-1"), max_tokens=2048, temperature=0)
    return GroqClient(os.environ["GROQ_API_KEY"], model)


def run_llm(rows, provider, model, sleep):
    cache_path = ROOT / "data" / "llm_zero_shot_cache.jsonl"
    cache = {(c["id"], c["model"]): c for c in (read_jsonl(cache_path) if cache_path.exists() else [])}
    client = make_client(provider, model)
    preds, times = [], []
    for i, r in enumerate(rows):
        key = (r["id"], model)
        if key not in cache:
            msgs = [{"role": "system", "content": ZERO_SHOT_SYSTEM}, {"role": "user", "content": r["text"]}]
            for attempt in range(4):
                try:
                    t0 = time.perf_counter()
                    raw = client.chat_json(msgs)
                    seconds = time.perf_counter() - t0
                    break
                except LLMError as e:
                    print(f"{r['id']}: {e}", file=sys.stderr)
                    time.sleep(20 * (attempt + 1))
            else:
                raw, seconds = {"entities": []}, None
            cache[key] = {"id": r["id"], "model": model, "entities": raw.get("entities", []), "seconds": seconds}
            write_jsonl(cache_path, list(cache.values()))
            print(f"llm {i + 1}/{len(rows)}")
            time.sleep(sleep)
        c = cache[key]
        ents = c["entities"] if isinstance(c["entities"], list) else []
        _, tags = spans_to_bio(r["text"], align_entities(r["text"], [e for e in ents if isinstance(e, dict)]))
        preds.append(tags)
        times.append(c["seconds"])
    return preds, times


def fmt_ms(times):
    times = [t for t in times if t is not None]
    if not times:
        return "n/a"
    ms = statistics.median(times) * 1000
    return f"{ms:.1f} ms" if ms < 10 else f"{ms:,.0f} ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--model-dir", default="models/resume-ner")
    ap.add_argument("--llm-provider", choices=["bedrock", "groq"], default="bedrock")
    ap.add_argument("--llm-model", default=None,
                    help="default: BEDROCK_MODEL_ID or amazon.nova-lite-v1:0 (bedrock), GROQ_MODEL or llama-3.1-8b-instant (groq)")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()
    if args.llm_model is None:
        args.llm_model = (os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0") if args.llm_provider == "bedrock"
                          else os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"))

    rows = read_jsonl(ROOT / args.test)
    true = [r["tags"] for r in rows]
    checked = sum(bool(r.get("checked")) for r in rows)
    results = {}

    preds, times = run_bert(rows, ROOT / args.model_dir)
    results["Fine-tuned DistilBERT (ONNX, int8)"] = (score(true, preds), fmt_ms(times), fmt_ms(per_resume(rows, times)))
    print(classification_report(true, preds, digits=3, zero_division=0))

    if not args.skip_llm:
        preds, times = run_llm(rows, args.llm_provider, args.llm_model, args.sleep)
        name = f"{'Bedrock' if args.llm_provider == 'bedrock' else 'Groq'} {args.llm_model}, zero-shot"
        results[name] = (score(true, preds), fmt_ms(times), fmt_ms(per_resume(rows, times)))
        print(classification_report(true, preds, digits=3, zero_division=0))

    lines = [
        "# Evaluation: BERT vs LLM on the hand-checked test set",
        "",
        f"Test set: `{args.test}`, {len(rows)} examples ({checked} hand-checked), never used in training.",
        "F1 is entity-level (seqeval): an entity counts only if its span and label are both exactly right.",
        "Token accuracy counts every word, including the many `O` words, so it always looks high.",
        "Times are medians: per text chunk, and per resume (all its chunks). BERT runs on this machine's CPU;",
        "the LLM time includes the network round trip.",
        "",
        "| Model | Token accuracy | Macro F1 | Micro F1 | Time per chunk | Time per resume |",
        "|---|---|---|---|---|---|",
    ]
    for name, (s, ms, ms_doc) in results.items():
        lines.append(f"| {name} | {s['token_accuracy']:.3f} | {s['macro_f1']:.3f} | {s['micro_f1']:.3f} | {ms} | {ms_doc} |")
    lines += ["", "## F1 per label", "", "| Model | " + " | ".join(LABELS) + " |",
              "|---|" + "---|" * len(LABELS)]
    for name, (s, *_) in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{s['per_label'][l]:.3f}" for l in LABELS) + " |")
    lines += ["", "## Precision / recall per label", "", "| Model | " + " | ".join(LABELS) + " |",
              "|---|" + "---|" * len(LABELS)]
    for name, (s, *_) in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{p:.2f} / {r:.2f}" for p, r in (s['per_label_pr'][l] for l in LABELS)) + " |")
    lines += ["", "## Decision", "",
              "_Write one sentence here: which model you would put in production, and why._", ""]
    out = ROOT / "docs" / "evaluation.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps({k: v[0] | {"time_per_chunk": v[1], "time_per_resume": v[2]} for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    main()
