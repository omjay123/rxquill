"""Run Qwen image-grounded QA evaluation without modifying ground truth."""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rxquill.application import RxQuillApplication
from rxquill.core.benchmark_repository import BenchmarkDatasetRepository


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data/generated/benchmark/benchmark_questions.jsonl"
MANIFEST_PATH = ROOT / "data/generated/benchmark/image_generation_manifest.json"
OUTPUT_PATH = ROOT / "data/generated/benchmark/benchmark_evaluation_report.json"

REFERENCE_REQUIRED_QUESTION = "HV-IMG-003-REFERENCE_MATCH"


def load_manifest() -> dict[str, dict[str, Any]]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("images", [])
    return {item["image_id"]: item for item in items}


def normalize_answer(value: Any, expected: Any) -> Any:
    """Normalize a model answer to the ground-truth data type."""

    if isinstance(expected, bool):
        if isinstance(value, bool):
            return value

        text = str(value).strip().lower()
        true_values = {"true", "yes", "y", "1", "present", "visible"}
        false_values = {"false", "no", "n", "0", "absent", "not visible"}

        if text in true_values:
            return True
        if text in false_values:
            return False
        return None

    if isinstance(expected, int) and not isinstance(expected, bool):
        if isinstance(value, int) and not isinstance(value, bool):
            return value

        if isinstance(value, float) and value.is_integer():
            return int(value)

        text = str(value).strip().lower()
        word_numbers = {
            "zero": 0, "none": 0, "no people": 0,
            "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10,
        }

        if text in word_numbers:
            return word_numbers[text]

        match = re.search(r"(?<!\d)\d+(?!\d)", text)
        return int(match.group()) if match else None

    if isinstance(expected, str):
        text = str(value).strip().lower()

        if text in {"none", "no text", "no visible text", "no text visible"}:
            return "none"

        if "no visible text" in text or "no text is visible" in text:
            return "none"

        if "german" in text or "deutsch" in text:
            return "German"

        if "english" in text:
            return "English"

        if "hindi" in text:
            return "Hindi"

        return text

    return value


def evaluate_question(
    app: RxQuillApplication,
    record: Any,
    image_path: Path,
    skill_instructions: str,
) -> dict[str, Any]:
    expected = record.ground_truth

    expected_type = (
        "boolean" if isinstance(expected, bool)
        else "integer" if isinstance(expected, int)
        else "string"
    )

    system_prompt = f"""
You are evaluating one visual question for the HealthVision AI
synthetic image benchmark.

Answer only from visible evidence in the supplied image.
Do not use the ground-truth answer or assume the scene specification
is correct. Do not guess.

Reusable image-grounded QA instructions:
{skill_instructions}

Return exactly one JSON object with these fields:
- answer: the direct answer, using the expected JSON type
- evidence: an array of short descriptions of visible evidence
- uncertainties: an array of unresolved uncertainties
- requires_human_review: a boolean

Expected answer type: {expected_type}

For integer questions, answer with an integer.
For yes/no questions, answer with a JSON boolean.
For language questions, answer with the language name, or "none"
if no visible text is present.

Do not provide confidence scores. Do not invent evidence regions.
"""

    user_prompt = f"""
Question: {record.question}

Inspect the supplied image and answer this question only.
Return JSON only.
"""

    raw = app.vlm_client.analyze(
        image_path=image_path,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        json_mode=True,
    )

    payload = app.vlm_client.parse_json(raw)

    if "answer" not in payload:
        raise ValueError("Model JSON did not contain an answer field.")

    answer = normalize_answer(payload["answer"], expected)
    correct = answer == expected if answer is not None else False

    evidence = payload.get("evidence", [])
    uncertainties = payload.get("uncertainties", [])

    if not isinstance(evidence, list):
        evidence = [str(evidence)]

    if not isinstance(uncertainties, list):
        uncertainties = [str(uncertainties)]

    return {
        "status": "EVALUATED",
        "model_answer_raw": payload["answer"],
        "normalized_answer": answer,
        "ground_truth": expected,
        "correct": correct,
        "evidence": [str(item) for item in evidence],
        "uncertainties": [str(item) for item in uncertainties],
        "requires_human_review": bool(
            payload.get("requires_human_review", False)
        ),
        "error": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N eligible questions (0 = all).",
    )
    args = parser.parse_args()

    print("Loading benchmark records...")
    records = BenchmarkDatasetRepository(DATASET_PATH).load()
    manifest = load_manifest()

    print(f"Loaded {len(records)} questions.")
    print("Initializing RxQuill application and shared VLM client...")

    app = RxQuillApplication(project_root=ROOT)

    if not app.vlm_client.is_available():
        raise RuntimeError(
            "Ollama is unavailable. Start Ollama and verify qwen3-vl:4b."
        )

    skill = app.skill_registry.get("SKILL_IMAGE_GROUNDED_QA")
    skill_instructions = skill.instructions

    eligible = [
        record for record in records
        if record.question_id != REFERENCE_REQUIRED_QUESTION
    ]

    if args.limit > 0:
        eligible = eligible[:args.limit]

    results = []

    for index, record in enumerate(records, start=1):
        print(
            f"\n[{index}/{len(records)}] {record.question_id}",
            flush=True,
        )

        if record.question_id == REFERENCE_REQUIRED_QUESTION:
            results.append({
                "question_id": record.question_id,
                "image_id": record.image_id,
                "question": record.question,
                "status": "REFERENCE_REQUIRED",
                "ground_truth": record.ground_truth,
                "correct": None,
                "error": (
                    "The actual reference image HV-REF-001 is not available "
                    "in the current image assets. This question was not sent "
                    "to the model."
                ),
            })
            print("  Skipped: reference image required.")
            continue

        if record not in eligible:
            results.append({
                "question_id": record.question_id,
                "image_id": record.image_id,
                "question": record.question,
                "status": "NOT_RUN_LIMIT",
                "ground_truth": record.ground_truth,
                "correct": None,
                "error": "Excluded by --limit.",
            })
            continue

        item = manifest.get(record.image_id)

        if not item:
            result = {
                "status": "FAILED",
                "error": "Image ID missing from generation manifest.",
                "correct": False,
            }
        else:
            image_path = (ROOT / item["image_path"]).resolve()

            if not image_path.is_file():
                result = {
                    "status": "FAILED",
                    "error": f"Image file not found: {image_path}",
                    "correct": False,
                }
            else:
                try:
                    result = evaluate_question(
                        app=app,
                        record=record,
                        image_path=image_path,
                        skill_instructions=skill_instructions,
                    )
                except Exception as exc:
                    result = {
                        "status": "FAILED",
                        "error": f"{type(exc).__name__}: {exc}",
                        "correct": False,
                    }

        result.update({
            "question_id": record.question_id,
            "image_id": record.image_id,
            "question": record.question,
        })
        results.append(result)

        if result["status"] == "EVALUATED":
            print(
                f"  GT={record.ground_truth!r} | "
                f"Prediction={result['normalized_answer']!r} | "
                f"Correct={result['correct']}"
            )
        else:
            print(f"  FAILED: {result['error']}")

    scored = [
        item for item in results
        if item["status"] in {"EVALUATED", "FAILED"}
    ]
    evaluated = [
        item for item in results
        if item["status"] == "EVALUATED"
    ]

    correct_count = sum(
        item["correct"] is True for item in evaluated
    )

    by_type = defaultdict(lambda: {"total": 0, "correct": 0})

    for record, result in zip(records, results):
        if result["status"] not in {"EVALUATED", "FAILED"}:
            continue

        value = record.ground_truth
        answer_type = (
            "boolean" if isinstance(value, bool)
            else "integer" if isinstance(value, int)
            else "string"
        )

        by_type[answer_type]["total"] += 1
        if result["correct"] is True:
            by_type[answer_type]["correct"] += 1

    metrics = {
        "eligible_questions": len(eligible),
        "evaluated_questions": len(evaluated),
        "failed_questions": sum(
            item["status"] == "FAILED" for item in results
        ),
        "correct_answers": correct_count,
        "accuracy": (
            round(correct_count / len(scored), 4)
            if scored else None
        ),
        "accuracy_denominator": len(scored),
        "reference_required_questions": sum(
            item["status"] == "REFERENCE_REQUIRED" for item in results
        ),
        "not_run_due_to_limit": sum(
            item["status"] == "NOT_RUN_LIMIT" for item in results
        ),
        "by_answer_type": {},
    }

    for answer_type, counts in by_type.items():
        metrics["by_answer_type"][answer_type] = {
            **counts,
            "accuracy": round(
                counts["correct"] / counts["total"], 4
            ) if counts["total"] else None,
        }

    report = {
        "benchmark": "HealthVision AI Synthetic Image QA Benchmark",
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "model": app.vlm_client.model,
        "dataset_path": str(DATASET_PATH.relative_to(ROOT)),
        "evaluation_method": "single_image_question_answering",
        "ground_truth_modified": False,
        "human_answer_verification_performed": False,
        "metrics": metrics,
        "results": results,
        "interpretation": (
            "Model agreement is not human answer verification. "
            "All canonical answer_verified flags remain unchanged."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(metrics, indent=2))
    print(f"\nReport saved to: {OUTPUT_PATH.relative_to(ROOT)}")
    print("Canonical benchmark JSONL was not modified.")


if __name__ == "__main__":
    main()
