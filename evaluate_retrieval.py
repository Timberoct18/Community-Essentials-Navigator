import csv
import json
from pathlib import Path

import pandas as pd

from app import (
    DATA_PATH,
    SEMANTIC_MIN_SIMILARITY,
    load_resources,
    semantic_search,
    semantic_search_raw,
)


PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_PATH = PROJECT_ROOT / "evaluation_queries.json"
DETAILS_PATH = PROJECT_ROOT / "retrieval_evaluation_results.csv"


def evaluate():
    resources = load_resources(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    with EVALUATION_PATH.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)

    def calculate_metrics(retriever):
        relevant_precision = []
        relevant_recall = []
        hit_count = 0
        relevant_count = 0
        clearly_irrelevant_count = 0
        ambiguous_count = 0
        clearly_irrelevant_false_positives = 0
        ambiguous_false_positives = 0
        details = []

        for case in cases:
            results = retriever(
                resources, case["query"], "All cities", "All food resources"
            )
            returned_ids = results["id"].tolist()
            expected_ids = set(case["expected_ids"])
            returned_relevant = [
                resource_id
                for resource_id in returned_ids
                if resource_id in expected_ids
            ]

            if case["category"] == "relevant":
                relevant_count += 1
                precision = (
                    len(returned_relevant) / len(returned_ids)
                    if returned_ids else 0.0
                )
                recall = (
                    len(returned_relevant) / len(expected_ids)
                    if expected_ids else 0.0
                )
                relevant_precision.append(precision)
                relevant_recall.append(recall)
                hit_count += int(bool(returned_relevant))
            elif case["category"] == "irrelevant":
                clearly_irrelevant_count += 1
                clearly_irrelevant_false_positives += int(bool(returned_ids))
            elif case["category"] == "ambiguous":
                ambiguous_count += 1
                ambiguous_false_positives += int(bool(returned_ids))

            details.append({
                "query": case["query"],
                "category": case["category"],
                "expected_ids": "|".join(sorted(expected_ids)),
                "returned_ids": "|".join(returned_ids),
                "hit": bool(returned_relevant),
                "notes": case["notes"],
            })

        return {
            "precision": sum(relevant_precision) / relevant_count if relevant_count else 0.0,
            "recall": sum(relevant_recall) / relevant_count if relevant_count else 0.0,
            "hit_rate": hit_count / relevant_count if relevant_count else 0.0,
            "clearly_irrelevant_fp": clearly_irrelevant_false_positives,
            "clearly_irrelevant_count": clearly_irrelevant_count,
            "clearly_irrelevant_fp_rate": (
                clearly_irrelevant_false_positives / clearly_irrelevant_count
                if clearly_irrelevant_count else 0.0
            ),
            "ambiguous_fp": ambiguous_false_positives,
            "ambiguous_count": ambiguous_count,
            "ambiguous_fp_rate": (
                ambiguous_false_positives / ambiguous_count
                if ambiguous_count else 0.0
            ),
            "combined_negative_fp": (
                clearly_irrelevant_false_positives + ambiguous_false_positives
            ),
            "combined_negative_count": clearly_irrelevant_count + ambiguous_count,
            "details": details,
        }

    raw = calculate_metrics(semantic_search_raw)
    application = calculate_metrics(semantic_search)

    with DETAILS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "measurement",
                "query",
                "category",
                "expected_ids",
                "returned_ids",
                "hit",
                "notes",
            ],
        )
        writer.writeheader()
        for measurement, details in (
            ("raw_semantic", raw["details"]),
            ("application_level", application["details"]),
        ):
            for detail in details:
                writer.writerow({"measurement": measurement, **detail})

    print("Retrieval evaluation")
    print(f"Number of test queries: {len(cases)}")
    print(f"Relevant queries: {sum(c['category'] == 'relevant' for c in cases)}")
    print(
        "Clearly irrelevant queries: "
        f"{sum(c['category'] == 'irrelevant' for c in cases)}"
    )
    print(f"Ambiguous queries: {sum(c['category'] == 'ambiguous' for c in cases)}")
    print(f"Semantic threshold: {SEMANTIC_MIN_SIMILARITY:.2f}")
    print("Raw semantic retrieval:")
    print(f"  Precision@5: {raw['precision']:.3f}")
    print(f"  Recall@5: {raw['recall']:.3f}")
    print(f"  Hit Rate@5: {raw['hit_rate']:.3f}")
    print(
        "  Clearly irrelevant false-positive rate: "
        f"{raw['clearly_irrelevant_fp_rate']:.3f}"
    )
    print(f"  Ambiguous false-positive rate: {raw['ambiguous_fp_rate']:.3f}")
    print("Application-level retrieval:")
    print(f"  Precision@5: {application['precision']:.3f}")
    print(f"  Recall@5: {application['recall']:.3f}")
    print(f"  Hit Rate@5: {application['hit_rate']:.3f}")
    print(
        "  Clearly irrelevant false-positive rate: "
        f"{application['clearly_irrelevant_fp_rate']:.3f}"
    )
    print(
        f"  Ambiguous false-positive rate: {application['ambiguous_fp_rate']:.3f}"
    )
    print(f"Detailed results: {DETAILS_PATH}")


if __name__ == "__main__":
    evaluate()
