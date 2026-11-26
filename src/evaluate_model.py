
from pathlib import Path
import csv

import torch

torch.serialization.add_safe_globals([getattr])

from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore


def main():
    # Locate project files
    project_root = Path(__file__).resolve().parents[1]

    test_folder = project_root / "dataset" / "screw" / "test"

    checkpoint = (
        project_root
        / "results"
        / "Patchcore"
        / "MVTecAD"
        / "screw"
        / "v2"
        / "weights"
        / "lightning"
        / "model.ckpt"
    )

    # Where the CSV report will be saved
    report_path = project_root / "results" / "evaluation_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    categories = [
        "good",
        "manipulated_front",
        "scratch_head",
        "scratch_neck",
        "thread_side",
        "thread_top",
    ]

    model = Patchcore()
    engine = Engine(accelerator="gpu", devices=1)

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0
    total = 0

    # Store one row for every image
    report_rows = []

    print("\nStarting full dataset evaluation...\n")

    for category in categories:
        folder = test_folder / category
        images = sorted(folder.glob("*.png"))

        if not images:
            print(f"WARNING: No images found in {category}")
            continue

        actual_defective = category != "good"

        dataset = PredictDataset(
            path=str(folder),
            image_size=(256, 256),
        )

        predictions = engine.predict(
            model=model,
            dataset=dataset,
            ckpt_path=str(checkpoint),
        )

        if predictions is None:
            print(f"ERROR: No predictions returned for {category}")
            continue

        category_correct = 0

        for index, prediction in enumerate(predictions):
            predicted_defective = (
                int(torch.as_tensor(prediction.pred_label).item()) == 1
            )

            anomaly_score = float(
                torch.as_tensor(prediction.pred_score).item()
            )

            # Use the image path returned by Anomalib when available
            image_path = getattr(prediction, "image_path", None)

            if image_path is None:
                image_path = images[index]
            elif isinstance(image_path, (list, tuple)):
                image_path = image_path[0]

            image_name = Path(str(image_path)).name

            actual_label = "defective" if actual_defective else "normal"
            predicted_label = (
                "defective" if predicted_defective else "normal"
            )

            is_correct = actual_defective == predicted_defective

            report_rows.append({
                "image": image_name,
                "category": category,
                "actual_label": actual_label,
                "predicted_label": predicted_label,
                "anomaly_score": anomaly_score,
                "correct": is_correct,
            })

            total += 1

            if actual_defective and predicted_defective:
                true_positive += 1
                category_correct += 1

            elif not actual_defective and not predicted_defective:
                true_negative += 1
                category_correct += 1

            elif not actual_defective and predicted_defective:
                false_positive += 1

            else:
                false_negative += 1

        accuracy = category_correct / len(predictions) * 100

        print(
            f"{category}: "
            f"{category_correct}/{len(predictions)} correct "
            f"({accuracy:.1f}%)"
        )

    # Save the image-by-image report
    with open(report_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "category",
                "actual_label",
                "predicted_label",
                "anomaly_score",
                "correct",
            ],
        )
        writer.writeheader()
        writer.writerows(report_rows)

    # Calculate overall metrics
    correct = true_positive + true_negative

    accuracy = correct / total if total else 0

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Total images:       {total}")
    print(f"True positives:     {true_positive}")
    print(f"True negatives:     {true_negative}")
    print(f"False positives:    {false_positive}")
    print(f"False negatives:    {false_negative}")

    print(f"\nAccuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 score:  {f1 * 100:.2f}%")

    print("========================================")
    print(f"\nCSV report saved to:\n{report_path}")


if __name__ == "__main__":
    main()
