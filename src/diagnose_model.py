
from pathlib import Path
import csv

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

torch.serialization.add_safe_globals([getattr])

from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore


def main():
    # Locate project folders
    project_root = Path(__file__).resolve().parents[1]
    test_folder = project_root / "dataset" / "screw" / "test"

    checkpoint = (
        project_root / "results" / "Patchcore" / "MVTecAD"
        / "screw" / "v2" / "weights" / "lightning" / "model.ckpt"
    )

    # Diagnostic output folders
    output_folder = project_root / "results" / "diagnostics"
    image_folder = output_folder / "misclassified_images"

    image_folder.mkdir(parents=True, exist_ok=True)

    categories = [
        "good",
        "manipulated_front",
        "scratch_head",
        "scratch_neck",
        "thread_side",
        "thread_top",
    ]

    # Initialize model and GPU
    model = Patchcore()
    engine = Engine(accelerator="gpu", devices=1)

    report_rows = []

    print("\nRunning diagnostic evaluation...\n")

    for category in categories:
        folder = test_folder / category
        images = sorted(folder.glob("*.png"))

        if not images:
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
            print(f"Could not get predictions for {category}")
            continue

        for index, prediction in enumerate(predictions):

            # Read prediction
            predicted_defective = (
                int(torch.as_tensor(prediction.pred_label).item()) == 1
            )

            score = float(
                torch.as_tensor(prediction.pred_score).item()
            )

            # Determine image path
            image_path = getattr(prediction, "image_path", None)

            if image_path is None:
                image_path = images[index]
            elif isinstance(image_path, (list, tuple)):
                image_path = image_path[0]

            image_path = Path(str(image_path))

            # Determine whether prediction is correct
            correct = actual_defective == predicted_defective

            actual_label = (
                "defective" if actual_defective else "normal"
            )

            predicted_label = (
                "defective" if predicted_defective else "normal"
            )

            # Store information for CSV
            report_rows.append({
                "image": image_path.name,
                "category": category,
                "actual": actual_label,
                "predicted": predicted_label,
                "score": score,
                "correct": correct,
            })

            # Only generate detailed images for mistakes
            if correct:
                continue

            print(
                f"MISCLASSIFIED: {category}/{image_path.name} "
                f"| Actual: {actual_label} "
                f"| Predicted: {predicted_label} "
                f"| Score: {score:.4f}"
            )

            # Load original image
            original = Image.open(image_path).convert("RGB")

            # Get anomaly heatmap from PatchCore
            anomaly_map = (
                torch.as_tensor(prediction.anomaly_map)
                .squeeze()
                .detach()
                .cpu()
                .numpy()
            )

            # Normalize heatmap for display
            anomaly_map = np.nan_to_num(anomaly_map)

            # Create diagnostic visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(original)
            axes[0].set_title("Original Image")

            axes[1].imshow(
                anomaly_map,
                cmap="jet",
                vmin=0,
                vmax=max(float(anomaly_map.max()), 1e-8),
            )
            axes[1].set_title("Anomaly Heatmap")

            axes[2].imshow(original)
            axes[2].imshow(
                anomaly_map,
                cmap="jet",
                alpha=0.45,
                extent=(
                    0,
                    original.width,
                    original.height,
                    0,
                ),
            )
            axes[2].set_title("Heatmap Overlay")

            for axis in axes:
                axis.axis("off")

            fig.suptitle(
                f"{category}/{image_path.name} | "
                f"Actual: {actual_label} | "
                f"Predicted: {predicted_label} | "
                f"Score: {score:.4f}"
            )

            fig.tight_layout()

            output_name = (
                f"{category}_{image_path.stem}_diagnostic.png"
            )

            fig.savefig(
                image_folder / output_name,
                dpi=150,
                bbox_inches="tight",
            )

            plt.close(fig)

    # Save CSV report
    report_path = output_folder / "diagnostic_report.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "category",
                "actual",
                "predicted",
                "score",
                "correct",
            ],
        )

        writer.writeheader()
        writer.writerows(report_rows)

    # Summarize anomaly scores
    print("\n========== SCORE ANALYSIS ==========")

    groups = {
        "True negatives": [],
        "False positives": [],
        "True positives": [],
        "False negatives": [],
    }

    for row in report_rows:
        if row["actual"] == "normal":
            group = (
                "True negatives" if row["correct"]
                else "False positives"
            )
        else:
            group = (
                "True positives" if row["correct"]
                else "False negatives"
            )

        groups[group].append(row["score"])

    for name, scores in groups.items():
        if scores:
            print(
                f"{name}: {len(scores)} images | "
                f"Mean score: {np.mean(scores):.4f} | "
                f"Min: {np.min(scores):.4f} | "
                f"Max: {np.max(scores):.4f}"
            )

    print("\nDiagnostics complete!")
    print(f"CSV report: {report_path}")
    print(f"Diagnostic images: {image_folder}")


if __name__ == "__main__":
    main()
