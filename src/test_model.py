
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

torch.serialization.add_safe_globals([getattr])

from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore


def main():
    # Locate the project and trained model
    project_root = Path(__file__).resolve().parents[1]

    checkpoint = (
        project_root
        / "results"
        / "Patchcore"
        / "MVTecAD"
        / "screw"
        / "latest"
        / "weights"
        / "lightning"
        / "model.ckpt"
    )

    # Select one defective screw image, change last entry to "good" to test a normal screw image
    image_folder = project_root / "dataset" / "screw" / "test" / "scratch_head"
    image_path = sorted(image_folder.glob("*.png"))[0]

    print(f"Testing image: {image_path.name}")

    # Load the image dataset
    dataset = PredictDataset(
        path=str(image_path),
        image_size=(256, 256),
    )

    # Initialize PatchCore and load its trained checkpoint
    model = Patchcore()
    engine = Engine(accelerator="gpu", devices=1)

    # Predict
    predictions = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=str(checkpoint),
    )

    # Display results
    if predictions:
        prediction = predictions[0]

        label = int(torch.as_tensor(prediction.pred_label).item())
        score = float(torch.as_tensor(prediction.pred_score).item())

        print("\nPrediction results:")
        print("Classification:", "DEFECTIVE" if label == 1 else "NORMAL")
        print(f"Anomaly score: {score:.4f}")

        # Display original image and anomaly heatmap
        anomaly_map = torch.as_tensor(prediction.anomaly_map).squeeze().cpu().numpy()

        original = Image.open(image_path)

        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(original)
        plt.title("Original Screw")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(anomaly_map, cmap="jet")
        plt.title("Anomaly Heatmap")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

    else:
        print("No predictions returned.")


if __name__ == "__main__":
    main()
