
from pathlib import Path

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore


def main():
    # Project paths
    project_root = Path(__file__).resolve().parents[1]
    dataset_path = project_root / "dataset"

    # Load the screw dataset
    datamodule = MVTecAD(
        root=str(dataset_path),
        category="screw",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )

    # Initialize PatchCore
    model = Patchcore()

    # Configure GPU training
    engine = Engine(
        accelerator="gpu",
        devices=1,
        max_epochs=1,
    )

    print("Starting PatchCore training...")

    engine.fit(
        model=model,
        datamodule=datamodule,
    )

    print("Training complete!")


if __name__ == "__main__":
    main()
