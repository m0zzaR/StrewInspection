
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Find project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATASET_DIR = PROJECT_DIR / "dataset" / "screw"

# Categories to inspect
categories = [
    "good",
    "manipulated_front",
    "scratch_head",
    "scratch_neck",
    "thread_side",
    "thread_top"
]

print("\nSCREW DATASET INSPECTION")
print("=" * 40)

# Count training images
train_folder = DATASET_DIR / "train" / "good"
train_images = list(train_folder.glob("*.png"))

print(f"Training images (good): {len(train_images)}")

# Count test images
print("\nTEST IMAGES")

for category in categories:

    folder = DATASET_DIR / "test" / category
    images = list(folder.glob("*.png"))

    print(f"{category}: {len(images)}")


# Display example images
fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for i, category in enumerate(categories):

    folder = DATASET_DIR / "test" / category
    images = sorted(folder.glob("*.png"))

    if len(images) == 0:
        print(f"WARNING: No images found for {category}")
        continue

    # Load first image
    image = cv2.imread(str(images[0]))

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Display image
    ax = axes.flat[i]
    ax.imshow(image)
    ax.set_title(category)
    ax.axis("off")

plt.tight_layout()
plt.show()
