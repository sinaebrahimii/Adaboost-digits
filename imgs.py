import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the CSV file into a DataFrame
csv_file = "image_dataset.csv"
df = pd.read_csv(csv_file)

# Extract the image data (excluding the label column)
image_data = df.drop(columns=["label"]).values

# Extract the labels
labels = df["label"].values

# Define the original image shape (must match the shape used during flattening)
image_shape = (70,70)  # Example: 64x64 pixels

# Function to display images
def display_images(image_data, labels, image_shape, num_images=5):
    plt.figure(figsize=(10, 5))
    for i in range(num_images):
        # Reshape the flattened image back to its original shape
        image = image_data[i].reshape(image_shape)

        # Display the image
        plt.subplot(1, num_images, i + 1)
        plt.imshow(image, cmap="gray")
        plt.title(f"Label: {labels[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

# Display the first 5 images
display_images(image_data, labels, image_shape, num_images=5)