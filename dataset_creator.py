import os
from PIL import Image
import numpy as np
import pandas as pd

# Directory containing images
image_dir = "bn"

# Initialize lists to store flattened images and labels
flattened_images = []
labels = []

# Loop through each image in the directory
for image_name in os.listdir(image_dir):
    if image_name.endswith(".jpg") or image_name.endswith(".png"):  # Check for image files
        # Load the image
        image_path = os.path.join(image_dir, image_name)
        image = Image.open(image_path).convert("L")  # Convert to grayscale

        # Resize the image (optional, but recommended for consistency)

        # Convert the image to a NumPy array
        image_array = np.array(image)

        # Binarize the image (pixel values will be 0 or 1)
        threshold = 0  # Midpoint of 0-255 grayscale range
        binary_image = (image_array == threshold).astype(int)

        # Flatten the binary image (convert to 1D array)
        flattened_image = binary_image.flatten()

        # Extract the label from the image name (last number before the file extension)
        label = int(image_name.split(".")[0].split("-")[-1])

        # Append to lists
        flattened_images.append(flattened_image)
        labels.append(label)

# Convert lists to a DataFrame
df = pd.DataFrame(flattened_images)
df["label"] = labels

# Save the DataFrame to a CSV file
output_csv = "image_dataset.csv"
df.to_csv(output_csv, index=False)

print(f"Dataset saved to {output_csv}")