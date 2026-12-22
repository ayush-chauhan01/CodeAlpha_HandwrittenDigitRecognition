import joblib
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageFilter

# Load the trained model
model = joblib.load("models/handwritten_digit_model.pkl")


def preprocess_image(image_path):

    # Open image and convert to grayscale
    image = Image.open(image_path).convert("L")

    # Invert black handwriting on white background
    image = ImageOps.invert(image)

    # Improve contrast
    image = ImageOps.autocontrast(image)

    # Apply thresholding
    image = image.point(lambda p: 255 if p > 100 else 0)

    # Make thin strokes thicker
    image = image.filter(ImageFilter.MaxFilter(3))

    # Find digit boundaries
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("No handwritten digit detected.")

    # Crop around the digit
    image = image.crop(bbox)

    # Resize while maintaining proportions
    image.thumbnail((6, 6))

    # Create an 8x8 black canvas
    canvas = Image.new("L", (8, 8), 0)

    # Centre the digit
    x = (8 - image.width) // 2
    y = (8 - image.height) // 2

    canvas.paste(image, (x, y))

    # Convert to NumPy array
    image_array = np.array(canvas, dtype=np.float32)

    # Scale pixel values to match training dataset
    image_array = image_array / 255.0 * 16.0

    # Flatten image
    image_array = image_array.reshape(1, -1)

    return image_array, canvas


def predict_digit(image_path):

    image_array, processed_image = preprocess_image(image_path)

    # Predict digit
    prediction = model.predict(image_array)[0]

    print("\nHANDWRITTEN DIGIT PREDICTION")
    print("----------------------------")
    print("Predicted Digit:", prediction)

    # Display original and processed images
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    original = Image.open(image_path).convert("L")

    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(processed_image, cmap="gray")
    axes[1].set_title(f"Processed Image: {prediction}")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


# Main program
if __name__ == "__main__":

    image_path = input("Enter handwritten digit image path: ")

    try:
        predict_digit(image_path)

    except FileNotFoundError:
        print("Error: Image file not found.")

    except Exception as e:
        print("Error:", e)