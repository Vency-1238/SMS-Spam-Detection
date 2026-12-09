import argparse
import sys
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "artifacts" / "model.joblib"


NUMBER_TO_LABEL = {0: "HAM", 1: "SPAM"}


def load_model():
    """Load the saved pipeline, with clear errors for common problems."""
    if not MODEL_FILE.exists():
        print("ERROR: Trained model not found.")
        print(f"Expected location: {MODEL_FILE}")
        print("Train the model first:")
        print("  python code/train.py")
        return None

    try:
        model = joblib.load(MODEL_FILE)
    except Exception as exc:
        print("ERROR: The model file exists but could not be loaded.")
        print(f"Details: {exc}")
        print("Try retraining the model with: python code/train.py")
        return None

    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        print("ERROR: The model file does not contain a usable classifier pipeline.")
        print("Retrain it with: python code/train.py")
        return None

    return model


def predict_message(model, message):
    """Predict one message and print both class probabilities."""
    predicted_class = int(model.predict([message])[0])
    probabilities = model.predict_proba([message])[0]

    classes = [int(label) for label in model.classes_]
    spam_probability = float(probabilities[classes.index(1)])
    ham_probability = float(probabilities[classes.index(0)])

    print(f"Message: {message}")
    print(f"Prediction: {NUMBER_TO_LABEL[predicted_class]}")
    print(f"Spam Probability: {spam_probability * 100:.2f}%")
    print(f"Ham Probability: {ham_probability * 100:.2f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Classify one SMS message as SPAM or HAM.",
        epilog='Example: python code/predict.py "Congratulations! You won a free prize"',
    )
    parser.add_argument(
        "message",
        nargs="*",
        help="SMS text to classify. Quote it when it contains spaces.",
    )
    args = parser.parse_args()

    model = load_model()
    if model is None:
        return 1

    if args.message:
        message = " ".join(args.message)
    else:
        try:
            message = input("Enter an SMS message: ")
        except (EOFError, KeyboardInterrupt):
            print("\nNo message entered.")
            return 1

    if not message.strip():
        print("ERROR: The message is empty. Please provide SMS text.")
        print('Example: python code/predict.py "Congratulations! You won a free prize"')
        return 1

    try:
        predict_message(model, message)
    except Exception as exc:
        print(f"ERROR: Prediction failed.\nDetails: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
