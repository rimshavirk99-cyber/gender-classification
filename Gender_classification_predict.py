"""
gender_classification_predict.py — Command line gender classification
Usage: python gender_classification_predict.py --image path/to/image.jpg
Uses DeepFace for 96%+ accuracy.
"""

import argparse
import os
from deepface import DeepFace


def classify(image_path):
    if not os.path.exists(image_path):
        return None, f"File not found: {image_path}"

    try:
        results = DeepFace.analyze(
            img_path          = image_path,
            actions           = ["gender", "age"],
            enforce_detection = False,
            silent            = True
        )

        if isinstance(results, dict):
            results = [results]

        output = []
        for r in results:
            gender        = r.get("dominant_gender", "Man")
            age           = int(r.get("age", 25))
            gender_scores = r.get("gender", {})
            confidence    = gender_scores.get(gender) or gender_scores.get(gender.lower(), 0.0)
            confidence    = round(float(confidence), 1)

            is_child = age < 18
            if gender == "Man":
                label = "Boy" if is_child else "Male"
            else:
                label = "Girl" if is_child else "Female"

            output.append({
                "label":      label,
                "gender":     gender,
                "age":        age,
                "confidence": confidence
            })

        return output, None

    except Exception as e:
        return None, str(e)


def main():
    parser = argparse.ArgumentParser(description="Gender Classification using DeepFace")
    parser.add_argument("--image", required=True, help="Path to the input image")
    args = parser.parse_args()

    print(f"\nAnalyzing: {args.image}")
    print("-" * 40)

    results, error = classify(args.image)

    if error:
        print(f"Error: {error}")
        return

    if not results:
        print("No face detected in the image.")
        return

    for i, r in enumerate(results):
        print(f"Face {i+1}:")
        print(f"  Result     : {r['label']}")
        print(f"  Gender     : {r['gender']}")
        print(f"  Age        : {r['age']} years")
        print(f"  Confidence : {r['confidence']}%")
        print("-" * 40)


if __name__ == "__main__":
    main()