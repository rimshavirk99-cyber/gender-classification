# Gender Classification System

A face-based gender classification system that detects whether a person is **Male**, **Female**, **Boy**, or **Girl** from an image using DeepFace deep learning library.

---

## What This Project Does

This system takes a face image as input and classifies it into one of four categories:

| Label  | Condition                   |
|--------|-----------------------------|
| Male   | Detected as man, age ≥ 18   |
| Female | Detected as woman, age ≥ 18 |
| Boy    | Detected as man, age < 18   |
| Girl   | Detected as woman, age < 18 |

Supports **multiple faces** in a single image — each face gets its own label.

---

## How It Works

1. User uploads an image or takes a photo using webcam
2. **DeepFace** analyzes the face using VGG-Face neural network
3. Gender is classified as Man or Woman with confidence score
4. Age is estimated as exact years
5. If age < 18 → Boy or Girl | If age ≥ 18 → Male or Female

---

## Technologies Used

| Component      | Technology                        |
|----------------|-----------------------------------|
| Language       | Python 3.11                       |
| Face Analysis  | DeepFace (VGG-Face backbone)      |
| Face Drawing   | OpenCV                            |
| UI             | Streamlit                         |
| Dataset        | UTKFace (20,000+ labeled images)  |

---

## Model Accuracy

| Feature        | Performance     |
|----------------|-----------------|
| Gender         | 96%+            |
| Age estimation | ± 5 years       |
| Multiple faces | ✅ Supported    |
| Webcam input   | ✅ Supported    |

---

## Dataset

This project is based on the **UTKFace** dataset.

- 20,000+ face images
- Each image labeled with age, gender, and ethnicity
- Download from: https://susanqq.github.io/UTKFace/

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/gender-classification.git
cd gender-classification

# 2. Create virtual environment with Python 3.11
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

> First run will automatically download DeepFace model weights (~500MB). Internet required only once.

---

## Running the App

```bash
streamlit run gender_classification_app.py
```

Open `http://localhost:8501` in your browser.

### Option 2 — Command Line

```bash
python gender_classification_predict.py --image path/to/image.jpg
```

Example output:
```
Analyzing: test.jpg
----------------------------------------
Face 1:
  Result     : Female
  Gender     : Woman
  Age        : 26 years
  Confidence : 97.2%
----------------------------------------
```

---

## Project Structure

```
gender-classification/
│
├── gender_classification_app.py      # Streamlit web application
├── gender_classification_predict.py  # Command line prediction script
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## Limitations

- Works best with clear, front-facing images
- Age estimation can vary with image quality and lighting
- Same person may get slightly different results in different lighting conditions — this is normal as the model uses fixed pre-trained weights and does not learn from new images

---

## References

- DeepFace Library: https://github.com/serengil/deepface
- UTKFace Dataset: https://susanqq.github.io/UTKFace/
- VGG-Face Model: https://www.robots.ox.ac.uk/~vgg/software/vgg_face/