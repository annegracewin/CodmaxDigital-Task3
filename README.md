# Amazon Product Review Sentiment Analysis

**Week 3 Internship Project | Codomax Digital Solutions**

A beginner-friendly machine learning project that classifies Amazon-style product reviews as **positive** or **negative** using TF-IDF text features and a Logistic Regression classifier.

## Project objectives

- Load and clean review text with Pandas.
- Handle missing values and duplicate reviews.
- Convert text into numerical features using TF-IDF.
- Split data into training and testing sets.
- Train a Scikit-learn classification model.
- Predict sentiment for new reviews.
- Evaluate the model using accuracy, F1-score, a classification report, and a confusion matrix.

## Project structure

```text
Amazon-Product-Review-Sentiment-Analysis/
├── data/
│   └── sample_reviews.csv
├── models/                  # Trained model is saved here
├── outputs/                 # Evaluation report and chart are saved here
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

- Python 3.9 or newer
- pip

## Setup

Open a terminal in this project folder.

### 1. Create a virtual environment (recommended)

Windows:

```bash
py -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Train and evaluate the model

```bash
python main.py train
```

The command trains the model and creates:

- `models/sentiment_model.joblib`
- `outputs/classification_report.txt`
- `outputs/confusion_matrix.png`

### 4. Predict a review from the terminal

```bash
python main.py predict --review "The product quality is excellent and it works perfectly."
```

Try a negative review too:

```bash
python main.py predict --review "The item arrived broken and stopped working."
```

### 5. Open the interactive menu

```bash
python main.py
```

Choose option 1 to train, or option 2 to classify several new reviews.

## Dataset

`data/sample_reviews.csv` is a small, balanced, hand-curated demonstration dataset. It includes these columns:

| Column | Description |
|---|---|
| `review_id` | Unique example identifier |
| `review_text` | Product review text |
| `sentiment` | Positive or negative label |
| `rating` | Example rating from 1 to 5 |

The included dataset is intended to make the project runnable immediately. It is **not** a representative Amazon dataset and is too small to support claims about real-world model performance.

### Using a larger dataset

You can supply another labelled CSV with a review-text column named `review_text`, `review`, or `text`, and a label column named `sentiment`, `label`, or `polarity`.

Example:

```bash
python main.py train --data "data/your_reviews.csv"
```

Labels may be `positive`/`negative`, `pos`/`neg`, or numeric rating-style labels. The script maps 4/5 to positive and 1/2/3/0/-1 to negative. If you use numeric labels, review this mapping and adjust it to match the dataset's labelling rules before training.

## How it works

1. **Load:** Pandas reads the CSV file.
2. **Clean:** Missing rows and duplicate reviews are removed; review text is normalized.
3. **Vectorize:** TF-IDF represents words and two-word phrases as numerical features.
4. **Split:** Data is divided into training and test sets using stratification.
5. **Train:** Logistic Regression learns patterns associated with positive and negative labels.
6. **Evaluate:** Accuracy, F1-score, precision, recall, and a confusion matrix are generated.
7. **Predict:** The saved pipeline classifies new review text.

## Important notes

- The model is a learning demonstration, not a production moderation or customer-feedback system.
- Confidence is the highest predicted class probability; it is not a guarantee of correctness.
- Results from the small sample dataset are not meaningful estimates of performance on real Amazon reviews.
- For a stronger experiment, use a larger, properly labelled dataset and document its source, licence, class balance, and any preprocessing decisions.

## Skills demonstrated

Python, Pandas, NumPy, text preprocessing, TF-IDF, Scikit-learn, Logistic Regression, train/test split, classification metrics, and Matplotlib.

## Author

Add your name and GitHub profile here before publishing.
