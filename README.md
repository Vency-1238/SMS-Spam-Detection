# SMS Spam Detection

A complete end-to-end machine learning project that classifies SMS messages as **spam** or **ham** (a normal, legitimate message). The project includes a training pipeline, a command-line predictor, a FastAPI backend, and a responsive website.

The website never fakes a prediction. Every result comes from the trained machine learning model through the FastAPI `/api/predict` endpoint. The interface supports both a light theme and a dark theme, and remembers the user's choice.

---

## 1. Project Overview

This project demonstrates the full workflow of an AI/ML application:

1. Load and validate the UCI SMS Spam Collection dataset.
2. Clean missing, empty, duplicate, and conflicting data.
3. Explore class balance and message lengths.
4. Convert text into numeric features using **TF-IDF**.
5. Train and compare three classifiers with **5-fold cross-validation**.
6. Evaluate the best model on an untouched test set.
7. Save the complete pipeline and evaluation artifacts.
8. Expose the model through a **FastAPI** backend.
9. Use a modern **HTML/CSS/JavaScript** website to call the API.

The project is intentionally organized into three working parts:

- **Machine Learning** — `code/train.py` and `code/predict.py`
- **Backend API** — `api/main.py`
- **Website** — `website/index.html`, `style.css`, and `script.js`

---

## 2. Problem Statement

Mobile users receive unwanted messages such as fake prizes, loan offers, promotional texts, and scams. Reading every message manually is slow and error-prone.

The goal is to answer one question automatically:

> Given the text of an SMS message, is it **spam** or **ham**?

This is a **binary text classification** problem. The model learns word patterns from thousands of labeled messages and predicts the label of a new message.

Spam is the minority class, so plain accuracy is not enough. A model that always predicts ham can look accurate while catching no spam at all. For that reason, this project focuses on **spam precision**, **spam recall**, and **spam F1-score**.

---

## 3. Dataset Information

**Dataset:** SMS Spam Collection v.1, UCI Machine Learning Repository

- **Official source:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Local file:** `data/raw/SMSSpamCollection`
- **Format:** tab-separated text file
- **Columns:** `label` and `message`
- **Labels:** `ham` and `spam`
- **Official size:** 5,574 messages

### Original label counts

| Label | Count | Percentage |
|---|---:|---:|
| Ham | 4,827 | 86.6% |
| Spam | 747 | 13.4% |
| **Total** | **5,574** | **100%** |

### Counts after cleaning

| Label | Count | Percentage |
|---|---:|---:|
| Ham | 4,518 | 87.56% |
| Spam | 642 | 12.44% |
| **Total** | **5,160** | **100%** |

The dataset is **imbalanced**: normal messages are far more common than spam. There are 414 exact duplicate rows, which are removed before splitting.

### What the data shows

- **Class imbalance:** only 12.44% of cleaned messages are spam. Accuracy can therefore hide poor spam detection.
- **Message length:** spam messages are longer on average. Ham has a mean length of 70.86 characters and a median of 53, while spam has a mean of 137.41 and a median of 148. Promotional text, contact numbers, and calls to action add length.
- **Duplicates:** duplicate messages are removed before the train/test split so the model cannot memorize a message and then see it again in the test set.

---

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.11** | Main programming language |
| **pandas** | Load, validate, clean, and summarize the dataset |
| **NumPy** | Numerical support used by pandas, scikit-learn, and matplotlib |
| **scikit-learn** | TF-IDF, pipelines, models, cross-validation, and metrics |
| **matplotlib** | Class distribution and message length charts |
| **seaborn** | Styled confusion matrix chart |
| **joblib** | Save and load the complete trained pipeline |
| **FastAPI** | REST API for predictions |
| **Pydantic** | Request validation and response schemas |
| **Uvicorn** | ASGI server that runs FastAPI |
| **HTML/CSS/JavaScript** | Responsive website frontend |

No database, notebook, or external frontend framework is required.

---

## 5. Project Architecture

```text
SMS-Spam-Detection/
│
├── code/
│   ├── train.py
│   └── predict.py
│
├── api/
│   └── main.py
│
├── website/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── data/
│   └── raw/
│       └── SMSSpamCollection
│
├── artifacts/
│   └── model.joblib
│
├── outputs/
│   ├── class_distribution.png
│   ├── message_length_distribution.png
│   ├── confusion_matrix.png
│   ├── model_comparison.csv
│   ├── final_metrics.json
│   └── misclassified_examples.csv
│
├── examples/
│   └── sample_messages.txt
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Data flow

```text
data/raw/SMSSpamCollection
        │
        ▼
code/train.py  ──►  artifacts/model.joblib
        │           outputs/*.png, *.csv, *.json
        │
        ├──► code/predict.py (CLI)
        │
        └──► api/main.py (FastAPI)
                    │
                    ▼
             website/index.html
             website/style.css
             website/script.js
```

---

## 6. Explanation of Every Folder and File

### `code/train.py`

The complete machine learning pipeline: loading, validation, cleaning, EDA, TF-IDF, cross-validation, model selection, final test evaluation, artifact generation, and model saving.

### `code/predict.py`

Command-line prediction tool. It loads `artifacts/model.joblib`, accepts an SMS message, and prints the predicted label with spam and ham probabilities.

### `api/main.py`

FastAPI application with:

- `GET /api/health` — checks API and model status.
- `POST /api/predict` — validates JSON input and returns a real model prediction.
- Website serving at `/` and static files at `/static`.

### `website/index.html`

Page structure: heading, SMS textarea, character counter, Clear button, Check Message button, loading state, result area, probability bars, and error area.

### `website/style.css`

Responsive white and light-blue design, plus a complete dark theme. Spam results are red; ham results are green, in both themes. Layout adapts to phone and desktop screens.

### `website/script.js`

Frontend logic. Sends the message to `/api/predict`, displays the real prediction and probabilities, updates the character counter, shows loading and error states, checks API health on page load, and switches between light and dark themes.

### `data/raw/SMSSpamCollection`

Original UCI dataset. Do not edit this file. `train.py` reads it with the tab separator and keeps all 5,574 messages intact.

### `artifacts/model.joblib`

Generated by training. Contains the fitted TF-IDF vectorizer and the selected classifier in one scikit-learn Pipeline.

### `outputs/class_distribution.png`

Bar chart of ham and spam counts.

### `outputs/message_length_distribution.png`

Histogram of message lengths for ham and spam.

### `outputs/confusion_matrix.png`

Visual confusion matrix for the selected model on the test set.

### `outputs/model_comparison.csv`

Cross-validation accuracy, spam precision, spam recall, and spam F1 for all three models, including mean and standard deviation.

### `outputs/final_metrics.json`

Machine-readable summary of dataset counts, configuration, cross-validation scores, selected model, test metrics, confusion matrix values, and misclassified count.

### `outputs/misclassified_examples.csv`

All test messages the selected model got wrong, with sensitive emails and long numbers masked.

### `examples/sample_messages.txt`

Ready-to-use spam and ham messages for demonstrations.

### `requirements.txt`

All Python dependencies for training, prediction, and the API.

### `.gitignore`

Prevents virtual environments, Python caches, logs, environment files, and editor files from being committed.

---

## 7. Data Preprocessing

### Loading and validation

The file is loaded with:

```python
pd.read_csv(
    DATA_FILE,
    sep="\t",
    header=None,
    names=["label", "message"],
    dtype=str,
    quoting=csv.QUOTE_NONE,
)
```

`quoting=csv.QUOTE_NONE` matters because some SMS messages contain double quotes. With pandas' default quote handling, those rows can be merged incorrectly and the row count drops. Turning quoting off keeps all 5,574 messages.

The script then checks:

- The file exists.
- There are exactly two columns.
- Row count matches the official dataset (with a warning if not).
- Only the labels `ham` and `spam` are present.

### Missing and empty messages

Missing and whitespace-only messages are removed because they contain no usable text. In this dataset, the counts are zero, but the cleaning code still handles them.

### Duplicate policy

1. Missing and empty messages are removed.
2. If the same message has conflicting labels, all occurrences are counted and the **majority label** wins. A perfect tie is removed because there is no reliable ground truth.
3. Exact duplicate rows are removed.
4. Any remaining duplicate messages are reduced to one row.

All cleaning happens **before** the split. This prevents data leakage: the same message cannot be in both the training and test sets.

### Train/test split

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
```

- **80% training:** 4,128 messages, including 514 spam.
- **20% testing:** 1,032 messages, including 128 spam.
- **Stratified:** both sets keep the same ham/spam ratio as the full dataset.

### Leakage-safe pipeline

TF-IDF is inside each scikit-learn Pipeline, not fitted on the full dataset beforehand. During cross-validation, TF-IDF learns its vocabulary and IDF weights only from the training folds. The test set is never used for feature learning.

---

## 8. TF-IDF Explanation

Machines cannot learn directly from raw text, so each message is converted into numbers using **TF-IDF** (Term Frequency–Inverse Document Frequency).

### Term Frequency (TF)

How often a word appears in one message.

Example: if "free" appears three times in a message, it has a high term frequency for that message.

### Inverse Document Frequency (IDF)

How rare a word is across all training messages.

- Common words such as "the", "to", and "and" receive low weights.
- Rare, informative words such as "prize", "claim", and "urgent" receive high weights.

### TF-IDF score

```text
TF-IDF = TF × IDF
```

A word gets a high score when it appears often in one message but rarely across the rest of the dataset. This helps the model identify words that separate spam from normal text.

Example: "free" may be common overall but appears very often in spam-like messages, so it receives a useful weight. "the" is so common everywhere that it contributes little.

The fitted vocabulary and IDF values are stored inside `model.joblib`, so prediction never needs to fit TF-IDF again.

### Word features and character features

A single word-level TF-IDF misses patterns such as obfuscated spam ("fr33", "w1n", "ca$h") and message structure. To capture both, each pipeline combines two TF-IDF blocks with `FeatureUnion`:

- **Word TF-IDF:** `ngram_range=(1, 3)` with `sublinear_tf=True`. It learns single words plus two- and three-word phrases such as "free prize" or "claim now".
- **Character TF-IDF:** `analyzer="char_wb"`, `ngram_range=(2, 5)`, `min_df=2`, `max_features=50000`, `sublinear_tf=True`. It learns short character sequences, which makes the model more robust to misspellings, unusual capitalization, and symbol substitutions.

`sublinear_tf=True` applies `1 + log(tf)` instead of raw term frequency, so a word repeated many times does not dominate the feature vector. The two feature blocks are concatenated before the classifier sees them.

---

## 9. Machine Learning Algorithms

Three models are compared with the same TF-IDF settings and the same data split.

### 1. DummyClassifier (baseline)

A baseline that always predicts the most frequent class (ham). It checks whether the real models actually learn something useful.

Result: about 87.55% cross-validation accuracy but **0% spam recall**, because it never predicts spam.

### 2. Multinomial Naive Bayes

A fast and popular text classification algorithm. It assumes that word contributions are conditionally independent given the class. Despite this simplifying assumption, it works well with word and character TF-IDF features.

It uses `alpha=0.05`, a low smoothing value that suits this dataset, and it shares the same word + character TF-IDF features as the other models.

Result: strong spam F1 (0.9568) and high spam recall (0.9300), but slightly behind Logistic Regression.

### 3. Logistic Regression

A linear classifier that learns a weight for each token. Positive weights push a message toward spam; negative weights push it toward ham.

It provides well-calibrated probabilities and strong performance on text data. The selected configuration uses `C=5`, `class_weight="balanced"`, and `max_iter=2000`. `class_weight="balanced"` gives the minority spam class more influence during training, which improves spam recall. `C=5` was chosen after testing several values, and `max_iter=2000` guarantees convergence.

Result: best spam F1-score and best overall accuracy, so it is selected as the final model.

---

## 10. Cross-Validation

Cross-validation estimates performance on unseen data without touching the final test set.

- **Method:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- The training set is divided into five folds.
- Each model trains on four folds and validates on the fifth.
- This repeats five times, so every training message is used for validation exactly once.
- Scores are averaged across all five runs.

**Stratified** means each fold keeps approximately the same spam/ham ratio.

Only the training set is used in this step. The test set stays untouched until the final evaluation, so the final score is an honest estimate.

### Cross-validation results (mean scores on spam)

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| DummyClassifier | 0.8755 | 0.0000 | 0.0000 | 0.0000 |
| MultinomialNB | 0.9896 | 0.9856 | 0.9300 | 0.9568 |
| **LogisticRegression** | **0.9915** | **0.9839** | **0.9475** | **0.9652** |

### Why Logistic Regression was selected

The selection rule is:

1. Highest mean **spam F1-score**.
2. If tied, highest spam recall.
3. If still tied, highest accuracy.

Logistic Regression has the best spam F1 (0.9652) and the best accuracy (0.9915). Its spam precision (0.9839) means that when it predicts spam, it is almost always correct. Its spam recall (0.9475) is better than Naive Bayes (0.9300), so it catches more spam while keeping false positives low.

Spam F1 is the main metric because it balances precision and recall for the minority class. Accuracy alone could reward a model that simply predicts ham.

---

## 11. Evaluation Metrics

### Accuracy

```text
Accuracy = correct predictions / all predictions
```

Useful for a general summary, but misleading on imbalanced data. Always predicting ham would already give about 87.6% accuracy while detecting no spam.

### Precision (spam)

```text
Precision = true spam / (true spam + ham wrongly flagged as spam)
```

Answers: *When the model says "spam", how often is it right?*

High precision means few legitimate messages are blocked.

### Recall (spam)

```text
Recall = true spam / (true spam + spam missed by the model)
```

Answers: *Out of all real spam messages, how many did the model catch?*

High recall means fewer spam messages reach the user.

### F1-score (spam)

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

The harmonic balance of precision and recall. It is the main selection metric because both types of errors matter and spam is the minority class.

---

## 12. Confusion Matrix Explanation

A confusion matrix compares actual labels with predicted labels.

|  | Predicted Ham | Predicted Spam |
|---|---:|---:|
| **Actual Ham** | True Negative (TN) = 900 | False Positive (FP) = 4 |
| **Actual Spam** | False Negative (FN) = 6 | True Positive (TP) = 122 |

- **True Positive (TP):** spam correctly predicted as spam. These messages are blocked. **122 cases.**
- **True Negative (TN):** ham correctly predicted as ham. These messages are delivered normally. **900 cases.**
- **False Positive (FP):** ham wrongly predicted as spam. A legitimate message is blocked. **4 cases.**
- **False Negative (FN):** spam wrongly predicted as ham. A spam message reaches the user. **6 cases.**

### What the errors mean

A **false positive** is inconvenient because the user may miss an important normal message. This model produces very few false positives (4), so it rarely blocks legitimate texts.

A **false negative** is a security concern because unwanted or fraudulent messages still reach the user. This model misses only 6 spam messages, which keeps spam recall high.

The trade-off between these two errors is controlled by the probability threshold and model settings.

---

## 13. Actual Model Results

All numbers below were produced by running `code/train.py` on the actual test set. They are not hardcoded predictions in the application.

### Final test metrics

| Metric | Score |
|---|---:|
| Accuracy | **0.9903 (99.03%)** |
| Spam Precision | **0.9683** |
| Spam Recall | **0.9531** |
| Spam F1-score | **0.9606** |

### Classification report

```text
              precision    recall  f1-score   support

         Ham     0.9934    0.9956    0.9945       904
        Spam     0.9683    0.9531    0.9606       128

    accuracy                         0.9903      1032
   macro avg     0.9808    0.9744    0.9776      1032
weighted avg     0.9903    0.9903    0.9903      1032
```

### Summary

- The model classifies about **99 of every 100** test messages correctly.
- When it predicts spam, it is right about **96.8%** of the time.
- It catches about **95.3%** of all spam messages.
- Only **10 messages** were misclassified out of 1,032: 4 ham messages flagged as spam and 6 spam messages missed.
- The saved model is **Logistic Regression** with combined word + character TF-IDF.

Minor differences are possible with different library versions, but the experiment is reproducible because every random state is fixed.

---

## 14. FastAPI Architecture

### How the API works

```text
Client / Website
      │
      │  POST /api/predict  {"message": "..."}
      ▼
FastAPI (api/main.py)
      │
      ├── Pydantic validates the JSON and trims the message
      ├── Rejects empty, whitespace-only, missing, or over-1000-character input
      │
      ▼
Trained Pipeline (artifacts/model.joblib)
      ├── TF-IDF transforms text
      ├── Logistic Regression predicts the class
      └── predict_proba() returns class probabilities
      │
      ▼
JSON response:
{
  "message": "...",
  "prediction": "SPAM",
  "spam_probability": 0.881905,
  "ham_probability": 0.118095
}
```

### Endpoints

#### `GET /api/health`

Returns API and model readiness:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "LogisticRegression",
  "model_file": "artifacts/model.joblib"
}
```

If the model is missing, the API still starts, reports `"status": "degraded"`, and prediction requests return **503** with instructions to train the model.

#### `POST /api/predict`

Request:

```json
{
  "message": "Congratulations! You won a free prize"
}
```

Response:

```json
{
  "message": "Congratulations! You won a free prize",
  "prediction": "SPAM",
  "spam_probability": 0.881905,
  "ham_probability": 0.118095
}
```

### Validation and error handling

- Missing field → **422 Unprocessable Entity**
- Empty string → **422**
- Whitespace-only string → **422**
- Message longer than 1,000 characters → **422**
- Non-string message → **422**
- Invalid JSON → **422**
- Model not trained → **503 Service Unavailable**
- Internal prediction failure → **500 Internal Server Error**

### CORS

CORS is enabled so other local frontends can call the API during development. The project uses a wildcard origin with credentials disabled because it has no authentication. In a production deployment, replace `*` with the exact trusted frontend domain.

### Website serving

FastAPI serves:

- `/` → `website/index.html`
- `/static/style.css` → website stylesheet
- `/static/script.js` → website JavaScript
- `/docs` → interactive FastAPI documentation

The website and API share the same origin, so the browser can use the relative URL `/api/predict`.

---

## 15. Website Explanation

The website is a single-page, professionally styled interface with a clean white and light-blue theme and a matching dark theme.

### Features

- Centered, modern card layout with soft shadows and rounded corners.
- Responsive design for desktop and mobile.
- **Light and dark themes**, switchable with the header toggle and saved in `localStorage`.
- Attractive **SMS Spam Detector** heading.
- Large SMS textarea with a **1,000-character limit**.
- Live character counter.
- **Clear** button.
- **Check Message** button with a loading spinner.
- Health indicator that shows whether the API and model are ready.
- Result section with a **red SPAM** badge or **green HAM** badge.
- Spam and ham percentages.
- Animated probability bars.
- Error message area for network or validation problems.
- Example message shortcuts for quick demonstrations.
- `Ctrl+Enter` / `Cmd+Enter` submits the message.

### How it connects to the model

1. The user types a message.
2. `script.js` sends it to `/api/predict` with `fetch`.
3. FastAPI validates it with Pydantic.
4. The saved TF-IDF + Logistic Regression pipeline predicts.
5. The response returns the label and both probabilities.
6. JavaScript updates the badge, text, percentages, and bars.

There is no frontend-only classification logic and no hardcoded prediction.

### Accessibility

- Labels for form controls.
- `aria-live` result announcements.
- Progress bars with `aria-valuenow`.
- Visible focus outlines.
- Reduced-motion support.

---

## 16. Example Predictions

### Spam example

```text
Message: Congratulations! You won a free prize
Prediction: SPAM
Spam Probability: 88.19%
Ham Probability: 11.81%
```

### Ham example

```text
Message: Hey, are we still meeting at 6 pm today?
Prediction: HAM
Spam Probability: 1.79%
Ham Probability: 98.21%
```

### Misclassified examples

The training output prints three misclassified test messages with emails and long numbers masked. The full masked list is in `outputs/misclassified_examples.csv`. Example:

```text
Actual label     : Spam
Predicted label  : Ham
Spam probability : 0.1215
Message          : Sorry I missed your call let's talk when you have the time. I'm on [NUMBER]
```

These examples show the main remaining weakness: some spam messages look similar to casual personal texts, so the model gives them a spam probability just below the decision boundary.

---

## 17. Limitations and Future Improvements

### Limitations

- **Old dataset:** messages are mostly from 2002–2005, so modern spam wording has changed.
- **English only:** the model may perform poorly on other languages.
- **Small dataset:** 5,160 unique messages is small for modern NLP.
- **Imbalanced classes:** spam is only about 12.4% of the data, making spam recall harder.
- **Short text:** SMS messages contain limited context.
- **Linear model:** Logistic Regression cannot capture complex non-linear patterns.
- **No metadata:** sender reputation, URLs, phone numbers, and timing are not used as features.
- **Default threshold:** the 0.5 cutoff is a fixed choice; it can be tuned to trade precision for recall.
- **Not production-ready:** there is no authentication, monitoring, rate limiting, or retraining schedule.
- **CORS wildcard:** suitable for local demonstration, not for a secure production API.
- **Model versioning:** a scikit-learn model should be retrained when the library version changes.

### Future improvements

- Tune the remaining TF-IDF and classifier parameters with `GridSearchCV`.
- Adjust the decision threshold to tune the precision/recall trade-off for the deployment context.
- Compare Linear SVM, Random Forest, and Gradient Boosting.
- Add URL, phone-number, capital-letter, and punctuation features.
- Use modern sentence embeddings or a fine-tuned transformer.
- Add explainability so users can see which words influenced a prediction.
- Add authentication, rate limiting, and request logging.
- Add automated tests and continuous integration.
- Retrain regularly as spam language evolves.

---

## 18. Dataset Reference

**UCI Machine Learning Repository — SMS Spam Collection**

- Dataset page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Original corpus page: http://www.dt.fee.unicamp.br/~tiago/smsspamcollection/

**Paper:**

Almeida, T. A., Gómez Hidalgo, J. M., and Yamakami, A. *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011 ACM Symposium on Document Engineering (DOCENG'11), Mountain View, CA, USA.

Please cite the dataset and paper if you use this data in research or publications.

---

## 19. Complete Installation and Execution Commands

All commands below are for **Windows PowerShell**. Run them from the project root unless a step says otherwise.

### 1. Clone the repository

```powershell
git clone https://github.com/Vency-1238/SMS-Spam-Detection.git
```

### 2. Navigate into the project

```powershell
cd SMS-Spam-Detection
```

### 3. Create a virtual environment

```powershell
python -m venv .venv
```

### 4. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow it for only this terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Train the model and generate all artifacts

```powershell
python code/train.py
```

This creates:

- `artifacts/model.joblib`
- `outputs/class_distribution.png`
- `outputs/message_length_distribution.png`
- `outputs/confusion_matrix.png`
- `outputs/model_comparison.csv`
- `outputs/final_metrics.json`
- `outputs/misclassified_examples.csv`

### 7. Run a command-line spam prediction

```powershell
python code/predict.py "Congratulations! You won a free prize"
```

### 8. Run a command-line ham prediction

```powershell
python code/predict.py "Hey, are we still meeting at 6 pm today?"
```

### 9. Check empty input handling

```powershell
python code/predict.py "   "
```

The script prints a helpful error and exits.

### 10. Start the FastAPI server

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Leave this terminal running.

Always start the server with `python -m uvicorn` from the project root. If you use the bare `uvicorn` command instead, `--reload` can fail on Windows with `ModuleNotFoundError: No module named 'api'` because the reloader subprocess does not keep the project root on `sys.path`. If you prefer the bare command, add the app directory explicitly:

```powershell
uvicorn --app-dir . api.main:app --reload --host 127.0.0.1 --port 8000
```

If Windows asks whether to allow Python through the firewall, allow it for private networks.

### 11. Open the website

Open this address in a browser:

```text
http://127.0.0.1:8000
```

### 12. Check the health endpoint (second terminal)

Open a second PowerShell terminal, activate the environment, and run:

```powershell
cd SMS-Spam-Detection
.\.venv\Scripts\Activate.ps1
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

### 13. Test the prediction API (second terminal)

```powershell
$body = @{ message = "Congratulations! You won a free prize" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType "application/json" -Body $body
```

### 14. Test API validation (second terminal)

```powershell
$body = @{ message = "   " } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType "application/json" -Body $body
```

The API returns a **422** validation error for an empty or whitespace-only message.

### 15. Stop the server

Press `Ctrl+C` in the terminal running Uvicorn.

### 16. Review changes and push to GitHub

```powershell
git status
git add -A
git commit -m "Build complete SMS spam detection ML system with FastAPI and website"
git push origin main
```

If the push is rejected because the remote has new commits:

```powershell
git pull origin main
git push origin main
```

### 17. Optional: view the API documentation

With the server running, open:

```text
http://127.0.0.1:8000/docs
```

That is the complete workflow: install, train, predict, run the API, open the website, verify, and publish.
