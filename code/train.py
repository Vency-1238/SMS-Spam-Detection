import csv
import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "raw" / "SMSSpamCollection"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODEL_FILE = ARTIFACTS_DIR / "model.joblib"
CLASS_PLOT_FILE = OUTPUTS_DIR / "class_distribution.png"
LENGTH_PLOT_FILE = OUTPUTS_DIR / "message_length_distribution.png"
CONFUSION_PLOT_FILE = OUTPUTS_DIR / "confusion_matrix.png"
COMPARISON_FILE = OUTPUTS_DIR / "model_comparison.csv"
METRICS_FILE = OUTPUTS_DIR / "final_metrics.json"
MISCLASSIFIED_FILE = OUTPUTS_DIR / "misclassified_examples.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


LABEL_TO_NUMBER = {"ham": 0, "spam": 1}
NUMBER_TO_LABEL = {0: "Ham", 1: "Spam"}


def print_section(title):
    """Print a clear section heading."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_subsection(title):
    """Print a smaller heading inside a section."""
    print("\n--- " + title + " " + "-" * max(0, 73 - len(title)))


def load_dataset():
    """Load the UCI SMS Spam Collection from data/raw."""
    if not DATA_FILE.exists():
        sys.exit(
            "ERROR: Dataset file not found.\n"
            f"Expected location: {DATA_FILE}\n"
            "Download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
            "and place SMSSpamCollection inside data/raw/."
        )

    try:
        df = pd.read_csv(
            DATA_FILE,
            sep="\t",
            header=None,
            names=["label", "message"],
            dtype=str,
            quoting=csv.QUOTE_NONE,
            encoding="utf-8",
        )
    except Exception as exc:
        sys.exit(f"ERROR: Could not read the dataset.\nDetails: {exc}")

    if df.shape[1] != 2:
        sys.exit(
            f"ERROR: Expected 2 columns (label, message), found {df.shape[1]}.\n"
            "Check that the file is tab-separated."
        )

    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].astype("string").str.strip()

    print(f"Dataset file : {DATA_FILE.relative_to(BASE_DIR)}")
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    if df.shape[0] == 5574:
        print("Row count matches the official UCI dataset (5,574 messages).")
    else:
        print(
            "WARNING: The official UCI dataset has 5,574 messages. "
            f"This file has {df.shape[0]}. Training will continue."
        )

    unexpected_labels = sorted(set(df["label"].dropna()) - set(LABEL_TO_NUMBER))
    if unexpected_labels:
        sys.exit(
            "ERROR: Unexpected label(s): "
            + ", ".join(repr(label) for label in unexpected_labels)
            + "\nOnly 'ham' and 'spam' are allowed."
        )

    print(f"Label mapping used: {LABEL_TO_NUMBER}")
    return df


def clean_dataset(df):
    """
    Handle missing, empty, duplicate, and conflicting messages.

    Policy
    ------
    1. Missing and empty messages are removed (they contain no usable text).
    2. If the same message has conflicting labels, all occurrences are counted
       and the majority label wins. A perfect tie is removed because there is
       no reliable ground truth.
    3. Exact duplicate rows are removed.
    4. Any remaining duplicate messages are reduced to one row.

    All cleaning happens BEFORE the train/test split so that identical messages
    cannot appear in both sets. This prevents data leakage.
    """
    df = df.copy()

    missing_before = int(df["message"].isna().sum())
    empty_before = int((df["message"].fillna("").str.strip() == "").sum())

    df = df.dropna(subset=["label", "message"])
    df = df[df["message"].str.strip() != ""]

    labels_per_message = df.groupby("message")["label"].nunique()
    conflicting_messages = labels_per_message[labels_per_message > 1].index

    conflicts_resolved = 0
    conflicts_dropped = 0

    if len(conflicting_messages) > 0:
        conflict_mask = df["message"].isin(conflicting_messages)
        resolved_rows = []

        for message, group in df[conflict_mask].groupby("message"):
            label_counts = group["label"].value_counts()
            highest_count = label_counts.max()
            winners = label_counts[label_counts == highest_count].index.tolist()

            if len(winners) == 1:
                resolved_rows.append({"label": winners[0], "message": message})
                conflicts_resolved += 1
            else:
                conflicts_dropped += 1

        df = pd.concat(
            [
                df[~conflict_mask],
                pd.DataFrame(resolved_rows, columns=["label", "message"]),
            ],
            ignore_index=True,
        )

    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()

    duplicate_messages = int(df.duplicated(subset=["message"]).sum())
    df = df.drop_duplicates(subset=["message"], keep="first")
    df = df.reset_index(drop=True)

    summary = {
        "missing_messages_removed": missing_before,
        "empty_messages_removed": empty_before,
        "duplicate_rows_removed": exact_duplicates,
        "remaining_duplicate_messages": duplicate_messages,
        "conflicting_messages": int(len(conflicting_messages)),
        "conflicts_resolved": conflicts_resolved,
        "conflicts_dropped": conflicts_dropped,
    }

    print_section("DATA CLEANING REPORT")
    print(f"Missing message values removed     : {missing_before}")
    print(f"Empty / whitespace-only messages  : {empty_before}")
    print(f"Duplicate rows removed            : {exact_duplicates}")
    print(f"Messages with conflicting labels  : {len(conflicting_messages)}")
    print(f"  resolved by majority vote       : {conflicts_resolved}")
    print(f"  dropped because of a tie        : {conflicts_dropped}")
    print(f"Remaining duplicate messages      : {duplicate_messages}")
    print(
        "\nPolicy: remove empty messages, resolve conflicting labels by "
        "majority vote (drop ties), remove duplicates, then split."
    )
    print(f"Clean dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")

    return df, summary


def save_class_distribution(df):
    """Save a bar chart of spam vs ham counts."""
    counts = df["label"].value_counts().reindex(["ham", "spam"], fill_value=0)
    percentages = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(
        ["Ham", "Spam"],
        [counts["ham"], counts["spam"]],
        color=["#2E8B57", "#D64550"],
        width=0.55,
    )
    ax.set_title("SMS Class Distribution")
    ax.set_ylabel("Number of messages")
    ax.set_xlabel("Class")

    for bar, count, pct in zip(bars, [counts["ham"], counts["spam"]], percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.01,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylim(0, counts.max() * 1.16)
    fig.tight_layout()
    fig.savefig(CLASS_PLOT_FILE, dpi=150)
    plt.close(fig)

    return counts, percentages


def explore_data(df):
    """Print basic EDA statistics and save two charts."""
    print_section("DATA EXPLORATION")

    print_subsection("First five records")
    preview = df.head(5).copy()
    preview["message"] = preview["message"].str.slice(0, 100)
    print(preview.to_string(index=False))

    print_subsection("Missing and empty message analysis")
    print(f"Missing messages : {int(df['message'].isna().sum())}")
    print(f"Empty messages   : {int((df['message'].str.strip() == '').sum())}")

    print_subsection("Duplicate message analysis")
    print(f"Duplicate rows in cleaned data     : {int(df.duplicated().sum())}")
    print(
        "Duplicate messages in cleaned data : "
        f"{int(df.duplicated(subset=['message']).sum())}"
    )

    print_subsection("Spam and ham counts")
    counts, percentages = save_class_distribution(df)
    for label in ["ham", "spam"]:
        print(
            f"{label.upper():<5}: {counts[label]:>5} messages "
            f"({percentages[label]:.2f}%)"
        )
    print(f"Saved chart: {CLASS_PLOT_FILE.relative_to(BASE_DIR)}")

    df = df.copy()
    df["length"] = df["message"].str.len()
    overall = df["length"].describe()

    print_subsection("Message length analysis (characters)")
    print(f"Overall mean length   : {overall['mean']:.2f}")
    print(f"Overall median length : {overall['50%']:.2f}")
    print(f"Minimum length        : {int(overall['min'])}")
    print(f"Maximum length        : {int(overall['max'])}")

    length_stats = df.groupby("label")["length"].agg(["count", "mean", "median"])
    print("\nMean and median message length by class:")
    for label in ["ham", "spam"]:
        print(
            f"{label.upper():<5}: n={int(length_stats.loc[label, 'count']):>5}, "
            f"mean={length_stats.loc[label, 'mean']:.2f}, "
            f"median={length_stats.loc[label, 'median']:.2f}"
        )

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bins = range(0, int(df["length"].max()) + 10, 10)
    ax.hist(
        [
            df.loc[df["label"] == "ham", "length"],
            df.loc[df["label"] == "spam", "length"],
        ],
        bins=bins,
        label=["Ham", "Spam"],
        color=["#2E8B57", "#D64550"],
        alpha=0.72,
    )
    ax.set_title("Message Length Distribution by Class")
    ax.set_xlabel("Message length (characters)")
    ax.set_ylabel("Number of messages")
    ax.legend()
    fig.tight_layout()
    fig.savefig(LENGTH_PLOT_FILE, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {LENGTH_PLOT_FILE.relative_to(BASE_DIR)}")

    print_subsection("Key observations")
    print(
        f"1. The data is imbalanced: {percentages['ham']:.2f}% ham and "
        f"{percentages['spam']:.2f}% spam. Accuracy alone can be misleading, "
        "so spam recall and spam F1-score are the main focus."
    )
    print(
        f"2. Spam messages are longer on average ({length_stats.loc['spam', 'mean']:.1f} "
        f"characters) than ham messages ({length_stats.loc['ham', 'mean']:.1f} "
        "characters). Promotional text, contact numbers, and calls to action "
        "add length."
    )
    print(
        "3. Duplicates were removed before splitting, so identical messages "
        "cannot appear in both training and testing."
    )

    return df


def build_models():
    """
    Create one leakage-safe Pipeline per model.

    Each pipeline contains:
        1. TF-IDF features - word n-grams plus character n-grams
        2. Classifier      - learns from those features

    TF-IDF lives inside the pipeline, so during cross-validation and the final
    fit it is learned only from training data. The test set is never used to
    build the vocabulary or IDF weights.
    """

    def build_vectorizer():
        word_tfidf = TfidfVectorizer(
            ngram_range=(1, 3),
            sublinear_tf=True,
        )
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
            max_features=50000,
        )
        return FeatureUnion(
            [
                ("word_tfidf", word_tfidf),
                ("char_tfidf", char_tfidf),
            ]
        )

    return {
        "DummyClassifier": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "MultinomialNB": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("classifier", MultinomialNB(alpha=0.05)),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "classifier",
                    LogisticRegression(
                        C=5,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(models, X_train, y_train):
    """Compare all models with 5-fold stratified cross-validation."""
    print_section("MODEL COMPARISON - 5-FOLD CROSS-VALIDATION")
    print(
        f"Strategy: StratifiedKFold(n_splits={CV_FOLDS}, shuffle=True, "
        f"random_state={RANDOM_STATE})"
    )
    print("Only the training set is used. All metrics describe the spam class.\n")

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    summary_rows = []
    for name, pipeline in models.items():
        results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise",
        )

        row = {
            "model": name,
            "accuracy_mean": results["test_accuracy"].mean(),
            "accuracy_std": results["test_accuracy"].std(),
            "spam_precision_mean": results["test_precision"].mean(),
            "spam_precision_std": results["test_precision"].std(),
            "spam_recall_mean": results["test_recall"].mean(),
            "spam_recall_std": results["test_recall"].std(),
            "spam_f1_mean": results["test_f1"].mean(),
            "spam_f1_std": results["test_f1"].std(),
        }
        summary_rows.append(row)

        print(
            f"{name:<20} "
            f"Accuracy={row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}  "
            f"Spam Precision={row['spam_precision_mean']:.4f}  "
            f"Spam Recall={row['spam_recall_mean']:.4f}  "
            f"Spam F1={row['spam_f1_mean']:.4f} +/- {row['spam_f1_std']:.4f}"
        )

    comparison = pd.DataFrame(summary_rows)

    best_position = max(
        range(len(summary_rows)),
        key=lambda index: (
            summary_rows[index]["spam_f1_mean"],
            summary_rows[index]["spam_recall_mean"],
            summary_rows[index]["accuracy_mean"],
        ),
    )
    best_row = summary_rows[best_position]
    best_name = best_row["model"]

    comparison["selected"] = comparison["model"] == best_name

    print("\nCross-validation summary (mean scores):")
    display = comparison[
        [
            "model",
            "accuracy_mean",
            "spam_precision_mean",
            "spam_recall_mean",
            "spam_f1_mean",
        ]
    ].copy()
    display.columns = ["Model", "Accuracy", "Spam Precision", "Spam Recall", "Spam F1"]
    print(display.round(4).to_string(index=False))

    print("\nMODEL SELECTION")
    print(f"Selected model: {best_name}")
    print(
        f"Reason: highest mean spam F1-score ({best_row['spam_f1_mean']:.4f}), "
        f"with spam recall {best_row['spam_recall_mean']:.4f} and spam "
        f"precision {best_row['spam_precision_mean']:.4f}."
    )
    print(
        "Spam F1 balances precision and recall, which matters because spam is "
        "the minority class."
    )

    comparison_to_save = comparison.copy()
    numeric_columns = comparison_to_save.select_dtypes(include="number").columns
    comparison_to_save[numeric_columns] = comparison_to_save[numeric_columns].round(4)
    comparison_to_save.to_csv(COMPARISON_FILE, index=False)
    print(f"\nSaved: {COMPARISON_FILE.relative_to(BASE_DIR)}")

    return models[best_name], best_name, comparison


def mask_sensitive(text):
    """Hide emails and long numbers before saving/printing example messages."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", text)
    text = re.sub(r"\+?\d[\d\s().-]{5,}\d", "[NUMBER]", text)
    text = re.sub(r"\b\d{5,}\b", "[NUMBER]", text)
    return text


def save_confusion_matrix(cm, model_name):
    """Save a labeled confusion matrix chart."""
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
        ax=ax,
        annot_kws={"size": 13},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(CONFUSION_PLOT_FILE, dpi=150)
    plt.close(fig)


def evaluate_on_test(model, model_name, X_test, y_test):
    """Evaluate the selected model once on the untouched test set."""
    print_section("FINAL EVALUATION ON THE UNTOUCHED TEST SET")
    print(f"Selected model: {model_name}")
    print(f"Test messages : {len(X_test)}\n")

    y_pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    classes = [int(label) for label in model.classes_]
    spam_index = classes.index(1)

    accuracy = accuracy_score(y_test, y_pred)
    spam_precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    spam_recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    spam_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

    print("Test metrics (spam is the positive class):")
    print(f"  Accuracy       : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"  Spam Precision : {spam_precision:.4f}")
    print(f"  Spam Recall    : {spam_recall:.4f}")
    print(f"  Spam F1-score  : {spam_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Ham", "Spam"],
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in cm.ravel())
    save_confusion_matrix(cm, model_name)

    print("Confusion matrix (rows = actual, columns = predicted):")
    print("                 Predicted Ham   Predicted Spam")
    print(f"Actual Ham   {tn:>15}   {fp:>14}")
    print(f"Actual Spam  {fn:>15}   {tp:>14}")
    print(f"\nSaved: {CONFUSION_PLOT_FILE.relative_to(BASE_DIR)}")

    print("\nWhat the confusion matrix means:")
    print(f"  True Positive  (TP) = {tp}: spam correctly caught as spam.")
    print(f"  True Negative  (TN) = {tn}: ham correctly left as ham.")
    print(
        f"  False Positive (FP) = {fp}: ham incorrectly flagged as spam "
        "(legitimate message blocked)."
    )
    print(
        f"  False Negative (FN) = {fn}: spam incorrectly labeled as ham "
        "(spam reaches the user)."
    )

    test_frame = pd.DataFrame(
        {
            "message": X_test.to_numpy(),
            "actual": y_test.to_numpy(),
            "predicted": y_pred,
            "spam_probability": probabilities[:, spam_index],
        },
        index=X_test.index,
    )
    errors = test_frame[test_frame["actual"] != test_frame["predicted"]].copy()
    errors["actual_label"] = errors["actual"].map(NUMBER_TO_LABEL)
    errors["predicted_label"] = errors["predicted"].map(NUMBER_TO_LABEL)
    errors["masked_message"] = errors["message"].map(mask_sensitive)
    errors["spam_probability"] = errors["spam_probability"].round(4)

    errors_csv = errors[
        [
            "masked_message",
            "actual_label",
            "predicted_label",
            "spam_probability",
        ]
    ].copy()
    errors_csv.columns = [
        "message",
        "actual_label",
        "predicted_label",
        "spam_probability",
    ]
    errors_csv.to_csv(MISCLASSIFIED_FILE, index=False, encoding="utf-8")

    print(f"\nMisclassified messages: {len(errors)} out of {len(test_frame)}")
    print(f"Saved: {MISCLASSIFIED_FILE.relative_to(BASE_DIR)}")

    if len(errors) > 0:
        sample = errors.sample(n=min(3, len(errors)), random_state=RANDOM_STATE)
        print("\nThree misclassified examples (sensitive data masked):")
        for number, (_, row) in enumerate(sample.iterrows(), start=1):
            print(f"\n  Example {number}:")
            print(f"    Actual label     : {row['actual_label']}")
            print(f"    Predicted label  : {row['predicted_label']}")
            print(f"    Spam probability : {row['spam_probability']:.4f}")
            print(f"    Message          : {row['masked_message']}")
    else:
        print("No misclassified messages were found.")

    test_metrics = {
        "accuracy": round(float(accuracy), 4),
        "spam_precision": round(float(spam_precision), 4),
        "spam_recall": round(float(spam_recall), 4),
        "spam_f1": round(float(spam_f1), 4),
    }
    matrix = {
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }

    return test_metrics, matrix, len(errors)


def save_final_metrics(
    best_name,
    comparison,
    test_metrics,
    matrix,
    misclassified_count,
    dataset_summary,
):
    """Save the complete experiment summary as a JSON file."""
    cv_summary = {}
    for row in comparison.to_dict(orient="records"):
        cv_summary[row["model"]] = {
            key: round(float(value), 4)
            for key, value in row.items()
            if key not in {"model", "selected"}
        }

    metrics = {
        "dataset": dataset_summary,
        "configuration": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "positive_class": "spam",
        },
        "cross_validation": cv_summary,
        "selected_model": best_name,
        "test_metrics": test_metrics,
        "confusion_matrix": matrix,
        "misclassified_count": misclassified_count,
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print_section("SAVED METRICS SUMMARY")
    print(f"Saved: {METRICS_FILE.relative_to(BASE_DIR)}")


def save_model(model):
    """Save the complete fitted TF-IDF + classifier pipeline."""
    print_section("MODEL SAVING")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(model, MODEL_FILE)
    except OSError as exc:
        sys.exit(f"ERROR: Could not save the model.\nDetails: {exc}")

    print(f"Saved complete pipeline: {MODEL_FILE.relative_to(BASE_DIR)}")
    print(
        "The file contains both the fitted TF-IDF vectorizer and the classifier, "
        "so code/predict.py and the API can use it without fitting again."
    )


def main():
    print_section("SMS SPAM DETECTION - TRAINING")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset()

    print_subsection("Raw label counts")
    print(raw_df["label"].value_counts().to_string())

    df, cleaning_summary = clean_dataset(raw_df)
    df = explore_data(df)

    X = df["message"]
    y = df["label"].map(LABEL_TO_NUMBER).astype(int)

    print_section("TRAIN / TEST SPLIT")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Training messages: {len(X_train)} ({len(X_train) / len(X) * 100:.0f}%)")
    print(f"Testing messages : {len(X_test)} ({len(X_test) / len(X) * 100:.0f}%)")
    print(f"Training spam    : {int(y_train.sum())}")
    print(f"Testing spam     : {int(y_test.sum())}")
    print("\nTF-IDF is inside each Pipeline, so it is fitted on training data only.")

    models = build_models()
    best_model, best_name, comparison = cross_validate_models(models, X_train, y_train)

    print_section("FINAL MODEL TRAINING")
    print(f"Fitting {best_name} on all {len(X_train)} training messages...")
    best_model.fit(X_train, y_train)
    print("Training complete.")

    test_metrics, matrix, misclassified_count = evaluate_on_test(
        best_model, best_name, X_test, y_test
    )

    dataset_summary = {
        "raw_messages": int(len(raw_df)),
        "clean_messages": int(len(df)),
        "ham_messages": int((df["label"] == "ham").sum()),
        "spam_messages": int((df["label"] == "spam").sum()),
        "train_messages": int(len(X_train)),
        "test_messages": int(len(X_test)),
        "train_spam_messages": int(y_train.sum()),
        "test_spam_messages": int(y_test.sum()),
        **cleaning_summary,
    }

    save_final_metrics(
        best_name,
        comparison,
        test_metrics,
        matrix,
        misclassified_count,
        dataset_summary,
    )
    save_model(best_model)

    print_section("TRAINING COMPLETE")
    print(f"Selected model : {best_name}")
    print(f"Test accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"Spam F1-score  : {test_metrics['spam_f1']:.4f}")
    print("\nNext steps:")
    print('  python code/predict.py "Congratulations! You won a free prize"')
    print("  python -m uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
