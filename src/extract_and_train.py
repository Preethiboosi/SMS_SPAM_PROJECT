
"""
SMS Spam Mini-Pipeline

WHAT THIS PROGRAM DOES (plain English):
1) Reads a text file where each line looks like:  message,label
   Example: "Win £1000! Call 0906...",spam
            "See you at 5?",ham

2) Turns each message into a few simple numbers (“features”) that a computer
   can understand, such as:
   - How long the message is
   - How many money symbols it contains (£, $, €…)
   - How many groups of digits it contains (phone numbers, codes, etc.)
   - How many times the most common word (in the whole dataset) appears

3) Saves those numbers as:
   - CSV (for spreadsheets and Python)
   - ARFF (for the WEKA tool)

4) Trains several machine-learning models and uses a fair testing method
   (“10-fold cross-validation”) to report:
   - Accuracy (overall correctness)
   - TPR for spam (how many spam messages we correctly caught)
   - FPR for spam (how many ham messages we wrongly called spam)
"""

import argparse
import re
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


# -----------------------------
# A) DATA LOADING
# -----------------------------
def load_messages(txt_path: Path) -> pd.DataFrame:
    """
    Read a plain text dataset where each line is "message,label".

    Why we split on the LAST comma:
      Messages themselves can contain commas. Using rsplit(",", 1)
      safely separates the label (right side) from the full message (left side).

    Returns:
      A table (DataFrame) with two columns:
        - text   : the SMS message
        - target : the label ("ham" or "spam")
    """
    records = []
    with txt_path.open("r", encoding="latin-1") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            # skip empty lines or malformed lines
            if not line or "," not in line:
                continue
            # Split only once from the right to keep commas inside the message
            msg, lab = line.rsplit(",", 1)
            records.append((msg.strip(), lab.strip()))
    return pd.DataFrame(records, columns=["text", "target"])


# -----------------------------
# B) FEATURE ENGINEERING
# -----------------------------
# A "token" is a word-like chunk of letters/numbers.
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
# Currency symbols that often appear in spam offers
_CURR_RE = re.compile(r"[£$€¥₹]")

def _tokenize(s: str):
    """
    Turn a message into a list of lower-cased tokens (words/numbers).
    We ignore punctuation so 'WIN!!!' becomes 'win'.
    """
    return _WORD_RE.findall(s.lower())

def build_features(df: pd.DataFrame):
    """
    Convert raw text into simple numeric features a model can use.

    Features we build for EACH message:
      1) char_len        : number of characters in the message
      2) currency_count  : how many currency symbols (£ $ € …)
      3) digit_groups    : how many groups of digits (e.g., '0906', '12345')
      4) top_token_freq  : how many times the most common token in the WHOLE
                           dataset appears in THIS message

    Why 'top_token_freq' helps:
      If promotional words (like 'free', 'call', 'win') are common in spam,
      counting their presence can help distinguish spam from normal messages.

    Returns:
      - A new table (DataFrame) with one column per feature.
      - The actual most common token (so we can report it).
    """
    # 1) total characters in each message
    char_len = df["text"].map(len)

    # 2) how many currency symbols appear
    currency_count = df["text"].map(lambda s: len(_CURR_RE.findall(s)))

    # 3) how many digit sequences appear (phone numbers, codes, dates)
    digit_groups = df["text"].map(lambda s: len(re.findall(r"\d+", s)))

    # Find the most common token (length >= 2) across the entire dataset.
    # We build one big "bag" of all tokens, then pick the most frequent.
    bag = []
    for t in df["text"]:
        bag.extend(_tokenize(t))

    top_token = ""
    if bag:
        # Counter(...).most_common() lists tokens from most frequent to least.
        for token, _cnt in Counter(bag).most_common():
            if len(token) >= 2:
                top_token = token
                break
        # Fallback: if somehow every token was length 1, pick the top anyway.
        if not top_token:
            top_token = Counter(bag).most_common(1)[0][0]

    def token_hits(s: str) -> int:
        """Count how often that 'top token' occurs in ONE message."""
        return _tokenize(s).count(top_token) if top_token else 0

    top_token_freq = df["text"].map(token_hits)

    # Combine all features into a single table
    feat_frame = pd.DataFrame(
        {
            "char_len": char_len,
            "currency_count": currency_count,
            "digit_groups": digit_groups,
            "top_token_freq": top_token_freq,
        }
    )
    return feat_frame, top_token


# -----------------------------
# C) ARFF EXPORT (WEKA)
# -----------------------------
def write_arff(feats: pd.DataFrame, y_labels, relation: str, out_file: Path):
    """
    Create a minimal ARFF file (the format WEKA expects).

    ARFF structure (simplified):
      @RELATION name
      @ATTRIBUTE feature1 NUMERIC
      ...
      @ATTRIBUTE class {ham,spam}
      @DATA
      10, 0, 1, 2, ham
      42, 1, 3, 0, spam
      ...

    Parameters:
      feats    : numeric features (one row per message)
      y_labels : list/series of 'ham' or 'spam' matching feats row-by-row
      relation : a short name for this dataset inside WEKA
      out_file : where to save the .arff text file
    """
    with out_file.open("w", encoding="utf-8") as fh:
        fh.write(f"@RELATION {relation}\n\n")
        # Declare each numeric feature
        for col in feats.columns:
            fh.write(f"@ATTRIBUTE {col} NUMERIC\n")
        # Declare the class (label) as a small fixed set of values
        classes = sorted(pd.Series(y_labels).unique().tolist()) 
        fh.write(f"@ATTRIBUTE class {{{','.join(classes)}}}\n\n")
        # Write the rows
        fh.write("@DATA\n")
        for i in range(len(feats)):
            row_vals = ",".join(str(v) for v in feats.iloc[i].tolist())
            fh.write(f"{row_vals},{y_labels[i]}\n")


# -----------------------------
# D) MODELING + EVALUATION
# -----------------------------
def crossval_report(X_np: np.ndarray, y_np: np.ndarray):
    """
    Evaluate several models using stratified 10-fold cross-validation.

    What this means:
      - We split the data into 10 parts ("folds").
      - We train on 9 parts and test on the remaining 1 part.
      - We repeat this so every part gets to be the test set once.
      - "Stratified" keeps the spam/ham ratio similar in each fold.
      - This gives a fairer estimate than testing on the same data we trained on.

    For each model, we report:
      - Accuracy   : % predictions that were correct overall
      - TPR_spam   : among TRUE spam messages, the fraction we correctly caught
      - FPR_spam   : among TRUE ham messages, the fraction we wrongly flagged as spam

    Note:
      Here we treat 'spam' as the positive class (1) and 'ham' as negative (0).
    """
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # A small “model zoo” to compare different algorithms
    model_bank = {
        "DecisionTree (CART)": DecisionTreeClassifier(random_state=42),
        "MultinomialNB": MultinomialNB(),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(kernel="rbf", random_state=42),
        "RandomForest (200)": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    all_results = []
    for name, clf in model_bank.items():
        fold_acc = []
        # These accumulate counts across all folds for one overall confusion matrix
        TP = FP = TN = FN = 0

        for tr_idx, te_idx in splitter.split(X_np, y_np):
            # Learn from the training fold
            clf.fit(X_np[tr_idx], y_np[tr_idx])
            # Predict on the test fold (unseen in training)
            preds = clf.predict(X_np[te_idx])

            # Accuracy for this fold
            fold_acc.append(accuracy_score(y_np[te_idx], preds))

            # Break down predictions into the 4 basic counts:
            # TN: ham predicted ham
            # FP: ham predicted spam (false alarm)
            # FN: spam predicted ham (missed spam)
            # TP: spam predicted spam (caught spam)
            tn, fp, fn, tp = confusion_matrix(y_np[te_idx], preds, labels=[0, 1]).ravel()
            TP += tp
            FP += fp
            TN += tn
            FN += fn

        # Average accuracy across the 10 folds
        mean_acc = float(np.mean(fold_acc))
        # Among true spam, how many we caught
        tpr_spam = (TP / (TP + FN)) if (TP + FN) else 0.0
        # Among true ham, how many we wrongly flagged as spam
        fpr_spam = (FP / (FP + TN)) if (FP + TN) else 0.0

        all_results.append(
            {
                "Model": name,
                "Accuracy": round(mean_acc, 4),
                "TPR_spam": round(tpr_spam, 4),
                "FPR_spam": round(fpr_spam, 4),
            }
        )

    return all_results


# -----------------------------
# E) MAIN ENTRY
# -----------------------------
def main():
    """
    Parse command-line options, run the full pipeline, and save outputs.

    Example run:
      python extract_and_train.py --input english_big.txt --save_to artifacts
    """
    parser = argparse.ArgumentParser(description="Run SMS spam mini-pipeline.")
    parser.add_argument("--input", required=True, help="Path to english_big.txt")
    parser.add_argument("--save_to", default="artifacts", help="Directory to write outputs")
    args = parser.parse_args()

    out_dir = Path(args.save_to)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Read and summarize the data
    print("[1/4] Loading data…")
    df_raw = load_messages(Path(args.input))
    print(f"  Total rows: {len(df_raw)}")
    print("  Label counts:\n", df_raw["target"].value_counts())

    # 2) Turn messages into numeric features
    print("[2/4] Feature extraction…")
    X_df, corpus_token = build_features(df_raw)
    print(f"  Global common token (len>=2): '{corpus_token}'")

    # Save features + labels in two formats
    csv_path = out_dir / "sms_features.csv"
    arff_path = out_dir / "sms_features.arff"
    pd.concat([X_df, df_raw["target"]], axis=1).to_csv(csv_path, index=False)
    write_arff(X_df, df_raw["target"].tolist(), relation="sms_spam", out_file=arff_path)
    print(f"  Wrote {csv_path}")
    print(f"  Wrote {arff_path}")

    # 3) Evaluate several models with fair testing (10-fold CV)
    print("[3/4] Cross-validation (10-fold)…")
    # Map 'ham' -> 0, 'spam' -> 1 so the metrics know which is positive
    y_vec = (
        df_raw["target"]
        .str.strip()
        .str.lower()
        .map({"ham": 0, "spam": 1})
        .astype(int)
        .values
    )
    # Feature matrix as plain numbers
    X_mat = X_df.values.astype(float)
    metrics = crossval_report(X_mat, y_vec)

    # 4) Save the summary files a TA can quickly read
    results_csv = out_dir / "results.csv"
    pd.DataFrame(metrics).to_csv(results_csv, index=False)

    summary_txt = out_dir / "metrics_summary.txt"
    with summary_txt.open("w", encoding="utf-8") as fh:
        fh.write("Model Results (10-fold CV)\n")
        fh.write("-" * 28 + "\n")
        for row in metrics:
            fh.write(
                f"{row['Model']}: Accuracy={row['Accuracy']}, "
                f"TPR_spam={row['TPR_spam']}, FPR_spam={row['FPR_spam']}\n"
            )
        # Highlight the top performer
        best_row = max(metrics, key=lambda d: d["Accuracy"])
        fh.write("\nBest by Accuracy:\n")
        fh.write(json.dumps(best_row, indent=2))

    print(f"  Wrote {results_csv}")
    print(f"  Wrote {summary_txt}")
    print("[4/4] Done.")


if __name__ == "__main__":
    main()
