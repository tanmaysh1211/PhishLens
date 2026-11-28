
import os
import re
import pickle
import numpy as np
import scipy.sparse as sp
import nltk

from typing import Dict, List

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier


# ---------------------------------------------------------
# 1. NLTK RESOURCE SETUP
# ---------------------------------------------------------

def ensure_nltk_resources():
    """Download required NLTK resources if they are unavailable."""

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab")
    ]

    for resource_path, download_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_name, quiet=True)


ensure_nltk_resources()


# ---------------------------------------------------------
# 2. PHISHING-RELATED KEYWORDS
# ---------------------------------------------------------

URGENCY_WORDS = [
    "urgent",
    "immediately",
    "act now",
    "limited time",
    "expires",
    "verify",
    "confirm",
    "suspended",
    "account",
    "prize",
    "winner",
    "free",
    "click",
    "login",
    "password",
    "bank",
    "credit"
]


# ---------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------

class FeatureEngineer:

    def __init__(self):

        self.ps = PorterStemmer()

        # Load English stopwords.
        self.stop = set(stopwords.words("english"))

        # Preserve negation words because they change sentence meaning.
        self.stop.difference_update({
            "no",
            "not",
            "never"
        })

        # TF-IDF text feature extraction.
        self.tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )

        # Scale manually extracted numerical features.
        self.manual_scaler = StandardScaler()

    # -----------------------------------------------------
    # TEXT PREPROCESSING
    # -----------------------------------------------------

    def clean_text(self, text: str) -> str:
        """Lowercase, tokenize, remove stopwords and apply stemming."""

        if not isinstance(text, str):
            text = ""

        text = text.lower()

        tokens = nltk.word_tokenize(text)

        tokens = [
            self.ps.stem(word)
            for word in tokens
            if word.isalnum() and word not in self.stop
        ]

        return " ".join(tokens)

    # -----------------------------------------------------
    # MANUAL FEATURE EXTRACTION
    # -----------------------------------------------------

    def extract_manual_features(self, text: str) -> np.ndarray:
        """Extract numerical metadata features from raw text."""

        if not isinstance(text, str):
            text = ""

        text_lower = text.lower()

        # Extract URLs.
        urls = re.findall(
            r"(?:https?://|www\.)[^\s]+",
            text_lower
        )

        # Count urgency keywords using word boundaries.
        urgency_count = sum(
            1
            for word in URGENCY_WORDS
            if re.search(
                r"\b" + re.escape(word) + r"\b",
                text_lower
            )
        )

        features = [
            float(bool(urls)),  # Has URL

            float(len(urls)),  # URL count

            float(text.count("!")),  # Exclamation count

            float(
                sum(1 for char in text if char.isupper())
                / max(len(text), 1)
            ),  # Capital letter ratio

            float(urgency_count),  # Urgency keyword count

            float(
                sum(1 for char in text if char.isdigit())
                / max(len(text), 1)
            ),  # Digit ratio

            float(len(text))  # Character length
        ]

        return np.array(features, dtype=np.float32)

    # -----------------------------------------------------
    # FIT TRANSFORM - TRAINING DATA
    # -----------------------------------------------------

    def fit_transform(self, texts: List[str]) -> sp.csr_matrix:
        """Fit TF-IDF and scaler using training data only."""

        cleaned_texts = [
            self.clean_text(text)
            for text in texts
        ]

        # Fit TF-IDF on training data.
        tfidf_features = self.tfidf.fit_transform(
            cleaned_texts
        )

        # Extract numerical features.
        manual_features = np.array(
            [
                self.extract_manual_features(text)
                for text in texts
            ],
            dtype=np.float32
        )

        # Fit scaler using training data only.
        manual_scaled = self.manual_scaler.fit_transform(
            manual_features
        )

        # Convert numerical features to sparse matrix.
        manual_sparse = sp.csr_matrix(
            manual_scaled
        )

        # Combine TF-IDF and numerical features.
        combined_features = sp.hstack(
            [
                tfidf_features,
                manual_sparse
            ],
            format="csr"
        )

        return combined_features

    # -----------------------------------------------------
    # TRANSFORM - VALIDATION / TEST / NEW DATA
    # -----------------------------------------------------

    def transform(self, texts: List[str]) -> sp.csr_matrix:
        """Transform new data using previously fitted TF-IDF and scaler."""

        cleaned_texts = [
            self.clean_text(text)
            for text in texts
        ]

        # Reuse the fitted TF-IDF vectorizer.
        tfidf_features = self.tfidf.transform(
            cleaned_texts
        )

        # Extract numerical features.
        manual_features = np.array(
            [
                self.extract_manual_features(text)
                for text in texts
            ],
            dtype=np.float32
        )

        # Reuse the fitted scaler.
        # Never fit again on validation or test data.
        manual_scaled = self.manual_scaler.transform(
            manual_features
        )

        manual_sparse = sp.csr_matrix(
            manual_scaled
        )

        return sp.hstack(
            [
                tfidf_features,
                manual_sparse
            ],
            format="csr"
        )


# ---------------------------------------------------------
# 4. CLASSICAL MODEL WRAPPER
# ---------------------------------------------------------

class ClassicalModelWrapper:

    def __init__(self, model_type: str = "logistic_regression"):

        self.model_type = model_type.lower()

        self.fe = FeatureEngineer()

        self.model = None

        # -------------------------------------------------
        # LOGISTIC REGRESSION
        # -------------------------------------------------

        if self.model_type == "logistic_regression":

            self.model = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )

        # -------------------------------------------------
        # CALIBRATED LINEAR SVM
        # -------------------------------------------------

        elif self.model_type == "svm":

            base_model = LinearSVC(
                class_weight="balanced",
                random_state=42,
                max_iter=20000,
                tol=1e-4
            )

            self.model = CalibratedClassifierCV(
                estimator=base_model,
                method="sigmoid",
                cv=3
            )

        # -------------------------------------------------
        # RANDOM FOREST
        # -------------------------------------------------

        elif self.model_type == "random_forest":

            self.model = RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )

        # -------------------------------------------------
        # XGBOOST
        # -------------------------------------------------

        elif self.model_type == "xgboost":

            self.model = XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            )

        else:

            raise ValueError(
                f"Unknown model type: {model_type}"
            )

    # -----------------------------------------------------
    # MODEL TRAINING
    # -----------------------------------------------------

    def train(self, X_texts: List[str], y: List[int]):
        """Train feature extraction and the selected classifier."""

        if len(X_texts) != len(y):
            raise ValueError(
                "Number of texts and labels must be equal."
            )

        if len(X_texts) == 0:
            raise ValueError(
                "Training data cannot be empty."
            )

        y_arr = np.asarray(y)

        if not np.isin(y_arr, [0, 1]).all():
            raise ValueError(
                "Labels must contain only 0 (ham) and 1 (spam)."
            )

        if len(np.unique(y_arr)) != 2:
            raise ValueError(
                "Training data must contain both classes: ham and spam."
            )

        # Fit feature extraction on training data.
        X_features = self.fe.fit_transform(
            X_texts
        )

        # Calculate class imbalance ratio for XGBoost.
        if self.model_type == "xgboost":

            n_negative = np.sum(y_arr == 0)
            n_positive = np.sum(y_arr == 1)

            scale = n_negative / max(n_positive, 1)

            self.model.set_params(
                scale_pos_weight=scale
            )

        # Train classifier.
        self.model.fit(
            X_features,
            y_arr
        )

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    def predict(self, X_texts: List[str]) -> np.ndarray:
        """Predict classes: 0 = ham, 1 = spam."""

        X_features = self.fe.transform(
            X_texts
        )

        return self.model.predict(
            X_features
        )

    # -----------------------------------------------------
    # PREDICTION PROBABILITIES
    # -----------------------------------------------------

    def predict_proba(self, X_texts: List[str]) -> np.ndarray:
        """Return probabilities in [ham, spam] order."""

        X_features = self.fe.transform(
            X_texts
        )

        if not hasattr(self.model, "predict_proba"):
            raise RuntimeError(
                "Selected classifier does not support probability prediction."
            )

        probabilities = self.model.predict_proba(
            X_features
        )

        # Ensure probability columns are ordered as [0, 1].
        classes = list(self.model.classes_)

        if 0 not in classes or 1 not in classes:
            raise RuntimeError(
                "Expected classifier classes 0 and 1."
            )

        ham_index = classes.index(0)
        spam_index = classes.index(1)

        return probabilities[
            :,
            [ham_index, spam_index]
        ]

    # -----------------------------------------------------
    # MODEL EVALUATION
    # -----------------------------------------------------

    def evaluate(
        self,
        X_texts: List[str],
        y: List[int]
    ) -> Dict[str, float]:
        """Evaluate model using classification metrics."""

        if len(X_texts) != len(y):
            raise ValueError(
                "Number of texts and labels must be equal."
            )

        y_true = np.asarray(y)

        # Transform data once.
        X_features = self.fe.transform(
            X_texts
        )

        # Get predictions.
        y_pred = self.model.predict(
            X_features
        )

        # Get probabilities.
        probabilities = self.model.predict_proba(
            X_features
        )

        classes = list(self.model.classes_)

        if 0 not in classes or 1 not in classes:
            raise RuntimeError(
                "Expected classifier classes 0 and 1."
            )

        spam_index = classes.index(1)

        spam_probabilities = probabilities[
            :,
            spam_index
        ]

        # Calculate metrics.
        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_true,
            spam_probabilities
        )

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc)
        }

    # -----------------------------------------------------
    # SAVE TRAINED MODEL
    # -----------------------------------------------------

    def save(self, filepath: str):
        """Save the trained wrapper and its feature engineer."""

        dirname = os.path.dirname(filepath)

        if dirname:
            os.makedirs(
                dirname,
                exist_ok=True
            )

        with open(filepath, "wb") as file:
            pickle.dump(
                self,
                file
            )

    # -----------------------------------------------------
    # LOAD TRAINED MODEL
    # -----------------------------------------------------

    @staticmethod
    def load(filepath: str) -> "ClassicalModelWrapper":
        """Load a previously saved model wrapper."""

        with open(filepath, "rb") as file:
            return pickle.load(file)
