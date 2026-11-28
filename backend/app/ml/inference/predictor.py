
import os
import logging
from typing import Optional

import joblib
import numpy as np
import torch

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

from backend.app.core.config import settings


logger = logging.getLogger("phishing_platform")


class Predictor:
    """
    Loads trained DistilBERT and classical ML models independently.

    Supported models:
        1. Fine-tuned DistilBERT
        2. Saved classical model (e.g. Calibrated Linear SVM)

    Labels:
        0 = Ham
        1 = Spam
    """

    def __init__(
        self,
        bert_model_dir: Optional[str] = None,
        classical_model_path: Optional[str] = None
    ):

        # --------------------------------------------------
        # DEVICE CONFIGURATION
        # --------------------------------------------------

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # --------------------------------------------------
        # MODEL PATHS
        # --------------------------------------------------

        self.model_dir = bert_model_dir or settings.BERT_MODEL_DIR

        self.classical_model_path = (
            classical_model_path
            or os.getenv(
                "PHISHLENS_CLASSICAL_MODEL_PATH",
                "best_model.pkl"
            )
        )

        # Resolve paths relative to the current working directory.
        self.model_dir = os.path.abspath(self.model_dir)
        self.classical_model_path = os.path.abspath(
            self.classical_model_path
        )

        # --------------------------------------------------
        # MODEL INITIALIZATION
        # --------------------------------------------------

        self.tokenizer = None
        self.bert_model = None
        self.classical_model = None

        self.bert_available = False
        self.classical_available = False

        self.bert_version = "unavailable"
        self.classical_version = "unavailable"

        self.model_version = "unavailable"

        logger.info("Initializing PhishLens Predictor...")
        logger.info("Inference device: %s", self.device)

        # Load both models independently.
        self._load_bert_model()
        self._load_classical_model()

        # --------------------------------------------------
        # VALIDATE MODEL AVAILABILITY
        # --------------------------------------------------

        if not self.bert_available and not self.classical_available:

            message = (
                "No trained model is available. "
                "Provide a fine-tuned DistilBERT checkpoint "
                "or a trained classical model."
            )

            if settings.REQUIRE_TRAINED_MODEL:
                raise RuntimeError(message)

            logger.warning(message)

        elif self.bert_available and self.classical_available:

            self.model_version = (
                f"DistilBERT:{self.bert_version} | "
                f"Classical:{self.classical_version}"
            )

        elif self.bert_available:

            self.model_version = f"DistilBERT:{self.bert_version}"

        else:

            self.model_version = (
                f"Classical:{self.classical_version}"
            )

        logger.info(
            "Predictor initialization completed. "
            "DistilBERT available: %s | Classical available: %s",
            self.bert_available,
            self.classical_available
        )

    # ======================================================
    # DISTILBERT MODEL LOADING
    # ======================================================

    def _load_bert_model(self):

        if not os.path.isdir(self.model_dir):

            logger.warning(
                "DistilBERT checkpoint not found at: %s",
                self.model_dir
            )

            return

        try:

            self.tokenizer = (
                DistilBertTokenizerFast.from_pretrained(
                    self.model_dir,
                    local_files_only=True
                )
            )

            self.bert_model = (
                DistilBertForSequenceClassification.from_pretrained(
                    self.model_dir,
                    local_files_only=True
                )
            )

            if self.bert_model.config.num_labels != 2:

                raise RuntimeError(
                    "Expected a binary DistilBERT checkpoint "
                    "with exactly two labels."
                )

            self.bert_model.to(self.device)
            self.bert_model.eval()

            self.bert_available = True

            self.bert_version = os.path.basename(
                os.path.abspath(self.model_dir)
            )

            logger.info(
                "Loaded fine-tuned DistilBERT checkpoint from %s",
                self.model_dir
            )

        except Exception:

            logger.exception(
                "Unable to load DistilBERT checkpoint."
            )

            raise

    # ======================================================
    # CLASSICAL MODEL LOADING
    # ======================================================

    def _load_classical_model(self):

        if not os.path.isfile(self.classical_model_path):

            logger.warning(
                "Classical model not found at: %s",
                self.classical_model_path
            )

            return

        try:

            self.classical_model = joblib.load(
                self.classical_model_path
            )

            # Validate the expected prediction interface.
            if not callable(
                getattr(self.classical_model, "predict", None)
            ):

                raise RuntimeError(
                    "Loaded classical model does not implement predict()."
                )

            if not callable(
                getattr(self.classical_model, "predict_proba", None)
            ):

                raise RuntimeError(
                    "Loaded classical model does not implement predict_proba()."
                )

            self.classical_available = True

            self.classical_version = os.path.basename(
                self.classical_model_path
            )

            logger.info(
                "Loaded classical model from %s",
                self.classical_model_path
            )

        except Exception:

            logger.exception(
                "Unable to load classical model."
            )

            raise

    # ======================================================
    # DISTILBERT PREDICTION
    # ======================================================

    def predict_bert(self, text: str) -> np.ndarray:
        """
        Returns:
            [P(ham), P(spam)]
        """

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Input text must be a non-empty string."
            )

        if not self.bert_available:

            raise RuntimeError(
                "Fine-tuned DistilBERT model is unavailable."
            )

        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        enc = {
            key: value.to(self.device)
            for key, value in enc.items()
        }

        with torch.inference_mode():

            logits = self.bert_model(**enc).logits

            probs = torch.softmax(
                logits,
                dim=-1
            ).cpu().numpy()[0]

        return probs

    # ======================================================
    # CLASSICAL MODEL PREDICTION
    # ======================================================

    def predict_classical(self, text: str) -> np.ndarray:
        """
        Returns:
            [P(ham), P(spam)]

        Uses the preprocessing and feature extraction
        stored inside the trained ClassicalModelWrapper.
        """

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Input text must be a non-empty string."
            )

        if not self.classical_available:

            raise RuntimeError(
                "Trained classical model is unavailable."
            )

        probabilities = self.classical_model.predict_proba(
            [text]
        )

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        if probabilities.shape != (1, 2):

            raise RuntimeError(
                "Expected binary classification probabilities "
                "with shape (1, 2). Received: "
                f"{probabilities.shape}"
            )

        return probabilities[0]

    # ======================================================
    # GENERIC PREDICTION INTERFACE
    # ======================================================

    def predict(
        self,
        text: str,
        model: str = "bert"
    ) -> np.ndarray:
        """
        Selects a specific model for prediction.

        model="bert"      -> DistilBERT
        model="classical" -> Classical model

        No silent model fallback is performed.
        """

        if model == "bert":

            return self.predict_bert(text)

        elif model == "classical":

            return self.predict_classical(text)

        else:

            raise ValueError(
                "Invalid model selection. "
                "Choose 'bert' or 'classical'."
            )

    # ======================================================
    # DISTILBERT TOKEN IMPORTANCE
    # ======================================================

    def get_token_importance(
        self,
        text: str,
        top_k: int = 30
    ) -> list[dict]:
        """
        Gradient x input attribution proxy.

        This is NOT Integrated Gradients.
        Positive scores support class 1 (spam).
        Negative scores oppose class 1.
        """

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Input text must be a non-empty string."
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be greater than zero."
            )

        if not self.bert_available:

            return []

        self.bert_model.eval()

        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        enc = {
            key: value.to(self.device)
            for key, value in enc.items()
        }

        input_ids = enc["input_ids"]

        tokens = self.tokenizer.convert_ids_to_tokens(
            input_ids[0]
        )

        # Obtain input embeddings.
        embeddings = (
            self.bert_model
            .distilbert
            .embeddings(input_ids)
            .detach()
        )

        embeddings.requires_grad_(True)

        self.bert_model.zero_grad(set_to_none=True)

        # Enable gradients for attribution.
        with torch.enable_grad():

            logits = self.bert_model(
                inputs_embeds=embeddings,
                attention_mask=enc["attention_mask"]
            ).logits

            # Class 1 represents spam.
            target_score = logits[0, 1]

            target_score.backward()

            grads = embeddings.grad

            attribution = (
                grads * embeddings
            ).sum(dim=-1)[0].detach().cpu().numpy()

        attention_mask = (
            enc["attention_mask"][0]
            .detach()
            .cpu()
            .numpy()
        )

        special_tokens = {
            self.tokenizer.cls_token,
            self.tokenizer.sep_token,
            self.tokenizer.pad_token,
            self.tokenizer.unk_token
        }

        result = []

        for token, score, mask in zip(
            tokens,
            attribution,
            attention_mask
        ):

            if mask and token not in special_tokens:

                result.append({
                    "token": token,
                    "score": float(score)
                })

        return sorted(
            result,
            key=lambda item: abs(item["score"]),
            reverse=True
        )[:top_k]
