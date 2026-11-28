import os
import logging
import random
from typing import List, Dict, Any, Optional

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


logger = logging.getLogger("phishing_platform")


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

def set_seed(seed: int = 42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================
# DATASET
# ==========================================================

class SpamDataset(Dataset):

    def __init__(self, encodings, labels=None):

        self.encodings = encodings
        self.labels = labels

    def __len__(self):

        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):

        item = {
            key: self.encodings[key][idx]
            for key in self.encodings
        }

        if self.labels is not None:
            item["labels"] = int(self.labels[idx])

        return item


# ==========================================================
# DISTILBERT PIPELINE
# ==========================================================

class DistilBERTPipeline:

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        save_dir: str = "./bert_model",
        max_length: int = 128,
        seed: int = 42
    ):

        self.model_name = model_name
        self.save_dir = save_dir
        self.max_length = max_length
        self.seed = seed

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model = None

        logger.info(
            "DistilBERT pipeline initialized on %s",
            self.device
        )

    # ======================================================
    # INPUT VALIDATION
    # ======================================================

    @staticmethod
    def _validate_data(texts, labels, name):

        if len(texts) != len(labels):

            raise ValueError(
                f"{name}: number of texts and labels do not match."
            )

        if len(texts) == 0:

            raise ValueError(
                f"{name}: dataset cannot be empty."
            )

        for text in texts:

            if not isinstance(text, str) or not text.strip():

                raise ValueError(
                    f"{name}: every text must be a non-empty string."
                )

        invalid_labels = set(labels) - {0, 1}

        if invalid_labels:

            raise ValueError(
                f"{name}: invalid labels found: {invalid_labels}. "
                "Expected 0=Ham and 1=Spam."
            )

        if len(set(labels)) < 2:

            raise ValueError(
                f"{name}: both classes must be present."
            )

    # ======================================================
    # INITIALIZE MODEL
    # ======================================================

    def initialize_new(self):

        logger.info(
            "Initializing pretrained DistilBERT: %s",
            self.model_name
        )

        self.tokenizer = (
            DistilBertTokenizerFast.from_pretrained(
                self.model_name
            )
        )

        self.model = (
            DistilBertForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=2,
                id2label={
                    0: "HAM",
                    1: "SPAM"
                },
                label2id={
                    "HAM": 0,
                    "SPAM": 1
                }
            )
        )

        self.model.to(self.device)

    # ======================================================
    # LOAD TRAINED CHECKPOINT
    # ======================================================

    def load(self, model_dir: Optional[str] = None):

        target_dir = model_dir or self.save_dir

        if not os.path.isdir(target_dir):

            raise FileNotFoundError(
                f"Checkpoint directory not found: {target_dir}"
            )

        logger.info(
            "Loading DistilBERT checkpoint from %s",
            target_dir
        )

        self.tokenizer = (
            DistilBertTokenizerFast.from_pretrained(
                target_dir,
                local_files_only=True
            )
        )

        self.model = (
            DistilBertForSequenceClassification.from_pretrained(
                target_dir,
                local_files_only=True
            )
        )

        if self.model.config.num_labels != 2:

            raise RuntimeError(
                "Checkpoint must contain exactly two output labels."
            )

        self.model.to(self.device)
        self.model.eval()

        logger.info("DistilBERT checkpoint loaded successfully.")

    # ======================================================
    # DYNAMIC BATCH COLLATION
    # ======================================================

    def _create_collate_fn(self):

        def collate_fn(batch):

            labels = torch.tensor(
                [item["labels"] for item in batch],
                dtype=torch.long
            )

            features = [
                {
                    key: value
                    for key, value in item.items()
                    if key != "labels"
                }
                for item in batch
            ]

            padded = self.tokenizer.pad(
                features,
                padding=True,
                return_tensors="pt"
            )

            padded["labels"] = labels

            return padded

        return collate_fn

    # ======================================================
    # TRAINING
    # ======================================================

    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str],
        val_labels: List[int],
        epochs: int = 2,
        batch_size: int = 8,
        lr: float = 2e-5,
        patience: int = 2
    ) -> Dict[str, Any]:

        set_seed(self.seed)

        # Validate inputs.
        self._validate_data(
            train_texts,
            train_labels,
            "Training"
        )

        self._validate_data(
            val_texts,
            val_labels,
            "Validation"
        )

        if epochs < 1 or batch_size < 1 or patience < 1:

            raise ValueError(
                "epochs, batch_size and patience must be positive."
            )

        # Initialize a fresh pretrained model if necessary.
        if self.model is None or self.tokenizer is None:

            self.initialize_new()

        logger.info("Tokenizing training and validation data...")

        train_encodings = self.tokenizer(
            list(train_texts),
            truncation=True,
            max_length=self.max_length,
            padding=False
        )

        val_encodings = self.tokenizer(
            list(val_texts),
            truncation=True,
            max_length=self.max_length,
            padding=False
        )

        train_ds = SpamDataset(
            train_encodings,
            train_labels
        )

        val_ds = SpamDataset(
            val_encodings,
            val_labels
        )

        collate_fn = self._create_collate_fn()

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )

        # --------------------------------------------------
        # CLASS WEIGHTS
        # --------------------------------------------------

        n_ham = sum(
            1 for label in train_labels if label == 0
        )

        n_spam = sum(
            1 for label in train_labels if label == 1
        )

        total = n_ham + n_spam

        weights = torch.tensor(
            [
                total / (2.0 * n_ham),
                total / (2.0 * n_spam)
            ],
            dtype=torch.float32,
            device=self.device
        )

        loss_fn = torch.nn.CrossEntropyLoss(
            weight=weights
        )

        logger.info(
            "Class distribution: Ham=%d, Spam=%d",
            n_ham,
            n_spam
        )

        # --------------------------------------------------
        # OPTIMIZER AND SCHEDULER
        # --------------------------------------------------

        optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01
        )

        total_steps = len(train_loader) * epochs

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, total_steps // 10),
            num_training_steps=total_steps
        )

        logger.info(
            "Starting DistilBERT fine-tuning | "
            "Device=%s | Epochs=%d | Batch size=%d",
            self.device,
            epochs,
            batch_size
        )

        # --------------------------------------------------
        # TRAINING TRACKING
        # --------------------------------------------------

        best_val_f1 = -1.0
        best_epoch = 0
        epochs_without_improvement = 0

        history = []

        os.makedirs(self.save_dir, exist_ok=True)

        # --------------------------------------------------
        # EPOCH LOOP
        # --------------------------------------------------

        for epoch in range(epochs):

            self.model.train()

            total_loss = 0.0

            for step, batch in enumerate(train_loader):

                optimizer.zero_grad(set_to_none=True)

                batch = {
                    key: value.to(self.device)
                    for key, value in batch.items()
                }

                labels = batch.pop("labels")

                outputs = self.model(**batch)

                loss = loss_fn(
                    outputs.logits,
                    labels
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()
                scheduler.step()

                total_loss += loss.item()

                if (step + 1) % 50 == 0:

                    logger.info(
                        "Epoch %d/%d | Batch %d/%d | Loss %.4f",
                        epoch + 1,
                        epochs,
                        step + 1,
                        len(train_loader),
                        loss.item()
                    )

            avg_train_loss = (
                total_loss / len(train_loader)
            )

            # --------------------------------------------------
            # VALIDATION
            # --------------------------------------------------

            val_metrics = self.evaluate(
                val_loader,
                loss_fn
            )

            epoch_result = {
                "epoch": epoch + 1,
                "train_loss": float(avg_train_loss),
                **val_metrics
            }

            history.append(epoch_result)

            logger.info(
                "Epoch %d/%d | Train Loss: %.4f | "
                "Validation Loss: %.4f | "
                "Validation F1: %.4f | "
                "Validation ROC-AUC: %.4f",
                epoch + 1,
                epochs,
                avg_train_loss,
                val_metrics["val_loss"],
                val_metrics["f1"],
                val_metrics["roc_auc"]
            )

            # --------------------------------------------------
            # SAVE BEST CHECKPOINT
            # --------------------------------------------------

            if val_metrics["f1"] > best_val_f1:

                best_val_f1 = val_metrics["f1"]
                best_epoch = epoch + 1
                epochs_without_improvement = 0

                logger.info(
                    "New best checkpoint: epoch=%d, F1=%.4f",
                    best_epoch,
                    best_val_f1
                )

                self.model.save_pretrained(
                    self.save_dir
                )

                self.tokenizer.save_pretrained(
                    self.save_dir
                )

            else:

                epochs_without_improvement += 1

            # --------------------------------------------------
            # EARLY STOPPING
            # --------------------------------------------------

            if epochs_without_improvement >= patience:

                logger.info(
                    "Early stopping triggered after epoch %d.",
                    epoch + 1
                )

                break

        # --------------------------------------------------
        # RELOAD BEST CHECKPOINT
        # --------------------------------------------------

        logger.info(
            "Reloading best checkpoint from epoch %d.",
            best_epoch
        )

        self.load(self.save_dir)

        return {
            "best_val_f1": float(best_val_f1),
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "history": history
        }

    # ======================================================
    # EVALUATION
    # ======================================================

    def evaluate(
        self,
        val_loader: DataLoader,
        loss_fn: torch.nn.Module
    ) -> Dict[str, float]:

        self.model.eval()

        total_loss = 0.0

        all_preds = []
        all_labels = []
        all_probs = []

        with torch.inference_mode():

            for batch in val_loader:

                batch = {
                    key: value.to(self.device)
                    for key, value in batch.items()
                }

                labels = batch.pop("labels")

                outputs = self.model(**batch)

                loss = loss_fn(
                    outputs.logits,
                    labels
                )

                total_loss += loss.item()

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=1
                )

                predictions = torch.argmax(
                    probabilities,
                    dim=1
                )

                all_preds.extend(
                    predictions.cpu().numpy()
                )

                all_labels.extend(
                    labels.cpu().numpy()
                )

                all_probs.extend(
                    probabilities[:, 1].cpu().numpy()
                )

        y_true = np.asarray(all_labels)
        y_pred = np.asarray(all_preds)
        y_probs = np.asarray(all_probs)

        return {
            "val_loss": float(
                total_loss / len(val_loader)
            ),

            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),

            "precision": float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

            "f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

            "roc_auc": float(
                roc_auc_score(y_true, y_probs)
            )
        }

    # ======================================================
    # PREDICT PROBABILITIES
    # ======================================================

    def predict_proba(
        self,
        texts: List[str]
    ) -> np.ndarray:
        """
        Returns probabilities in this order:

        Column 0 = Ham probability
        Column 1 = Spam probability
        """

        if self.model is None or self.tokenizer is None:

            raise RuntimeError(
                "Model or tokenizer is not loaded. "
                "Train or load the model first."
            )

        if not texts:

            return np.empty((0, 2))

        for text in texts:

            if not isinstance(text, str) or not text.strip():

                raise ValueError(
                    "All prediction texts must be non-empty strings."
                )

        self.model.eval()

        all_probs = []

        # Batch inference to avoid excessive memory use.
        batch_size = 16

        with torch.inference_mode():

            for start in range(0, len(texts), batch_size):

                batch_texts = texts[
                    start:start + batch_size
                ]

                encodings = self.tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt"
                )

                encodings = {
                    key: value.to(self.device)
                    for key, value in encodings.items()
                }

                logits = self.model(**encodings).logits

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                )

                all_probs.extend(
                    probabilities.cpu().numpy()
                )

        return np.asarray(all_probs)
