import os
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger("phishing_platform")
RANDOM_STATE = 42
LABEL_MAPPING = {"ham": 0,"spam": 1}

def resolve_dataset_path(raw_csv_path: str) -> str:
    """
    Resolve the dataset path from the current working directory
    or the backend directory.
    """
    possible_paths = [
        raw_csv_path,
        os.path.join("backend", raw_csv_path),
        os.path.join("..", raw_csv_path)
    ]
    for path in possible_paths:
        if os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Dataset '{raw_csv_path}' was not found. "f"Checked paths: {possible_paths}")


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the raw dataset structure, labels and message content.
    """

    required_columns = {"v1", "v2"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}. "
            f"Expected columns: {required_columns}"
        )

    df = df[["v1", "v2"]].copy()

    df.columns = ["label", "text"]

    # Normalize labels and text.
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # Convert missing text values to empty strings.
    df["text"] = df["text"].fillna("").astype(str).str.strip()

    # Remove rows with empty messages.
    initial_count = len(df)

    df = df[df["text"] != ""].copy()

    removed_empty = initial_count - len(df)

    if removed_empty:
        logger.warning(
            "Removed %d rows containing empty messages.",
            removed_empty
        )

    # Reject unexpected labels rather than silently discarding them.
    unexpected_labels = set(df["label"].unique()) - set(LABEL_MAPPING)

    if unexpected_labels:
        raise ValueError(
            f"Unexpected labels found: {unexpected_labels}. "
            "Expected only 'ham' and 'spam'."
        )

    # Convert labels to numeric values.
    df["label_num"] = df["label"].map(LABEL_MAPPING).astype(int)

    if df.empty:
        raise ValueError("Dataset contains no valid messages after cleaning.")

    # Remove exact duplicate messages after normalizing whitespace
    # and case for duplicate detection.
    df["text_key"] = (
        df["text"]
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Detect identical messages assigned conflicting labels.
    conflicts = df.groupby("text_key")["label_num"].nunique()

    conflicting_keys = conflicts[conflicts > 1]

    if not conflicting_keys.empty:
        raise ValueError(
            f"Found {len(conflicting_keys)} duplicate message(s) "
            "with conflicting labels. Resolve these records manually."
        )

    # Remove duplicate messages while preserving the original text.
    before_duplicates = len(df)

    df = (
        df.drop_duplicates(subset=["text_key"])
        .drop(columns=["text_key"])
        .reset_index(drop=True)
    )

    removed_duplicates = before_duplicates - len(df)

    if removed_duplicates:
        logger.info(
            "Removed %d duplicate messages.",
            removed_duplicates
        )

    # Both classes must be present.
    class_counts = df["label_num"].value_counts()

    if set(class_counts.index) != {0, 1}:
        raise ValueError(
            "Dataset must contain both ham (0) and spam (1) messages."
        )

    # Stratified splitting needs enough examples from each class.
    if class_counts.min() < 10:
        raise ValueError(
            "At least 10 samples per class are required for "
            "reliable stratified train/validation/test splitting."
        )

    return df


def log_class_distribution(name: str, df: pd.DataFrame):
    """
    Log total samples and individual class distributions.
    """

    total = len(df)

    ham_count = int((df["label_num"] == 0).sum())
    spam_count = int((df["label_num"] == 1).sum())

    ham_percentage = (ham_count / total) * 100
    spam_percentage = (spam_count / total) * 100

    logger.info(
        "%s: %d samples | Ham: %d (%.2f%%) | Spam: %d (%.2f%%)",
        name,
        total,
        ham_count,
        ham_percentage,
        spam_count,
        spam_percentage
    )


def validate_split(name: str, df: pd.DataFrame):
    """
    Ensure every split contains both classes.
    """

    classes = set(df["label_num"].unique())

    if classes != {0, 1}:
        raise ValueError(
            f"{name} split does not contain both ham and spam classes."
        )

    if df.empty:
        raise ValueError(f"{name} split is empty.")


def prepare_dataset(
    raw_csv_path: str = "spam.csv",
    output_dir: str = "datasets"
):
    """
    Load, validate, clean and split the spam dataset.

    Split ratios:
        Training:   80%
        Validation: 10%
        Testing:    10%

    Stratified splitting preserves class proportions across splits.
    """

    # --------------------------------------------------
    # 1. Resolve dataset path
    # --------------------------------------------------

    dataset_path = resolve_dataset_path(raw_csv_path)

    logger.info("Loading raw dataset from %s...", dataset_path)

    # --------------------------------------------------
    # 2. Load raw CSV
    # --------------------------------------------------

    try:
        raw_df = pd.read_csv(
            dataset_path,
            encoding="latin-1"
        )

    except pd.errors.EmptyDataError as exc:
        raise ValueError("The supplied CSV file is empty.") from exc

    except pd.errors.ParserError as exc:
        raise ValueError("Unable to parse the supplied CSV file.") from exc

    logger.info("Original dataset contains %d rows.", len(raw_df))

    # --------------------------------------------------
    # 3. Validate and clean dataset
    # --------------------------------------------------

    df = validate_dataset(raw_df)

    logger.info(
        "Dataset contains %d valid unique messages.",
        len(df)
    )

    log_class_distribution("Complete dataset", df)

    # --------------------------------------------------
    # 4. First stratified split: 80% train, 20% remaining
    # --------------------------------------------------

    train_df, val_test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_num"]
    )

    # --------------------------------------------------
    # 5. Second stratified split: 10% validation, 10% test
    # --------------------------------------------------

    val_df, test_df = train_test_split(
        val_test_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=val_test_df["label_num"]
    )

    # --------------------------------------------------
    # 6. Validate all splits
    # --------------------------------------------------

    validate_split("Training", train_df)
    validate_split("Validation", val_df)
    validate_split("Testing", test_df)

    # Reset indexes for clean output.
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # --------------------------------------------------
    # 7. Verify split sizes
    # --------------------------------------------------

    total_samples = len(train_df) + len(val_df) + len(test_df)

    if total_samples != len(df):
        raise RuntimeError(
            "Split size mismatch. Some dataset records were lost."
        )

    # --------------------------------------------------
    # 8. Save datasets
    # --------------------------------------------------

    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "validation.csv")
    test_path = os.path.join(output_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # --------------------------------------------------
    # 9. Log final dataset statistics
    # --------------------------------------------------

    logger.info("=" * 65)
    logger.info("DATASET SPLITTING COMPLETED")
    logger.info("=" * 65)

    log_class_distribution("Training set", train_df)
    log_class_distribution("Validation set", val_df)
    log_class_distribution("Testing set", test_df)

    logger.info(
        "Split ratios: Train %.2f%% | Validation %.2f%% | Test %.2f%%",
        len(train_df) / total_samples * 100,
        len(val_df) / total_samples * 100,
        len(test_df) / total_samples * 100
    )

    logger.info("Dataset files saved successfully:")
    logger.info("Training:   %s", train_path)
    logger.info("Validation: %s", val_path)
    logger.info("Testing:    %s", test_path)

    return train_path, val_path, test_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    prepare_dataset()
