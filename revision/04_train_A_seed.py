r"""
04_train_A_seed.py - YOUR train_lnn.py, unchanged except: data from revision\data\processed, output to
revision\models\seed<N>\A, and the seed from  --seed N .   Run:  python revision\04_train_A_seed.py --seed 1
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lnn_model import build_lnn_model, SimpleLiquidLayer


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "revision" / "data" / "processed"
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 42
MODEL_DIR = ROOT / "revision" / "models" / f"seed{SEED}" / "A"

TRAIN_FILE = DATA_DIR / "train_scaled.csv"
VAL_FILE = DATA_DIR / "validation_scaled.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 512

WARMUP_EPOCHS = 5
PHASE1_EPOCHS = 30
PHASE2_EPOCHS = 15

INITIAL_LR = 0.001
PHASE2_LR = 0.0001

tf.keras.utils.set_random_seed(SEED)


# ==================================================
# 2. CHECK INPUT FILES
# ==================================================

for file_path in [TRAIN_FILE, VAL_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

print("Project directory:", ROOT)
print("Training file:", TRAIN_FILE)
print("Validation file:", VAL_FILE)
print("Batch size:", BATCH_SIZE)
print("Sampling: disabled")


# ==================================================
# 3. MEMORY-CONSCIOUS CSV PIPELINE
# ==================================================

def make_csv_dataset(path, training):
    """
    Read scaled CSV records in batches instead of loading
    the complete dataset into NumPy arrays.
    """

    print(f"\nPreparing dataset: {path.name}")

    # Read only the header to inspect column names.
    columns = pd.read_csv(path, nrows=0).columns.tolist()

    if "Label" not in columns:
        raise ValueError(
            f"Label column is missing from {path.name}"
        )

    if len(columns) != 71:
        raise ValueError(
            f"Expected 70 features + Label, "
            f"but found {len(columns)} columns."
        )

    feature_columns = [
        column for column in columns
        if column != "Label"
    ]

    # Match the data types already stored in our CSV files.
    column_defaults = [
        tf.int32 if column == "Label" else tf.float32
        for column in columns
    ]

    dataset = tf.data.experimental.make_csv_dataset(
        file_pattern=str(path),
        batch_size=BATCH_SIZE,
        column_defaults=column_defaults,
        label_name="Label",
        select_columns=columns,
        header=True,
        shuffle=training,
        shuffle_buffer_size=10000,
        shuffle_seed=SEED,
        num_epochs=1,
        num_parallel_reads=1,
        prefetch_buffer_size=1
    )

    def prepare_batch(features, labels):
        # Keep feature order consistent with the CSV header.
        X = tf.stack(
            [features[column] for column in feature_columns],
            axis=1
        )

        y = tf.cast(
            tf.reshape(labels, [-1]),
            tf.int32
        )

        return X, y

    dataset = dataset.map(
        prepare_batch,
        num_parallel_calls=1
    )

    dataset = dataset.prefetch(1)

    return dataset


train_dataset = make_csv_dataset(
    TRAIN_FILE,
    training=True
)

val_dataset = make_csv_dataset(
    VAL_FILE,
    training=False
)


# ==================================================
# 4. VERIFY ONE BATCH BEFORE TRAINING
# ==================================================

print("\nChecking one training batch...")

for X_batch, y_batch in train_dataset.take(1):
    print("Feature batch shape:", X_batch.shape)
    print("Label batch shape:", y_batch.shape)
    print("Feature dtype:", X_batch.dtype)
    print("Label dtype:", y_batch.dtype)

    tf.debugging.assert_equal(
        tf.shape(X_batch)[1],
        70,
        message="Expected 70 input features."
    )

    tf.debugging.assert_equal(
        tf.shape(X_batch)[0],
        tf.shape(y_batch)[0],
        message="Feature and label batch sizes differ."
    )

    tf.debugging.assert_all_finite(
        X_batch,
        "Non-finite feature values found."
    )

    tf.debugging.assert_greater_equal(
        y_batch,
        0,
        message="Negative labels found."
    )

    tf.debugging.assert_less_equal(
        y_batch,
        1,
        message="Labels must be 0 or 1."
    )

print("Batch verification passed.")


# ==================================================
# 5. LEARNING-RATE CALLBACK
# ==================================================

class WarmupCosineWithPlateau(tf.keras.callbacks.Callback):
    """
    Engineering implementation combining:
    - Linear learning-rate warm-up
    - Cosine annealing
    - Validation-loss plateau reduction

    Verify the exact CALRS equation against the paper
    before claiming an exact reproduction.
    """

    def __init__(
        self,
        initial_lr=0.001,
        warmup_epochs=5,
        total_epochs=30,
        min_lr=1e-6,
        plateau_factor=0.2,
        plateau_patience=3
    ):
        super().__init__()

        self.initial_lr = initial_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.plateau_factor = plateau_factor
        self.plateau_patience = plateau_patience

        self.lr_multiplier = 1.0
        self.best_val_loss = float("inf")
        self.wait = 0

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            base_lr = self.initial_lr * (
                (epoch + 1) / self.warmup_epochs
            )
        else:
            progress = (
                (epoch - self.warmup_epochs)
                / max(
                    1,
                    self.total_epochs - self.warmup_epochs - 1
                )
            )

            progress = min(max(progress, 0.0), 1.0)

            cosine_value = (
                1.0 + np.cos(np.pi * progress)
            ) / 2.0

            base_lr = (
                self.min_lr
                + (self.initial_lr - self.min_lr)
                * cosine_value
            )

        learning_rate = max(
            base_lr * self.lr_multiplier,
            self.min_lr
        )

        self.model.optimizer.learning_rate.assign(
            learning_rate
        )

        print(
            f"\nLearning rate for epoch {epoch + 1}: "
            f"{learning_rate:.8f}"
        )

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get("val_loss")

        if val_loss is None:
            return

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.wait = 0
        else:
            self.wait += 1

            if self.wait >= self.plateau_patience:
                self.lr_multiplier *= self.plateau_factor
                self.wait = 0

                print(
                    "\nValidation loss plateau detected. "
                    f"LR multiplier: {self.lr_multiplier:.4f}"
                )


# ==================================================
# 6. BUILD AND COMPILE THE MODEL
# ==================================================

print("\nBuilding LNN model...")

model = build_lnn_model(input_features=70)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LR
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

print("\nTotal parameters:", model.count_params())


# ==================================================
# 7. PHASE 1 CALLBACKS
# ==================================================

phase1_checkpoint = MODEL_DIR / "lnn_best.keras"

callbacks_phase1 = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(phase1_checkpoint),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    WarmupCosineWithPlateau(
        initial_lr=INITIAL_LR,
        warmup_epochs=WARMUP_EPOCHS,
        total_epochs=PHASE1_EPOCHS,
        min_lr=1e-6,
        plateau_factor=0.2,
        plateau_patience=3
    ),

    tf.keras.callbacks.CSVLogger(
        str(MODEL_DIR / "lnn_training_history.csv"),
        append=False
    )
]


# ==================================================
# 8. PHASE 1 TRAINING
# ==================================================

print("\nStarting Phase 1 training...")
print("Maximum epochs:", PHASE1_EPOCHS)
print("Initial learning rate:", INITIAL_LR)

history_phase1 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=PHASE1_EPOCHS,
    callbacks=callbacks_phase1,
    verbose=1
)

print("\nPhase 1 completed or stopped early.")


# ==================================================
# 9. LOAD BEST PHASE 1 CHECKPOINT
# ==================================================

if not phase1_checkpoint.exists():
    raise FileNotFoundError(
        "Phase 1 checkpoint was not created."
    )

print("\nLoading best Phase 1 checkpoint...")

model = tf.keras.models.load_model(
    phase1_checkpoint,
    custom_objects={
        "SimpleLiquidLayer": SimpleLiquidLayer
    }
)


# ==================================================
# 10. PHASE 2 COMPILATION
# ==================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=PHASE2_LR
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

phase2_checkpoint = MODEL_DIR / "lnn_phase2_best.keras"

callbacks_phase2 = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(phase2_checkpoint),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        str(MODEL_DIR / "lnn_phase2_history.csv"),
        append=False
    )
]


# ==================================================
# 11. PHASE 2 TRAINING
# ==================================================

print("\nStarting Phase 2 training...")
print("Maximum epochs:", PHASE2_EPOCHS)
print("Initial learning rate:", PHASE2_LR)

history_phase2 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=PHASE2_EPOCHS,
    callbacks=callbacks_phase2,
    verbose=1
)

print("\nPhase 2 completed or stopped early.")


# ==================================================
# 12. SAVE THE FINAL MODEL
# ==================================================

if not phase2_checkpoint.exists():
    raise FileNotFoundError(
        "Phase 2 checkpoint was not created."
    )

# Save the best Phase 2 checkpoint as the final model.
model = tf.keras.models.load_model(
    phase2_checkpoint,
    custom_objects={
        "SimpleLiquidLayer": SimpleLiquidLayer
    }
)

final_model_path = MODEL_DIR / "lnn_final.keras"
model.save(final_model_path)

print("\nTraining workflow completed.")
print("Final model:", final_model_path)
print("Best Phase 1 model:", phase1_checkpoint)
print("Best Phase 2 model:", phase2_checkpoint)
print(
    "Phase 1 history:",
    MODEL_DIR / "lnn_training_history.csv"
)
print(
    "Phase 2 history:",
    MODEL_DIR / "lnn_phase2_history.csv"
)