"""
one_vs_rest_trainer.py — One-vs-Rest (OvR) Classification using LightGBM

This module trains a One-vs-Rest classifier using LightGBM as the base estimator.
It performs preprocessing, model training, evaluation, and optional model saving.

Steps:
1. Load and preprocess dataset
2. Train One-vs-Rest classifier (LightGBM base)
3. Evaluate model performance
4. Optionally save model

"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.multiclass import OneVsRestClassifier
from lightgbm import LGBMClassifier
import joblib


class OneVsRestTrainer:
    def __init__(
        self,
        filepath: str,
        target_col: str,
        test_size: float = 0.2,
        random_state: int = 42,
        model_save_path: str = None,
    ):
        """
        Initialize the OneVsRestTrainer.

        Args:
            filepath (str): Path to dataset CSV
            target_col (str): Target column name
            test_size (float): Fraction of test data
            random_state (int): Random seed for reproducibility
            model_save_path (str, optional): Where to save trained model (e.g., 'models/ovr_lgbm.pkl')
        """
        self.filepath = filepath
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state
        self.model_save_path = model_save_path

        # Internal state
        self.df = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.model = None
        self.accuracy = None
        self.report = None

    # -------------------------------------------------------
    # 1️⃣ Load and preprocess dataset
    # -------------------------------------------------------
    def load_and_preprocess(self):
        """Load dataset, compute BMI (if missing), encode categoricals, and scale features."""
        print(f"📂 Loading dataset from {self.filepath} ...")
        df = pd.read_csv(self.filepath)

        if "id" in df.columns:
            df = df.drop(columns=["id"])

        if "Height" in df.columns and "Weight" in df.columns and "BMI" not in df.columns:
            df["BMI"] = df["Weight"] / (df["Height"] ** 2)
            print("📏 BMI column added.")

        # Label encode categorical columns
        for col in df.select_dtypes(include=["object"]).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        self.df = df
        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
        print(f"✅ Dataset prepared: Train={X_train.shape[0]}, Test={X_test.shape[0]}")

    # -------------------------------------------------------
    # 2️⃣ Train One-vs-Rest LightGBM Classifier
    # -------------------------------------------------------
    def train_model(self):
        """Train One-vs-Rest model using LightGBM base classifier."""
        if self.X_train is None:
            self.load_and_preprocess()

        print("\n🚀 Training One-vs-Rest Classifier (LightGBM base)...")

        base_model = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary",  # for OvR base learner
            random_state=self.random_state,
            n_jobs=-1
        )

        ovr_model = OneVsRestClassifier(base_model)
        ovr_model.fit(self.X_train, self.y_train)

        self.model = ovr_model
        print("✅ Training complete.")

    # -------------------------------------------------------
    # 3️⃣ Evaluate model performance
    # -------------------------------------------------------
    def evaluate_model(self):
        """Evaluate model performance on test data."""
        if self.model is None:
            raise ValueError("Model not trained yet. Run train_model() first.")

        y_pred = self.model.predict(self.X_test)
        self.accuracy = accuracy_score(self.y_test, y_pred)
        self.report = classification_report(self.y_test, y_pred, output_dict=False)

        print(f"\n📊 One-vs-Rest Accuracy: {self.accuracy:.4f}")
        print("\n📋 Classification Report:\n")
        print(classification_report(self.y_test, y_pred))

        return self.accuracy, self.report

    # -------------------------------------------------------
    # 4️⃣ Save trained model
    # -------------------------------------------------------
    def save_model(self):
        """Save the trained model to disk."""
        if self.model_save_path and self.model is not None:
            joblib.dump(self.model, self.model_save_path)
            print(f"💾 Model saved to {self.model_save_path}")
        else:
            print("⚠️ Model not saved — missing path or model not trained yet.")

    # -------------------------------------------------------
    # 5️⃣ Full pipeline
    # -------------------------------------------------------
    def run_full_pipeline(self):
        """Run the entire OvR training and evaluation pipeline."""
        self.load_and_preprocess()
        self.train_model()
        self.evaluate_model()
        if self.model_save_path:
            self.save_model()
        return self.model, self.accuracy


# Example usage
if __name__ == "__main__":
    trainer = OneVsRestTrainer(
        filepath="train1.csv",
        target_col="WeightCategory",
        model_save_path="models/ovr_lightgbm.pkl"
    )
    model, acc = trainer.run_full_pipeline()

