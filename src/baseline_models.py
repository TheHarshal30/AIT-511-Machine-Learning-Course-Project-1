"""
baseline_models.py — Baseline Model Training Module

This class automates:
- Preprocessing (BMI computation, encoding, scaling)
- Training multiple baseline classifiers
- Reporting model performance (accuracy)
- Optional visualization of comparison

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


class BaselineModelTrainer:
    def __init__(self, filepath: str, target_col: str, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize trainer.

        Args:
            filepath (str): Path to dataset CSV
            target_col (str): Target column name
            test_size (float): Fraction of data to reserve for testing
            random_state (int): Random seed
        """
        self.filepath = filepath
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state

        # Storage
        self.df = None
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None
        self.results = pd.DataFrame()

    # -------------------------------------------------------
    # 1️⃣ Load and preprocess data
    # -------------------------------------------------------
    def load_and_preprocess(self):
        """Loads and preprocesses the dataset."""
        df = pd.read_csv(self.filepath)
        print(f"✅ Loaded dataset: {self.filepath} | Shape: {df.shape}")

        # Drop unnecessary ID columns
        df = df.drop(columns=["id"], errors="ignore")

        # Compute BMI if possible
        if "Height" in df.columns and "Weight" in df.columns and "BMI" not in df.columns:
            df["BMI"] = df["Weight"] / (df["Height"] ** 2)
            print("📏 BMI column added.")

        # Encode categorical columns
        for col in df.select_dtypes(include=["object"]).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

        # Split features and target
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]

        # Scale numeric features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        # Save references
        self.df = df
        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
        print(f"📚 Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    # -------------------------------------------------------
    # 2️⃣ Train baseline models
    # -------------------------------------------------------
    def train_models(self):
        """Trains multiple baseline classifiers and stores accuracies."""
        if self.X_train is None:
            raise ValueError("Please call load_and_preprocess() before training models.")

        models = {
            "Ridge Classifier": RidgeClassifier(),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Weighted KNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
            "Random Forest": RandomForestClassifier(random_state=self.random_state),
            "LightGBM": LGBMClassifier(random_state=self.random_state),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=self.random_state),
        }

        results = []
        print("\n🚀 Training baseline models...")
        for name, model in models.items():
            model.fit(self.X_train, self.y_train)
            preds = model.predict(self.X_test)
            acc = accuracy_score(self.y_test, preds)
            results.append((name, acc))
            print(f"✅ {name}: {acc:.4f}")

        self.results = pd.DataFrame(results, columns=["Model", "Accuracy"]).sort_values(by="Accuracy", ascending=False)
        return self.results

    # -------------------------------------------------------
    # 3️⃣ Visualize comparison
    # -------------------------------------------------------
    def plot_results(self, save_path: str = None):
        """Plots a bar chart comparing model accuracies."""
        if self.results.empty:
            raise ValueError("No results found. Run train_models() first.")

        plt.figure(figsize=(10, 5))
        sns.barplot(x="Model", y="Accuracy", data=self.results, palette="viridis")
        plt.xticks(rotation=30, ha="right")
        plt.title("Baseline Model Performance Comparison", fontsize=13)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            print(f"📁 Saved plot to {save_path}")
        plt.show()

    # -------------------------------------------------------
    # 4️⃣ Full pipeline
    # -------------------------------------------------------
    def run_full_baseline(self, visualize: bool = True, save_plot: str = None):
        """Runs the full baseline training and optionally visualizes results."""
        self.load_and_preprocess()
        self.train_models()
        print("\n📊 Baseline Model Accuracies:\n", self.results)
        if visualize:
            self.plot_results(save_plot)
        return self.results


# Example usage
if __name__ == "__main__":
    trainer = BaselineModelTrainer("train1.csv", target_col="WeightCategory")
    results = trainer.run_full_baseline(visualize=True)

