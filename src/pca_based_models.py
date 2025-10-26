"""
pca_comparison.py — PCA-based Model Performance Comparison

This module compares the performance of various baseline classifiers
before and after applying Principal Component Analysis (PCA).

Steps:
1. Load and preprocess dataset (scaling, encoding)
2. Train multiple classifiers before PCA
3. Apply PCA (retain 95% variance)
4. Retrain classifiers and compare accuracy
5. Plot and report results

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


class PCAComparison:
    def __init__(self, filepath: str, target_col: str, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize PCAComparison.

        Args:
            filepath (str): Path to the dataset CSV
            target_col (str): Target column name
            test_size (float): Proportion of data to use for testing
            random_state (int): Random seed
        """
        self.filepath = filepath
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state

        self.df = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.original_acc = {}
        self.pca_acc = {}
        self.models = {}

    # -------------------------------------------------------
    # 1️⃣ Load and preprocess data
    # -------------------------------------------------------
    def load_and_preprocess(self):
        """Loads the dataset and prepares scaled train/test data."""
        df = pd.read_csv(self.filepath)
        print(f"✅ Loaded dataset: {self.filepath} | Shape: {df.shape}")

        if "id" in df.columns:
            df = df.drop(columns=["id"])

        # Compute BMI if not present
        if "Height" in df.columns and "Weight" in df.columns and "BMI" not in df.columns:
            df["BMI"] = df["Weight"] / (df["Height"] ** 2)
            print("📏 BMI column added.")

        # Encode categorical columns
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
        print(f"📚 Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    # -------------------------------------------------------
    # 2️⃣ Define models
    # -------------------------------------------------------
    def _initialize_models(self):
        """Initializes a set of baseline classifiers."""
        self.models = {
            "Ridge": RidgeClassifier(),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Weighted KNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
            "Random Forest": RandomForestClassifier(random_state=self.random_state),
            "LightGBM": LGBMClassifier(random_state=self.random_state),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=self.random_state),
        }

    # -------------------------------------------------------
    # 3️⃣ Train and evaluate before/after PCA
    # -------------------------------------------------------
    def run_comparison(self):
        """Trains models before and after PCA and compares accuracies."""
        if self.X_train is None:
            raise ValueError("Please call load_and_preprocess() before run_comparison().")

        self._initialize_models()
        print("\n🚀 Training models before PCA...")
        for name, model in self.models.items():
            model.fit(self.X_train, self.y_train)
            self.original_acc[name] = accuracy_score(self.y_test, model.predict(self.X_test))

        # Apply PCA
        pca = PCA(n_components=0.95, random_state=self.random_state)
        X_train_pca = pca.fit_transform(self.X_train)
        X_test_pca = pca.transform(self.X_test)

        print(f"\n🧩 PCA applied: reduced {self.X_train.shape[1]} → {X_train_pca.shape[1]} features")

        print("\n🚀 Training models after PCA...")
        for name, model in self.models.items():
            model.fit(X_train_pca, self.y_train)
            self.pca_acc[name] = accuracy_score(self.y_test, model.predict(X_test_pca))

        print("\n✅ PCA Comparison Complete!")

    # -------------------------------------------------------
    # 4️⃣ Display results
    # -------------------------------------------------------
    def display_results(self):
        """Prints and returns a summary DataFrame."""
        if not self.original_acc or not self.pca_acc:
            raise ValueError("Run run_comparison() first.")

        model_names = list(self.models.keys())
        df_results = pd.DataFrame({
            "Model": model_names,
            "Before PCA (%)": [self.original_acc[m] * 100 for m in model_names],
            "After PCA (%)": [self.pca_acc[m] * 100 for m in model_names],
        })
        df_results["Δ Change (%)"] = df_results["After PCA (%)"] - df_results["Before PCA (%)"]

        print("\n📊 Model Accuracies (Before vs After PCA):\n")
        print(f"{'Model':20s} {'Before PCA':>12s} {'After PCA':>12s} {'Δ Change':>10s}")
        print("=" * 45)
        for _, row in df_results.iterrows():
            print(f"{row['Model']:20s} {row['Before PCA (%)']:10.2f}% {row['After PCA (%)']:10.2f}% {row['Δ Change (%)']:+8.2f}%")

        return df_results

    # -------------------------------------------------------
    # 5️⃣ Visualization
    # -------------------------------------------------------
    def plot_comparison(self, save_path: str = None):
        """Plots model performance before and after PCA."""
        df_results = self.display_results()

        x = np.arange(len(df_results))
        width = 0.35
        plt.figure(figsize=(12, 6))

        plt.bar(x - width/2, df_results["Before PCA (%)"], width, label="Before PCA")
        plt.bar(x + width/2, df_results["After PCA (%)"], width, label="After PCA")

        # Difference line plot
        diff = df_results["Δ Change (%)"]
        plt.plot(x, diff + np.max(df_results[["Before PCA (%)", "After PCA (%)"]].values) * 0.02,
                 color='black', marker='o', label="Δ Accuracy (After - Before)")

        # Annotate values
        for i, v in enumerate(df_results["Before PCA (%)"]):
            plt.text(x[i] - width/2, v + 0.5, f"{v:.1f}%", ha='center', fontsize=9)
        for i, v in enumerate(df_results["After PCA (%)"]):
            plt.text(x[i] + width/2, v + 0.5, f"{v:.1f}%", ha='center', fontsize=9)

        plt.xlabel("Models", fontsize=12)
        plt.ylabel("Accuracy (%)", fontsize=12)
        plt.title("Model Performance Comparison: Before vs After PCA", fontsize=14, pad=15)
        plt.xticks(x, df_results["Model"], rotation=30, ha="right")
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            print(f"📁 Plot saved to: {save_path}")

        plt.show()

    # -------------------------------------------------------
    # 6️⃣ Full pipeline
    # -------------------------------------------------------
    def run_full_pca_comparison(self, visualize=True, save_plot=None):
        """Executes full PCA comparison workflow."""
        self.load_and_preprocess()
        self.run_comparison()
        df_results = self.display_results()
        if visualize:
            self.plot_comparison(save_plot)
        return df_results


# Example usage
if __name__ == "__main__":
    pca_comp = PCAComparison("train1.csv", target_col="WeightCategory")
    pca_comp.run_full_pca_comparison(visualize=True)

