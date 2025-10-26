"""
hyperparameter_tuning.py — Hyperparameter Tuning using Optuna + LightGBM

This module performs automated hyperparameter optimization for a LightGBM model
using Optuna, with cross-validation for robust performance estimation.

Steps:
1. Load and preprocess dataset
2. Define Optuna objective function
3. Run study for multiple trials
4. Train best model using optimal parameters
5. Evaluate and visualize results

"""

import optuna
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from lightgbm import LGBMClassifier

import matplotlib.pyplot as plt
import seaborn as sns


class HyperparameterTuner:
    def __init__(self, filepath: str, target_col: str, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize the hyperparameter tuning pipeline.

        Args:
            filepath (str): Path to dataset CSV
            target_col (str): Target column name
            test_size (float): Fraction of test data
            random_state (int): Random seed for reproducibility
        """
        self.filepath = filepath
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state

        self.df = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.best_params = None
        self.best_model = None
        self.best_acc = None
        self.study = None

    # -------------------------------------------------------
    # 1️⃣ Data loading & preprocessing
    # -------------------------------------------------------
    def load_and_preprocess(self):
        """Load CSV and prepare scaled train/test data."""
        df = pd.read_csv(self.filepath)
        print(f"✅ Loaded dataset: {self.filepath} | Shape: {df.shape}")

        if "id" in df.columns:
            df = df.drop(columns=["id"], errors="ignore")

        # Compute BMI if available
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
    # 2️⃣ Define Optuna objective function
    # -------------------------------------------------------
    def _objective(self, trial):
        """Objective function for Optuna."""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 200),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'n_jobs': -1,
            'random_state': self.random_state,
        }

        model = LGBMClassifier(**params)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        return scores.mean()

    # -------------------------------------------------------
    # 3️⃣ Run Optuna study
    # -------------------------------------------------------
    def run_study(self, n_trials: int = 30):
        """Run Optuna study with specified number of trials."""
        if self.X_train is None:
            self.load_and_preprocess()

        print(f"\n🔍 Running Optuna optimization for {n_trials} trials...")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study = optuna.create_study(direction='maximize')

        for _ in tqdm(range(n_trials), desc="⏳ Optuna Trials"):
            self.study.optimize(self._objective, n_trials=1, catch=(Exception,))

        self.best_params = self.study.best_trial.params
        print("\n🏆 Best Parameters Found:")
        for k, v in self.best_params.items():
            print(f"  {k}: {v}")

    # -------------------------------------------------------
    # 4️⃣ Train model with best parameters
    # -------------------------------------------------------
    def train_best_model(self):
        """Train LightGBM using the best parameters found."""
        if not self.best_params:
            raise ValueError("Please run run_study() first to find optimal parameters.")

        self.best_model = LGBMClassifier(random_state=self.random_state, **self.best_params)
        self.best_model.fit(self.X_train, self.y_train)

        preds = self.best_model.predict(self.X_test)
        self.best_acc = accuracy_score(self.y_test, preds)

        print(f"\n✅ Optimized LightGBM Accuracy: {self.best_acc:.4f}")
        print("\n📋 Classification Report:")
        print(classification_report(self.y_test, preds))

    # -------------------------------------------------------
    # 5️⃣ Plot parameter importance
    # -------------------------------------------------------
    def plot_importance(self, save_path: str = None):
        """Visualize which hyperparameters influenced performance most."""
        if self.study is None:
            raise ValueError("No Optuna study found. Run run_study() first.")

        fig = optuna.visualization.matplotlib.plot_param_importances(self.study)
        plt.title("Optuna Parameter Importance (LightGBM)")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            print(f"📁 Saved plot to {save_path}")
        plt.show()

    # -------------------------------------------------------
    # 6️⃣ Full pipeline
    # -------------------------------------------------------
    def run_full_tuning(self, n_trials: int = 30, visualize: bool = True, save_plot: str = None):
        """Executes full hyperparameter tuning + evaluation pipeline."""
        self.load_and_preprocess()
        self.run_study(n_trials=n_trials)
        self.train_best_model()
        if visualize:
            self.plot_importance(save_plot)
        return self.best_model, self.best_acc, self.best_params


# Example usage
if __name__ == "__main__":
    tuner = HyperparameterTuner("train1.csv", target_col="WeightCategory")
    best_model, best_acc, best_params = tuner.run_full_tuning(n_trials=30, visualize=True)

