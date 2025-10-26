"""
xgboost_tuner_train2.py — Hyperparameter Tuning for XGBoost (train1 + train2)

This class performs Optuna-based hyperparameter tuning for XGBoost
on the merged train1 + train2 dataset, using 3-fold Stratified CV.

"""

import pandas as pd
import numpy as np
import optuna
import xgboost as xgb
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


class XGBoostTunerTrain2:
    def __init__(self, train1_path: str, train2_path: str, target_col: str, random_state: int = 42):
        """
        Initialize tuner.

        Args:
            train1_path (str): Path to train1.csv
            train2_path (str): Path to train2.csv
            target_col (str): Target column name
            random_state (int): Seed for reproducibility
        """
        self.train1_path = train1_path
        self.train2_path = train2_path
        self.target_col = target_col
        self.random_state = random_state

        self.X = self.y = None
        self.best_params = None
        self.best_score = None
        self.study = None
        self.n_classes = None

    # -------------------------------------------------------
    # 1️⃣ Load and preprocess data
    # -------------------------------------------------------
    def load_and_preprocess(self):
        """Load train1 and train2, merge, encode, and prepare for tuning."""
        print("📂 Loading datasets...")
        df1 = pd.read_csv(self.train1_path)
        df2 = pd.read_csv(self.train2_path)
        df = pd.concat([df1, df2], ignore_index=True)

        df = df.drop(columns=["id"], errors="ignore")
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]

        # Encode categorical features
        for col in X.select_dtypes(include=["object", "category"]).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

        # Encode target
        target_le = LabelEncoder()
        y = target_le.fit_transform(y)
        self.n_classes = len(target_le.classes_)

        self.X, self.y = X, y
        print(f"✅ Loaded merged dataset: {df.shape}, Classes: {self.n_classes}")

    # -------------------------------------------------------
    # 2️⃣ Define Optuna objective function
    # -------------------------------------------------------
    def _objective(self, trial):
        params = {
            "objective": "multi:softprob",
            "num_class": self.n_classes,
            "eval_metric": "mlogloss",
            "tree_method": "gpu_hist",
            "predictor": "gpu_predictor",
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
            "n_estimators": trial.suggest_int("n_estimators", 400, 1000),
            "random_state": self.random_state,
            "verbosity": 0,
        }

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        scores = []

        for tr_idx, va_idx in skf.split(self.X, self.y):
            X_tr, X_va = self.X.iloc[tr_idx], self.X.iloc[va_idx]
            y_tr, y_va = self.y[tr_idx], self.y[va_idx]

            model = xgb.XGBClassifier(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], early_stopping_rounds=50, verbose=False)
            preds = model.predict(X_va)
            scores.append(accuracy_score(y_va, preds))

        return float(np.mean(scores))

    # -------------------------------------------------------
    # 3️⃣ Run Optuna tuning
    # -------------------------------------------------------
    def tune(self, n_trials: int = 30):
        """Run Optuna hyperparameter tuning."""
        if self.X is None:
            self.load_and_preprocess()

        print(f"\n🚀 Running Optuna tuning ({n_trials} trials)...")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=self.random_state))
        self.study.optimize(self._objective, n_trials=n_trials, show_progress_bar=True)

        self.best_params = self.study.best_trial.params
        self.best_score = self.study.best_trial.value

        print("\n🏆 Best Parameters:")
        for k, v in self.best_params.items():
            print(f"  {k}: {v}")
        print(f"✅ Best Accuracy: {self.best_score:.4f}")

        return self.best_params, self.best_score


# Example usage
if __name__ == "__main__":
    tuner = XGBoostTunerTrain2("train1.csv", "train2.csv", target_col="WeightCategory")
    tuner.tune(n_trials=30)

