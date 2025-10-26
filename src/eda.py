"""
eda.py — Automated EDA class for weight category prediction dataset.

This class encapsulates the exploratory data analysis process:
- Loading and inspecting the dataset
- Visualizing distributions (numerical + categorical)
- Correlation heatmaps
- Target variable analysis

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class EDA:
    def __init__(self, filepath: str, target_col: str = None):
        """
        Initialize EDA object.

        Args:
            filepath (str): Path to the dataset CSV.
            target_col (str, optional): Target column name for supervised analysis.
        """
        self.filepath = filepath
        self.target_col = target_col
        self.df = None
        sns.set(style="whitegrid", palette="viridis")

    # -------------------------------------------------------
    # 1️⃣ Load and summarize dataset
    # -------------------------------------------------------
    def load_data(self):
        """Loads CSV data into a DataFrame and performs basic inspection."""
        self.df = pd.read_csv(self.filepath)
        print("=" * 70)
        print(f"✅ Dataset loaded successfully from: {self.filepath}")
        print("Shape:", self.df.shape)
        print("Columns:", list(self.df.columns))
        print("=" * 70)
        display(self.df.info())
        display(self.df.head())
        display(self.df.isnull().sum())
        print("Duplicate Rows:", self.df.duplicated().sum())
        display(self.df.describe().T)

        # Compute BMI if missing
        if "Height" in self.df.columns and "Weight" in self.df.columns and "BMI" not in self.df.columns:
            self.df["BMI"] = self.df["Weight"] / (self.df["Height"] ** 2)
            print("\n📏 BMI column created successfully.")

        return self.df

    # -------------------------------------------------------
    # 2️⃣ Numerical feature distributions
    # -------------------------------------------------------
    def plot_numerical_distributions(self):
        """Plots histograms with KDE for all numerical features."""
        if self.df is None:
            raise ValueError("Please load the dataset first using load_data().")

        num_cols = self.df.select_dtypes(include=["float64", "int64"]).columns
        print(f"\n📊 Plotting distributions for {len(num_cols)} numerical features...")
        for col in num_cols:
            plt.figure(figsize=(6, 4))
            sns.histplot(self.df[col], kde=True, bins=30)
            plt.title(f"Distribution of {col}")
            plt.tight_layout()
            plt.show()

    # -------------------------------------------------------
    # 3️⃣ Categorical feature distributions
    # -------------------------------------------------------
    def plot_categorical_distributions(self):
        """Plots count plots for all categorical features."""
        if self.df is None:
            raise ValueError("Please load the dataset first using load_data().")

        cat_cols = self.df.select_dtypes(include=["object"]).columns
        print(f"\n📦 Plotting distributions for {len(cat_cols)} categorical features...")
        for col in cat_cols:
            plt.figure(figsize=(7, 4))
            sns.countplot(data=self.df, x=col, order=self.df[col].value_counts().index)
            plt.title(f"Count of {col}")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()

    # -------------------------------------------------------
    # 4️⃣ Correlation heatmap
    # -------------------------------------------------------
    def correlation_heatmap(self):
        """Plots correlation heatmap for numerical features."""
        if self.df is None:
            raise ValueError("Please load the dataset first using load_data().")

        plt.figure(figsize=(10, 8))
        sns.heatmap(self.df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.show()

    # -------------------------------------------------------
    # 5️⃣ Target variable & relationships
    # -------------------------------------------------------
    def analyze_target_relationships(self):
        """Plots class distribution and relationships with key numerical features."""
        if self.df is None:
            raise ValueError("Please load the dataset first using load_data().")

        if not self.target_col or self.target_col not in self.df.columns:
            print("⚠️ Target column not found or not specified.")
            return

        print(f"\n🎯 Analyzing target variable: {self.target_col}")

        # Class distribution
        plt.figure(figsize=(10, 5))
        sns.countplot(data=self.df, x=self.target_col, order=self.df[self.target_col].value_counts().index)
        plt.title(f"Class Distribution: {self.target_col}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        # Relationship with numerical columns
        for col in ["Age", "Height", "Weight", "BMI"]:
            if col in self.df.columns:
                plt.figure(figsize=(10, 5))
                sns.boxplot(data=self.df, x=self.target_col, y=col)
                plt.title(f"{col} vs {self.target_col}")
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.show()

    # -------------------------------------------------------
    # 6️⃣ Combined EDA workflow
    # -------------------------------------------------------
    def full_eda_report(self):
        """Runs the complete EDA pipeline."""
        print("🚀 Starting full EDA process...")
        self.load_data()
        self.plot_numerical_distributions()
        self.plot_categorical_distributions()
        self.correlation_heatmap()
        if self.target_col:
            self.analyze_target_relationships()
        print("\n✅ EDA Completed Successfully!")


# Example usage (you can delete this before using in production)
if __name__ == "__main__":
    eda = EDA("train1.csv", target_col="WeightCategory")
    eda.full_eda_report()

