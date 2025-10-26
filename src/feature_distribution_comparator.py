"""
feature_distribution_comparator.py — Compare feature distributions between datasets

This module compares the distributions of numerical features between
two datasets (e.g., original vs synthetic) using:
- KDE plots (visual comparison)
- Kolmogorov–Smirnov (KS) test (statistical similarity check)

It automatically identifies common numerical features
and reports which ones differ significantly.


"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp


class FeatureDistributionComparator:
    def __init__(self, dataset_a_path: str, dataset_b_path: str, dataset_a_name: str = "Original", dataset_b_name: str = "Synthetic"):
        """
        Initialize comparator.

        Args:
            dataset_a_path (str): Path to first dataset (e.g., original)
            dataset_b_path (str): Path to second dataset (e.g., synthetic)
            dataset_a_name (str): Label for first dataset (for plots)
            dataset_b_name (str): Label for second dataset (for plots)
        """
        self.dataset_a_path = dataset_a_path
        self.dataset_b_path = dataset_b_path
        self.dataset_a_name = dataset_a_name
        self.dataset_b_name = dataset_b_name

        self.df_a = None
        self.df_b = None
        self.common_cols = []
        self.ks_results = None

        sns.set(style="whitegrid", palette="tab10")

    # -------------------------------------------------------
    # 1️⃣ Load and identify common features
    # -------------------------------------------------------
    def load_datasets(self):
        """Load both datasets and find common numerical features."""
        print("📂 Loading datasets...")
        self.df_a = pd.read_csv(self.dataset_a_path)
        self.df_b = pd.read_csv(self.dataset_b_path)

        num_cols_a = self.df_a.select_dtypes(include=["float64", "int64"]).columns
        num_cols_b = self.df_b.select_dtypes(include=["float64", "int64"]).columns
        self.common_cols = list(set(num_cols_a).intersection(set(num_cols_b)))

        print(f"\n✅ Datasets loaded successfully:")
        print(f"  • {self.dataset_a_name}: {self.df_a.shape}")
        print(f"  • {self.dataset_b_name}: {self.df_b.shape}")
        print(f"\n🔍 Number of common numerical columns: {len(self.common_cols)}")
        print(f"Common columns:\n{self.common_cols}\n")

    # -------------------------------------------------------
    # 2️⃣ Visual comparison (KDE plots)
    # -------------------------------------------------------
    def plot_distributions(self, save_dir: str = None, max_features: int = None):
        """
        Plot KDE distributions for each common feature.

        Args:
            save_dir (str, optional): Directory to save plots.
            max_features (int, optional): Limit number of features to plot.
        """
        if self.df_a is None or self.df_b is None:
            raise ValueError("Please load datasets first using load_datasets().")

        cols_to_plot = self.common_cols if not max_features else self.common_cols[:max_features]

        for col in cols_to_plot:
            plt.figure(figsize=(7, 4))
            sns.kdeplot(self.df_a[col], label=self.dataset_a_name, fill=True, alpha=0.4)
            sns.kdeplot(self.df_b[col], label=self.dataset_b_name, fill=True, alpha=0.4)
            plt.title(f"Distribution Comparison: {col}")
            plt.xlabel(col)
            plt.ylabel("Density")
            plt.legend()
            plt.tight_layout()

            if save_dir:
                plt.savefig(f"{save_dir}/dist_{col}.png", bbox_inches="tight")
            plt.show()

    # -------------------------------------------------------
    # 3️⃣ Statistical comparison (KS test)
    # -------------------------------------------------------
    def ks_test(self):
        """Run Kolmogorov–Smirnov test on common numerical features."""
        if not self.common_cols:
            raise ValueError("Please load datasets and identify common columns first.")

        results = []
        print("\n📊 Running Kolmogorov–Smirnov tests...")

        for col in self.common_cols:
            data_a = self.df_a[col].dropna()
            data_b = self.df_b[col].dropna()

            if len(data_a) < 10 or len(data_b) < 10:
                continue

            stat, p_val = ks_2samp(data_a, data_b)
            results.append({
                "Feature": col,
                "KS Statistic": stat,
                "p-value": p_val,
                "Distribution_Match": "Different" if p_val < 0.05 else "Similar"
            })

        self.ks_results = pd.DataFrame(results).sort_values(by="KS Statistic", ascending=False)
        print("\n✅ KS Test Completed.")
        print(self.ks_results)
        return self.ks_results

    # -------------------------------------------------------
    # 4️⃣ Combined workflow
    # -------------------------------------------------------
    def compare_distributions(self, save_dir: str = None, max_features: int = None):
        """Run full workflow: load → visualize → KS test."""
        self.load_datasets()
        self.plot_distributions(save_dir=save_dir, max_features=max_features)
        return self.ks_test()


# Example usage
if __name__ == "__main__":
    comparator = FeatureDistributionComparator(
        dataset_a_path="ObesityDataSet.csv",
        dataset_b_path="train1.csv",
        dataset_a_name="Original",
        dataset_b_name="Synthetic"
    )

    results = comparator.compare_distributions(save_dir="results/distribution_comparison", max_features=5)

