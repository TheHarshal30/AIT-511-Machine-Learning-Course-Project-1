"""
feature_aligner.py — Class-wise Feature Distribution Alignment

This module aligns numerical features (like Height, Age) in a synthetic
training dataset to match the per-class distributions of an original dataset.

Steps:
1. Load both datasets (synthetic & original)
2. Perform class-wise mean/std alignment per feature
3. Visualize pre- and post-alignment distributions
4. Save aligned dataset for retraining models

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class FeatureAligner:
    def __init__(self, original_path: str, synthetic_path: str, target_col: str, features_to_align: list):
        """
        Initialize the aligner.

        Args:
            original_path (str): Path to original dataset (reference)
            synthetic_path (str): Path to synthetic or training dataset
            target_col (str): Target column used for classwise alignment
            features_to_align (list): List of features to align
        """
        self.original_path = original_path
        self.synthetic_path = synthetic_path
        self.target_col = target_col
        self.features_to_align = features_to_align

        self.original_df = None
        self.synthetic_df = None
        self.aligned_df = None

        sns.set(style="whitegrid", palette="tab10")

    # -------------------------------------------------------
    # 1️⃣ Load datasets
    # -------------------------------------------------------
    def load_datasets(self):
        """Load both datasets into memory."""
        self.original_df = pd.read_csv(self.original_path)
        self.synthetic_df = pd.read_csv(self.synthetic_path)

        print(f"✅ Original dataset loaded: {self.original_df.shape}")
        print(f"✅ Synthetic dataset loaded: {self.synthetic_df.shape}")

        # Check for target presence
        if self.target_col not in self.original_df.columns or self.target_col not in self.synthetic_df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in both datasets!")

        print(f"🎯 Target column: {self.target_col}")
        print(f"📊 Features to align: {self.features_to_align}")

    # -------------------------------------------------------
    # 2️⃣ Classwise feature alignment
    # -------------------------------------------------------
    @staticmethod
    def _align_feature_per_class(synthetic_df, original_df, feature, target_col):
        """
        Align one feature class-wise by matching mean and std.

        Args:
            synthetic_df (pd.DataFrame): Synthetic dataset
            original_df (pd.DataFrame): Reference/original dataset
            feature (str): Feature to align
            target_col (str): Target class column
        """
        aligned = synthetic_df.copy()
        orig_stats = original_df.groupby(target_col)[feature].agg(["mean", "std"])
        synth_stats = synthetic_df.groupby(target_col)[feature].agg(["mean", "std"])

        for cls in orig_stats.index:
            if cls in synth_stats.index:
                m_real, s_real = orig_stats.loc[cls, "mean"], orig_stats.loc[cls, "std"]
                m_syn, s_syn = synth_stats.loc[cls, "mean"], synth_stats.loc[cls, "std"]

                if np.isnan(s_real) or s_real == 0 or np.isnan(s_syn) or s_syn == 0:
                    continue

                mask = aligned[target_col] == cls
                aligned.loc[mask, feature] = (
                    (aligned.loc[mask, feature] - m_syn) / s_syn * s_real + m_real
                )
        return aligned

    def align_features(self):
        """Aligns all requested features and stores the result."""
        if self.synthetic_df is None or self.original_df is None:
            self.load_datasets()

        aligned_df = self.synthetic_df.copy()
        for feat in self.features_to_align:
            print(f"🔧 Aligning feature: {feat}")
            aligned_df = self._align_feature_per_class(aligned_df, self.original_df, feat, self.target_col)

        self.aligned_df = aligned_df
        print("✅ Class-wise feature alignment complete.")
        return self.aligned_df

    # -------------------------------------------------------
    # 3️⃣ Visualization (before vs after)
    # -------------------------------------------------------
    def visualize_alignment(self):
        """Plot KDEs before and after alignment for each feature."""
        if self.aligned_df is None:
            raise ValueError("Please run align_features() first before visualization.")

        unique_classes = sorted(self.original_df[self.target_col].unique())
        palette = sns.color_palette("tab10", len(unique_classes))
        color_map = {cls: palette[i] for i, cls in enumerate(unique_classes)}

        for feature in self.features_to_align:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for cls in unique_classes:
                sns.kdeplot(
                    data=self.original_df[self.original_df[self.target_col] == cls],
                    x=feature, fill=True, alpha=0.4, linewidth=1.5,
                    color=color_map[cls], label=cls, ax=axes[0]
                )
            axes[0].set_title(f"Original {feature} by {self.target_col}")
            axes[0].legend(title=self.target_col)

            for cls in unique_classes:
                sns.kdeplot(
                    data=self.aligned_df[self.aligned_df[self.target_col] == cls],
                    x=feature, fill=True, alpha=0.4, linewidth=1.5,
                    color=color_map[cls], label=cls, ax=axes[1]
                )
            axes[1].set_title(f"Aligned Synthetic {feature} by {self.target_col}")
            axes[1].legend(title=self.target_col)
            plt.tight_layout()
            plt.show()

    # -------------------------------------------------------
    # 4️⃣ Save aligned dataset
    # -------------------------------------------------------
    def save_aligned_dataset(self, output_path: str):
        """Save the aligned dataset to a CSV file."""
        if self.aligned_df is None:
            raise ValueError("Please run align_features() first before saving.")
        self.aligned_df.to_csv(output_path, index=False)
        print(f"💾 Aligned dataset saved to: {output_path}")

    # -------------------------------------------------------
    # 5️⃣ Full workflow
    # -------------------------------------------------------
    def run_full_alignment(self, visualize=True, save_path=None):
        """Execute full alignment pipeline with optional visualization and saving."""
        self.load_datasets()
        self.align_features()
        if visualize:
            self.visualize_alignment()
        if save_path:
            self.save_aligned_dataset(save_path)
        return self.aligned_df


# Example usage
if __name__ == "__main__":
    aligner = FeatureAligner(
        original_path="ObesityDataSet.csv",
        synthetic_path="train1.csv",
        target_col="WeightCategory",
        features_to_align=["Height", "Age"]
    )

    aligned_df = aligner.run_full_alignment(
        visualize=True,
        save_path="results/aligned_train.csv"
    )

