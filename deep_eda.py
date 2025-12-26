import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from scipy.stats import shapiro, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Create a folder for deep eda plots if it doesn't exist
plots_dir = 'plots/deep_eda'
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

def perform_deep_eda(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # --- 1. Advanced Data Cleaning (Imputation) ---
    print("\n--- Advanced Data Cleaning ---")
    cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    # Replace zeros with NaN to make imputation easier
    df_imputed = df.copy()
    for col in cols_to_impute:
        df_imputed[col] = df_imputed[col].replace(0, np.nan)
    
    # Impute missing values with median grouped by Outcome
    for col in cols_to_impute:
        df_imputed[col] = df_imputed[col].fillna(df_imputed.groupby('Outcome')[col].transform('median'))
    
    print("Zero values imputed with group-wise medians.")

    # --- 2. Outlier Analysis (IQR Method) ---
    print("\n--- Outlier Analysis ---")
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(df.columns[:-1]):
        plt.subplot(3, 3, i+1)
        sns.boxplot(y=df[col])
        plt.title(f'Outliers in {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'outliers_boxplot.png'))
    plt.close()
    
    # Calculate IQR and identifies outliers count
    outlier_report = {}
    for col in df.columns[:-1]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
        outlier_report[col] = outliers
    print("Outlier counts (IQR method):", outlier_report)

    # --- 3. Statistical Significance Testing ---
    print("\n--- Statistical Significance Testing ---")
    stats_results = []
    for col in df.columns[:-1]:
        # Normality test
        _, p_norm = shapiro(df[col])
        is_normal = p_norm > 0.05
        
        # Mann-Whitney U test (comparing Outcome 0 vs 1)
        group0 = df[df['Outcome'] == 0][col]
        group1 = df[df['Outcome'] == 1][col]
        u_stat, p_val = mannwhitneyu(group0, group1)
        
        stats_results.append({
            'Feature': col,
            'Normality_p': f"{p_norm:.4f}",
            'Normal': is_normal,
            'MWU_p': f"{p_val:.4f}",
            'Significant': p_val < 0.05
        })
    
    stats_df = pd.DataFrame(stats_results)
    print(stats_df)

    # --- 4. Multivariate Analysis ---
    print("\n--- Multivariate Analysis ---")
    # Pairplot (selective features for performance)
    print("Generating pairplot...")
    sns.pairplot(df, vars=['Glucose', 'BMI', 'Age', 'Insulin'], hue='Outcome', diag_kind='kde')
    plt.savefig(os.path.join(plots_dir, 'pairplot_selective.png'))
    plt.close()

    # PCA Visualization
    print("Generating PCA visualization...")
    features = df.columns[:-1]
    x = StandardScaler().fit_transform(df[features])
    pca = PCA(n_components=2)
    principalComponents = pca.fit_transform(x)
    pca_df = pd.DataFrame(data=principalComponents, columns=['PC1', 'PC2'])
    pca_df['Outcome'] = df['Outcome']
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='PC1', y='PC2', hue='Outcome', data=pca_df, alpha=0.7)
    plt.title('PCA of Diabetes Dataset (2 Components)')
    plt.savefig(os.path.join(plots_dir, 'pca_visualization.png'))
    plt.close()

    # --- 5. Feature Importance (Random Forest) ---
    print("\n--- Feature Importance (Random Forest) ---")
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    importances.plot(kind='bar')
    plt.title('Feature Importance (Random Forest)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'feature_importance.png'))
    plt.close()
    print("Feature Importances:\n", importances)

    print(f"\nDeep EDA completed. All reports and plots saved to {plots_dir}")

if __name__ == "__main__":
    csv_path = 'Data/diabetes.csv'
    perform_deep_eda(csv_path)
