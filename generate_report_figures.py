import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

# Set plot style for scientific report
sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams['figure.dpi'] = 300

# Directory for report assets
report_plots_dir = 'plots/report_figures'
if not os.path.exists(report_plots_dir):
    os.makedirs(report_plots_dir)

def generate_report_figures(file_path):
    print("Loading data...")
    df = pd.read_csv(file_path)
    cols_with_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df_missing = df.copy()
    for col in cols_with_missing:
        df_missing[col] = df_missing[col].replace(0, np.nan)
    
    X = df_missing.drop('Outcome', axis=1)
    y = df_missing['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Imputers to compare
    imputers = {
        'Median': SimpleImputer(strategy='median'),
        'KNN (k=9)': KNNImputer(n_neighbors=9),
        'MICE': IterativeImputer(random_state=42),
        'MissForest': IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=10, random_state=42),
            random_state=42
        )
    }

    # Figure 1: Distribution Comparison for Insulin
    print("Generating Figure 1: Distribution Comparison...")
    plt.figure(figsize=(12, 6))
    sns.kdeplot(df['Insulin'].replace(0, np.nan).dropna(), label='Original (Non-Zero)', fill=True, color='gray')
    
    colors = ['blue', 'green', 'orange', 'red']
    for (name, imputer), color in zip(imputers.items(), colors):
        X_train_imp = imputer.fit_transform(X_train)
        # Reconstruct Insulin column from imputed array (index 4 for Insulin)
        insulin_imputed = X_train_imp[:, 4]
        sns.kdeplot(insulin_imputed, label=f'Imputed ({name})', color=color)
    
    plt.title('Dampak Teknik Imputasi pada Distribusi Data Insulin')
    plt.xlabel('Nilai Insulin')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(report_plots_dir, 'fig1_insulin_distribution.png'))
    plt.close()

    # Performance loop for curves and metrics
    print("Generating Figure 2 & 3: Curves and Heatmap...")
    plt.figure(figsize=(16, 7))
    roc_ax = plt.subplot(1, 2, 1)
    pr_ax = plt.subplot(1, 2, 2)
    
    results = []

    for (name, imputer), color in zip(imputers.items(), colors):
        pipeline = Pipeline([
            ('imputer', imputer),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = pipeline.predict(X_test)
        
        # ROC Calculation
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        roc_ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
        
        # PR Calculation
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        avg_precision = average_precision_score(y_test, y_prob)
        pr_ax.plot(recall, precision, color=color, lw=2, label=f'{name} (AP = {avg_precision:.3f})')
        
        # Metrics for heatmap
        results.append({
            'Algorithm': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc
        })

    roc_ax.plot([0, 1], [0, 1], 'k--', lw=2)
    roc_ax.set_title('Receiver Operating Characteristic (ROC) Curves')
    roc_ax.set_xlabel('False Positive Rate')
    roc_ax.set_ylabel('True Positive Rate')
    roc_ax.legend(loc="lower right")

    pr_ax.set_title('Precision-Recall Curves')
    pr_ax.set_xlabel('Recall')
    pr_ax.set_ylabel('Precision')
    pr_ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(report_plots_dir, 'fig2_performance_curves.png'))
    plt.close()

    # Figure 3: Metric Heatmap
    results_df = pd.DataFrame(results).set_index('Algorithm')
    plt.figure(figsize=(10, 5))
    sns.heatmap(results_df, annot=True, cmap='YlGnBu', fmt=".4f")
    plt.title('Matriks Performa Komparatif')
    plt.tight_layout()
    plt.savefig(os.path.join(report_plots_dir, 'fig3_performance_heatmap.png'))
    plt.close()

    print(f"Report figures generated in {report_plots_dir}")

if __name__ == "__main__":
    generate_report_figures('Data/diabetes.csv')
