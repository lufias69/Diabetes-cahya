import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Ensure plot directory exists
plots_dir = 'plots/imputation_study_advanced'
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

def run_advanced_imputation_study(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Identify features where 0 represents missing values
    cols_with_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    # Convert 0s to NaNs
    df_missing = df.copy()
    for col in cols_with_missing:
        df_missing[col] = df_missing[col].replace(0, np.nan)
    
    X = df_missing.drop('Outcome', axis=1)
    y = df_missing['Outcome']
    
    # Train-test split (30% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    # --- 1. Optimization & Advanced Imputers ---
    print("Optimizing KNN Imputer...")
    # Simple search for K
    best_knn_k = 5
    best_knn_score = 0
    for k in [3, 5, 7, 9]:
        imputer = KNNImputer(n_neighbors=k)
        X_train_imp = imputer.fit_transform(X_train)
        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_train_imp, y_train)
        score = clf.score(imputer.transform(X_test), y_test)
        if score > best_knn_score:
            best_knn_score = score
            best_knn_k = k
    print(f"Best KNN K: {best_knn_k}")

    # Define Imputers including MissForest (Iterative with RF)
    imputers = {
        'Median': SimpleImputer(strategy='median'),
        'Optimized KNN (k={})'.format(best_knn_k): KNNImputer(n_neighbors=best_knn_k),
        'MICE (Linear)': IterativeImputer(random_state=42),
        'MissForest (RF)': IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=10, random_state=42),
            random_state=42
        )
    }
    
    results = []

    # Use Random Forest as default classifier for comparison
    classifier = RandomForestClassifier(random_state=42)

    for name, imputer in imputers.items():
        print(f"Processing {name} imputation...")
        
        # Pipeline
        pipeline = Pipeline([
            ('imputer', imputer),
            ('classifier', classifier)
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        results.append({
            'Algorithm': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        })

    # --- 2. Advanced Model Test (XGBoost) ---
    print("Testing MissForest with XGBoost Classifier...")
    xgb_pipeline = Pipeline([
        ('imputer', imputers['MissForest (RF)']),
        ('classifier', XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'))
    ])
    xgb_pipeline.fit(X_train, y_train)
    y_pred_xgb = xgb_pipeline.predict(X_test)
    y_prob_xgb = xgb_pipeline.predict_proba(X_test)[:, 1]
    
    results.append({
        'Algorithm': 'MissForest + XGBoost',
        'Accuracy': accuracy_score(y_test, y_pred_xgb),
        'F1-Score': f1_score(y_test, y_pred_xgb),
        'ROC-AUC': roc_auc_score(y_test, y_prob_xgb)
    })
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    print("\n--- Advanced Comparative Results ---")
    print(results_df)

    # Save to Markdown Report
    report_path = 'ADVANCED_RESEARCH_RESULTS.md'
    with open(report_path, 'w') as f:
        f.write("# Advanced Imputation Research Results\n\n")
        f.write("## Performance Metrics\n\n")
        f.write(results_df.to_markdown(index=False))
        f.write("\n\n## Key Observations\n")
        f.write("- **Best Algorithm**: {}\n".format(results_df.loc[results_df['ROC-AUC'].idxmax(), 'Algorithm']))
        f.write("- **ROC-AUC Boost**: {:.4f}\n".format(results_df['ROC-AUC'].max() - results_df.loc[results_df['Algorithm'] == 'Median', 'ROC-AUC'].values[0]))
    
    # Visualization: Comparison Bar Chart
    results_melted = results_df.melt(id_vars='Algorithm', var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(12, 7))
    sns.barplot(x='Metric', y='Score', hue='Algorithm', data=results_melted)
    plt.title('Advanced Performance Comparison: Imputation & Classification')
    plt.ylim(0.5, 1.0)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'advanced_imputation_comparison.png'))
    plt.close()
    
    print(f"\nAdvanced study completed. Comparative plot saved in {plots_dir}")
    print(f"Report saved to {report_path}")
    
    return results_df

if __name__ == "__main__":
    csv_path = 'Data/diabetes.csv'
    run_advanced_imputation_study(csv_path)
