import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

# Ensure plot directory exists
plots_dir = 'plots/imputation_study'
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

def run_imputation_study(file_path):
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
    
    # Define Imputers
    imputers = {
        'Median': SimpleImputer(strategy='median'),
        'KNN': KNNImputer(n_neighbors=5),
        'MICE': IterativeImputer(random_state=42)
    }
    
    results = []

    for name, imputer in imputers.items():
        print(f"Processing {name} imputation...")
        
        # Create pipeline with imputer and classifier
        pipeline = Pipeline([
            ('imputer', imputer),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results.append({
            'Algorithm': name,
            'Accuracy': acc,
            'F1-Score': f1,
            'ROC-AUC': auc
        })
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    print("\n--- Comparative Results ---")
    print(results_df)
    
    # Visualization: Comparison Bar Chart
    results_melted = results_df.melt(id_vars='Algorithm', var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Metric', y='Score', hue='Algorithm', data=results_melted)
    plt.title('Performance Comparison: Median vs KNN vs MICE Imputation')
    plt.ylim(0.6, 1.0) # Focus on the range of interest
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'imputation_comparison.png'))
    plt.close()
    
    print(f"\nStudy completed. Comparative plot saved in {plots_dir}")
    
    # Return results for further reporting
    return results_df

if __name__ == "__main__":
    csv_path = 'Data/diabetes.csv'
    run_imputation_study(csv_path)
