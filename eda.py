import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create a folder for plots if it doesn't exist
plots_dir = 'plots'
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)

def perform_eda(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # 1. Basic Structure
    print("\n--- Basic Information ---")
    print(df.info())
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    # 2. Summary Statistics
    print("\n--- Summary Statistics ---")
    print(df.describe())
    
    # 3. Missing/Zero Values
    # In this dataset, some columns use 0 to represent missing values (e.g., Glucose, BloodPressure)
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    print("\n--- Count of zeros in critical columns ---")
    for col in cols_with_zeros:
        count = (df[col] == 0).sum()
        print(f"{col}: {count} zeros ({(count/len(df)*100):.2f}%)")
    
    # 4. Correlation Analysis
    print("\nGenerating correlation heatmap...")
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Heatmap')
    plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'))
    plt.close()
    
    # 5. Outcome Distribution
    print("Generating outcome distribution plot...")
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Outcome', data=df)
    plt.title('Distribution of Diabetes Outcome (0: No, 1: Yes)')
    plt.savefig(os.path.join(plots_dir, 'outcome_distribution.png'))
    plt.close()
    
    # 6. Histograms for numeric columns
    print("Generating feature histograms...")
    df.hist(figsize=(15, 12), bins=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'feature_histograms.png'))
    plt.close()

    # 7. BMI vs Outcome Boxplot
    print("Generating BMI vs Outcome boxplot...")
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='Outcome', y='BMI', data=df)
    plt.title('BMI Distribution by Outcome')
    plt.savefig(os.path.join(plots_dir, 'bmi_vs_outcome.png'))
    plt.close()

    print("\nEDA completed. Plots saved to 'plots/' directory.")

if __name__ == "__main__":
    csv_path = 'Data/diabetes.csv'
    perform_eda(csv_path)
