import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

def load_and_clean_data(filepath):
    print("Loading and cleaning data...")
    df = pd.read_csv(filepath)
    df.drop('CustomerID', axis=1, inplace=True) # Drop identifier
    
    # Convert categorical to dummy variables
    df = pd.get_dummies(df, columns=['Contract_Type', 'Internet_Service'], drop_first=True)
    return df

def perform_eda(df):
    print("Generating EDA visualizations...")
    # 1. Churn by Tenure
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Churn', y='Tenure_Months', data=df)
    plt.title('Customer Tenure vs. Churn')
    plt.savefig('churn_vs_tenure.png')
    plt.close()

    # 2. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')
    plt.close()
    print("Visualizations saved to disk.")

def calculate_vif(X):
    print("Calculating Variance Inflation Factor (VIF)...")
    # VIF requires all numeric data, which we ensured with get_dummies
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
    print(vif_data)
    return vif_data

def train_and_evaluate_model(df):
    print("\nTraining Random Forest Model...")
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Calculate VIF before splitting
    calculate_vif(X)
    
    # Note: If VIF was exceptionally high for a feature (e.g., Total_Charges vs Monthly_Charges), 
    # we would drop it here to improve interpretability. 
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    
    print("\nModel Evaluation:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # Feature Importance
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances, y=importances.index)
    plt.title('Random Forest Feature Importance')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    print("Feature importance chart saved.")

if __name__ == "__main__":
    try:
        df = load_and_clean_data('customer_data.csv')
        perform_eda(df)
        train_and_evaluate_model(df)
        print("\nPipeline execution complete!")
    except FileNotFoundError:
        print("Error: 'customer_data.csv' not found. Please run 'generate_data.py' first.")
