import pandas as pd
import numpy as np

def generate_telecom_data(n_samples=1000):
    np.random.seed(42)
    
    data = {
        'CustomerID': range(1, n_samples + 1),
        'Tenure_Months': np.random.randint(1, 72, n_samples),
        'Monthly_Charges': np.random.uniform(20.0, 120.0, n_samples),
        'Total_Charges': np.zeros(n_samples), # Will calculate based on tenure and monthly
        'Support_Calls': np.random.randint(0, 10, n_samples),
        'Contract_Type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'Internet_Service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
    }
    
    df = pd.DataFrame(data)
    df['Total_Charges'] = df['Tenure_Months'] * df['Monthly_Charges'] + np.random.normal(0, 50, n_samples)
    df['Total_Charges'] = df['Total_Charges'].abs() # No negative charges
    
    # Logic for churn: high support calls, low tenure, month-to-month contract increases churn probability
    churn_prob = (df['Support_Calls'] * 0.1) - (df['Tenure_Months'] * 0.01)
    churn_prob += np.where(df['Contract_Type'] == 'Month-to-month', 0.3, 0)
    
    # Normalize probabilities
    churn_prob = (churn_prob - churn_prob.min()) / (churn_prob.max() - churn_prob.min())
    
    df['Churn'] = np.where(np.random.rand(n_samples) < churn_prob, 1, 0)
    
    df.to_csv('customer_data.csv', index=False)
    print("Synthetic dataset 'customer_data.csv' created successfully.")

if __name__ == "__main__":
    generate_telecom_data()
