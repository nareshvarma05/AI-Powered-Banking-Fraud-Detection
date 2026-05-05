import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import os

def create_dirs():
    os.makedirs('models', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('dataset', exist_ok=True)

def train_and_evaluate():
    create_dirs()
    print("Loading dataset...")
    # Load dataset
    try:
        df = pd.read_csv('dataset/creditcard.csv')
    except FileNotFoundError:
        print("Dataset not found! Please run generate_dummy_data.py first.")
        return

    # 1. Exploratory Data Analysis & Visualization
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Class', data=df)
    plt.title('Class Distribution (0: Normal, 1: Fraud)')
    plt.savefig('static/class_distribution.png')
    plt.close()

    # Adding Advanced Features: Time and Amount are not enough. 
    # Real systems use location, device info, merchant risk, etc.
    # We will map V1-V5 to realistic names to simulate this real-world behaviour.
    rename_mapping = {
        'V1': 'Location_Distance',
        'V2': 'Merchant_Risk_Score',
        'V3': 'Transaction_Velocity',
        'V4': 'Device_Trust_Score',
        'V5': 'Failed_Auth_Attempts'
    }
    df = df.rename(columns=rename_mapping)

    # Save a balanced sample of the data for the frontend to use for demonstrations
    fraud_samples = df[df['Class'] == 1]
    if not fraud_samples.empty:
        fraud_samples = fraud_samples.sample(n=min(10, len(fraud_samples)), random_state=42)
    legit_samples = df[df['Class'] == 0].sample(n=10, random_state=42)
    
    sample_df = pd.concat([fraud_samples, legit_samples]).sample(frac=1, random_state=42) # shuffle
    sample_df.to_csv('dataset/sample_transactions.csv', index=False)

    print("Data Preprocessing...")
    # Feature Engineering: Time to Transaction_Hour (Time is in seconds from start)
    df['Transaction_Hour'] = (df['Time'] / 3600) % 24
    
    # Drop original Time and remaining PCA features, keep Amount, Transaction_Hour and our 5 new features
    cols_to_drop = ['Time'] + [f'V{i}' for i in range(6, 29)]
    df = df.drop(columns=cols_to_drop, errors='ignore')

    X = df.drop('Class', axis=1)
    y = df['Class']

    # Preprocessing
    # Handle missing values ONLY on features
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    X = X_imputed

    # Scaling Amount and Transaction_Hour
    scaler = StandardScaler()
    X[['Amount', 'Transaction_Hour']] = scaler.fit_transform(X[['Amount', 'Transaction_Hour']])

    # Split dataset FIRST before SMOTE to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Check if there are enough minority class samples for SMOTE (usually k_neighbors=5, meaning need at least 6 samples)
    fraud_count = y_train.sum()
    print(f"Fraud cases in training set: {fraud_count}")
    
    if fraud_count > 5:
        print("Applying SMOTE...")
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    else:
        print("Not enough fraud samples for SMOTE. Proceeding without SMOTE.")
        X_train_resampled, y_train_resampled = X_train, y_train

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42, n_jobs=-1)
    }

    results = {}
    best_model = None
    best_f1 = -1
    best_name = ""

    print("\nTraining and Evaluating Models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_resampled, y_train_resampled)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # Protect against errors if only 1 class is in y_test
        try:
            roc = roc_auc_score(y_test, y_prob)
        except ValueError:
            roc = 0.5

        results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1, 'ROC-AUC': roc}
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    print("\nModel Comparison:")
    for name, metrics in results.items():
        print(f"--- {name} ---")
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

    print(f"\nBest Model Selected: {best_name} with F1-Score: {best_f1:.4f}")

    # Save Best Model and Preprocessors
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(imputer, 'models/imputer.pkl')
    # Save the feature columns so we know exactly what we trained on
    joblib.dump(list(X.columns), 'models/features.pkl')

    # Radar Plot for Model Evaluation
    y_pred = best_model.predict(X_test)
    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred

    # Gather metrics of the best model
    metrics_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metrics_values = [results[best_name][m] for m in metrics_labels]

    # Close the loop by appending the first value to the end
    metrics_values += [metrics_values[0]]
    angles = np.linspace(0, 2 * np.pi, len(metrics_labels), endpoint=False).tolist()
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Plot star edges with solid straight lines
    ax.plot(angles, metrics_values, color='blue', linewidth=2, linestyle='solid')
    ax.fill(angles, metrics_values, color='blue', alpha=0.3)
    
    # Add scatter points on each vertex to highlight the star edges
    ax.scatter(angles, metrics_values, color='red', s=80, zorder=5)
    
    # Formatting
    ax.set_ylim(0, 1)
    ax.grid(True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_labels, fontsize=11)
    
    plt.title('Model Performance (Star Plot)', y=1.08, fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig('static/radar_plot.png')
    plt.close()

    # Feature Importance (if applicable)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title('Feature Importances')
        # Only show top 15 features for readability
        top_n = min(15, len(importances))
        plt.bar(range(top_n), importances[indices][:top_n], align='center')
        plt.xticks(range(top_n), [X.columns[i] for i in indices][:top_n], rotation=45)
        plt.tight_layout()
        plt.savefig('static/feature_importance.png')
        plt.close()
    
    print("Training complete! Model and visuals have been saved.")

if __name__ == '__main__':
    train_and_evaluate()
