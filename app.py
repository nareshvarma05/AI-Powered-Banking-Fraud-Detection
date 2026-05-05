from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
import random

app = Flask(__name__)

# Load Model and Preprocessors
MODEL_PATH = 'models/best_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
IMPUTER_PATH = 'models/imputer.pkl'
FEATURES_PATH = 'models/features.pkl'

model = None
scaler = None
imputer = None
feature_columns = None

def load_resources():
    global model, scaler, imputer, feature_columns
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        imputer = joblib.load(IMPUTER_PATH)
        feature_columns = joblib.load(FEATURES_PATH)
        print("Model and preprocessors loaded successfully!")
        return True
    return False

# Attempt to load initially, but if not found, we can still start the app
load_resources()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get_sample', methods=['GET'])
def get_sample():
    try:
        sample_df = pd.read_csv('dataset/sample_transactions.csv')
        # Select one random row
        idx = random.randint(0, len(sample_df)-1)
        row = sample_df.iloc[idx].to_dict()
        return jsonify(row)
    except FileNotFoundError:
        return jsonify({'error': 'Sample file not found. Ensure train_model.py was executed.'}), 404

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        if not load_resources():
            return jsonify({'error': 'Model not loaded. Train the model first using train_model.py.'}), 500
        
    try:
        data = request.json
        
        if not data:
            return jsonify({'error': 'Invalid Input: No data received.'}), 400
        
        # Server-side validation
        expected_cols = [
            'Time', 'Amount', 
            'Location_Distance', 'Merchant_Risk_Score', 
            'Transaction_Velocity', 'Device_Trust_Score', 'Failed_Auth_Attempts'
        ]
        
        validation_errors = []
        input_data = {}
        
        for col in expected_cols:
            val = data.get(col, '')
            if val is None or str(val).strip() == '':
                validation_errors.append(f'{col} is required and cannot be empty.')
                input_data[col] = [np.nan]
            else:
                try:
                    parsed = float(val)
                    input_data[col] = [parsed]
                except (ValueError, TypeError):
                    validation_errors.append(f'{col} must be a valid number (got: "{val}").')
                    input_data[col] = [np.nan]
        
        # Amount-specific check
        if 'Amount' not in [e.split(' ')[0] for e in validation_errors]:
            amt = float(data.get('Amount', 0))
            if amt < 0:
                validation_errors.append('Amount must be a positive value.')
        
        if validation_errors:
            return jsonify({
                'error': 'Invalid Input: Please correct the highlighted fields.',
                'validation_errors': validation_errors
            }), 400
                
        df = pd.DataFrame(input_data)
        
        # Apply the exact same preprocessing steps as train_model.py
        
        # 1. Feature Engineering
        df['Transaction_Hour'] = (df['Time'] / 3600) % 24
        df = df.drop(['Time'], axis=1)
        
        # At this point df has: 'Amount', 'Location_Distance', ..., 'Transaction_Hour'
        # Let's ensure the order matches the one during imputation/training
        # feature_columns contains the exact ordered list of features
        
        # Select and order columns as expected by the imputer
        df = df[feature_columns]
        
        # 2. Imputation
        X_imputed = pd.DataFrame(imputer.transform(df), columns=df.columns)
        
        # 3. Scaling
        X_imputed[['Amount', 'Transaction_Hour']] = scaler.transform(X_imputed[['Amount', 'Transaction_Hour']])
        
        # 4. Predict
        prediction = model.predict(X_imputed)[0]
        
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(X_imputed)[0][1] # Probability of Class 1 (Fraud)
        else:
            probability = float(prediction) # fallback
            
        result = {
            'prediction': 'Fraud' if prediction == 1 else 'Legitimate',
            'probability': round(float(probability), 4)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
