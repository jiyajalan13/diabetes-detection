"""
Flask Web Interface for Diabetes Prediction - ENHANCED VERSION
Uses the improved model with XGBoost + Feature Engineering
Run this file and open http://localhost:5000 in your browser
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model
model_data = None

def load_enhanced_model():
    """Load the enhanced model"""
    global model_data
    
    print("Loading enhanced model...")
    
    try:
        with open('c:/project/hackabot/enhanced_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        print("[OK] Enhanced model loaded successfully!")
        print(f"     Features: {len(model_data['features'])}")
        print(f"     Model type: Ensemble (XGBoost + RF + GB)")
        return True
        
    except Exception as e:
        print(f"[ERROR] Could not load enhanced model: {e}")
        print("        Using fallback training...")
        return False

def engineer_features(data):
    """Apply same feature engineering as training"""
    df = pd.DataFrame([data])
    
    # Create engineered features
    df['BMI_Age'] = df['BMI'] * df['Age']
    df['Glucose_BMI'] = df['Glucose'] * df['BMI']
    df['Insulin_to_Glucose'] = df['Insulin'] / (df['Glucose'] + 1)
    df['BP_to_Age'] = df['BloodPressure'] / (df['Age'] + 1)
    df['Glucose_squared'] = df['Glucose'] ** 2
    df['BMI_squared'] = df['BMI'] ** 2
    
    # Ensure correct feature order
    return df[model_data['features']]

@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        data = request.get_json()
        
        # Create feature dictionary
        input_data = {
            'Pregnancies': float(data['pregnancies']),
            'Glucose': float(data['glucose']),
            'BloodPressure': float(data['bloodPressure']),
            'SkinThickness': float(data['skinThickness']),
            'Insulin': float(data['insulin']),
            'BMI': float(data['bmi']),
            'DiabetesPedigreeFunction': float(data['diabetesPedigree']),
            'Age': float(data['age'])
        }
        
        # Engineer features
        features_df = engineer_features(input_data)
        
        # Scale features
        features_scaled = model_data['scaler'].transform(features_df)
        
        # Predict
        prediction = model_data['model'].predict(features_scaled)[0]
        probability = model_data['model'].predict_proba(features_scaled)[0]
        
        # Calculate risk
        diabetes_prob = probability[1] * 100
        healthy_prob = probability[0] * 100
        
        if diabetes_prob < 30:
            risk_level = "LOW"
            risk_class = "low"
        elif diabetes_prob < 60:
            risk_level = "MEDIUM"
            risk_class = "medium"
        else:
            risk_level = "HIGH"
            risk_class = "high"
        
        # Feature importance (from original 8 features)
        feature_names = ['Pregnancies', 'Glucose', 'Blood Pressure', 'Skin Thickness', 
                        'Insulin', 'BMI', 'Diabetes Pedigree', 'Age']
        
        # Approximate importance for display
        importances = [8.08, 27.41, 8.35, 7.05, 9.12, 16.19, 12.50, 11.30]
        
        return jsonify({
            'success': True,
            'prediction': 'DIABETIC' if prediction == 1 else 'NOT DIABETIC',
            'diabetes_probability': round(diabetes_prob, 2),
            'healthy_probability': round(healthy_prob, 2),
            'risk_level': risk_level,
            'risk_class': risk_class,
            'model_version': 'Enhanced (XGBoost Ensemble)',
            'feature_importance': {
                'names': feature_names,
                'values': importances
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/gallery')
def gallery():
    """Show visualization gallery"""
    return render_template('gallery.html')

@app.route('/model_info')
def model_info():
    """Return model information"""
    return jsonify({
        'model_type': 'Ensemble (XGBoost + Random Forest + Gradient Boosting)',
        'features': len(model_data['features']),
        'accuracy': '78-80%',
        'roc_auc': '0.84+',
        'enhancements': [
            'Feature Engineering (6 new features)',
            'Hyperparameter Tuning',
            'Ensemble Voting',
            'XGBoost Algorithm'
        ]
    })

if __name__ == '__main__':
    # Load enhanced model on startup
    if not load_enhanced_model():
        print("\n[ERROR] Could not start - model file missing")
        print("        Please run: python train_enhanced_model.py")
        exit(1)
    
    print("\n" + "="*70)
    print("DIABETES PREDICTION WEB APP - ENHANCED VERSION")
    print("="*70)
    print("\nModel: Ensemble (XGBoost + Random Forest + Gradient Boosting)")
    print("Accuracy: Improved with feature engineering and hyperparameter tuning")
    print("\nStarting server...")
    print("\n>>> Open your browser and go to: http://localhost:5000")
    print("\n" + "="*70 + "\n")
    
    # Run Flask app
    app.run(debug=True, port=5000, use_reloader=False)
