"""
Interactive Patient Diabetes Risk Predictor
Use the trained model to predict diabetes risk for new patients
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class PatientPredictor:
    """Predict diabetes risk for new patients"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                             'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        
    def train_model(self):
        """Train the best model (Gradient Boosting) on full dataset"""
        print("Loading and training model...")
        
        # Load data
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                   'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
        df = pd.read_csv(url, names=columns)
        
        # Preprocess
        df_processed = df.copy()
        zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        for col in zero_cols:
            df_processed.loc[df_processed[col] == 0, col] = np.nan
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
        
        # Split and scale
        X = df_processed.drop('Outcome', axis=1)
        y = df_processed['Outcome']
        
        # Scale
        X_scaled = self.scaler.fit_transform(X)
        
        # Train best model (Gradient Boosting)
        self.model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_scaled, y)
        
        print("[OK] Model trained successfully!\n")
    
    def predict_patient(self, patient_data):
        """
        Predict diabetes risk for a patient
        
        Parameters:
        -----------
        patient_data : dict
            Patient information with keys:
            - Pregnancies (int)
            - Glucose (float)
            - BloodPressure (float)
            - SkinThickness (float)
            - Insulin (float)
            - BMI (float)
            - DiabetesPedigreeFunction (float)
            - Age (int)
        
        Returns:
        --------
        dict : Prediction results including risk level and probability
        """
        # Convert to DataFrame
        df = pd.DataFrame([patient_data])
        
        # Ensure correct order
        df = df[self.feature_names]
        
        # Scale
        X_scaled = self.scaler.transform(df)
        
        # Predict
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0]
        
        # Risk assessment
        risk_prob = probability[1] * 100  # Probability of diabetes
        
        if risk_prob < 30:
            risk_level = "LOW"
            risk_color = "[GREEN]"
        elif risk_prob < 60:
            risk_level = "MEDIUM"
            risk_color = "[YELLOW]"
        else:
            risk_level = "HIGH"
            risk_color = "[RED]"
        
        return {
            'prediction': 'DIABETIC' if prediction == 1 else 'NOT DIABETIC',
            'diabetes_probability': risk_prob,
            'healthy_probability': probability[0] * 100,
            'risk_level': risk_level,
            'risk_color': risk_color
        }
    
    def print_result(self, patient_data, result):
        """Pretty print prediction results"""
        print("="*70)
        print("PATIENT DIABETES RISK ASSESSMENT")
        print("="*70)
        
        print("\nPatient Information:")
        print(f"  Age: {patient_data['Age']} years")
        print(f"  BMI: {patient_data['BMI']:.1f}")
        print(f"  Glucose: {patient_data['Glucose']:.0f} mg/dL")
        print(f"  Blood Pressure: {patient_data['BloodPressure']:.0f} mm Hg")
        print(f"  Insulin: {patient_data['Insulin']:.0f} mu U/ml")
        print(f"  Pregnancies: {patient_data['Pregnancies']}")
        
        print("\n" + "="*70)
        print("PREDICTION RESULTS")
        print("="*70)
        
        print(f"\n  Diagnosis: {result['prediction']}")
        print(f"\n  Diabetes Risk: {result['diabetes_probability']:.2f}%")
        print(f"  Healthy Probability: {result['healthy_probability']:.2f}%")
        print(f"\n  Risk Level: {result['risk_color']} {result['risk_level']} RISK")
        
        print("\n" + "="*70)
        
        if result['risk_level'] == 'HIGH':
            print("RECOMMENDATION: Consult a healthcare professional immediately.")
        elif result['risk_level'] == 'MEDIUM':
            print("RECOMMENDATION: Monitor glucose levels and maintain healthy lifestyle.")
        else:
            print("RECOMMENDATION: Continue healthy habits and regular check-ups.")
        
        print("="*70 + "\n")


def main():
    """Demo: Predict diabetes for sample patients"""
    
    # Initialize predictor
    predictor = PatientPredictor()
    predictor.train_model()
    
    # Sample patients
    print("\n" + "="*70)
    print("DEMO: Testing with Sample Patients")
    print("="*70 + "\n")
    
    # Patient 1: Low risk
    print("\n>>> PATIENT 1: Young, Healthy")
    patient1 = {
        'Pregnancies': 1,
        'Glucose': 85,
        'BloodPressure': 66,
        'SkinThickness': 29,
        'Insulin': 0,
        'BMI': 26.6,
        'DiabetesPedigreeFunction': 0.351,
        'Age': 31
    }
    result1 = predictor.predict_patient(patient1)
    predictor.print_result(patient1, result1)
    
    # Patient 2: High risk
    print("\n>>> PATIENT 2: High Glucose, High BMI")
    patient2 = {
        'Pregnancies': 8,
        'Glucose': 183,
        'BloodPressure': 64,
        'SkinThickness': 0,
        'Insulin': 0,
        'BMI': 23.3,
        'DiabetesPedigreeFunction': 0.672,
        'Age': 32
    }
    result2 = predictor.predict_patient(patient2)
    predictor.print_result(patient2, result2)
    
    # Patient 3: Medium risk
    print("\n>>> PATIENT 3: Moderate Risk Factors")
    patient3 = {
        'Pregnancies': 3,
        'Glucose': 130,
        'BloodPressure': 78,
        'SkinThickness': 25,
        'Insulin': 100,
        'BMI': 30.5,
        'DiabetesPedigreeFunction': 0.421,
        'Age': 45
    }
    result3 = predictor.predict_patient(patient3)
    predictor.print_result(patient3, result3)
    
    print("\n" + "="*70)
    print("TIP: Edit this script to test with your own patient data!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
