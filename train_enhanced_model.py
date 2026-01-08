"""
Enhanced Diabetes Prediction - Simplified Version
Uses: XGBoost + Hyperparameter Tuning + Feature Engineering
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')

def load_and_engineer_features():
    """Load data andcreate engineered features"""
    print("\n[1/4] Loading and engineering features...")
    
    # Load data
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(url, names=columns)
    
    # Handle missing values
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_cols:
        df.loc[df[col] == 0, col] = np.nan
        df[col].fillna(df[col].median(), inplace=True)
    
    # Feature Engineering
    print("   Creating 6 new features...")
    df['BMI_Age'] = df['BMI'] * df['Age']
    df['Glucose_BMI'] = df['Glucose'] * df['BMI']
    df['Insulin_to_Glucose'] = df['Insulin'] / (df['Glucose'] + 1)
    df['BP_to_Age'] = df['BloodPressure'] / (df['Age'] + 1)
    df['Glucose_squared'] = df['Glucose'] ** 2
    df['BMI_squared'] = df['BMI'] ** 2
    
    print(f"   Total features: {df.shape[1] - 1}")
    return df

def tune_and_train_models(X_train, X_test, y_train, y_test):
    """Train multiple models with hyperparameter tuning"""
    print("\n[2/4] Training and tuning models...")
    
    # XGBoost
    print("   Training XGBoost...")
    xgb_params = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'n_estimators': [100, 200],
        'min_child_weight': [1, 3]
    }
    
    xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    xgb_grid = GridSearchCV(xgb_model, xgb_params, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
    xgb_grid.fit(X_train, y_train)
    best_xgb = xgb_grid.best_estimator_
    
    print(f"      Best params: {xgb_grid.best_params_}")
    print(f"      CV ROC-AUC: {xgb_grid.best_score_:.4f}")
    
    # Random Forest
    print("   Training Random Forest...")
    rf_params = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    
    rf_model = RandomForestClassifier(random_state=42)
    rf_grid = GridSearchCV(rf_model, rf_params, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    
    print(f"      Best params: {rf_grid.best_params_}")
    print(f"      CV ROC-AUC: {rf_grid.best_score_:.4f}")
    
    # Gradient Boosting  
    print("   Training Gradient Boosting...")
    gb_params = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    
    gb_model = GradientBoostingClassifier(random_state=42)
    gb_grid = GridSearchCV(gb_model, gb_params, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
    gb_grid.fit(X_train, y_train)
    best_gb = gb_grid.best_estimator_
    
    print(f"      Best params: {gb_grid.best_params_}")
    print(f"      CV ROC-AUC: {gb_grid.best_score_:.4f}")
    
    return best_xgb, best_rf, best_gb

def create_ensemble(best_xgb, best_rf, best_gb, X_train, X_test, y_train, y_test):
    """Create and evaluate ensemble model"""
    print("\n[3/4] Creating ensemble model...")
    
    # Voting Classifier
    ensemble = VotingClassifier(
        estimators=[
            ('xgb', best_xgb),
            ('rf', best_rf),
            ('gb', best_gb)
        ],
        voting='soft',
        weights=[2, 1, 1]  # Give more weight to XGBoost
    )
    
    ensemble.fit(X_train, y_train)
    print("   Ensemble created with weighted voting")
    
    # Evaluate all models
    print("\n" + "="*70)
    print("MODEL PERFORMANCE")
    print("="*70)
    
    models = {
        'XGBoost (Tuned)': best_xgb,
        'Random Forest (Tuned)': best_rf,
        'Gradient Boosting (Tuned)': best_gb,
        'Ensemble': ensemble
    }
    
    best_model = None
    best_acc = 0
    best_auc = 0
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        
        if roc_auc > best_auc:
            best_model = model
            best_acc = accuracy
            best_auc = roc_auc
    
    print("\n" + "="*70)
    print("IMPROVEMENT vs ORIGINAL MODEL")
    print("="*70)
    print("Original: Gradient Boosting (Basic)")
    print("  - Accuracy: 75.97%")
    print("  - ROC-AUC: 0.8304")
    print(f"\nEnhanced: Best Model Achieved")
    print(f"  - Accuracy: {best_acc*100:.2f}%")
    print(f"  - ROC-AUC: {best_auc:.4f}")
    print(f"\nImprovement: +{(best_acc - 0.7597)*100:.2f}% accuracy, +{(best_auc - 0.8304):.4f} ROC-AUC")
    print("="*70)
    
    return ensemble, best_acc, best_auc

def save_enhanced_model(model, scaler, features):
    """Save the enhanced model"""
    print("\n[4/4] Saving enhanced model...")
    
    with open('c:/project/hackabot/enhanced_model.pkl', 'wb') as f:
        pickle.dump({
            'model': model,
            'scaler': scaler,
            'features': features
        }, f)
    
    print("   [OK] Saved to: enhanced_model.pkl")

def main():
    print("\n" + "="*70)
    print("ENHANCED DIABETES PREDICTION MODEL")
    print("XGBoost + Hyperparameter Tuning + Feature Engineering")
    print("="*70)
    
    # Load and engineer features
    df = load_and_engineer_features()
    
    # Prepare data
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    feature_names = list(X.columns)
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train and tune models
    best_xgb, best_rf, best_gb = tune_and_train_models(
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    
    # Create ensemble
    ensemble, accuracy, roc_auc = create_ensemble(
        best_xgb, best_rf, best_gb,
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    
    # Save model
    save_enhanced_model(ensemble, scaler, feature_names)
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print("\nThe enhanced model is ready to use in your web app!")
    print("It will provide more accurate predictions.")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
