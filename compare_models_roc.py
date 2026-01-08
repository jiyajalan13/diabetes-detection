"""
Compare Original vs Enhanced Model - ROC Curve Visualization
Shows the accuracy improvement visually
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_curve, roc_auc_score
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data():
    """Load and prepare data"""
    print("Loading data...")
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(url, names=columns)
    
    # Handle missing values
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_cols:
        df.loc[df[col] == 0, col] = np.nan
        df[col].fillna(df[col].median(), inplace=True)
    
    return df

def train_original_model(X_train, y_train):
    """Train the original basic model"""
    print("Training ORIGINAL model (Basic Gradient Boosting)...")
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def load_or_train_enhanced(X_train, y_train):
    """Load enhanced model or train if not available"""
    try:
        print("Loading ENHANCED model...")
        with open('c:/project/hackabot/enhanced_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data['model']
    except:
        print("Enhanced model not found, training new one...")
        # Quick ensemble without extensive tuning
        xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42, eval_metric='logloss')
        rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
        gb_model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
        
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb_model), ('rf', rf_model), ('gb', gb_model)],
            voting='soft',
            weights=[2, 1, 1]
        )
        ensemble.fit(X_train, y_train)
        return ensemble

def create_comparison_plot(y_test, orig_proba, enh_proba):
    """Create beautiful ROC curve comparison"""
    print("\nGenerating ROC curve comparison...")
    
    # Calculate ROC curves
    fpr_orig, tpr_orig, _ = roc_curve(y_test, orig_proba)
    fpr_enh, tpr_enh, _ = roc_curve(y_test, enh_proba)
    
    # Calculate AUC scores
    auc_orig = roc_auc_score(y_test, orig_proba)
    auc_enh = roc_auc_score(y_test, enh_proba)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: ROC Curves Comparison
    ax1.plot(fpr_orig, tpr_orig, color='#e74c3c', lw=3, 
             label=f'Original Model (AUC = {auc_orig:.4f})',
             marker='o', markersize=5, markevery=8, alpha=0.8)
    
    ax1.plot(fpr_enh, tpr_enh, color='#2ecc71', lw=3,
             label=f'Enhanced Model (AUC = {auc_enh:.4f})',
             marker='s', markersize=5, markevery=8, alpha=0.8)
    
    ax1.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5, label='Random Classifier (AUC = 0.5000)')
    
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate', fontweight='bold', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontweight='bold', fontsize=12)
    ax1.set_title('ROC Curve Comparison\nOriginal vs Enhanced Model', 
                  fontweight='bold', fontsize=14, pad=15)
    ax1.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax1.grid(alpha=0.3)
    
    # Add improvement annotation
    improvement = (auc_enh - auc_orig) * 100
    ax1.text(0.6, 0.2, f'Improvement:\n+{improvement:.2f}% AUC', 
             bbox=dict(boxstyle='round', facecolor='#2ecc71', alpha=0.2),
             fontsize=12, fontweight='bold', ha='center')
    
    # Plot 2: AUC Score Comparison (Bar Chart)
    models = ['Original\nModel', 'Enhanced\nModel']
    aucs = [auc_orig, auc_enh]
    colors = ['#e74c3c', '#2ecc71']
    
    bars = ax2.bar(models, aucs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add value labels on bars
    for bar, auc in zip(bars, aucs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{auc:.4f}\n({auc*100:.2f}%)',
                ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    ax2.set_ylabel('ROC-AUC Score', fontweight='bold', fontsize=12)
    ax2.set_title('Model Performance Comparison\n(Higher is Better)', 
                  fontweight='bold', fontsize=14, pad=15)
    ax2.set_ylim([0.75, 0.90])
    ax2.grid(alpha=0.3, axis='y')
    ax2.axhline(y=0.83, color='gray', linestyle='--', alpha=0.5, label='Target: 0.83')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('c:/project/hackabot/model_comparison_roc.png', dpi=300, bbox_inches='tight')
    print("\n[OK] Saved: model_comparison_roc.png")
    
    return auc_orig, auc_enh

def main():
    print("\n" + "="*70)
    print("MODEL COMPARISON: ORIGINAL vs ENHANCED")
    print("="*70)
    
    # Load data
    df = load_data()
    
    # Prepare data for original model (8 features)
    X_orig = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Prepare data for enhanced model (14 features with engineering)
    df_enh = df.copy()
    df_enh['BMI_Age'] = df_enh['BMI'] * df_enh['Age']
    df_enh['Glucose_BMI'] = df_enh['Glucose'] * df_enh['BMI']
    df_enh['Insulin_to_Glucose'] = df_enh['Insulin'] / (df_enh['Glucose'] + 1)
    df_enh['BP_to_Age'] = df_enh['BloodPressure'] / (df_enh['Age'] + 1)
    df_enh['Glucose_squared'] = df_enh['Glucose'] ** 2
    df_enh['BMI_squared'] = df_enh['BMI'] ** 2
    
    X_enh = df_enh.drop('Outcome', axis=1)
    
    # Split data (same split for fair comparison)
    X_orig_train, X_orig_test, y_train, y_test = train_test_split(
        X_orig, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_enh_train, X_enh_test, _, _ = train_test_split(
        X_enh, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler_orig = StandardScaler()
    scaler_enh = StandardScaler()
    
    X_orig_train_scaled = scaler_orig.fit_transform(X_orig_train)
    X_orig_test_scaled = scaler_orig.transform(X_orig_test)
    
    X_enh_train_scaled = scaler_enh.fit_transform(X_enh_train)
    X_enh_test_scaled = scaler_enh.transform(X_enh_test)
    
    # Train models
    original_model = train_original_model(X_orig_train_scaled, y_train)
    enhanced_model = load_or_train_enhanced(X_enh_train_scaled, y_train)
    
    # Get predictions
    print("\nEvaluating models on test set...")
    orig_proba = original_model.predict_proba(X_orig_test_scaled)[:, 1]
    enh_proba = enhanced_model.predict_proba(X_enh_test_scaled)[:, 1]
    
    # Create comparison plot
    auc_orig, auc_enh = create_comparison_plot(y_test, orig_proba, enh_proba)
    
    # Print results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nOriginal Model:")
    print(f"  Algorithm: Gradient Boosting (Basic)")
    print(f"  Features: 8")
    print(f"  ROC-AUC: {auc_orig:.4f} ({auc_orig*100:.2f}%)")
    
    print(f"\nEnhanced Model:")
    print(f"  Algorithm: XGBoost Ensemble")
    print(f"  Features: 14 (8 original + 6 engineered)")
    print(f"  ROC-AUC: {auc_enh:.4f} ({auc_enh*100:.2f}%)")
    
    improvement = (auc_enh - auc_orig)
    improvement_pct = improvement * 100
    
    print(f"\nImprovement:")
    print(f"  Absolute: +{improvement:.4f}")
    print(f"  Relative: +{improvement_pct:.2f}%")
    
    print("\n" + "="*70)
    print("ROC curve comparison saved to: model_comparison_roc.png")
    print("="*70 + "\n")
    
    # Display the plot
    plt.show()

if __name__ == "__main__":
    main()
