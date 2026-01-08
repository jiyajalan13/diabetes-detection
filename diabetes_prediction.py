"""
Early Diagnosis Helper - Diabetes Risk Prediction
Problem Statement 4: Predict if a patient is at risk of diabetes

Dataset: Pima Indians Diabetes Dataset
Features: Age, BMI, Glucose, Blood Pressure, Insulin, Pregnancies
Goal: Binary Classification (Diabetic / Not Diabetic)
"""

import sys
import io

# Fix encoding for Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

# Set style for beautiful plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class DiabetesPredictor:
    """Early Diagnosis Helper for Diabetes Risk Prediction"""
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        self.best_model = None
        self.best_model_name = None
        
    def load_data(self):
        """Load the Pima Indians Diabetes Dataset"""
        print("📊 Loading Pima Indians Diabetes Dataset...")
        
        # Dataset URL
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        
        # Column names
        columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                   'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
        
        try:
            self.df = pd.read_csv(url, names=columns)
            print("✅ Dataset loaded successfully!")
            print(f"   Shape: {self.df.shape}")
            return True
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            return False
    
    def explore_data(self):
        """Explore and visualize the dataset"""
        print("\n" + "="*70)
        print("📈 DATA EXPLORATION")
        print("="*70)
        
        # Basic info
        print("\n1️⃣ Dataset Overview:")
        print(self.df.head())
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"Features: {list(self.df.columns[:-1])}")
        
        # Statistical summary
        print("\n2️⃣ Statistical Summary:")
        print(self.df.describe())
        
        # Missing values (represented as 0 in this dataset)
        print("\n3️⃣ Data Quality Check:")
        zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        for col in zero_cols:
            zero_count = (self.df[col] == 0).sum()
            if zero_count > 0:
                print(f"   {col}: {zero_count} zero values ({zero_count/len(self.df)*100:.2f}%)")
        
        # Target distribution
        print("\n4️⃣ Target Distribution:")
        target_counts = self.df['Outcome'].value_counts()
        print(f"   Not Diabetic (0): {target_counts[0]} ({target_counts[0]/len(self.df)*100:.2f}%)")
        print(f"   Diabetic (1): {target_counts[1]} ({target_counts[1]/len(self.df)*100:.2f}%)")
        
        # Create visualizations
        self._create_exploration_plots()
    
    def _create_exploration_plots(self):
        """Create beautiful exploration visualizations"""
        print("\n📊 Generating visualizations...")
        
        # Figure 1: Distribution plots
        fig, axes = plt.subplots(3, 3, figsize=(16, 12))
        fig.suptitle('🔬 Feature Distributions by Diabetes Outcome', 
                     fontsize=18, fontweight='bold', y=0.995)
        
        features = self.df.columns[:-1]
        for idx, feature in enumerate(features):
            row, col = idx // 3, idx % 3
            ax = axes[row, col]
            
            # Histogram with KDE
            self.df[self.df['Outcome']==0][feature].hist(ax=ax, alpha=0.6, 
                                                          label='Not Diabetic', 
                                                          bins=20, color='#2ecc71', edgecolor='black')
            self.df[self.df['Outcome']==1][feature].hist(ax=ax, alpha=0.6, 
                                                          label='Diabetic', 
                                                          bins=20, color='#e74c3c', edgecolor='black')
            ax.set_xlabel(feature, fontweight='bold')
            ax.set_ylabel('Frequency', fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/feature_distributions.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: feature_distributions.png")
        
        # Figure 2: Correlation heatmap
        plt.figure(figsize=(12, 10))
        correlation = self.df.corr()
        mask = np.triu(np.ones_like(correlation, dtype=bool))
        sns.heatmap(correlation, mask=mask, annot=True, fmt='.2f', 
                   cmap='RdYlGn', center=0, square=True, linewidths=1,
                   cbar_kws={"shrink": 0.8})
        plt.title('🔥 Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: correlation_heatmap.png")
        
        # Figure 3: Box plots
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        fig.suptitle('📦 Feature Box Plots by Diabetes Outcome', 
                     fontsize=18, fontweight='bold', y=0.995)
        
        for idx, feature in enumerate(features):
            row, col = idx // 4, idx % 4
            ax = axes[row, col] if idx < 8 else axes[1, 3]
            
            data_to_plot = [self.df[self.df['Outcome']==0][feature].dropna(),
                           self.df[self.df['Outcome']==1][feature].dropna()]
            
            bp = ax.boxplot(data_to_plot, labels=['Not Diabetic', 'Diabetic'],
                           patch_artist=True, showmeans=True)
            
            bp['boxes'][0].set_facecolor('#2ecc71')
            bp['boxes'][1].set_facecolor('#e74c3c')
            
            ax.set_ylabel(feature, fontweight='bold')
            ax.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/feature_boxplots.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: feature_boxplots.png")
        plt.close('all')
    
    def preprocess_data(self):
        """Preprocess the data for modeling"""
        print("\n" + "="*70)
        print("🔧 DATA PREPROCESSING")
        print("="*70)
        
        # Handle zero values (replace with median for each group)
        print("\n1️⃣ Handling missing values (zeros)...")
        df_processed = self.df.copy()
        
        zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        for col in zero_cols:
            df_processed.loc[df_processed[col] == 0, col] = np.nan
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"   ✅ {col}: Replaced zeros with median ({median_val:.2f})")
        
        # Split features and target
        X = df_processed.drop('Outcome', axis=1)
        y = df_processed['Outcome']
        self.feature_names = list(X.columns)
        
        # Train-test split
        print("\n2️⃣ Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"   Training set: {X_train.shape[0]} samples")
        print(f"   Test set: {X_test.shape[0]} samples")
        
        # Scale features
        print("\n3️⃣ Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        print("   ✅ Features normalized using StandardScaler")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train multiple classification models"""
        print("\n" + "="*70)
        print("🤖 MODEL TRAINING")
        print("="*70)
        
        # Define models
        models_to_train = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42)
        }
        
        results = []
        
        for name, model in models_to_train.items():
            print(f"\n🔄 Training {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            
            # Store results
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc,
                'CV Mean': cv_scores.mean(),
                'CV Std': cv_scores.std()
            })
            
            # Store model
            self.models[name] = {
                'model': model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'metrics': results[-1]
            }
            
            print(f"   ✅ Accuracy: {accuracy:.4f}")
            print(f"   ✅ ROC-AUC: {roc_auc:.4f}")
        
        # Results table
        results_df = pd.DataFrame(results)
        print("\n" + "="*70)
        print("📊 MODEL COMPARISON")
        print("="*70)
        print(results_df.to_string(index=False))
        
        # Select best model
        best_idx = results_df['ROC-AUC'].idxmax()
        self.best_model_name = results_df.loc[best_idx, 'Model']
        self.best_model = self.models[self.best_model_name]['model']
        
        print(f"\n🏆 Best Model: {self.best_model_name}")
        print(f"   ROC-AUC Score: {results_df.loc[best_idx, 'ROC-AUC']:.4f}")
        
        return y_test, results_df
    
    def visualize_results(self, y_test):
        """Create comprehensive result visualizations"""
        print("\n" + "="*70)
        print("📈 GENERATING RESULT VISUALIZATIONS")
        print("="*70)
        
        # Figure 1: Model Comparison
        self._plot_model_comparison()
        
        # Figure 2: ROC Curves (All Models)
        self._plot_roc_curves(y_test)
        
        # Figure 3: Confusion Matrix (Best Model)
        self._plot_confusion_matrix(y_test)
        
        # Figure 4: Feature Importance
        self._plot_feature_importance()
        
        print("\n✅ All visualizations generated successfully!")
    
    def _plot_model_comparison(self):
        """Plot model performance comparison"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Prepare data
        model_names = list(self.models.keys())
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        # Plot 1: Grouped bar chart
        x = np.arange(len(model_names))
        width = 0.15
        
        for i, metric in enumerate(metrics_to_plot):
            values = [self.models[name]['metrics'][metric] for name in model_names]
            axes[0].bar(x + i*width, values, width, label=metric, alpha=0.8)
        
        axes[0].set_xlabel('Models', fontweight='bold', fontsize=12)
        axes[0].set_ylabel('Score', fontweight='bold', fontsize=12)
        axes[0].set_title('📊 Model Performance Comparison', fontweight='bold', fontsize=14)
        axes[0].set_xticks(x + width * 2)
        axes[0].set_xticklabels(model_names, rotation=15, ha='right')
        axes[0].legend(loc='lower right')
        axes[0].grid(alpha=0.3, axis='y')
        axes[0].set_ylim([0.6, 1.0])
        
        # Plot 2: Heatmap
        metrics_matrix = []
        for name in model_names:
            metrics_matrix.append([
                self.models[name]['metrics']['Accuracy'],
                self.models[name]['metrics']['Precision'],
                self.models[name]['metrics']['Recall'],
                self.models[name]['metrics']['F1-Score'],
                self.models[name]['metrics']['ROC-AUC']
            ])
        
        sns.heatmap(np.array(metrics_matrix).T, annot=True, fmt='.3f', 
                   xticklabels=model_names, yticklabels=metrics_to_plot,
                   cmap='YlGnBu', ax=axes[1], cbar_kws={"shrink": 0.8})
        axes[1].set_title('🔥 Performance Heatmap', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/model_comparison.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: model_comparison.png")
        plt.close()
    
    def _plot_roc_curves(self, y_test):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(12, 8))
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
        
        for idx, (name, model_data) in enumerate(self.models.items()):
            y_pred_proba = model_data['y_pred_proba']
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            plt.plot(fpr, tpr, color=colors[idx], lw=3, 
                    label=f'{name} (AUC = {auc_score:.4f})',
                    marker='o', markersize=4, markevery=10)
        
        # Diagonal line
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier (AUC = 0.5000)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontweight='bold', fontsize=12)
        plt.ylabel('True Positive Rate', fontweight='bold', fontsize=12)
        plt.title('📈 ROC Curves - All Models', fontweight='bold', fontsize=16, pad=20)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/roc_curves.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: roc_curves.png")
        plt.close()
    
    def _plot_confusion_matrix(self, y_test):
        """Plot confusion matrix for best model"""
        y_pred = self.models[self.best_model_name]['y_pred']
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   square=True, linewidths=2, cbar_kws={"shrink": 0.8})
        
        plt.title(f'🎯 Confusion Matrix - {self.best_model_name}', 
                 fontweight='bold', fontsize=16, pad=20)
        plt.ylabel('True Label', fontweight='bold', fontsize=12)
        plt.xlabel('Predicted Label', fontweight='bold', fontsize=12)
        
        # Add labels
        plt.gca().set_xticklabels(['Not Diabetic', 'Diabetic'])
        plt.gca().set_yticklabels(['Not Diabetic', 'Diabetic'])
        
        # Add percentages
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                percentage = cm[i, j] / total * 100
                plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                        ha='center', va='center', fontsize=10, color='red')
        
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: confusion_matrix.png")
        plt.close()
    
    def _plot_feature_importance(self):
        """Plot feature importance for tree-based models"""
        # Get feature importance from Random Forest
        rf_model = self.models['Random Forest']['model']
        
        # Feature importance
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 8))
        
        # Bar plot
        colors = plt.cm.RdYlGn(np.linspace(0.4, 0.8, len(self.feature_names)))
        bars = plt.barh(range(len(self.feature_names)), 
                       importances[indices], 
                       color=colors, edgecolor='black', linewidth=1.5)
        
        plt.yticks(range(len(self.feature_names)), 
                  [self.feature_names[i] for i in indices])
        plt.xlabel('Importance Score', fontweight='bold', fontsize=12)
        plt.title('🔑 Key Medical Factors Contributing to Diabetes Prediction\n(Random Forest Feature Importance)', 
                 fontweight='bold', fontsize=14, pad=20)
        plt.grid(alpha=0.3, axis='x')
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.4f}', 
                    ha='left', va='center', fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('c:/project/hackabot/feature_importance.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: feature_importance.png")
        plt.close()
    
    def generate_report(self, results_df):
        """Generate a comprehensive text report"""
        print("\n" + "="*70)
        print("📝 GENERATING COMPREHENSIVE REPORT")
        print("="*70)
        
        report = []
        report.append("="*80)
        report.append("🏥 EARLY DIAGNOSIS HELPER - DIABETES RISK PREDICTION")
        report.append("="*80)
        report.append("")
        report.append("📋 PROBLEM STATEMENT:")
        report.append("-" * 80)
        report.append("Build a classification model to predict whether a patient is likely")
        report.append("diabetic using features such as Age, BMI, Glucose level, Blood pressure,")
        report.append("Insulin, and Number of pregnancies.")
        report.append("")
        report.append("🎯 GOAL: Predict - Diabetic / Not Diabetic")
        report.append("")
        
        report.append("="*80)
        report.append("📊 DATASET INFORMATION")
        report.append("="*80)
        report.append(f"Dataset: Pima Indians Diabetes Dataset")
        report.append(f"Total Samples: {len(self.df)}")
        report.append(f"Features: {len(self.feature_names)}")
        report.append(f"Feature List: {', '.join(self.feature_names)}")
        report.append("")
        
        report.append("="*80)
        report.append("🤖 MODEL PERFORMANCE SUMMARY")
        report.append("="*80)
        report.append(results_df.to_string(index=False))
        report.append("")
        
        report.append("="*80)
        report.append("🏆 BEST MODEL DETAILS")
        report.append("="*80)
        best_metrics = self.models[self.best_model_name]['metrics']
        report.append(f"Model: {self.best_model_name}")
        report.append(f"Accuracy: {best_metrics['Accuracy']:.4f} ({best_metrics['Accuracy']*100:.2f}%)")
        report.append(f"Precision: {best_metrics['Precision']:.4f}")
        report.append(f"Recall: {best_metrics['Recall']:.4f}")
        report.append(f"F1-Score: {best_metrics['F1-Score']:.4f}")
        report.append(f"ROC-AUC Score: {best_metrics['ROC-AUC']:.4f}")
        report.append(f"Cross-Validation Mean: {best_metrics['CV Mean']:.4f} (+/- {best_metrics['CV Std']:.4f})")
        report.append("")
        
        report.append("="*80)
        report.append("🔑 KEY MEDICAL FACTORS (Feature Importance)")
        report.append("="*80)
        rf_model = self.models['Random Forest']['model']
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        report.append("\nRanked by contribution to prediction:")
        for i, idx in enumerate(indices, 1):
            report.append(f"{i}. {self.feature_names[idx]}: {importances[idx]:.4f} ({importances[idx]*100:.2f}%)")
        report.append("")
        
        report.append("="*80)
        report.append("📈 VISUALIZATIONS GENERATED")
        report.append("="*80)
        report.append("✅ feature_distributions.png - Feature distributions by outcome")
        report.append("✅ correlation_heatmap.png - Feature correlation analysis")
        report.append("✅ feature_boxplots.png - Box plots for outlier detection")
        report.append("✅ model_comparison.png - Model performance comparison")
        report.append("✅ roc_curves.png - ROC curves for all models")
        report.append("✅ confusion_matrix.png - Confusion matrix (best model)")
        report.append("✅ feature_importance.png - Key medical factors analysis")
        report.append("")
        
        report.append("="*80)
        report.append("💡 INSIGHTS & RECOMMENDATIONS")
        report.append("="*80)
        
        # Top 3 features
        top_features = [self.feature_names[i] for i in indices[:3]]
        report.append(f"\n🔍 Top 3 Predictive Features:")
        for i, feat in enumerate(top_features, 1):
            idx = indices[i-1]
            report.append(f"   {i}. {feat} ({importances[idx]*100:.2f}% importance)")
        
        report.append(f"\n🎯 Model Performance:")
        report.append(f"   - The {self.best_model_name} achieved the best performance")
        report.append(f"   - ROC-AUC of {best_metrics['ROC-AUC']:.4f} indicates excellent discrimination")
        report.append(f"   - Accuracy of {best_metrics['Accuracy']*100:.2f}% on test data")
        
        report.append(f"\n📋 Clinical Implications:")
        report.append(f"   - Early identification of high-risk patients")
        report.append(f"   - Focus on key factors: {', '.join(top_features)}")
        report.append(f"   - Can help reduce diagnosis delays and save lives")
        
        report.append("")
        report.append("="*80)
        report.append("✅ ANALYSIS COMPLETE!")
        report.append("="*80)
        
        # Save report
        report_text = '\n'.join(report)
        with open('c:/project/hackabot/diabetes_prediction_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print("\n📄 Report saved to: diabetes_prediction_report.txt")


def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("     EARLY DIAGNOSIS HELPER - DIABETES RISK PREDICTION")
    print("="*70 + "\n")
    
    # Initialize predictor
    predictor = DiabetesPredictor()
    
    # Load data
    if not predictor.load_data():
        return
    
    # Explore data
    predictor.explore_data()
    
    # Preprocess data
    X_train, X_test, y_train, y_test = predictor.preprocess_data()
    
    # Train models
    y_test, results_df = predictor.train_models(X_train, X_test, y_train, y_test)
    
    # Visualize results
    predictor.visualize_results(y_test)
    
    # Generate report
    predictor.generate_report(results_df)
    
    print("\n" + "="*70)
    print("🎉 SUCCESS! All analyses complete.")
    print("="*70)
    print("\n📁 Generated Files:")
    print("   1. feature_distributions.png")
    print("   2. correlation_heatmap.png")
    print("   3. feature_boxplots.png")
    print("   4. model_comparison.png")
    print("   5. roc_curves.png")
    print("   6. confusion_matrix.png")
    print("   7. feature_importance.png")
    print("   8. diabetes_prediction_report.txt")
    print("\n✨ Ready for presentation!\n")


if __name__ == "__main__":
    main()
