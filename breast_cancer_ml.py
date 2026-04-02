"""
Breast Cancer Prediction using Random Forest and SVM
Complete ML Pipeline: Data Loading, Preprocessing, Training, Evaluation, Visualization
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report,
                             precision_recall_curve, average_precision_score)

# ─── Configuration ───
RANDOM_STATE = 42
TEST_SIZE = 0.2
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
COLORS = {'RF': '#2196F3', 'SVM': '#FF5722'}

print("=" * 60)
print("  Breast Cancer Prediction - ML Pipeline")
print("=" * 60)

# ─── 1. Load Dataset ───
print("\n[1/6] Loading dataset...")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
df['diagnosis'] = df['target'].map({0: 'Malignant', 1: 'Benign'})

print(f"  Samples: {len(df)}")
print(f"  Features: {len(data.feature_names)}")
print(f"  Classes: Malignant={sum(df['target']==0)}, Benign={sum(df['target']==1)}")
print(f"  Missing values: {df.isnull().sum().sum()}")

# ─── 2. Preprocessing ───
print("\n[2/6] Preprocessing...")
X = df[data.feature_names]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

# ─── 3. Train Models with Hyperparameter Tuning ───
print("\n[3/6] Training models with GridSearchCV...")

# Random Forest
rf_params = {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]}
rf_grid = GridSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE),
    rf_params, cv=5, scoring='f1', n_jobs=-1
)
rf_grid.fit(X_train_scaled, y_train)
rf_model = rf_grid.best_estimator_
print(f"  RF Best Params: {rf_grid.best_params_}")
print(f"  RF Best CV F1: {rf_grid.best_score_:.4f}")

# SVM
svm_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1]}
svm_grid = GridSearchCV(
    SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE),
    svm_params, cv=5, scoring='f1', n_jobs=-1
)
svm_grid.fit(X_train_scaled, y_train)
svm_model = svm_grid.best_estimator_
print(f"  SVM Best Params: {svm_grid.best_params_}")
print(f"  SVM Best CV F1: {svm_grid.best_score_:.4f}")

# Save models
joblib.dump(rf_model, os.path.join(MODELS_DIR, "rf_model.pkl"))
joblib.dump(svm_model, os.path.join(MODELS_DIR, "svm_model.pkl"))

# ─── 4. Evaluation ───
print("\n[4/6] Evaluating models...")

results = {}
for name, model in [('Random Forest', rf_model), ('SVM', svm_model)]:
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
    }
    results[name] = metrics
    
    print(f"\n  {name}:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}")

# Save metrics
with open(os.path.join(OUTPUT_DIR, "metrics.json"), 'w') as f:
    json.dump(results, f, indent=2)

# ─── 5. Visualizations ───
print("\n[5/6] Generating visualizations...")

# 5a. Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, model) in zip(axes, [('Random Forest', rf_model), ('SVM', svm_model)]):
    cm = confusion_matrix(y_test, model.predict(X_test_scaled))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
    ax.set_title(f'{name} - Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "confusion_matrices.png"), dpi=150, bbox_inches='tight')
plt.close()

# 5b. ROC Curves
fig, ax = plt.subplots(figsize=(8, 6))
for name, model, color in [('Random Forest', rf_model, COLORS['RF']), ('SVM', svm_model, COLORS['SVM'])]:
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "roc_curves.png"), dpi=150, bbox_inches='tight')
plt.close()

# 5c. Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
metrics_names = list(list(results.values())[0].keys())
x = np.arange(len(metrics_names))
width = 0.35
rf_vals = [results['Random Forest'][m] for m in metrics_names]
svm_vals = [results['SVM'][m] for m in metrics_names]
bars1 = ax.bar(x - width/2, rf_vals, width, label='Random Forest', color=COLORS['RF'], alpha=0.85)
bars2 = ax.bar(x + width/2, svm_vals, width, label='SVM', color=COLORS['SVM'], alpha=0.85)
for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=11)
ax.set_ylim(0.85, 1.02)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "comparison_bar_chart.png"), dpi=150, bbox_inches='tight')
plt.close()

# 5d. Feature Importance (Random Forest)
importances = rf_model.feature_importances_
indices = np.argsort(importances)[-15:]
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(range(len(indices)), importances[indices], color=COLORS['RF'], alpha=0.85)
ax.set_yticks(range(len(indices)))
ax.set_yticklabels([data.feature_names[i] for i in indices], fontsize=10)
ax.set_xlabel('Feature Importance', fontsize=12)
ax.set_title('Random Forest - Top 15 Feature Importances', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "feature_importance.png"), dpi=150, bbox_inches='tight')
plt.close()

# 5e. Learning Curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, model, color) in zip(axes, [('Random Forest', rf_model, COLORS['RF']), ('SVM', svm_model, COLORS['SVM'])]):
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train_scaled, y_train, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='f1'
    )
    ax.plot(train_sizes, train_scores.mean(axis=1), 'o-', color=color, label='Training')
    ax.fill_between(train_sizes, train_scores.mean(axis=1)-train_scores.std(axis=1),
                    train_scores.mean(axis=1)+train_scores.std(axis=1), alpha=0.1, color=color)
    ax.plot(train_sizes, val_scores.mean(axis=1), 's--', color='#4CAF50', label='Validation')
    ax.fill_between(train_sizes, val_scores.mean(axis=1)-val_scores.std(axis=1),
                    val_scores.mean(axis=1)+val_scores.std(axis=1), alpha=0.1, color='#4CAF50')
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('F1 Score')
    ax.set_title(f'{name} - Learning Curve', fontsize=13, fontweight='bold')
    ax.legend()
    ax.set_ylim(0.85, 1.02)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "learning_curves.png"), dpi=150, bbox_inches='tight')
plt.close()

# 5f. Precision-Recall Curves
fig, ax = plt.subplots(figsize=(8, 6))
for name, model, color in [('Random Forest', rf_model, COLORS['RF']), ('SVM', svm_model, COLORS['SVM'])]:
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    ax.plot(recall, precision, color=color, lw=2, label=f'{name} (AP = {ap:.4f})')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "precision_recall_curves.png"), dpi=150, bbox_inches='tight')
plt.close()

# ─── 6. Error Analysis ───
print("\n[6/6] Error analysis...")
for name, model in [('Random Forest', rf_model), ('SVM', svm_model)]:
    y_pred = model.predict(X_test_scaled)
    misclassified = np.where(y_pred != y_test.values)[0]
    print(f"\n  {name}: {len(misclassified)} misclassified samples out of {len(y_test)}")
    for idx in misclassified[:3]:
        actual = 'Malignant' if y_test.values[idx] == 0 else 'Benign'
        predicted = 'Malignant' if y_pred[idx] == 0 else 'Benign'
        print(f"    Sample {idx}: Actual={actual}, Predicted={predicted}")
        print(f"      mean radius={X_test.values[idx][0]:.2f}, mean texture={X_test.values[idx][1]:.2f}, "
              f"mean area={X_test.values[idx][3]:.2f}")

print("\n" + "=" * 60)
print("  Pipeline Complete!")
print(f"  Models saved to: {MODELS_DIR}/")
print(f"  Charts saved to: {CHARTS_DIR}/")
print("=" * 60)
