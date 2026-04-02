# 🔬 Breast Cancer Prediction using Random Forest and SVM

A Machine Learning-Based Decision Support System for classifying breast tumors as Malignant or Benign.

## 📁 Project Structure

```
breast_cancer_project/
├── breast_cancer_ml.py    # ML pipeline (training, evaluation, charts)
├── app.py                 # Streamlit web application
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── metrics.json           # Model evaluation results
├── models/
│   ├── rf_model.pkl       # Trained Random Forest model
│   ├── svm_model.pkl      # Trained SVM model
│   └── scaler.pkl         # StandardScaler
└── charts/
    ├── confusion_matrices.png
    ├── roc_curves.png
    ├── comparison_bar_chart.png
    ├── feature_importance.png
    ├── learning_curves.png
    └── precision_recall_curves.png
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models & Generate Charts
```bash
python breast_cancer_ml.py
```

### 3. Launch Web App
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## 📊 Results Summary

| Metric     | Random Forest | SVM (RBF) |
|------------|--------------|-----------|
| Accuracy   | 94.74%       | 96.49%    |
| Precision  | 95.83%       | 98.57%    |
| Recall     | 95.83%       | 95.83%    |
| F1-Score   | 95.83%       | 97.18%    |
| ROC-AUC    | 0.9937       | 0.9940    |

## ⚠️ Disclaimer

This system is a decision-support tool and does not replace clinical judgment.
Always consult a qualified healthcare provider for medical advice.

## 📚 References

- Wisconsin Breast Cancer Dataset (UCI ML Repository)
- Scikit-learn Documentation
- Breiman, L. (2001). Random Forests
- Cortes & Vapnik (1995). Support-Vector Networks
