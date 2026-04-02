"""
Breast Cancer Prediction - Streamlit Web Application
A Decision Support System using Random Forest and SVM
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.datasets import load_breast_cancer

# ─── Configuration ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

# ─── Page Setup ───
st.set_page_config(
    page_title="Breast Cancer Prediction System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Load Models ───
@st.cache_resource
def load_models():
    rf = joblib.load(os.path.join(MODELS_DIR, "rf_model.pkl"))
    svm = joblib.load(os.path.join(MODELS_DIR, "svm_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    return rf, svm, scaler

try:
    rf_model, svm_model, scaler = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"⚠️ Models not found. Run `python breast_cancer_ml.py` first.\n\nError: {e}")

# ─── Sidebar Navigation ───
st.sidebar.title("🔬 Navigation")
page = st.sidebar.radio("Go to:", ["🏠 Home", "🔮 Prediction", "📊 Results", "ℹ️ About"])

# Load dataset info
data = load_breast_cancer()

# ════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════
if page == "🏠 Home":
    st.title("🔬 Breast Cancer Prediction System")
    st.markdown("### A Machine Learning-Based Decision Support System")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Dataset Size", "569 samples")
    with col2:
        st.metric("Features", "30 numerical")
    with col3:
        st.metric("Models", "RF + SVM")
    
    st.markdown("---")
    
    st.markdown("""
    #### About This System
    
    This application uses two machine learning algorithms to predict whether a breast tumor 
    is **Malignant** (cancerous) or **Benign** (non-cancerous) based on cell nuclei characteristics 
    extracted from digitized images of fine needle aspirate (FNA) biopsies.
    
    **Algorithms Used:**
    - 🌲 **Random Forest** — An ensemble method using multiple decision trees
    - 📐 **Support Vector Machine (SVM)** — Uses RBF kernel for non-linear classification
    
    #### System Workflow
    ```
    Input Features → StandardScaler → Trained Models → Prediction + Confidence
    ```
    """)
    
    st.markdown("---")
    
    st.warning("""
    ⚠️ **Medical Disclaimer**
    
    This system is designed as a decision-support tool to assist medical professionals 
    and does not replace clinical judgment. It should not be used as a standalone diagnostic 
    device. Always consult a qualified healthcare provider for medical advice.
    """)

# ════════════════════════════════════════
# PAGE: PREDICTION
# ════════════════════════════════════════
elif page == "🔮 Prediction":
    st.title("🔮 Tumor Prediction")
    st.markdown("Enter the tumor characteristics below to get predictions from both models.")
    
    if not models_loaded:
        st.stop()
    
    st.markdown("---")
    
    # Feature inputs - using the 10 most important features
    feature_info = {
        'mean radius': (6.0, 28.0, 14.0, "Mean of distances from center to points on the perimeter"),
        'mean texture': (9.0, 40.0, 19.0, "Standard deviation of gray-scale values"),
        'mean perimeter': (40.0, 190.0, 92.0, "Mean perimeter of the cell nucleus"),
        'mean area': (140.0, 2500.0, 655.0, "Mean area of the cell nucleus"),
        'mean smoothness': (0.05, 0.16, 0.10, "Local variation in radius lengths"),
        'mean compactness': (0.02, 0.35, 0.10, "Perimeter² / area - 1.0"),
        'mean concavity': (0.0, 0.43, 0.09, "Severity of concave portions of the contour"),
        'mean concave points': (0.0, 0.20, 0.05, "Number of concave portions of the contour"),
        'mean symmetry': (0.10, 0.30, 0.18, "Symmetry of the cell nucleus"),
        'mean fractal dimension': (0.05, 0.10, 0.06, "Coastline approximation - 1"),
    }
    
    st.markdown("#### Input Features")
    
    col1, col2 = st.columns(2)
    input_values = {}
    
    for i, (feat, (min_v, max_v, default, desc)) in enumerate(feature_info.items()):
        with col1 if i % 2 == 0 else col2:
            input_values[feat] = st.number_input(
                f"{feat}", min_value=min_v, max_value=max_v, value=default,
                help=desc, format="%.4f"
            )
    
    st.markdown("---")
    
    # Use sample defaults for remaining features
    use_defaults = st.checkbox("Use dataset median for remaining 20 features", value=True)
    
    if st.button("🔍 Predict", type="primary", use_container_width=True):
        # Build full 30-feature input
        df_data = pd.DataFrame(data.data, columns=data.feature_names)
        medians = df_data.median()
        
        full_input = medians.copy()
        for feat, val in input_values.items():
            full_input[feat] = val
        
        input_array = full_input.values.reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        
        # Predictions
        rf_pred = rf_model.predict(input_scaled)[0]
        rf_prob = rf_model.predict_proba(input_scaled)[0]
        svm_pred = svm_model.predict(input_scaled)[0]
        svm_prob = svm_model.predict_proba(input_scaled)[0]
        
        st.markdown("### 📋 Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🌲 Random Forest")
            diagnosis = "✅ Benign" if rf_pred == 1 else "🔴 Malignant"
            st.markdown(f"**Prediction:** {diagnosis}")
            confidence = max(rf_prob) * 100
            st.progress(confidence / 100)
            st.markdown(f"**Confidence:** {confidence:.1f}%")
            st.markdown(f"- Malignant probability: {rf_prob[0]:.4f}")
            st.markdown(f"- Benign probability: {rf_prob[1]:.4f}")
        
        with col2:
            st.markdown("#### 📐 SVM")
            diagnosis = "✅ Benign" if svm_pred == 1 else "🔴 Malignant"
            st.markdown(f"**Prediction:** {diagnosis}")
            confidence = max(svm_prob) * 100
            st.progress(confidence / 100)
            st.markdown(f"**Confidence:** {confidence:.1f}%")
            st.markdown(f"- Malignant probability: {svm_prob[0]:.4f}")
            st.markdown(f"- Benign probability: {svm_prob[1]:.4f}")
        
        # Agreement check
        if rf_pred == svm_pred:
            st.success("✅ Both models agree on the prediction.")
        else:
            st.warning("⚠️ Models disagree — consult a medical professional for further evaluation.")

# ════════════════════════════════════════
# PAGE: RESULTS
# ════════════════════════════════════════
elif page == "📊 Results":
    st.title("📊 Model Evaluation Results")
    
    # Metrics table
    st.markdown("### Performance Metrics")
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        'Random Forest': ['94.74%', '95.83%', '95.83%', '95.83%', '0.9937'],
        'SVM': ['96.49%', '98.57%', '95.83%', '97.18%', '0.9940'],
    }
    st.table(pd.DataFrame(metrics_data).set_index('Metric'))
    
    # Charts
    charts = [
        ("Confusion Matrices", "confusion_matrices.png"),
        ("ROC Curves", "roc_curves.png"),
        ("Performance Comparison", "comparison_bar_chart.png"),
        ("Feature Importance (Random Forest)", "feature_importance.png"),
        ("Learning Curves", "learning_curves.png"),
        ("Precision-Recall Curves", "precision_recall_curves.png"),
    ]
    
    for title, filename in charts:
        path = os.path.join(CHARTS_DIR, filename)
        if os.path.exists(path):
            st.markdown(f"### {title}")
            st.image(path, use_column_width=True)
        else:
            st.warning(f"Chart not found: {filename}. Run breast_cancer_ml.py first.")

# ════════════════════════════════════════
# PAGE: ABOUT
# ════════════════════════════════════════
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    
    st.markdown("""
    ### Dataset: Wisconsin Breast Cancer (Diagnostic)
    
    The dataset contains **569 samples** with **30 numerical features** computed from digitized 
    images of fine needle aspirate (FNA) of breast masses. Features describe characteristics 
    of cell nuclei present in the image.
    
    **Feature Categories (10 base features × 3 statistics = 30 total):**
    - **Mean, Standard Error, and Worst** values for:
      - Radius, Texture, Perimeter, Area, Smoothness
      - Compactness, Concavity, Concave Points, Symmetry, Fractal Dimension
    
    ---
    
    ### Algorithms
    
    #### 🌲 Random Forest
    An ensemble learning method that constructs multiple decision trees during training 
    and outputs the mode of their predictions. Key advantages:
    - Handles high-dimensional data well
    - Provides feature importance rankings
    - Resistant to overfitting
    - No feature scaling required (though we scale for consistency)
    
    #### 📐 Support Vector Machine (SVM)
    A supervised learning model that finds the optimal hyperplane separating classes. 
    With the **RBF (Radial Basis Function) kernel**, it can handle non-linear boundaries:
    - Maps data to higher-dimensional space
    - Maximizes margin between classes
    - Requires feature scaling for optimal performance
    - Controlled by C (regularization) and gamma (kernel coefficient)
    
    ---
    
    ### Methodology
    1. Data loaded from scikit-learn's built-in dataset
    2. Features scaled using StandardScaler
    3. 80/20 train-test split with stratification
    4. Hyperparameter tuning via GridSearchCV (5-fold CV)
    5. Comprehensive evaluation with multiple metrics
    6. Models saved for deployment in this web application
    
    ---
    
    ### References
    - Scikit-learn: Machine Learning in Python (Pedregosa et al., 2011)
    - UCI Machine Learning Repository: Breast Cancer Wisconsin Dataset
    - Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.
    - Cortes, C. & Vapnik, V. (1995). Support-Vector Networks. Machine Learning, 20(3), 273-297.
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("*Built with Streamlit & scikit-learn*")
st.sidebar.markdown("*© 2025 Final Year Project*")
