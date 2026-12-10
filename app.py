import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import imblearn
# Set page layout and configuration
st.set_page_config(
    page_title="ML Facility Suitability Classifier",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Mapping table of frontend feature names to exact training DataFrame column names
FEATURE_MAPPING = {
    'Bulk Density': 'Bulk_mean',
    'Coarse Fragments': 'Coarse_mean',
    'Sand': 'Sand_mean',
    'Clay': 'Clay_mean',
    'Mean Wind Speed': 'WindSpeed_mean',
    'Terrain Ruggedness Index': 'TRI_mean',
    'Elevation mean': 'Elevation_mean'
}

FEATURE_ORDER = [
    'WindSpeed_mean',
    'Bulk_mean',
    'Clay_mean',
    'Coarse_mean',
    'Sand_mean',
    'Silt_mean',
    'Elevation_mean',
    'TRI_mean'
]

VALIDATION_LIMITS = {
    'Bulk Density': (0.0, 174.0),
    'Coarse Fragments': (0.0, 588.0),
    'Sand': (0.0, 799.0),
    'Clay': (0.0, 799.0),
    'Mean Wind Speed': (0.0, 15.0),
    'Terrain Ruggedness Index': (0.0, 200.0),
    'Elevation mean': (0.0, 2500.0)
}

@st.cache_resource
def load_model():
    model_path = 'SVM.joblib'
    if not os.path.exists(model_path):
        return None, f"Model file '{model_path}' not found. Please ensure it is placed in the root directory."
    try:
        model = joblib.load(model_path)
        return model, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

# Initialize model loading
model, model_error = load_model()

# Page Title and Navigation
st.sidebar.title("Navigation Menu")
page = st.sidebar.radio("Go to:", ["Individual Prediction", "Dataset Classification"])

if model_error:
    st.error(model_error)
    st.info("💡 Put the 'SVM.joblib' file in the same directory as this app.py file to enable predictions.")

# -------------------------------------------------------------------------
# Page 1: Individual Prediction
# -------------------------------------------------------------------------
if page == "Individual Prediction":
    st.title("🌍 Individual Suitability Prediction")
    st.markdown("Adjust the environmental features below to obtain an instant prediction.")
    
    st.subheader("Input Features")
    col1, col2 = st.columns(2)
    
    with col1:
        bulk = st.slider("Bulk Density", 0.0, 174.0, 130.0, step=0.1, help="Range: 0 - 174")
        coarse = st.slider("Coarse Fragments", 0.0, 588.0, 100.0, step=1.0, help="Range: 0 - 588")
        sand = st.slider("Sand", 0.0, 799.0, 500.0, step=1.0, help="Range: 0 - 799")
        clay = st.slider("Clay", 0.0, 799.0, 200.0, step=1.0, help="Range: 0 - 799")

    with col2:
        wind = st.slider("Mean Wind Speed", 0.0, 15.0, 8.5, step=0.1, help="Range: 0 - 15")
        tri = st.slider("Terrain Ruggedness Index", 0.0, 200.0, 15.0, step=0.1, help="Range: 0 - 200")
        elev = st.slider("Elevation mean", 0.0, 2500.0, 400.0, step=1.0, help="Range: 0 - 2500")
        
    # Sync numeric inputs inside an expander for keyboard editing
    with st.expander("⌨️ Edit Values Manually via Keyboard", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        bulk = c1.number_input("Bulk Density Input", value=bulk, min_value=0.0, max_value=174.0)
        coarse = c2.number_input("Coarse Fragments Input", value=coarse, min_value=0.0, max_value=588.0)
        sand = c3.number_input("Sand Input", value=sand, min_value=0.0, max_value=799.0)
        clay = c4.number_input("Clay Input", value=clay, min_value=0.0, max_value=799.0)
        
        c5, c6, c7 = st.columns(3)
        wind = c5.number_input("Wind Speed Input", value=wind, min_value=0.0, max_value=15.0)
        tri = c6.number_input("TRI Input", value=tri, min_value=0.0, max_value=200.0)
        elev = c7.number_input("Elevation Input", value=elev, min_value=0.0, max_value=2500.0)

    if st.button("🔮 Predict", type="primary"):
        if model is None:
            st.error("Cannot perform prediction. Model is not loaded properly.")
        else:
            # Precompute Silt_mean using training constraints (Sand + Clay + Silt usually sum to constant, or simply use placeholder)
            # In our dataset: Silt_mean is standard column. Let us calculate Silt as remaining proportion or set a default.
            # Silt_mean will be assigned as 1000 - sand - clay (or just standard 150)
            silt = max(0.0, 1000.0 - sand - clay)
            
            # Construct features dictionary in order
            input_dict = {
                'WindSpeed_mean': [wind],
                'Bulk_mean': [bulk],
                'Clay_mean': [clay],
                'Coarse_mean': [coarse],
                'Sand_mean': [sand],
                'Silt_mean': [silt],
                'Elevation_mean': [elev],
                'TRI_mean': [tri]
            }
            
            df_single = pd.DataFrame(input_dict)[FEATURE_ORDER]
            
            try:
                pred = model.predict(df_single)[0]
                # Map representation: 1 is Yes, 0 is No (or custom mapping check)
                label = "YES" if pred == 1 else "NO"
                
                if label == "YES":
                    st.success("🎉 Prediction: YES (Suitable)")
                else:
                    st.error("❌ Prediction: NO (Not Suitable)")
            except Exception as e:
                st.error(f"Inference error: {str(e)}")

# -------------------------------------------------------------------------
# Page 2: Dataset Classification
# -------------------------------------------------------------------------
else:
    st.title("📊 Dataset Classification & Validation")
    st.markdown("Upload a dataset containing environmental features to classify them in bulk.")
    
    # Structure Explanation
    with st.expander("📋 View Required Dataset Format & Instructions"):
        st.write("The uploaded CSV or Excel file must contain these exact 7 columns:")
        dummy_data = pd.DataFrame([{
            'Bulk Density': 130.0,
            'Coarse Fragments': 100.0,
            'Sand': 500.0,
            'Clay': 200.0,
            'Mean Wind Speed': 8.5,
            'Terrain Ruggedness Index': 15.0,
            'Elevation mean': 400.0
        }])
        st.dataframe(dummy_data)
        
        # Downloadable Template
        template_csv = dummy_data.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download CSV Template",
            data=template_csv,
            file_name="template.csv",
            mime="text/csv"
        )

    uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_raw = pd.read_csv(uploaded_file)
            else:
                df_raw = pd.read_excel(uploaded_file)
            
            st.subheader("Uploaded Dataset Preview")
            st.dataframe(df_raw.head())
            
            # Validate Columns presence
            missing_cols = [c for c in VALIDATION_LIMITS.keys() if c not in df_raw.columns]
            if missing_cols:
                st.error(f"❌ Missing required columns: {missing_cols}")
            else:
                # Run Validation
                reasons = []
                valid_mask = pd.Series(True, index=df_raw.index)
                
                for idx, row in df_raw.iterrows():
                    row_errors = []
                    for col, (low, high) in VALIDATION_LIMITS.items():
                        val = row[col]
                        if pd.isna(val):
                            row_errors.append(f"{col} is missing")
                        elif not isinstance(val, (int, float, np.number)):
                            row_errors.append(f"{col} is non-numeric")
                        elif val < low or val > high:
                            row_errors.append(f"{col} ({val}) out of bounds [{low}, {high}]")
                    
                    if row_errors:
                        valid_mask.loc[idx] = False
                        reasons.append(", ".join(row_errors))
                    else:
                        reasons.append("Valid")
                        
                df_validated = df_raw.copy()
                df_validated['ValidationStatus'] = ["Valid" if m else "Invalid" for m in valid_mask]
                df_validated['ValidationDetails'] = reasons
                
                total_obs = len(df_raw)
                valid_count = int(valid_mask.sum())
                invalid_count = total_obs - valid_count
                invalid_pct = (invalid_count / total_obs) * 100
                
                st.subheader("Validation Summary")
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Total Observations", total_obs)
                col_b.metric("Valid Observations", valid_count)
                col_c.metric("Invalid Observations", f"{invalid_count} ({invalid_pct:.1f}%)")
                
                if invalid_count > 0:
                    st.warning("⚠️ Some rows are invalid and will be excluded from classification.")
                    st.dataframe(df_validated[df_validated['ValidationStatus'] == "Invalid"][['ValidationDetails'] + list(VALIDATION_LIMITS.keys())])
                
                if valid_count == 0:
                    st.error("❌ No valid observations found. Classification cannot run.")
                else:
                    if st.button("🚀 Run Classification", type="primary"):
                        if model is None:
                            st.error("Model is not loaded. Please upload SVM.joblib.")
                        else:
                            # Process predictions for valid rows
                            df_valid_only = df_raw[valid_mask].copy()
                            
                            # Map to model columns & inject default Silt
                            df_model_input = pd.DataFrame(index=df_valid_only.index)
                            for ui_col, model_col in FEATURE_MAPPING.items():
                                df_model_input[model_col] = df_valid_only[ui_col]
                            
                            # Assume Silt_mean as calculated or constant 150
                            df_model_input['Silt_mean'] = 1000.0 - df_model_input['Sand_mean'] - df_model_input['Clay_mean']
                            df_model_input['Silt_mean'] = df_model_input['Silt_mean'].clip(lower=0.0)
                            
                            # Reorder features
                            df_model_input = df_model_input[FEATURE_ORDER]
                            
                            # Batch Inference
                            preds = model.predict(df_model_input)
                            pred_labels = ["YES" if p == 1 else "NO" for p in preds]
                            
                            # Create final display frame
                            df_final = df_raw.copy()
                            df_final['Prediction'] = "Invalid – Excluded"
                            df_final.loc[valid_mask, 'Prediction'] = pred_labels
                            
                            yes_count = pred_labels.count("YES")
                            no_count = pred_labels.count("NO")
                            yes_pct = (yes_count / valid_count) * 100
                            no_pct = (no_count / valid_count) * 100
                            
                            st.success("✨ Classification complete!")
                            
                            # Statistics Dashboard
                            st.subheader("Classification Statistics")
                            m1, m2 = st.columns(2)
                            m1.metric("Prediction YES (Suitable) %", f"{yes_pct:.1f}%", f"{yes_count} entries")
                            m2.metric("Prediction NO (Not Suitable) %", f"{no_pct:.1f}%", f"{no_count} entries")
                            
                            # Donut chart
                            fig = px.pie(
                                names=["YES", "NO"],
                                values=[yes_count, no_count],
                                color=["YES", "NO"],
                                color_discrete_map={"YES": "#2ec4b6", "NO": "#e71d36"},
                                hole=0.4,
                                title="Classification Distribution"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            st.subheader("Classified Dataset Preview")
                            st.dataframe(df_final.head(10))
                            
                            # Download Button
                            final_csv = df_final.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Download Classified Dataset (CSV)",
                                data=final_csv,
                                file_name="classified_results.csv",
                                mime="text/csv"
                            )
        except Exception as e:
            st.error(f"An error occurred while parsing the dataset: {str(e)}")
