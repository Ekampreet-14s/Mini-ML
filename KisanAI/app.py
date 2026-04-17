import streamlit as st
import pickle
import numpy as np
import os
import joblib
import pandas as pd
from streamlit_option_menu import option_menu

import json
import warnings
warnings.filterwarnings('ignore')

# Loading all the models
working_dir = os.path.dirname(os.path.abspath(__file__))
crop_recom_model = pickle.load(open(f'{working_dir}/RF_Crop.sav', 'rb'))
rainfall_model = pickle.load(open(f'{working_dir}/Rainfall_Ridge.sav', 'rb'))
crop_yield_model = joblib.load(open(f'{working_dir}/voting_yield.sav', 'rb'))

# Load yield model feature column list
_yield_feature_cols_path = os.path.join(working_dir, 'yield_feature_columns.json')
with open(_yield_feature_cols_path, 'r') as _f:
    YIELD_FEATURE_COLUMNS = json.load(_f)

def build_yield_input(state, crop, season, pH, rainfall, temperature, area, production):
    row = {col: 0 for col in YIELD_FEATURE_COLUMNS}
    row['pH']          = pH
    row['Rainfall']    = rainfall
    row['Temperature'] = temperature
    row['Area']        = np.log(area) if area > 0 else 0
    row['Production']  = np.log(production) if production > 0 else 0
    s_lower = season.lower().strip()
    if s_lower != 'kharif' and s_lower in row:
        row[s_lower] = 1
    c_lower = crop.lower().strip()
    if c_lower != 'arecanut' and c_lower in row:
        row[c_lower] = 1
    st_lower = state.lower().strip()
    if st_lower != 'andaman and nicobar islands' and st_lower in row:
        row[st_lower] = 1
    return np.array([row[col] for col in YIELD_FEATURE_COLUMNS]).reshape(1, -1)

st.set_page_config(
    page_title="Kisan AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        /* ── Global page background ── */
        html, body,
        [data-testid="stAppViewContainer"],
        [data-testid="stApp"] {
            background-color: #F7F9F4 !important;
            color: #1E2E1A !important;
        }

        /* ── Colourful sidebar ── */
        [data-testid="stSidebar"] {
            background-color: #1B5E20 !important;
            border-right: none !important;
        }
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            color: #FFFFFF !important;
        }
        [data-testid="stSidebarResizer"] {
            background-color: #145214 !important;
        }

        /* ── Main content ── */
        [data-testid="stMain"] {
            background-color: #F7F9F4 !important;
        }

        /* ── Headings ── */
        h1, h2, h3, h4 {
            color: #1E4D1A !important;
            font-weight: 600 !important;
        }

        /* ── Body text ── */
        p, label, .stMarkdown, div[data-testid="stText"] {
            color: #2D3B29 !important;
        }

        /* ── Inputs ── */
        input, textarea,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            background-color: #FFFFFF !important;
            color: #1E2E1A !important;
            border: 1px solid #B5D4A8 !important;
            border-radius: 8px !important;
        }
        input:focus, textarea:focus {
            border-color: #3A7D34 !important;
            box-shadow: 0 0 0 2px rgba(58,125,52,0.15) !important;
        }

        /* ── Selectbox ── */
        [data-testid="stSelectbox"] > div > div {
            background-color: #FFFFFF !important;
            color: #1E2E1A !important;
            border: 1px solid #B5D4A8 !important;
            border-radius: 8px !important;
        }

        /* ── Buttons ── */
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background-color: #3A7D34 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1.4rem !important;
        }
        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background-color: #2E6329 !important;
            color: #FFFFFF !important;
        }

        /* ── Tables ── */
        table {
            background-color: #FFFFFF !important;
            color: #1E2E1A !important;
            border-collapse: collapse !important;
            width: 100% !important;
        }
        thead th {
            background-color: #3A7D34 !important;
            color: #FFFFFF !important;
            padding: 8px 14px !important;
            text-align: left !important;
        }
        tbody tr:nth-child(even) { background-color: #F0F7EE !important; }
        tbody tr:hover            { background-color: #DFF0D8 !important; }
        td {
            padding: 7px 14px !important;
            border-bottom: 1px solid #D6E8CE !important;
        }

        /* ── Expander ── */
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D6E8CE !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary {
            color: #2D4A27 !important;
            font-weight: 500 !important;
        }

        /* ── Misc ── */
        hr { border-color: #C8DFC2 !important; }
        .stCaption, small, [data-testid="stCaptionContainer"] {
            color: #5A7A53 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="
            text-align:center;
            padding:20px 12px 14px 12px;
            border-bottom:1px solid rgba(255,255,255,0.18);
            margin-bottom:6px;
        ">
            <div style="
                background:#2E7D32;
                width:60px; height:60px;
                border-radius:50%;
                display:inline-flex;
                align-items:center;
                justify-content:center;
                border:2px solid rgba(255,255,255,0.28);
                margin-bottom:8px;
            ">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none"
                     xmlns="http://www.w3.org/2000/svg">
                  <path d="M12 2C8 2 4 6 4 11c0 3.5 2 6.5 5 8v3h6v-3c3-1.5 5-4.5 5-8 0-5-4-9-8-9z"
                        fill="#A5D6A7"/>
                  <path d="M12 2v20M8 6c1.5 2 1.5 5 0 7M16 6c-1.5 2-1.5 5 0 7"
                        stroke="#1B5E20" stroke-width="1.2" stroke-linecap="round"/>
                </svg>
            </div>
            <div style="color:#FFFFFF;font-size:19px;font-weight:700;letter-spacing:.4px;">
                Kisan AI
            </div>
            <div style="color:rgba(255,255,255,.55);font-size:11px;margin-top:2px;">
                Smart Farming Assistant
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    options = ["Home", "Rainfall Prediction", "Crop Yield Prediction", "Crop Recommendation"]
    selected = option_menu(
        menu_title=None,
        options=options,
        icons=["house-fill", "cloud-rain-fill", "bar-chart-fill", "flower2"],
        default_index=0,
        styles={
            "container": {
                "background-color": "#1B5E20",
                "padding": "4px 8px",
            },
            "icon": {
                "color": "#A5D6A7",
                "font-size": "15px",
            },
            "nav-link": {
                "color": "rgba(255,255,255,0.82)",
                "font-size": "14px",
                "font-weight": "500",
                "border-radius": "8px",
                "padding": "10px 14px",
                "margin": "2px 0",
            },
            "nav-link-selected": {
                "background-color": "#FFFFFF",
                "color": "#1B5E20",
                "font-weight": "700",
                "border-radius": "8px",
            },
        },
    )

    st.markdown(
        """
        <div style="
            margin-top:40px;
            text-align:center;
            color:rgba(255,255,255,.35);
            font-size:11px;
            border-top:1px solid rgba(255,255,255,.1);
            padding-top:12px;
        ">
            Kisan AI &nbsp;|&nbsp; v1.0
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Rainfall Prediction ───────────────────────────────────────────────────────
if selected == "Rainfall Prediction":
    st.title("Rainfall Prediction")
    st.markdown("---")
    st.subheader("Enhanced Rainfall Prediction")

    subdivisions = [
        'ANDAMAN & NICOBAR ISLANDS', 'ARUNACHAL PRADESH', 'ASSAM & MEGHALAYA',
        'NAGA MANI MIZO TRIPURA', 'SUB HIMALAYAN WEST BENGAL & SIKKIM',
        'GANGETIC WEST BENGAL', 'ORISSA', 'JHARKHAND', 'BIHAR',
        'EAST UTTAR PRADESH', 'WEST UTTAR PRADESH', 'UTTARAKHAND',
        'HARYANA DELHI & CHANDIGARH', 'PUNJAB', 'HIMACHAL PRADESH',
        'JAMMU & KASHMIR', 'WEST RAJASTHAN', 'EAST RAJASTHAN',
        'WEST MADHYA PRADESH', 'EAST MADHYA PRADESH', 'GUJARAT REGION',
        'SAURASHTRA & KUTCH', 'KONKAN & GOA', 'MADHYA MAHARASHTRA',
        'MATATHWADA', 'VIDARBHA', 'CHHATTISGARH',
        'COASTAL ANDHRA PRADESH', 'TELANGANA', 'RAYALSEEMA',
        'TAMIL NADU', 'COASTAL KARNATAKA',
        'NORTH INTERIOR KARNATAKA', 'SOUTH INTERIOR KARNATAKA',
        'KERALA', 'LAKSHADWEEP'
    ]

    with st.form("rainfall_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            subdivision = st.selectbox("Subdivision", subdivisions)
            year = st.number_input("Year", 1900, 2100, 2023)
        with col2:
            may = st.number_input("May (mm)", 0.0, value=50.0)
            jun = st.number_input("June (mm)", 0.0, value=100.0)
        with col3:
            jul = st.number_input("July (mm)", 0.0, value=150.0)
            aug = st.number_input("August (mm)", 0.0, value=120.0)
            sep = st.number_input("September (mm)", 0.0, value=80.0)

        submitted = st.form_submit_button("Predict Rainfall")

    if submitted:
        rainfall_input_df = pd.DataFrame({
            'SUBDIVISION': [subdivision], 'YEAR': [year],
            'MAY': [may], 'JUN': [jun], 'JUL': [jul], 'AUG': [aug], 'SEP': [sep]
        })
        prediction = rainfall_model.predict(rainfall_input_df)
        st.success(f"Predicted Annual Rainfall: {prediction[0]:.2f} mm")
        with st.expander("Input Summary"):
            df = pd.DataFrame({
                "Month": ["May", "June", "July", "August", "September"],
                "Rainfall (mm)": [may, jun, jul, aug, sep]
            })
            st.table(df)

    with st.expander("How to interpret the prediction"):
        st.markdown("""
        The model predicts **Annual Rainfall (mm)** based on monsoon months (May-Sep)
        using a **Ridge Regression pipeline** trained on IMD data from 1901-2015.

        | Annual Rainfall | Interpretation |
        |-----------------|----------------|
        | < 500 mm        | Arid / Semi-arid region |
        | 500 - 1000 mm   | Sub-humid region |
        | 1000 - 2000 mm  | Humid region |
        | > 2000 mm       | Very humid / Tropical |
        """)


# ── Crop Recommendation ───────────────────────────────────────────────────────
elif selected == "Crop Recommendation":
    st.title("Crop Recommendation")
    st.markdown("---")
    st.subheader("Smart Crop Suggestion")

    with st.form("crop_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            N = st.number_input("Nitrogen (N)", 0, value=50)
            P = st.number_input("Phosphorus (P)", 0, value=40)
        with col2:
            K = st.number_input("Potassium (K)", 0, value=40)
            pH = st.number_input("pH", 0.0, 14.0, 6.5)
        with col3:
            temperature = st.number_input("Temperature (C)", value=25.0)
            humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
            rainfall = st.number_input("Rainfall (mm)", value=200.0)

        submitted = st.form_submit_button("Recommend Crop")

    if submitted:
        crop_input = np.array([[N, P, K, pH, temperature, humidity, rainfall]])
        prediction = crop_recom_model.predict(crop_input)
        st.success(f"Recommended Crop: {prediction[0]}")
        with st.expander("Input Summary"):
            df = pd.DataFrame({
                "Feature": ["N", "P", "K", "pH", "Temperature", "Humidity", "Rainfall"],
                "Value": [N, P, K, pH, temperature, humidity, rainfall]
            })
            st.table(df)

    with st.expander("Model Details"):
        st.markdown("""
        **Model**: Random Forest Classifier (20 estimators)  
        **Training accuracy**: ~100% | **Test accuracy**: ~99.4% | **Cross-validation**: ~99.3%

        **Feature order**: N, P, K, pH, Temperature, Humidity, Rainfall

        > Trained on the Kaggle Crop Recommendation dataset covering 22 crops.
        """)


# ── Crop Yield Prediction ─────────────────────────────────────────────────────
elif selected == "Crop Yield Prediction":
    st.title("Crop Yield Prediction")
    st.markdown("---")
    st.subheader("Enhanced Prediction (Aligned with Training Data)")
    st.caption(
        "Uses the exact same preprocessing pipeline (log-transform on Area & Production, "
        "correct one-hot encoding) as the training notebook."
    )

    states = [
        'Andaman and Nicobar Islands', 'Andhra Pradesh', 'Arunachal Pradesh', 'Assam',
        'Bihar', 'Chandigarh', 'Chhattisgarh', 'Dadra and Nagar Haveli', 'Goa', 'Gujarat',
        'Haryana', 'Himachal Pradesh', 'Jammu and Kashmir', 'Jharkhand', 'Karnataka',
        'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram',
        'Nagaland', 'Odisha', 'Puducherry', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu',
        'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
    ]
    crops = [
        'Arecanut', 'Barley', 'Banana', 'Blackpepper', 'Brinjal', 'Cabbage', 'Cardamom',
        'Cashewnuts', 'Cauliflower', 'Coriander', 'Cotton', 'Garlic', 'Grapes', 'Horsegram',
        'Jowar', 'Jute', 'Ladyfinger', 'Maize', 'Mango', 'Moong', 'Onion', 'Orange',
        'Papaya', 'Pineapple', 'Potato', 'Rapeseed', 'Ragi', 'Rice', 'Sesamum', 'Soyabean',
        'Sunflower', 'Sweetpotato', 'Tapioca', 'Tomato', 'Turmeric', 'Wheat'
    ]
    seasons = ['Kharif', 'Rabi', 'Summer', 'Whole Year']

    with st.form("enhanced_yield_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            enh_state  = st.selectbox("State",  states,  key="enh_state")
            enh_crop   = st.selectbox("Crop",   crops,   key="enh_crop")
            enh_season = st.selectbox("Season", seasons, key="enh_season")
        with col_b:
            enh_pH          = st.number_input("Soil pH",         min_value=0.0,   max_value=14.0, value=6.5,  key="enh_pH")
            enh_rainfall    = st.number_input("Rainfall (mm)",   min_value=0.0,   value=200.0,               key="enh_rain")
            enh_temperature = st.number_input("Temperature (C)", min_value=-10.0, value=25.0,                key="enh_temp")
        with col_c:
            enh_area       = st.number_input("Area (hectares)",   min_value=0.01, value=100.0, key="enh_area")
            enh_production = st.number_input("Production (tons)", min_value=0.01, value=200.0, key="enh_prod")

        submitted = st.form_submit_button("Predict Crop Yield")

    if submitted:
        try:
            if enh_area <= 0 or enh_production <= 0:
                st.error("Area and Production must be greater than 0 for the log transformation.")
            else:
                input_vec = build_yield_input(
                    enh_state, enh_crop, enh_season,
                    enh_pH, enh_rainfall, enh_temperature,
                    enh_area, enh_production
                )
                if input_vec.shape[1] != len(YIELD_FEATURE_COLUMNS):
                    st.error(
                        f"Feature shape mismatch: expected {len(YIELD_FEATURE_COLUMNS)}, "
                        f"got {input_vec.shape[1]}. Check yield_feature_columns.json."
                    )
                else:
                    enh_pred = crop_yield_model.predict(input_vec)
                    st.success(f"Predicted Yield: {enh_pred[0]:.4f} tons/hectare")
                    with st.expander("Input Summary"):
                        summary_df = pd.DataFrame({
                            "Parameter": [
                                "State", "Crop", "Season", "pH", "Rainfall (mm)",
                                "Temperature (C)", "Area (ha)", "Production (tons)",
                                "Area (log-transformed)", "Production (log-transformed)"
                            ],
                            "Value": [
                                enh_state, enh_crop, enh_season,
                                enh_pH, enh_rainfall, enh_temperature,
                                enh_area, enh_production,
                                f"{np.log(enh_area):.4f}", f"{np.log(enh_production):.4f}"
                            ]
                        })
                        st.table(summary_df)
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

    with st.expander("Model Details"):
        st.markdown("""
        **Model**: Voting Regressor (XGBoost + CatBoost + Decision Tree)  
        **Test R2 = 0.96** | **MAE = 0.41 tons/hectare**

        **Preprocessing**:
        - Area & Production: natural log transform (np.log)
        - Outlier removal via IQR on pH, Rainfall, Area, Production
        - One-hot encoding for State, Crop, Season (drop-first strategy)
        - Baseline dropped: Andaman and Nicobar Islands / Arecanut / Kharif
        """)


# ── Home ──────────────────────────────────────────────────────────────────────
else:
    st.title("Kisan AI — An AI-Powered Smart Farming Assistant")
    st.subheader("Everything You Need for Modern Farming")
    st.write(
        "Access real-time agricultural data and AI-powered insights to make informed "
        "decisions about your crops."
    )
    st.markdown("---")

    # Each card has a unique top-border accent colour
    cards = [
        ("Live Market Prices",
         "Get real-time mandi prices from AGMARKNET, eNAM, and NCDEX for informed selling decisions.",
         "#3A7D34"),
        ("Weather Insights",
         "Access IMD weather data and forecasts to plan your farming activities and protect your crops.",
         "#1976D2"),
        ("Pest and Disease Control",
         "Get expert advice on pest management and disease prevention with government-backed solutions.",
         "#E65100"),
        ("Voice and Text Queries",
         "Ask questions in your local language using voice or text and get instant, personalized responses.",
         "#6A1B9A"),
        ("Government Schemes",
         "Stay updated with the latest agricultural schemes, subsidies, and support programs.",
         "#F9A825"),
        ("Web Platform",
         "Access all features through a fast, responsive web interface designed for seamless use across modern browsers.",
         "#00838F"),
    ]

    for row_cards in [cards[:3], cards[3:]]:
        cols = st.columns(3)
        for col, (title, desc, accent) in zip(cols, row_cards):
            with col:
                st.markdown(
                    f"""
                    <div style="
                        background:#FFFFFF;
                        border:1px solid #C8DFC2;
                        border-top:4px solid {accent};
                        border-radius:12px;
                        padding:22px 20px;
                        margin-bottom:16px;
                    ">
                        <div style="
                            font-size:18px;
                            font-weight:700;
                            color:#1E4D1A;
                            margin-bottom:10px;
                        ">{title}</div>
                        <p style="color:#2D3B29;margin:0;line-height:1.6;">{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.write("")