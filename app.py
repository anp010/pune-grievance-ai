import streamlit as st
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import phonenumbers
import plotly.express as px
import random
import time
import os
from datetime import datetime

# ==========================================
# 1. CONFIGURATION & ASSETS
# ==========================================
st.set_page_config(
    page_title="Pune Smart Grievance",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FIXED NLTK DOWNLOADER ---
# We download data to a local folder to avoid permission/threading errors
@st.cache_resource
def setup_nltk():
    # Create a local nltk_data directory
    nltk_dir = os.path.join(os.getcwd(), 'nltk_data')
    if not os.path.exists(nltk_dir):
        os.makedirs(nltk_dir, exist_ok=True)
    
    # Add to NLTK path
    nltk.data.path.append(nltk_dir)
    
    # Download required packages quietly
    for package in ['punkt', 'stopwords', 'punkt_tab']:
        try:
            if package == 'punkt' or package == 'punkt_tab':
                nltk.data.find(f'tokenizers/{package}')
            else:
                nltk.data.find(f'corpora/{package}')
        except LookupError:
            nltk.download(package, download_dir=nltk_dir, quiet=True)

setup_nltk()

# ==========================================
# 2. PUNE GEOSPATIAL KNOWLEDGE BASE
# ==========================================
# Real Lat/Long for Pune Wards
WARD_COORDINATES = {
    "Aundh - Baner": [18.5590, 73.7868],
    "Kothrud - Bavdhan": [18.5074, 73.8077],
    "Shivajinagar - Ghole Road": [18.5314, 73.8446],
    "Dhole Patil Road": [18.5364, 73.8769],
    "Nagar Road - Vadgaonsheri": [18.5628, 73.9198],
    "Yerwada - Kalas - Dhanori": [18.5667, 73.8755],
    "Sangamwadi": [18.5431, 73.8648],
    "Bhavani Peth": [18.5067, 73.8699],
    "Kasba - Vishrambaug Wada": [18.5163, 73.8556],
    "Tilak Road": [18.5036, 73.8505],
    "Sahakar Nagar": [18.4849, 73.8498],
    "Hadapsar - Mundhwa": [18.5089, 73.9259],
    "Wanawadi - Ramtekdi": [18.4955, 73.9031],
    "Kondhwa - Yewalewadi": [18.4729, 73.8932],
    "Dhankawadi - Ambegaon": [18.4571, 73.8507]
}

HELPLINE_NUMBERS = {
    "Water Dept": "1800-1030-222 (PMC Water)",
    "Electricity Dept": "1912 (MSEDCL Power)",
    "Municipal Corp": "1800-1030-222 (PMC General)",
    "Police Dept": "100 / 112 (Pune Police)",
    "Health Dept": "108 (Ambulance)"
}

OFFICERS = {
    "Water Dept": "Mr. Aniruddha Pawaskar",
    "Electricity Dept": "Mr. Rajendra Pawar",
    "Municipal Corp": "Dr. Rajendra Bhosale",
    "Police Dept": "Amitesh Kumar",
    "Health Dept": "Dr. Bhagwan Pawar"
}

# ==========================================
# 3. SESSION STATE (LIVE DATABASE)
# ==========================================
if 'complaints_db' not in st.session_state:
    initial_data = [
        {"Ward": "Kothrud - Bavdhan", "Category": "Water Dept", "Severity": "High", "Status": "Pending", "lat": 18.5074, "lon": 73.8077},
        {"Ward": "Aundh - Baner", "Category": "Electricity Dept", "Severity": "Medium", "Status": "Resolved", "lat": 18.5590, "lon": 73.7868},
        {"Ward": "Hadapsar - Mundhwa", "Category": "Municipal Corp", "Severity": "Low", "Status": "Pending", "lat": 18.5089, "lon": 73.9259},
        {"Ward": "Shivajinagar - Ghole Road", "Category": "Police Dept", "Severity": "High", "Status": "Processing", "lat": 18.5314, "lon": 73.8446},
        {"Ward": "Kothrud - Bavdhan", "Category": "Water Dept", "Severity": "Medium", "Status": "Pending", "lat": 18.5074, "lon": 73.8077},
    ]
    st.session_state.complaints_db = pd.DataFrame(initial_data)

# ==========================================
# 4. AI ENGINE LOGIC
# ==========================================
@st.cache_resource
def load_ai_model():
    # Synthetic Training Data
    data = {
        "text": [
            "No water supply in Kothrud society", "Muddy water coming from tap", 
            "Pipeline burst near Nal Stop", "Water pressure very low in morning",
            "Power cut in Baner for 4 hours", "Transformer sparking", 
            "Electricity meter burnt", "Street light not working on JM Road",
            "Huge potholes on FC Road", "Garbage not collected in Hinjewadi",
            "Illegal hawkers blocking footpath", "Traffic signal broken at Swargate",
            "Loud music playing at night", "Theft in my apartment", 
            "Fighting in the neighborhood", "Suspicious person loitering",
            "Dengue cases rising in area", "Mosquito fogging not done",
            "Dead animal on road", "Drainage overflowing"
        ],
        "category": [
            "Water Dept", "Water Dept", "Water Dept", "Water Dept",
            "Electricity Dept", "Electricity Dept", "Electricity Dept", "Electricity Dept",
            "Municipal Corp", "Municipal Corp", "Municipal Corp", "Municipal Corp",
            "Police Dept", "Police Dept", "Police Dept", "Police Dept",
            "Health Dept", "Health Dept", "Health Dept", "Municipal Corp"
        ]
    }
    df = pd.DataFrame(data)
    # NLP Pipeline
    model = make_pipeline(TfidfVectorizer(stop_words='english'), MultinomialNB())
    model.fit(df['text'], df['category'])
    return model

model = load_ai_model()

def validate_mobile(number):
    """Validates Indian Mobile Numbers using Google's libphonenumber"""
    try:
        parsed = phonenumbers.parse(number, "IN")
        return phonenumbers.is_valid_number(parsed)
    except:
        return False

def detect_severity(text):
    """Simple keyword matching to determine urgency"""
    urgent_keywords = ['fire', 'blood', 'accident', 'burst', 'sparking', 'attack', 'dead', 'danger', 'emergency', 'fighting']
    if any(word in text.lower() for word in urgent_keywords):
        return "High"
    return "Medium"

# ==========================================
# 5. UI LAYOUT
# ==========================================

# --- SIDEBAR ---
with st.sidebar:
    if os.path.exists("assets/logo.png"):
        st.image("assets/logo.png", width=150)
    
    st.header("Team: NLP for Governance")
    st.info("""
    **Members:**
    1. **Atharva Pendse** (PRN: 40)
    2. **Vansh Putulu** (PRN: 63)
    3. **Nikhil Patil** (PRN: 38)
    4. **Pranav Potdar** (PRN: 43)
    
    **Institute:** Symbiosis Institute of Geoinformatics
    """)
    st.markdown("---")
    st.write("Developed for **Problem ID: SIH25066**")
    
    if st.button("Reset Dashboard Data"):
        st.session_state.complaints_db = st.session_state.complaints_db.iloc[0:5]
        st.rerun()

# --- MAIN HEADER ---
st.title("🇮🇳 Pune Citizen Grievance AI Portal")
st.markdown("*Bridging the gap between Citizens and Administration using NLP for Smart Governance*")

tabs = st.tabs(["📝 File Complaint", "📊 Live Admin Dashboard", "ℹ️ About System"])

# --- TAB 1: CITIZEN INTERFACE ---
with tabs[0]:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("New Grievance Form")
        c1, c2 = st.columns(2)
        name = c1.text_input("Full Name")
        mobile = c2.text_input("Mobile Number (+91)")
        
        ward = st.selectbox("Select Ward / Zone", list(WARD_COORDINATES.keys()))
        address = st.text_area("Detailed Address")
        complaint_text = st.text_area("Describe your Issue", height=100)

        if st.button("🚀 Submit Grievance", type="primary"):
            if not name or not address or not complaint_text:
                st.error("❌ Please fill all mandatory fields.")
            elif not validate_mobile(mobile):
                st.error("❌ Invalid Mobile Number. Please enter a valid Indian number.")
            else:
                # AI PREDICTION
                with st.spinner("AI analyzing intent & severity..."):
                    time.sleep(1) # UI Simulation
                    category = model.predict([complaint_text])[0]
                    severity = detect_severity(complaint_text)
                    probs = model.predict_proba([complaint_text])[0]
                    confidence = max(probs)
                
                # UPDATE LIVE DATABASE
                coords = WARD_COORDINATES[ward]
                new_entry = {
                    "Ward": ward,
                    "Category": category,
                    "Severity": severity,
                    "Status": "Open",
                    # Add slight jitter to coordinates so points don't overlap perfectly
                    "lat": coords[0] + random.uniform(-0.002, 0.002),
                    "lon": coords[1] + random.uniform(-0.002, 0.002)
                }
                # Safe append to DataFrame
                st.session_state.complaints_db = pd.concat(
                    [st.session_state.complaints_db, pd.DataFrame([new_entry])], 
                    ignore_index=True
                )
                
                # DISPLAY RECEIPT
                st.success(f"✅ Complaint Lodged! Routed to **{category}**")
                
                # Dynamic Severity Badge
                color = "#ff4b4b" if severity == "High" else "#ffa500"
                
                st.markdown(f"""
                <div style="background-color:#f0f2f6; padding:20px; border-radius:10px; border-left: 5px solid {color};">
                    <h3>🎫 Ticket ID: #PUNE-{random.randint(10000,99999)}</h3>
                    <p><b>Category:</b> {category} | <b>Severity:</b> <span style="color:{color}; font-weight:bold">{severity}</span></p>
                    <p><b>Assigned Officer:</b> {OFFICERS.get(category)}</p>
                    <p><b>Estimated Resolution:</b> {'24 Hours' if severity == 'High' else '3-5 Days'}</p>
                </div>
                """, unsafe_allow_html=True)

    with col2:
        st.info("💡 **AI Capabilities**")
        st.markdown("""
        * **Auto-Routing:** Text classification routes to Water, Electric, Police etc.
        * **Urgency Detection:** AI flags words like 'Fire', 'Sparking', 'Attack' as HIGH PRIORITY.
        * **Geotagging:** Auto-assigns coordinates based on Ward.
        """)

# --- TAB 2: LIVE ADMIN DASHBOARD ---
with tabs[1]:
    st.subheader(f"Administrator Command Center (Live Data)")
    
    # Fetch data from session state
    df = st.session_state.complaints_db
    
    # Top Level Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Complaints", len(df))
    m2.metric("Pending", len(df[df['Status'].isin(['Pending', 'Open'])]))
    m3.metric("High Severity", len(df[df['Severity']=='High']), delta_color="inverse")
    m4.metric("Avg Resolution Time", "4.2 Hours")
    
    st.markdown("---")

    # ROW 1: MAP & PIE CHART
    row1_1, row1_2 = st.columns([2, 1])
    
    with row1_1:
        st.markdown("### 🗺️ Live Grievance Heatmap (Pune)")
        # Plotly Map
        if not df.empty:
            fig_map = px.scatter_mapbox(
                df, 
                lat="lat", 
                lon="lon", 
                color="Category",
                size=df["Severity"].map({"High": 15, "Medium": 8, "Low": 5}).fillna(5), 
                hover_name="Ward",
                zoom=11,
                height=450
            )
            fig_map.update_layout(mapbox_style="carto-positron")
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.write("No data available for map.")
    
    with row1_2:
        st.markdown("### 🚨 Severity Breakdown")
        if not df.empty:
            fig_pie = px.pie(df, names='Severity', title='Complaint Urgency', color='Severity',
                             color_discrete_map={'High':'red', 'Medium':'orange', 'Low':'green'})
            st.plotly_chart(fig_pie, use_container_width=True)

    # ROW 2: DATA TABLE
    st.markdown("### 📋 Recent Incoming Data Log")
    st.dataframe(df.tail(10).iloc[::-1], use_container_width=True) # Show newest first

# --- TAB 3: ARCHITECTURE ---
with tabs[2]:
    st.markdown("### Technical Workflow")
    st.markdown("""
    1. **User Input** → Streamlit Interface
    2. **Validation** → Python Logic (Google `phonenumbers` library)
    3. **AI Classification** → Scikit-Learn Pipeline (`TF-IDF` + `Naive Bayes`)
    4. **Database** → Session State (In-Memory Pandas DataFrame)
    5. **Visualization** → Plotly Express & Mapbox
    """)

# --- SAFEGUARD FOR INCORRECT EXECUTION ---
if __name__ == "__main__":
    # This block checks if the user ran 'python app.py' instead of 'streamlit run app.py'
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if not get_script_run_ctx():
            print("\n⚠️  WARNING: You are running this script incorrectly! ⚠️")
            print("   To run this app, you must use the 'streamlit' command.")
            print("   Run this command in your terminal:\n")
            print("   streamlit run app.py\n")
    except ImportError:
        pass