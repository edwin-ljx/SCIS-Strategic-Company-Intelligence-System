"""
SCIS Strategic Intelligence Dashboard v3.0
==========================================
Streamlit-based dashboard for company analysis and benchmarking.
"""

# =============================================================================
# IMPORTS
# =============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import pickle

import torch
import torch.nn as nn
import torch.optim as optim

import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity

import google.generativeai as genai

# =============================================================================
# CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="SCIS: Strategic Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = 'processed_dashboard_data.csv'
SEED = 42

# API Key Configuration
GEMINI_API_KEY = "AIzaSyDYjIXSxR-6h2nT86mIt1WwSTd7hwZOByg"


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
if 'selected_target_index' not in st.session_state:
    st.session_state.selected_target_index = 0
if 'sel_country' not in st.session_state:
    st.session_state.sel_country = "All"
if 'sel_province' not in st.session_state:
    st.session_state.sel_province = "All"
if 'sel_sector' not in st.session_state:
    st.session_state.sel_sector = "All"
if 'sel_size' not in st.session_state:
    st.session_state.sel_size = "All"
if 'target_selector' not in st.session_state:
    st.session_state.target_selector = None


def set_seed(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)


# =============================================================================
# DATA LOADING
# =============================================================================
@st.cache_data
def load_data():
    """Load and prepare dashboard data."""
    try:
        df = pd.read_csv(DATA_PATH)

        if 'Company Name' in df.columns:
            df['Company Name'] = df['Company Name'].astype(str)
            df['Display_Name'] = df['Company Name'] + " (" + df['DUNS Number'].astype(str) + ")"
        else:
            df['Display_Name'] = df['DUNS Number'].astype(str)

        has_coords = False
        if 'Latitude' in df.columns and 'Longitude' in df.columns:
            valid = df[(df['Latitude'].notna()) & (df['Latitude'] != 0)]
            if not valid.empty:
                has_coords = True

        safe_rev = df['Revenue_Clean'].replace(0, np.nan)
        df['Digital_Maturity'] = df['IT_Spend_Clean'] / safe_rev
        df['Digital_Maturity'] = df['Digital_Maturity'].fillna(0)

        with open('similarity_df.pkl', 'rb') as f:
            similarity_df = pickle.load(f)

        return df, has_coords, similarity_df

    except FileNotFoundError:
        st.error("Data missing. Please run SCIS_cleaned.py first.")
        return pd.DataFrame(), False, pd.DataFrame()


df_master, has_coords, similarity_df = load_data()
if df_master.empty:
    st.stop()

# Initialize target selector
if st.session_state.target_selector is None:
    specific_company = df_master[df_master['Company Name'].str.contains('Anning Shuangyi', case=False, na=False)]
    if not specific_company.empty:
        st.session_state.target_selector = specific_company['Display_Name'].iloc[0]
    else:
        st.session_state.target_selector = df_master['Display_Name'].iloc[0]


# =============================================================================
# CALLBACKS
# =============================================================================
def set_target_from_click(new_target_name):
    """Callback to update target and reset filters."""
    st.session_state.sel_country = "All"
    st.session_state.sel_province = "All"
    st.session_state.sel_sector = "All"
    st.session_state.sel_size = "All"
    st.session_state.target_selector = new_target_name


# =============================================================================
# NEURAL NETWORK MODEL
# =============================================================================
class TabularAutoencoder(nn.Module):
    """Autoencoder for learning company embeddings."""

    def __init__(self, input_dim, embedding_dim=16):
        super(TabularAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, embedding_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

    def get_embedding(self, x):
        with torch.no_grad():
            return self.encoder(x)


@st.cache_resource
def train_embedding_model(df):
    """Train autoencoder and return embeddings."""
    numeric_features = ['Revenue_Clean', 'IT_Spend_Clean', 'Employees_Clean', 'Company_Age']
    categorical_features = ['Sector', 'Market_Position', 'State']

    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ])

    train_df = df if len(df) > 50 else df_master
    X_raw = preprocessor.fit_transform(train_df)
    if hasattr(X_raw, "toarray"):
        X_raw = X_raw.toarray()

    X_tensor = torch.FloatTensor(X_raw)
    input_dim = X_tensor.shape[1]
    model = TabularAutoencoder(input_dim=input_dim, embedding_dim=16)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(30):
        optimizer.zero_grad()
        _, decoded = model(X_tensor)
        loss = criterion(decoded, X_tensor)
        loss.backward()
        optimizer.step()

    model.eval()
    embeddings = model.get_embedding(X_tensor).numpy()
    return embeddings, train_df


# =============================================================================
# GENERATIVE AI
# =============================================================================
def generate_insight_real(context_data):
    """Generate strategic insights using Gemini AI."""
    try:
        if not GEMINI_API_KEY:
            return "Configuration Error: API Key is missing."

        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')

        prompt = f"""
        Act as a senior strategy consultant. Analyze this company data:
        Target Company: {context_data['name']}
        Sector: {context_data['sector']} ({context_data['size']})
        Location: {context_data['location']}

        Key Financials:
        - Revenue: ${context_data['revenue']:,.0f}
        - IT Spend: ${context_data['it_spend']:,.0f}
        - Employees: {context_data['employees']:,.0f}

        Benchmark Performance (Percentile vs Peers):
        - Revenue Efficiency: {context_data['p_rev']:.1%}
        - IT Intensity: {context_data['p_it']:.1%}
        - Digital Maturity: {context_data['p_mat']:.1%}

        Trend Analysis:
        - Efficiency Status: {context_data['status']}
        - Performance Gap: {context_data['gap_pct']:.1%} vs Expected Trend

        Task:
        Provide a 3-bullet executive summary. Take note of the sector/industry
        1. Strategic Position amongst its competitors in the same industry.
        2. Operational Verdict.
        3. Give top 3 Actionable Recommendation for the company. 

        Keep it professional, concise, and direct. Max 2 paragraph total. 
        """
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"API Error: {str(e)}"


# =============================================================================
# SIDEBAR: FILTERS
# =============================================================================
st.sidebar.title("Intelligence Control")
st.sidebar.header("1. Market Scope")

# Country Filter
countries = sorted(df_master['Country'].astype(str).unique().tolist())
if "Unknown" in countries:
    countries.remove("Unknown")
sel_country = st.sidebar.selectbox("Country", ["All"] + countries, key='sel_country')

# Province Filter
if sel_country != "All":
    avail_prov = sorted(df_master[df_master['Country'].astype(str) == sel_country]['State'].astype(str).unique().tolist())
else:
    avail_prov = sorted(df_master['State'].astype(str).unique().tolist()) if 'State' in df_master.columns else []
sel_province = st.sidebar.selectbox("Province", ["All"] + avail_prov, key='sel_province')

# Sector & Size
sel_sector = st.sidebar.selectbox("Sector", ["All"] + sorted(df_master['Sector'].unique().tolist()), key='sel_sector')
sel_size = st.sidebar.selectbox("Company Size", ["All"] + sorted(df_master['Market_Position'].unique().tolist()), key='sel_size')

# Apply Filters
df_pool = df_master.copy()
if sel_country != "All":
    df_pool = df_pool[df_pool['Country'].astype(str) == sel_country]
if sel_province != "All":
    df_pool = df_pool[df_pool['State'].astype(str) == sel_province]
if sel_sector != "All":
    df_pool = df_pool[df_pool['Sector'] == sel_sector]
if sel_size != "All":
    df_pool = df_pool[df_pool['Market_Position'] == sel_size]

st.sidebar.markdown(f"**Active Pool:** {len(df_pool)} companies")

# Target Selection
st.sidebar.header("2. Target Selection")
company_opts = sorted(df_pool['Display_Name'].unique().tolist())

if not company_opts:
    st.error("No companies found matching filters.")
    st.stop()

if st.session_state.target_selector not in company_opts:
    st.session_state.target_selector = company_opts[0]

sel_target_name = st.sidebar.selectbox(
    "Select Company",
    company_opts,
    key="target_selector"
)

# Derive target row
target_row = df_master[df_master['Display_Name'] == sel_target_name].iloc[0]
t_duns = target_row['DUNS Number']
t_name = str(target_row['Company Name'])
t_sector = target_row['Sector']
t_size = target_row['Market_Position']


# =============================================================================
# MAIN DASHBOARD
# =============================================================================
st.title(f"Target Intelligence: {t_name}")

# Custom CSS
st.markdown(
    """
    <style>
    .metric-box {
        background-color: #f9f9f9;
        border: 1px solid #ddd;
        padding: 10px;
        border-radius: 5px;
        min-height: 100px;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #666;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 1.1rem;
        font-weight: bold;
        color: #333;
        white-space: normal;
        word-wrap: break-word; 
    }
    </style>
    """, unsafe_allow_html=True
)

# Info Cards
c1, c2, c3, c4, c5 = st.columns(5)

def info_card(col, label, value):
    with col:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

info_card(c1, "DUNS", t_duns)
info_card(c2, "Industry", target_row['Sector'])
info_card(c3, "Total Revenue", f"${target_row['Revenue_Clean']/1e6:,.1f}M")
info_card(c4, "Employees", f"{target_row['Employees_Clean']:,.0f}")
info_card(c5, "Location", f"{target_row['State']}, {target_row['Country']}")

st.write("")

# Tabs
tab1, tab2, tab3 = st.tabs(["Strategic Benchmarking", "Regional Context", "Competitor Scout"])


# =============================================================================
# TAB 1: STRATEGIC BENCHMARKING
# =============================================================================
with tab1:
    # Get top 50 similar companies
    try:
        sim_scores = similarity_df.loc[t_duns].sort_values(ascending=False)
        top_similar_duns = sim_scores.index[1:51].tolist()
        df_peers = df_master[df_master['DUNS Number'].isin(top_similar_duns)].copy()

        if sel_country != "All":
            df_peers = df_peers[df_peers['Country'].astype(str) == sel_country]
    except KeyError:
        st.warning(f"Target not found in similarity matrix. Using sector/size filter.")
        df_peers = df_master[
            (df_master['Sector'] == t_sector) & 
            (df_master['Market_Position'] == t_size)
        ].copy()
        if sel_country != "All":
            df_peers = df_peers[df_peers['Country'].astype(str) == sel_country]

    # Regression model
    model = None
    reg_data = df_peers.dropna(subset=['IT_Spend_per_Employee', 'Rev_per_Employee'])
    reg_data = reg_data[reg_data['IT_Spend_per_Employee'] > 0]

    if len(reg_data) > 5:
        X = reg_data[['IT_Spend_per_Employee']]
        y = reg_data['Rev_per_Employee']
        model = LinearRegression().fit(X, y)
        expected_y = model.predict([[target_row['IT_Spend_per_Employee']]])[0]
        actual_y = target_row['Rev_per_Employee']
        gap_pct = (actual_y - expected_y) / expected_y if expected_y > 0 else 0
        status = "Efficient" if gap_pct > 0 else "Inefficient"
        m_slope = model.coef_[0]
        c_intercept = model.intercept_
    else:
        model = None
        status = "Unknown"
        gap_pct = 0

    def get_rank(series, target):
        try:
            return series.rank(pct=True)[df_peers['DUNS Number'] == target].iloc[0]
        except:
            return 0.5

    p_rev = get_rank(df_peers['Rev_per_Employee'], t_duns)
    p_it = get_rank(df_peers['IT_Spend_per_Employee'], t_duns)
    p_mat = get_rank(df_peers['Digital_Maturity'], t_duns)

    c1, c2 = st.columns([1, 2])

    with c1:
        st.subheader("Performance Scorecard")

        def metric_row(label, value, rank):
            st.metric(label, value)
            if rank is not None:
                color = "green" if rank >= 0.5 else "red"
                desc = "Higher" if rank >= 0.5 else "Lower"
                st.progress(rank)
                st.caption(f":{color}[{desc} than {rank:.1%} of peers]")
            st.write("")

        metric_row("Revenue Efficiency", f"${target_row['Rev_per_Employee']:,.0f}", p_rev)
        metric_row("IT Intensity", f"${target_row['IT_Spend_per_Employee']:,.0f}", p_it)
        val_mat = target_row['Digital_Maturity']
        metric_row("Digital Maturity", f"{val_mat:.2%}", p_mat)

    with c2:
        st.subheader(f"Position Matrix ({len(df_peers)} Peers)")
        df_plot = df_master[df_master['DUNS Number'] == t_duns].copy()
        df_plot['Type'] = 'Target'

        t_x = target_row['IT_Spend_per_Employee']
        t_y = target_row['Rev_per_Employee']

        x_max_peer = df_peers['IT_Spend_per_Employee'].max() * 1.1 if not df_peers.empty else t_x * 2
        y_max_peer = df_peers['Rev_per_Employee'].max() * 1.1 if not df_peers.empty else t_y * 2

        fig = px.scatter(
            df_plot, x="IT_Spend_per_Employee", y="Rev_per_Employee",
            color="Type", color_discrete_map={'Target': '#e74c3c'},
            size_max=20, size=pd.Series([20]),
            hover_name="Display_Name"
        )

        if model:
            y_at_max_x = m_slope * x_max_peer + c_intercept
            fig.add_trace(go.Scatter(
                x=[0, x_max_peer, x_max_peer, 0],
                y=[c_intercept, y_at_max_x, y_max_peer * 1.5, y_max_peer * 1.5],
                fill='toself', fillcolor='rgba(46, 204, 113, 0.1)',
                line=dict(width=0), showlegend=False, hoverinfo='skip'
            ))
            fig.add_trace(go.Scatter(
                x=[0, x_max_peer, x_max_peer, 0],
                y=[c_intercept, y_at_max_x, 0, 0],
                fill='toself', fillcolor='rgba(231, 76, 60, 0.1)',
                line=dict(width=0), showlegend=False, hoverinfo='skip'
            ))

            x_range = np.linspace(0, x_max_peer, 100).reshape(-1, 1)
            y_range = model.predict(x_range)
            fig.add_traces(go.Scatter(
                x=x_range.flatten(), y=y_range,
                mode='lines', name='Peer Trend',
                line=dict(color='#2c3e50', dash='dash')
            ))

        center_y = model.predict([[t_x]])[0] if model else t_y
        fig.update_layout(height=550, plot_bgcolor="white", showlegend=True)
        fig.update_xaxes(title="IT Spend ($/Emp)", range=[0, t_x*2.5], showgrid=True, gridcolor='#f0f0f0')
        fig.update_yaxes(title="Revenue ($/Emp)", range=[0, max(t_y, center_y)*1.5], showgrid=True, gridcolor='#f0f0f0')

        st.plotly_chart(fig, use_container_width=True)
        st.info("Paradox Explained: A company can have high efficiency (Green Percentile) but still be in the Red Zone (Below Trend). This indicates they are productive, but based on their high IT spend, the model predicts they should be generating even more revenue.")

    st.divider()
    st.markdown("#### Strategic Insight")

    context_data = {
        'name': t_name, 'sector': t_sector, 'size': t_size,
        'location': target_row['State'], 'revenue': target_row['Revenue_Clean'],
        'it_spend': target_row['IT_Spend_Clean'], 'employees': target_row['Employees_Clean'],
        'p_rev': p_rev, 'p_it': p_it, 'p_mat': p_mat,
        'status': status, 'gap_pct': gap_pct
    }

    if st.button("Generate AI Analysis"):
        with st.spinner("Consulting Gemini AI..."):
            insight = generate_insight_real(context_data)
            st.info(insight)


# =============================================================================
# TAB 2: REGIONAL CONTEXT
# =============================================================================
with tab2:
    st.subheader(f"Regional Context: {target_row['State']}, {target_row['Country']}")
    prov_data = df_master[df_master['State'] == target_row['State']].copy()
    c_map, c_growth = st.columns([2, 1])

    with c_growth:
        st.metric("Region Peers", f"{len(prov_data):,}")
        st.metric("Avg Region Age", f"{prov_data['Company_Age'].mean():.1f} Years")
        st.metric("Total Market Size", f"${prov_data['Revenue_Clean'].sum()/1e9:,.1f}B")
        st.divider()
        st.markdown("#### Top Sectors")
        top_sectors = prov_data['Sector'].value_counts().head(5)
        st.dataframe(top_sectors, height=200, use_container_width=True)

    with c_map:
        if has_coords:
            valid_peers = prov_data[
                (prov_data['Latitude'].notna()) & (prov_data['Latitude'] != 0) &
                (prov_data['Longitude'].notna()) & (prov_data['Longitude'] != 0)
            ].copy()

            t_df = prov_data[prov_data['DUNS Number'] == t_duns].copy()
            if t_df.empty:
                t_df = pd.DataFrame([target_row])

            t_lat_check = t_df.iloc[0]['Latitude']
            if pd.isna(t_lat_check) or t_lat_check == 0:
                if not valid_peers.empty:
                    mean_lat = valid_peers['Latitude'].mean()
                    mean_lon = valid_peers['Longitude'].mean()
                    t_df['Latitude'] = mean_lat
                    t_df['Longitude'] = mean_lon
                    st.toast(f"Target location approximated to regional center.", icon="i")

            peers_only = valid_peers[valid_peers['DUNS Number'] != t_duns]
            map_data = pd.concat([peers_only, t_df])

            if not map_data.empty:
                t_duns_str = str(t_duns)
                map_data['DUNS_Str'] = map_data['DUNS Number'].astype(str)
                map_data['Is_Target'] = np.where(map_data['DUNS_Str'] == t_duns_str, "Target", "Peer")
                map_data = map_data.sort_values('Is_Target', ascending=True)

                c_lat = t_df.iloc[0]['Latitude']
                c_lon = t_df.iloc[0]['Longitude']
                if pd.isna(c_lat) or c_lat == 0:
                    c_lat = map_data['Latitude'].mean()
                    c_lon = map_data['Longitude'].mean()

                fig_map = px.scatter_mapbox(
                    map_data, lat="Latitude", lon="Longitude", color="Is_Target",
                    color_discrete_map={'Target': 'red', 'Peer': 'blue'},
                    size="Revenue_Clean", size_max=15, hover_name="Company Name",
                    zoom=5, center={"lat": c_lat, "lon": c_lon},
                    mapbox_style="carto-positron", height=600,
                    title=f"Industrial Footprint: {target_row['State']}"
                )
                st.plotly_chart(fig_map, use_container_width=True)
                st.caption("Red: Target Company | Blue: Regional Peers | Bubble Size: Revenue")
            else:
                st.warning("No valid coordinates found for map.")
        else:
            st.warning("Coordinate data unavailable. Showing Regional Treemap instead.")
            fig_tree = px.treemap(prov_data, path=['Sector', 'Market_Position'], values='Revenue_Clean', color='Company_Age')
            st.plotly_chart(fig_tree, use_container_width=True)


# =============================================================================
# TAB 3: COMPETITOR SCOUT
# =============================================================================
with tab3:
    st.subheader("Competitor Scout (Deep Learning Engine)")
    st.caption("Identifies statistically similar companies using a PyTorch Autoencoder.")

    search_space = df_master[df_master['Country'] == target_row['Country']].copy().reset_index(drop=True)

    if len(search_space) > 5:
        with st.spinner("Neural Network analyzing profile signatures..."):
            embeddings, trained_df = train_embedding_model(search_space)
            try:
                t_idx = trained_df.index[trained_df['DUNS Number'] == t_duns][0]
                target_vec = embeddings[t_idx]
                sim_scores = cosine_similarity(target_vec.reshape(1, -1), embeddings).flatten()
                top_indices = sim_scores.argsort()[-6:][::-1]
                top_indices = [i for i in top_indices if i != t_idx][:5]

                cols = st.columns(5)
                for i, idx in enumerate(top_indices):
                    match_row = trained_df.iloc[idx]
                    comp_name = match_row['Display_Name']

                    with cols[i]:
                        st.info(f"{match_row['Company Name']}")
                        st.caption(f"{match_row['Sector']}")
                        st.caption(f"${match_row['Revenue_Clean']:,.0f} Rev")
                        st.caption(f"{match_row['State']}")

                        st.button(
                            "Analyze",
                            key=f"anl_{idx}",
                            on_click=set_target_from_click,
                            args=(comp_name,)
                        )
            except IndexError:
                st.error("Target company not found in the training pool.")
    else:
        st.warning("Not enough data in this country to run Similarity Search.")
