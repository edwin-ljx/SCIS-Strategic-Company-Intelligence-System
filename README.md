# SCIS: Strategic Company Intelligence System
 
**Purpose**: AI-powered company benchmarking and competitive intelligence platform for Datathon 2026
**Built With**: Python 3.13, Streamlit, PyTorch, Scikit-learn, Google Gemini API

---

## 🚀 Quick Start

### Installation (5 minutes)

1. **Download the Project Code**

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare Data Files** (Must be in project directory)
   - `champions_group_data.xlsx` — Raw company data
   - `imputed_ownership_results.csv` — Pre-computed ownership types

4. **Generate Processed Data** (Required first-time setup)
   ```bash
   jupyter notebook CAT_A_3littlemusketeers.ipynb
   # Run ALL cells in sequence
   ```
   This produces:
   - `processed_dashboard_data.csv` (8,559 companies, 33 clean columns)
   - `similarity_df.pkl` (8559×8559 cosine similarity matrix)

5. **Launch Dashboard**
   ```bash
   streamlit run dashboard.py
   ```
   Opens at `http://localhost:8501`

---

## 📊 Dashboard Features

### **Tab 1: Strategic Benchmarking**
- **Peer Selection**: AI-powered cosine similarity matching (hybrid numeric + categorical + text features)
- **Performance Scorecard**: Revenue Efficiency, IT Intensity, Digital Maturity rankings
- **Position Matrix**: Scatter plot with trend regression (Green Zone = Above Expected, Red Zone = Below)
- **AI Insights**: Google Gemini-powered strategic analysis (click "Generate AI Analysis")

### **Tab 2: Regional Context**
- **Geospatial Mapping**: Interactive Mapbox visualization of target + regional peers
- **Regional Metrics**: Peer count, average company age, market size, top sectors
- **Auto-Imputation**: Missing coordinates filled with regional mean

### **Tab 3: Competitor Scout**
- **Deep Learning Engine**: PyTorch autoencoder identifies 5 most similar competitors
- **One-Click Analysis**: Switch target to any competitor (preserves peer matching)

---

## 🔧 Data Pipeline

### Phase 1: Feature Engineering (CAT_A_3littlemusketeers.ipynb)

**Input**: `champions_group_data.xlsx`

**Step 1: Data Cleaning**
- Parse financial strings ("1.5B", "100M", "50K") → numeric values
- Extract years, clean coordinates (validate bounds)
- Map SIC/NAICS codes → 10 industry sectors
- Detect shell companies (low revenue + low employees)

**Step 2: Name Normalization**
- `vacuum_micro_breaks()`: Join fragmented characters ("d e p a r t m e n t" → "department")
- `greedy_stitch()`: Reconstruct abbreviated company names using word frequency analysis

**Step 3: Feature Engineering**
| Feature | Formula | Purpose |
|---------|---------|---------|
| `Rev_per_Employee` | Revenue ÷ Employees | Productivity benchmark |
| `IT_Spend_per_Employee` | IT Budget ÷ Employees | Digital intensity |
| `Digital_Maturity` | IT Spend ÷ Revenue | Tech adoption rate |
| `Company_Age` | 2026 - Year Founded | Maturity indicator |
| `Master_Description` | Company Name + Industries + Description | TF-IDF vectorization |

**Step 4: Hybrid Similarity Matrix Generation**

Uses **ColumnTransformer pipeline**:
```
Input Features:
├─ Numeric (12 cols): Employees, Revenue, Market Value, IT Spend, Hardware counts
│  └─ Processing: SimpleImputer (median) → RobustScaler
├─ Categorical (6 cols): Ownership Type, Entity Type, Legal Status, Sector, etc.
│  └─ Processing: SimpleImputer (most_frequent) → OneHotEncoder
└─ Text (1 col): Master_Description
   └─ Processing: TfidfVectorizer (200 features, English stop words removed)

Output: X_combined = [Scaled Numeric | One-Hot Categorical | TF-IDF Text]
                    Shape: (8559 × [12+89+200]) = (8559 × 301)

Cosine Similarity: similarity_df = cosine_similarity(X_combined)
                  Shape: 8559 × 8559 (586 MB pickle)
                  Index: DUNS Number (for O(1) peer lookup)
```

**Output**: 
- `processed_dashboard_data.csv` — 8,559 rows × 33 columns (NO NaNs)
- `similarity_df.pkl` — Pre-computed 8559×8559 similarity matrix

---

## 🎯 Peer Selection Logic

### Primary Strategy: Cosine Similarity (Fast & Intelligent)
```python
sim_scores = similarity_df.loc[target_duns].sort_values(ascending=False)
top_50_peers = sim_scores.index[1:51]  # Exclude self, take top 50
```

**Why Cosine Similarity?**
- Matches companies across **multiple dimensions** (financials + operations + industry + description)
- Captures nuance: Two IT-heavy companies in different sectors still match
- Avoids false positives from simple category matching

### Fallback Strategy: Sector + Market Position
If target DUNS not in similarity matrix:
```python
peers = companies where (Sector == target_sector) AND (Market_Position == target_size)
```
---

## 📋 Sample Workflow

1. **Open Dashboard** → Defaults to "Anning Shuangyi" (if available in data)
2. **Use Sidebar** to filter by Country → Province → Sector → Company Size
3. **View Performance Scorecard** → See where company ranks (percentile vs peers)
4. **Analyze Position Matrix** → Understand efficiency vs industry trend
5. **Click "Generate AI Analysis"** → Get Gemini-powered strategic insights
6. **Switch to Regional Map** → See geographic distribution of competitors
7. **Open Competitor Scout** → Explore 5 deep-learning-identified alternatives
8. **One-click Analysis** → Click "Analyze" button to pivot to any competitor

---

## 📦 Project Structure

```
Datathon 2026/
├── CAT_A_3littlemusketeers.ipynb                    # Data pipeline (Phase 1)
├── dashboard.py                            # Streamlit dashboard
├── README.md                           # This file
│
├──[INPUT DATA]
   ├── champions_group_data.xlsx           # Raw company data
   ├── imputed_ownership_results.csv       # Pre-computed ownership types
│
└── [GENERATED OUTPUT]
    ├── processed_dashboard_data.csv    # Clean data (8,559 rows × 33 cols)
    └── similarity_df.pkl               # Cosine similarity matrix (586 MB)
```

---

## 🔐 Configuration

### Edit Gemini API Key
**File**: `dashboard.py` (Line 31)
```python
GEMINI_API_KEY = "AIzaSyDYjIXSxR-6h2nT86mIt1WwSTd7hwZOByg"
```

Get a free API key: https://ai.google.dev
---

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| Data Load Time | <1 sec |
| Peer Lookup | <100 ms (pre-computed similarity) |
| Dashboard Render | 2-5 sec (first load) |
| AI Insight Generation | 3-8 sec (depends on Gemini API) |
| Geographic Map | 1-2 sec (500+ points) |
| Autoencoder Training | 10-15 sec (first run) |

---

## 🐛 Known Limitations

1. **Similarity Matrix Size**: 586 MB pickle file (loads as array in memory)
2. **China Geocoding**: Free pgeocode/Nominatim often fails for Chinese addresses
3. **Gemini API Rate Limits**: Free tier allows ~60 requests/minute
4. **Missing Coordinates**: Auto-imputes with regional mean (may skew map)
5. **Shell Company Detection**: Heuristic-based (low revenue + low employees)

---

**Happy Analyzing! 🎯**
