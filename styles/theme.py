MAIN_STYLE = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    :root {
        --bg:        #f8fafc;
        --card:      #ffffff;
        --primary:   #0ea5e9;
        --primary-dk:#0284c7;
        --text:      #0f172a;
        --text-muted:#64748b;
        --border:    #e2e8f0;
        --success:   #10b981;
        --danger:    #ef4444;
        --warning:   #f59e0b;
        --radius:    10px;
    }

    html, body, .stApp {
        background-color: var(--bg) !important;
        color: var(--text) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stBottom"] {
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid var(--border) !important;
    }

    .panel {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }

    .page-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.3px;
        margin-bottom: 1.2rem;
        padding-bottom: 0.7rem;
        border-bottom: 2px solid var(--border);
    }

    .callout {
        background: #f0f9ff;
        border-left: 3px solid var(--primary);
        padding: 0.75rem 1rem;
        border-radius: 0 6px 6px 0;
        margin: 0.6rem 0;
        font-size: 0.9rem;
    }
    .callout-danger  { background: #fef2f2; border-left-color: var(--danger);  }
    .callout-success { background: #f0fdf4; border-left-color: var(--success); }
    .callout-warning { background: #fffbeb; border-left-color: var(--warning); }

    [data-testid="stMetricValue"] { color: var(--primary) !important; font-weight: 700 !important; }
    [data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size: 0.82rem !important; }
    [data-testid="metric-container"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1rem 1.2rem !important;
    }

    .stButton > button, .stDownloadButton > button {
        background-color: var(--primary) !important;
        color: white !important;
        border: none !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        transition: background 0.2s;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: var(--primary-dk) !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        border-bottom: 2px solid var(--border) !important;
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--text-muted) !important;
        font-weight: 500 !important;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--primary) !important;
        border-bottom: 2px solid var(--primary) !important;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        background: var(--card) !important;
    }

    section[data-testid="stSidebar"] .stRadio label {
        font-size: 0.88rem !important;
        color: var(--text) !important;
    }

    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent !important; }
</style>
"""
