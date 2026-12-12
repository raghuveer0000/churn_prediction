
from pathlib import Path

import joblib
import torch
import torch.nn as nn
import streamlit as st


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


# BiLSTM Architecture
class BiLSTM(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            128,
            2,
            bidirectional=True,
            dropout=0.3,
            batch_first=True
        )
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        hn = torch.cat((hn[-2], hn[-1]), dim=1)
        return self.sigmoid(self.fc(hn))


@st.cache_resource
def load_assets():
    """Load trained models and preprocessing artifacts."""

    xgb = joblib.load(MODEL_DIR / "xgboost_model.pkl")
    pre = joblib.load(MODEL_DIR / "preprocessor.pkl")
    sel = joblib.load(MODEL_DIR / "selected_features.pkl")

    bilstm = BiLSTM(len(sel))

    state_dict = torch.load(
        MODEL_DIR / "bilstm_model.pth",
        map_location=torch.device("cpu")
    )

    bilstm.load_state_dict(state_dict)
    bilstm.eval()

    return xgb, pre, sel, bilstm
