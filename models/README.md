# models/

Place the following four files in this directory before running the app:

| File | Description |
|---|---|
| `xgboost_model.pkl` | Trained XGBoost classifier |
| `preprocessor.pkl` | sklearn ColumnTransformer / Pipeline |
| `selected_features.pkl` | List/array of feature indices for BiLSTM input |
| `bilstm_model.pth` | PyTorch state-dict for the BiLSTM model |

These files are loaded at startup via `utils/model_loader.py`.
