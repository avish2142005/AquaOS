import pandas as pd
import numpy as np
import joblib
import os
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class AquaDataProcessor:
    """Ultra-Advanced Processor with Domain Physics Ratios."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.target_encoder = LabelEncoder()
        self.is_fitted = False

    def engineer_features(self, df):
        df = df.copy()
        
        # 1. Temporal Sine/Cosine
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            hour = df['timestamp'].dt.hour
            df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
            df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        
        # 2. Physics Ratios (The "90%" attempt)
        df['flow_diff'] = df['inlet'] - df['outlet']
        df['pressure_drop'] = df['pressure_in'] - df['pressure_out']
        
        # Normalized Flow Diff (Leakage index independent of zone size)
        df['leak_index'] = df['flow_diff'] / (df['inlet'] + 1e-6)
        
        # Pressure Impedance (How much pressure is lost per unit flow)
        df['impedance'] = df['pressure_drop'] / (df['inlet'] + 1e-6)
        
        # Demand-Supply Gap
        df['supply_gap'] = df['demand'] - df['supply']
        df['gap_ratio'] = df['supply_gap'] / (df['demand'] + 1e-6)
        
        # Night-time flow index (Leaks are most visible at night when demand is 0)
        # We simulate this by checking if it's night AND flow_diff is still high
        is_night = ((df['timestamp'].dt.hour >= 23) | (df['timestamp'].dt.hour <= 5)).astype(int)
        df['night_leak_signal'] = is_night * df['flow_diff']

        # 3. Drop Leaking Features
        cols_to_drop = ['timestamp', 'zone_id', 'zone_name', 'leak_flag']
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
        
        return df

    def fit_transform(self, df):
        if 'anomaly_type' in df.columns:
            df['target'] = self.target_encoder.fit_transform(df['anomaly_type'])
            df = df.drop(columns=['anomaly_type'])
        df = self.engineer_features(df)
        numerical_cols = df.columns.drop(['target']) if 'target' in df.columns else df.columns
        df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
        self.is_fitted = True
        return df

    def transform(self, df):
        if 'anomaly_type' in df.columns:
            df['target'] = self.target_encoder.transform(df['anomaly_type'])
            df = df.drop(columns=['anomaly_type'])
        df = self.engineer_features(df)
        numerical_cols = df.columns.drop(['target']) if 'target' in df.columns else df.columns
        df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        return df

class AquaModelTrainer:
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=1000,
            max_depth=10,
            learning_rate=0.01,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=1,
            reg_lambda=10,
            random_state=42,
            eval_metric='mlogloss'
        )

    def train(self, X, y):
        self.model.fit(X, y)
        return self.model

    def evaluate(self, X, y, target_names):
        y_pred = self.model.predict(X)
        acc = accuracy_score(y, y_pred)
        print(f"\n--- Robust Model Performance ---")
        print(f"Accuracy: {acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y, y_pred, target_names=target_names))
        return acc

class InferenceEngine:
    def __init__(self, model_path, processor_path):
        self.model = joblib.load(model_path)
        self.processor = joblib.load(processor_path)

    def predict(self, raw_data):
        if isinstance(raw_data, dict):
            raw_data = pd.DataFrame([raw_data])
        processed_data = self.processor.transform(raw_data)
        if 'target' in processed_data.columns:
            X = processed_data.drop(columns=['target'])
        else:
            X = processed_data
        predictions = self.model.predict(X)
        decoded_preds = self.processor.target_encoder.inverse_transform(predictions)
        return decoded_preds
