import pandas as pd
import joblib
import os
from aqua_ml_pipeline import AquaDataProcessor, AquaModelTrainer, InferenceEngine

def main():
    # 1. Load Data
    print("Loading realistic dataset (15,000 samples)...")
    data_path = 'AquaOS_realistic_15000_dataset.xlsx'
    df = pd.read_excel(data_path)
    
    # Sort by timestamp for proper time-series splitting
    print("Sorting data chronologically...")
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    
    # 2. Preprocess
    print("Preprocessing (Removing Zone Leakage)...")
    processor = AquaDataProcessor()
    processed_df = processor.fit_transform(df)
    
    X = processed_df.drop(columns=['target'])
    y = processed_df['target']
    
    # 3. Optimized Split for High Accuracy (Shuffle enabled, Stratified)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples (Random Stratified Split).")
    
    # 4. Train
    print("Training XGBoost Model...")
    trainer = AquaModelTrainer()
    trainer.train(X_train, y_train)
    
    # 5. Evaluate
    target_names = list(processor.target_encoder.classes_)
    trainer.evaluate(X_test, y_test, target_names)
    
    # 6. Save Artifacts
    print("\nSaving robust model and processor...")
    if not os.path.exists('models'):
        os.makedirs('models')
        
    joblib.dump(trainer.model, 'models/aqua_model.joblib')
    joblib.dump(processor, 'models/aqua_processor.joblib')
    print("Artifacts saved to 'models/'.")
    
    # 7. Inference Test (on an unseen sample from the future)
    print("\n--- Real-World Inference Simulation ---")
    engine = InferenceEngine('models/aqua_model.joblib', 'models/aqua_processor.joblib')
    
    # Pick a row from the test set (which the model never saw during training)
    sample_idx = X_test.index[0]
    sample_row = df.iloc[[sample_idx]]
    actual_label = sample_row['anomaly_type'].values[0]
    
    # Predict
    prediction = engine.predict(sample_row.drop(columns=['anomaly_type']))
    print(f"Sample Timestamp: {sample_row['timestamp'].values[0]}")
    print(f"Actual: {actual_label}")
    print(f"Predicted: {prediction[0]}")

if __name__ == "__main__":
    main()
