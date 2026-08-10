import time
import os
import pandas as pd
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from aqua_ml_pipeline import InferenceEngine
import logging

# Configure Logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
WATCH_DIRECTORY = "data/incoming"
PROCESSED_DIRECTORY = "data/processed"
MODELS_PATH = "models"

class NewDataHandler(FileSystemEventHandler):
    def __init__(self, engine):
        self.engine = engine

    def on_created(self, event):
        if event.is_directory:
            return
        
        if event.src_path.endswith(('.xlsx', '.csv')):
            logger.info(f"New data detected: {event.src_path}")
            self.process_file(event.src_path)

    def process_file(self, file_path):
        try:
            # 1. Read Data
            if file_path.endswith('.xlsx'):
                df_new = pd.read_excel(file_path)
            else:
                df_new = pd.read_csv(file_path)
            
            logger.info(f"Processing {len(df_new)} rows...")
            
            # 2. Perform Inference
            predictions = self.engine.predict(df_new)
            df_new['anomaly_prediction'] = predictions
            
            # 3. Handle Alerts
            leaks = df_new[df_new['anomaly_prediction'] == 'leak']
            if not leaks.empty:
                logger.warning(f"!!! CRITICAL: {len(leaks)} leaks detected !!!")
                for _, row in leaks.iterrows():
                    logger.warning(f"Leak Alert in Zone {row.get('zone_id', 'Unknown')}!")
            
            # 4. Save results and move file
            timestamp = int(time.time())
            output_name = f"result_{timestamp}_{os.path.basename(file_path)}"
            if not os.path.exists(PROCESSED_DIRECTORY):
                os.makedirs(PROCESSED_DIRECTORY)
                
            df_new.to_csv(os.path.join(PROCESSED_DIRECTORY, output_name.replace('.xlsx', '.csv')), index=False)
            logger.info(f"Results saved to {PROCESSED_DIRECTORY}/{output_name}")
            
        except Exception as e:
            logger.error(f"Failed to process file {file_path}: {str(e)}")

def start_monitor():
    # Ensure directories exist
    for d in [WATCH_DIRECTORY, PROCESSED_DIRECTORY]:
        if not os.path.exists(d):
            os.makedirs(d)
            logger.info(f"Created directory: {d}")

    # Load Model
    logger.info("Loading ML Model...")
    try:
        engine = InferenceEngine(
            os.path.join(MODELS_PATH, 'aqua_model.joblib'),
            os.path.join(MODELS_PATH, 'aqua_processor.joblib')
        )
    except Exception as e:
        logger.error(f"Could not load model: {e}")
        return

    # Start Watchdog
    event_handler = NewDataHandler(engine)
    observer = Observer()
    observer.schedule(event_handler, WATCH_DIRECTORY, recursive=False)
    
    logger.info(f"Starting real-time monitor on {WATCH_DIRECTORY}...")
    logger.info("Drop an Excel/CSV file into the folder to trigger inference.")
    
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        logger.info("Monitor stopped.")
    observer.join()

if __name__ == "__main__":
    start_monitor()
