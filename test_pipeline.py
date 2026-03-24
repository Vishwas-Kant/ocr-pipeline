from pathlib import Path
from src.pipeline.document_pipeline import pipeline

images = [Path("non_existent1.jpg"), Path("non_existent2.jpg")]
print("Testing batch processing...")
try:
    results = pipeline.process_batch(images)
    print("Success! Processed length:", len(results))
except Exception as e:
    print("Error:", e)
