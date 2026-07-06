# Ingestion commands
python -m app.injection.processor data\true_data          # ingest true data
python -m app.injection.processor data\noisy_sample_10 noisy   # ingest 10-file noisy sample
python -m app.injection.processor data --wipe             # wipe collection + ingest everything