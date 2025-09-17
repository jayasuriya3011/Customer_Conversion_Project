# AIML_Clickstream_Customer_Conversion_Clean

Clean, modular, advanced implementation for the AIML Clickstream — Customer Conversion project.

Structure:
- src/ (features.py, models.py, clustering.py, utils.py)
- train.py (train classification + regression)
- predict.py (run predictions)
- data/ (train.csv, test.csv)
- requirements.txt

Quickstart (Linux/macOS/Windows WSL):

```bash
unzip AIML_Clickstream_Customer_Conversion_Clean.zip
cd AIML_Clickstream_Customer_Conversion_Clean
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train models on provided train.csv (with hyperparameter tuning)
python train.py --data data/train.csv --out_dir artifacts --tune --use_xgb

# Predict on test.csv
python predict.py --model artifacts/classifier.joblib --regressor artifacts/regressor.joblib --input data/test.csv --out predictions.csv
```

Notes:
- If xgboost installation fails, the code will still run using scikit-learn's RandomForest.
- The repository includes synthetic train/test data so you can run end-to-end without changing code.
