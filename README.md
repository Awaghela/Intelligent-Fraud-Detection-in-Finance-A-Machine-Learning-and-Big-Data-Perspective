# Fraud Detection Visual Analytics Dashboard

An interactive **Streamlit** dashboard for exploring credit card fraud, visualizing risk patterns, and comparing machine learning models across two datasets:

- **FraudTrain (Raw)** – rich transactional, customer, and merchant attributes.
- **CreditCard (PCA)** – anonymized PCA components (V1–V28), Time, Amount, and fraud labels.

The app lets you:

- Inspect **class imbalance** and sample transactions
- Explore **temporal, demographic, and merchant-level fraud patterns**
- Train and compare multiple **ML models** (Logistic Regression, Random Forest, Gradient Boosting, optional XGBoost)
- Compare **raw vs PCA** feature representations side-by-side.

## Folder contents

- `app.py` – main Streamlit app
- `requirements.txt` – Python dependencies
- `fraudTrain.csv` – raw fraud dataset
- `creditcard.csv` – PCA-style dataset

## How to run

```bash
# 1. Create & activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate        # On macOS/Linux
# .venv\Scripts\activate         # On Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```
