from src.data.ingestion import load_data


churn_df = load_data(
    "data/raw/Churn_Modelling.csv"
)

telco_df = load_data(
    "data/raw/Telco_customer_churn.xlsx"
)

print("Churn Modelling:", churn_df.shape)
print("IBM Telco:", telco_df.shape)