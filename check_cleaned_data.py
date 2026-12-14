
import pandas as pd

# Load cleaned delivery dataset
deliveries = pd.read_csv(
    "cleaned_data/deliveries_cleaned.csv"
)

# Load match dataset
matches = pd.read_csv(
    "dataset/matches.csv"
)

print("========== CLEANED DATA VERIFICATION ==========")

print("\nDELIVERIES DATA")
print("Shape:", deliveries.shape)

print("\nDelivery columns:")
print(deliveries.columns.tolist())

print("\nFirst 5 delivery records:")
print(deliveries.head())

print("\nMATCHES DATA")
print("Shape:", matches.shape)

print("\nMatch columns:")
print(matches.columns.tolist())

print("\nFirst 5 match records:")
print(matches.head())

print("\nVerification completed!")
