
print("IPL PROJECT STARTED SUCCESSFULLY!")

import pandas as pd

matches = pd.read_csv("dataset/matches.csv")
deliveries = pd.read_csv("dataset/deliveries.csv")

print("Total matches:", len(matches))
print("Total deliveries:", len(deliveries))

print("\nMatches columns:")
print(matches.columns.tolist())

print("\nDeliveries columns:")
print(deliveries.columns.tolist())

print("\nDataset loaded successfully!")
