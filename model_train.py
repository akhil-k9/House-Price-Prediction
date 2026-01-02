import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("house_price.csv")

# Split features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save trained model
with open("house_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as house_model.pkl")
