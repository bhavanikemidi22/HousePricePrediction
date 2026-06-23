import pandas as pd
import joblib

model = joblib.load("model/house_price_model.pkl")

square_feet = float(input("Enter Square Footage: "))
bedrooms = int(input("Enter Bedrooms: "))
bathrooms = int(input("Enter Bathrooms: "))

features = pd.DataFrame({
    "SquareFootage": [square_feet],
    "Bedrooms": [bedrooms],
    "Bathrooms": [bathrooms]
})

predicted_price = model.predict(features)

print(f"\nPredicted House Price: ${predicted_price[0]:,.2f}")