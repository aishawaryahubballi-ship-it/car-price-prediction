import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# STEP 1: Load dataset
df = pd.read_csv("car_price_prediction_.csv")

print("Data loaded")
print(df.head())

# 🔍 VERY IMPORTANT (see column names)
print("Columns:", df.columns)

# STEP 2: Clean data
df = df.dropna()

# Convert text to numbers
df = pd.get_dummies(df)

# ✅ STEP 3: Split data (FIXED)
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# STEP 4: Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained ✅")

# STEP 5: Predict
prediction = model.predict(X_test)

print("Sample Prediction:", prediction[0])
print("Actual Price:", y_test.iloc[0])

# STEP 6: Accuracy
score = r2_score(y_test, prediction)
print("Accuracy (R2 Score):", score)