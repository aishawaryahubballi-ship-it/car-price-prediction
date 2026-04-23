import pandas as pd
import tkinter as tk
from tkinter import messagebox
from sklearn.linear_model import LinearRegression

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("car_price_prediction_.csv")
df = df.dropna()

print("Columns in dataset:")
print(df.columns)

# ---------------- FIND PRICE COLUMN ---------------- #
price_column = None
for col in df.columns:
    if "price" in col.lower():
        price_column = col
        break

if price_column is None:
    print("❌ No price column found. Check dataset!")
    exit()

print("Using price column:", price_column)

# ---------------- PREPROCESS ---------------- #
df = pd.get_dummies(df)

X = df.drop(price_column, axis=1)
y = df[price_column]

# Train model
model = LinearRegression()
model.fit(X, y)

columns = X.columns

# ---------------- GUI ---------------- #
root = tk.Tk()
root.title("Car Price Predictor")
root.geometry("500x500")

# -------- VARIABLES -------- #
year_var = tk.StringVar()
engine_var = tk.StringVar()
mileage_var = tk.StringVar()
condition_var = tk.StringVar()

brand_var = tk.StringVar()
fuel_var = tk.StringVar()
trans_var = tk.StringVar()

# -------- TITLE -------- #
tk.Label(root, text="Car Price Predictor", font=("Arial", 16)).pack(pady=10)

# -------- INPUT FIELDS -------- #
def create_input(label, var):
    frame = tk.Frame(root)
    frame.pack(pady=5)

    tk.Label(frame, text=label, width=20, anchor="w").pack(side="left")
    tk.Entry(frame, textvariable=var).pack(side="right")

create_input("Year", year_var)
create_input("Engine Size", engine_var)
create_input("Mileage", mileage_var)
create_input("Condition", condition_var)

# -------- DROPDOWNS -------- #
def create_dropdown(label, var, options):
    frame = tk.Frame(root)
    frame.pack(pady=5)

    tk.Label(frame, text=label, width=20, anchor="w").pack(side="left")
    tk.OptionMenu(frame, var, *options).pack(side="right")

# Extract dropdown options
brands = sorted([col.replace("Brand_", "") for col in columns if col.startswith("Brand_")])
fuels = sorted([col.replace("Fuel Type_", "") for col in columns if col.startswith("Fuel Type_")])
transmissions = sorted([col.replace("Transmission_", "") for col in columns if col.startswith("Transmission_")])

create_dropdown("Brand", brand_var, brands)
create_dropdown("Fuel Type", fuel_var, fuels)
create_dropdown("Transmission", trans_var, transmissions)

# -------- PREDICT FUNCTION -------- #
def predict_price():
    try:
        # Empty validation
        if not year_var.get() or not engine_var.get() or not mileage_var.get() or not condition_var.get():
            messagebox.showwarning("Error", "Fill all numeric fields!")
            return

        if not brand_var.get() or not fuel_var.get() or not trans_var.get():
            messagebox.showwarning("Error", "Select all dropdown values!")
            return

        # Convert to numbers safely
        try:
            year = float(year_var.get())
            engine = float(engine_var.get())
            mileage = float(mileage_var.get())
            condition = float(condition_var.get())
        except:
            messagebox.showwarning("Error", "Enter valid numbers only!")
            return

        # Create input dataframe
        input_data = pd.DataFrame(columns=columns)
        input_data.loc[0] = 0

        # Fill numeric values
        if "Year" in columns:
            input_data.at[0, "Year"] = year
        if "Engine Size" in columns:
            input_data.at[0, "Engine Size"] = engine
        if "Mileage" in columns:
            input_data.at[0, "Mileage"] = mileage
        if "Condition" in columns:
            input_data.at[0, "Condition"] = condition

        # Fill categorical values
        brand_col = "Brand_" + brand_var.get()
        fuel_col = "Fuel Type_" + fuel_var.get()
        trans_col = "Transmission_" + trans_var.get()

        if brand_col in columns:
            input_data.at[0, brand_col] = 1

        if fuel_col in columns:
            input_data.at[0, fuel_col] = 1

        if trans_col in columns:
            input_data.at[0, trans_col] = 1

        # Prediction
        prediction = model.predict(input_data)[0]

        result_label.config(text=f"Predicted Price: ₹ {round(prediction, 2)}")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# -------- BUTTON -------- #
tk.Button(root, text="Predict Price", command=predict_price, bg="green", fg="white").pack(pady=20)

# -------- RESULT LABEL -------- #
result_label = tk.Label(root, text="Predicted Price: ", font=("Arial", 12))
result_label.pack(pady=10)

# -------- RUN APP -------- #
root.mainloop()