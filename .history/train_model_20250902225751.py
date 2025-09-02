import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
import joblib

# --- 1. Load Data ---
try:
    # IMPORTANT: Replace 'vehicle_data.csv' with the actual name of your dataset file.
    df = pd.read_csv("vehicle_data.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: Dataset file not found. Please check the filename and path.")
    exit()

# --- 2. Define Target and Features ---
# IMPORTANT: Replace 'price' with the name of your target column (the one you want to predict).
target_column = 'price'

if target_column not in df.columns:
    print(f"Error: Target column '{target_column}' not found in the dataset.")
    exit()

X = df.drop(target_column, axis=1)
y = df[target_column]

# --- 3. Extract Feature Information for the App ---
# This part creates the metadata that app.py uses to build the UI
print("Extracting feature information...")
features_info = {}
for col in X.columns:
    if pd.api.types.is_numeric_dtype(X[col]):
        features_info[col] = {
            'type': 'numeric',
            'mean': X[col].mean() # Used for default value in the app
        }
    else:
        # For categorical features, get the unique values
        unique_options = X[col].unique().tolist()
        features_info[col] = {
            'type': 'categorical',
            'options': unique_options
        }

# --- 4. Create Preprocessing Pipelines ---
# Separate pipelines for numeric and categorical features
numeric_features = [col for col, info in features_info.items() if info['type'] == 'numeric']
categorical_features = [col for col, info in features_info.items() if info['type'] == 'categorical']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')), # Fill missing values
    ('scaler', StandardScaler()) # Scale numeric data
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')) # Convert categories to numbers
])

# --- 5. Create the Main Preprocessor ---
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 6. Define the Model ---
# We use a RandomForestRegressor, a powerful and common model for this task.
model = RandomForestRegressor(n_estimators=100, random_state=42)

# --- 7. Create and Train the Full Pipeline ---
# This pipeline combines preprocessing and the model training in one step.
full_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                ('regressor', model)])

print("Training the model... This might take a few moments.")
full_pipeline.fit(X, y)
print("Model training complete.")

# --- 8. Bundle Everything for Saving ---
# We save the trained pipeline, the feature info, and the target column name
# into a single dictionary, just like app.py expects.
model_data_to_save = {
    'model': full_pipeline,
    'features_info': features_info,
    'target_column': target_column
}

# --- 9. Save the File ---
joblib.dump(model_data_to_save, 'model.joblib')
print("Model and feature info successfully saved to 'model.joblib'")