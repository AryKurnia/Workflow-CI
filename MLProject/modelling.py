# from preprocess import preprocess_data
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import random
import numpy as np
import os
import warnings
import sys

n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 505
max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 37

x_train_path = sys.argv[3]
y_train_path = sys.argv[4]

# Memuat dataset menggunakan path dinamis yang ditangkap
X_train = pd.read_csv(x_train_path)
y_train = pd.read_csv(y_train_path)



if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)
 
    # Split train dan temp (gabungan test + val) — 80% train, 20% sisanya
    X_train, X_test, y_train, y_test = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    input_example = X_train[0:5]
    n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 505
    max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 37
 
    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
        model.fit(X_train, y_train)
 
        predicted_qualities = model.predict(X_test)
 
        mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        input_example=input_example
        )
        model.fit(X_train, y_train)
        # Log metrics
        accuracy = model.score(X_test, y_test)
        mlflow.log_metric("accuracy", accuracy)

