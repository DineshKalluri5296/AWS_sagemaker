# sagemaker_linear_learner.py

import pandas as pd
import numpy as np
import boto3
import sagemaker
from sagemaker import Session
from sklearn.model_selection import train_test_split
import io
import os
import sagemaker.amazon.common as smac

# ----------------------------
# 1. Load and preprocess data
# ----------------------------
df = pd.read_csv("insurance.csv")

# One-hot encode categorical variables
df = pd.get_dummies(df, columns=["sex", "smoker", "region"], drop_first=True)

X = df.drop("charges", axis=1)
y = df["charges"]

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ----------------------------
# 2. Create SageMaker session and S3 paths
# ----------------------------
sagemaker_session = sagemaker.Session()
bucket_name = "dinesh-sagemaker-345"  # Replace with your bucket
prefix = "linear-model"
role = sagemaker.get_execution_role()

# S3 path for training data
key = "insurance_train"
s3_train_path = f"s3://{bucket_name}/{prefix}/train/{key}"

# ----------------------------
# 3. Convert data to SageMaker format and upload
# ----------------------------
buf = io.BytesIO()
smac.write_numpy_to_dense_tensor(buf, X_train.values.astype('float32'), y_train.values.astype('float32'))
buf.seek(0)

boto3.resource('s3').Bucket(bucket_name).Object(os.path.join(prefix, 'train', key)).upload_fileobj(buf)
print("Data uploaded to:", s3_train_path)

# ----------------------------
# 4. Set output location and container
# ----------------------------
output_location = f"s3://{bucket_name}/{prefix}/output"
container = sagemaker.image_uris.retrieve("linear-learner", boto3.Session().region_name)

# ----------------------------
# 5. Create Linear Learner estimator
# ----------------------------
linear = sagemaker.estimator.Estimator(
    container,
    role,
    instance_count=1,
    instance_type="ml.c4.xlarge",
    output_path=output_location,
    sagemaker_session=sagemaker_session
)

linear.set_hyperparameters(
    feature_dim=X_train.shape[1],  # number of features
    predictor_type="regressor",
    mini_batch_size=4,
    epochs=6,
    num_models=32,
    loss="absolute_loss"
)

# ----------------------------
# 6. Train the model
# ----------------------------
linear.fit({"train": s3_train_path})
print("Training job completed!")

# Deploy model
predictor = linear.deploy(
    initial_instance_count=1,
    instance_type="ml.m4.xlarge",
    endpoint_name="linear-learner-endpoint"
)
print("Endpoint deployed!")


from sagemaker.predictor import Predictor
from sagemaker.serializers import CSVSerializer
from sagemaker.deserializers import JSONDeserializer

# Configure predictor to handle CSV input/output
predictor.serializer = CSVSerializer()
predictor.deserializer = JSONDeserializer()

# Example: predict on first 5 test samples
X_test_sample = X_test.iloc[:5].values
response = predictor.predict(X_test_sample)
print("Predictions:", response)

