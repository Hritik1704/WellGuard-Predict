import joblib
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

heart_model =  joblib.load(os.path.join(MODEL_DIR, 'heart.pkl'))
diabetes_model = joblib.load(os.path.join(MODEL_DIR, 'diabetes.pkl'))

def predict_heart(data):
    return float(heart_model.predict_proba([data])[0][1])

def predict_diabetes(data):
    return float(diabetes_model.predict_proba([data])[0][1])

