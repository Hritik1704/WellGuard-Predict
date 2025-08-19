import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import  os

# Ensure models directory
os.makedirs('models',  exist_ok=True)

# Train Heart Disease Model
heart_df = pd.read_csv('data/heart.csv')
X_heart = heart_df.drop('target', axis=1)
y_heart = heart_df['target']
heart_model = RandomForestClassifier()
heart_model.fit(X_heart, y_heart)
joblib.dump(heart_model, 'models/heart.pkl')

# Train Diabetes Model
diab_df = pd.read_csv('data/diabetes.csv')
X_diab = diab_df.drop('Outcome', axis=1)
y_diab = diab_df['Outcome']
diab_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
diab_model.fit(X_diab, y_diab)
joblib.dump(diab_model, 'models/diabetes.pkl')

print("Models trained and saved to 'models/' folder.")
