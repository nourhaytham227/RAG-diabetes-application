import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.preprocessing import  LabelEncoder
import xgboost as xgb
import joblib
import os
from dotenv import load_dotenv
load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH")

def preprocess_data(data: dict) -> pd.DataFrame:
    mapping = {'never': 0, 'No Info': 1, 'ever': 2, 'former': 3, 'current': 4}
    gender_mapping = {('Male').lower(): 0, ('Female').lower(): 1}
    data = pd.DataFrame([data], columns=['gender', 'age', 'hypertension', 'heart_disease', 'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']) #same order as the model was trained on
    data['smoking_history'] = data['smoking_history'].map(mapping)
    data['gender'] = data['gender'].map(gender_mapping)
    data = pd.DataFrame.to_numpy(data)
    return data

if __name__ == "__main__":
    data= pd.read_csv('diabetes_prediction_dataset.csv')

    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    #training a simple XGBoost model for diabetes prediction
    def train_model(X,y):
        le= LabelEncoder()
        le_gender = LabelEncoder()
        X['gender'] = le_gender.fit_transform(X['gender'])
        X['smoking_history'] = le.fit_transform(X['smoking_history'])
        scaler = StandardScaler()
        
        x_train, x_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)

        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

        booster = xgb.XGBClassifier()
        booster.fit(x_train, y_train)

        report = classification_report(y_test, booster.predict(x_test))
        
        return booster, report



    model, report = train_model(X,y)

    results = f"Classification Report:\n{report}"

    print(results)

    #storing the model in a file
    if not os.path.exists(os.path.dirname(MODEL_PATH)):
        os.makedirs(os.path.dirname(MODEL_PATH))
        print(f"Created directory: {os.path.dirname(MODEL_PATH)}")

    joblib.dump(model, MODEL_PATH)

    #the agent returns the prediction as a dict, so we need to preprocess the data accordingly


