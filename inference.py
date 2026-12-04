# inference.py  (on the predict branch)
import joblib
import pandas as pd
 
model = joblib.load("models/loan_model.pkl")
 
def predict(applicant: dict) -> str:
    X = pd.DataFrame([applicant])
    return "approve" if model.predict(X)[0] == 1 else "reject"
 
if __name__ == "__main__":
    print(predict({"income": 52000, "loan_amount": 300000, "credit_score": 742}))
