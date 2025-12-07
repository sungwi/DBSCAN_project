import os
os.environ["SCIPY_ARRAY_API"] = "1"

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import train_test_split
import joblib

def encodeAndStandardize(X, y, scaler, maritalOHE):
    Xres = pd.DataFrame(index=X.index)

    yres = y.map({
        'Existing Customer': 0,
        'Attrited Customer': 1
    })

    # One hot encode Marital_Status
    marital_encoded = maritalOHE.transform(X[['Marital_Status']])
    marital_cols = [f'Marital_Status_{val}' for val in maritalOHE.categories_[0]]
    marital_df = pd.DataFrame(marital_encoded, columns=marital_cols, index=X.index)
    Xres = pd.concat([Xres, marital_df], axis=1)

    Xres['Gender'] = X['Gender'].map({'M': 0, 'F': 1})

    education_map = {
        'Unknown': 0,
        'Uneducated': 1,
        'High School': 2,
        'College': 3,
        'Graduate': 4,
        'Post-Graduate': 5,
        'Doctorate': 6
    }
    Xres['Education_Level'] = X['Education_Level'].map(education_map)

    card_map = {
        'Blue': 0,
        'Silver': 1,
        'Gold': 2,
        'Platinum': 3
    }
    Xres['Card_Category'] = X['Card_Category'].map(card_map)

    income_map = {
        'Unknown': 0,
        'Less than $40K': 1,
        '$40K - $60K': 2,
        '$60K - $80K': 3,
        '$80K - $120K': 4,
        '$120K +': 5
    }
    Xres['Income_Category'] = X['Income_Category'].map(income_map)

    numeric_cols = [
        'Customer_Age', 'Dependent_count', 'Months_on_book',
        'Total_Relationship_Count', 'Months_Inactive_12_mon',
        'Contacts_Count_12_mon', 'Credit_Limit', 'Total_Revolving_Bal',
        'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt',
        'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
    ]

    Xres[numeric_cols] = scaler.transform(X[numeric_cols])

    return Xres, yres


def genData(X, y):
    categorical_features = [
        'Gender', 'Education_Level', 'Marital_Status',
        'Income_Category', 'Card_Category'
    ]

    smote_nc = SMOTENC(categorical_features=categorical_features)
    Xres, yres = smote_nc.fit_resample(X, y)

    return Xres, yres

# Splits the data into training and testing sets
# Encodes categorical features and standardizes numerical features
# Generates synthetic data in the training set to address class imbalance
def splitData(df, test_size=0.2):
    unique_marital_statuses = [df['Marital_Status'].unique()]
    maritalOHE = OneHotEncoder(categories=unique_marital_statuses, sparse_output=False, drop=None)
    maritalOHE.fit(df[['Marital_Status']])

    target_col = 'Attrition_Flag'

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y
    )

    # Fit the standardization scaler to only the training data to avoid leakage with the test set
    # Should be done before generating data to avoid skewing the distribution as well
    scaler = StandardScaler()
    numeric_cols = [
        'Customer_Age', 'Dependent_count', 'Months_on_book',
        'Total_Relationship_Count', 'Months_Inactive_12_mon',
        'Contacts_Count_12_mon', 'Credit_Limit', 'Total_Revolving_Bal',
        'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt',
        'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio'
    ]
    scaler.fit(X_train[numeric_cols])

    # Only generate synthetic data for the training set to avoid data leakage from the test set
    X_train, y_train = genData(X_train, y_train)

    X_train, y_train = encodeAndStandardize(X_train, y_train, scaler, maritalOHE)
    X_test, y_test = encodeAndStandardize(X_test, y_test, scaler, maritalOHE)

    # Save the scaler to undo standardization later if needed
    # joblib.dump(scaler, "scaler.pkl")

    return X_train, X_test, y_train, y_test

