import pandas as pd
from sklearn.preprocessing import StandardScaler

def handle_missing_values(df):
    df = df.copy()
    df = df[df['Income'].notnull()]
    return df


def process_date(df):
    df = df.copy()
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format = '%d-%m-%Y')
    df['Customer_For_Days'] = (pd.to_datetime("today") - df['Dt_Customer']).dt.days
    df = df.drop('Dt_Customer', axis = 1)
    return df


def calculate_total_spent(df):
    df = df.copy()
    spend_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    df['TotalSpent'] = df[spend_cols].sum(axis=1)
    return df


def encode_categories(df):
    df = df.copy()
    df = pd.get_dummies(df, columns=['Education', 'Marital_Status'], drop_first=True)
    return df



def select_features(df):
    return df[['Income', 'Recency', 'Customer_for_Days', 'TotalSpent', 'Kidhome', 'Teenhome', 'NumWebPurchases', 'NumStorePurchases']]


def scale_features(df):
    scaler = StandardScaler()
    return scaler.fit_transform(df)
