import pandas as pd

def load_customer_data(path):
    df = pd.read_csv(path, sep = '\t')
    return df