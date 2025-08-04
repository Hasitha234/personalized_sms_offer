from src.load_data import load_customer_data
from src.preprocess import *
from src.segment import find_optimal_k, train_kmeans, attach_clusters

df = load_customer_data("data/marketing_campaign.csv")
df = handle_missing_values(df)
df = process_date(df)
df = calculate_total_spent(df)
df = encode_categories(df)
features = scale_features(df)
X_scaled = scale_features(features)


print("Final features for clustering: ", X_scaled.shape)

find_optimal_k(X_scaled, max_k=10)

k=4
model, labels = train_kmeans(X_scaled, k=k)

df_clustered = attach_clusters(df, labels)
print(df_clustered[['ID', 'TotalSpent', 'Recency', 'Cluster']].head())