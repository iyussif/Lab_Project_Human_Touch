import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import os

# -------- Load the feature CSV --------
feature_file = "/home/iyussif/Documents/Human touch/Nall_motions_features_avg_sensor.csv"  # replace with your file
df = pd.read_csv(feature_file)

# -------- Separate features and motion labels --------
X = df.drop(columns=["motion"])
y_true = df["motion"]  # for visualization only

# -------- Standardize features (important for KMeans) --------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------- KMeans clustering --------
k = 4  # number of motions
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add predicted cluster to DataFrame
df["cluster"] = clusters

# -------- PCA for 2D visualization --------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))
for cluster_id in range(k):
    plt.scatter(
        X_pca[clusters == cluster_id, 0],
        X_pca[clusters == cluster_id, 1],
        label=f"Cluster {cluster_id}",
        s=100,
        alpha=0.7
    )

# Optional: plot true motion labels for comparison
for i, motion in enumerate(y_true):
    plt.text(X_pca[i, 0], X_pca[i, 1], motion[0].upper(), fontsize=9, alpha=0.8)

plt.title("KMeans Clustering of Motion Segments (PCA 2D Projection)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.grid(True)
plt.show()

# -------- Optional: print cluster assignments --------
print(df[["motion", "cluster"]])

# -------- Save the KMeans model and scaler --------
model_dir = "/home/iyussif/Documents/Human touch/models"
os.makedirs(model_dir, exist_ok=True)  # create folder if it doesn't exist

# Save KMeans
model_path = os.path.join(model_dir, "kmeans_motion_model.joblib")
joblib.dump(kmeans, model_path)
print(f"KMeans model saved at: {model_path}")

# Save Scaler (important for real-time inference)
scaler_path = os.path.join(model_dir, "scaler_motion.joblib")
joblib.dump(scaler, scaler_path)
print(f"Scaler saved at: {scaler_path}")