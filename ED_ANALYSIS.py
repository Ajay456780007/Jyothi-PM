import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from collections import Counter
from imblearn.over_sampling import KMeansSMOTE
import os


def Apply_smote(n_clusters=3, save_dir="data_loader"):
    """
    Apply KMeans-based clustering and KMeansSMOTE to generate synthetic data
    for a more balanced set of pseudo-labeled DNA sequences.

    Parameters:
    - n_clusters: Number of KMeans clusters (which become pseudo-labels)
    - sample_size: Number of sequences to sample from the dataset
    - save_dir: Directory to save the resampled features and labels
    """
    # === Load the one-hot encoded DNA features
    sample_size = 20000
    features_path = os.path.join(save_dir, "Zea_mays_Features.npy")
    X = np.load(features_path)[:sample_size, :1024, :]  # Shape: (N, 1024, 4)
    # print("Loaded shape:", X.shape)

    # === Flatten for clustering and SMOTE (from 3D to 2D)
    X_flat = X.reshape(X.shape[0], -1)  # (N, 1024*4 = 4096)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_flat)
    print("Cluster label counts (before SMOTE):", Counter(labels))

    # === Reshape back to 3D and save original data with labels before SMOTE
    X_reshaped = X_flat.reshape(-1, 1024, 4)  # optional if X is unchanged
    os.makedirs("data_loader/Without_smote/", exist_ok=True)
    np.save(os.path.join("data_loader/Without_smote/Zea_mays_Features.npy"), X_reshaped)
    np.save(os.path.join("data_loader/Without_smote/Zea_mays_labels.npy"), labels)
    # print("Saved pre-SMOTE data and labels:")
    # print(" - Zea_mays_Features_original.npy")
    # print(" - Zea_mays_labels_original.npy")

    # np.save("data_loader/Without_snote/Zea_mays_Features.npy", )
    # === Apply KMeansSMOTE for balancing each cluster
    print("Applying KMeansSMOTE to balance Dataset...")
    kmeans_smote = KMeansSMOTE(random_state=42, cluster_balance_threshold=0.001)
    X_resampled, y_resampled = kmeans_smote.fit_resample(X_flat, labels)
    print("Cluster label counts (after SMOTE):", Counter(y_resampled))

    # === Reshape back to original one-hot format (N, 1024, 4)
    X_resampled_3d = X_resampled.reshape(-1, 1024, 4)

    # === Save resampled features and pseudo-labels
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "Zea_mays_Features.npy"), X_resampled_3d)
    np.save(os.path.join(save_dir, "Zea_mays_labels.npy"), y_resampled)
    print("Saved files:\n - Zea_mays_Features.npy\n - Zea_mays_labels.npy")


import customtkinter as ctk
import tkinter as tk

# Configure appearance and theme
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

# Main app window
app = ctk.CTk()
# Global variable to store result
result_var = tk.StringVar()


# Callback for YES
def on_yes():
    result_var.set('Yes')  # Set result to 'y'
    popup.destroy()


# Callback for NO
def on_no():
    result_var.set('No')  # Set result to 'n'
    popup.destroy()


# Function to open popup and wait for response
def open_popup(text, title="Confirm Action"):
    global popup
    popup = ctk.CTkToplevel(app)

    # Define popup size
    popup_width = 300
    popup_height = 150

    # Get screen width and height
    screen_width = popup.winfo_screenwidth()
    screen_height = popup.winfo_screenheight()

    # Calculate position x, y to center the popup
    x = int((screen_width / 2) - (popup_width / 2))
    y = int((screen_height / 2) - (popup_height / 2))

    popup.geometry(f"{popup_width}x{popup_height}+{x}+{y}")
    popup.title(title)

    label = ctk.CTkLabel(popup, text=text, font=("Arial", 16))
    label.pack(pady=20)

    # Frame to hold Yes/No buttons
    button_frame = ctk.CTkFrame(popup, fg_color="transparent")
    button_frame.pack(pady=10)

    yes_button = ctk.CTkButton(button_frame, text="Yes", command=on_yes, width=100)
    yes_button.pack(side="left", padx=10)

    no_button = ctk.CTkButton(button_frame, text="No", command=on_no, width=100)
    no_button.pack(side="left", padx=10)

    # Wait for the popup to close before continuing
    popup.grab_set()
    app.wait_window(popup)

    # After popup closes, get result
    response = result_var.get()
    # print(f"User selected: {response}")  # 'y' or 'n'
    return response
