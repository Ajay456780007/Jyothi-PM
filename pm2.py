import os
import numpy as np
import tensorflow as tf
import torch
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (LayerNormalization, Add, Dense, GlobalAveragePooling1D,
                                     Lambda, Conv1D, Concatenate, Reshape,
                                     Attention, MultiHeadAttention)
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter

from Sub_Functions.Evaluate import compute_binary_metrics, compute_metrics
from keras.utils import plot_model

# === Noise helper ===
def add_noise(x, noise_level):
    noise = tf.random.normal(shape=tf.shape(x), mean=0.0, stddev=noise_level)
    return x + noise


# === Diffusion Transformer ===
def diffusion_transformer(input_shape=(1024, 4), embed_dim=128, num_head=2, ff_dim=256):
    inputs = Input(shape=input_shape)
    x = Lambda(lambda x: add_noise(x, noise_level=0.1))(inputs)
    x = Conv1D(embed_dim, kernel_size=3, padding="same", activation="relu")(x)
    x = LayerNormalization()(x)

    attention_out = MultiHeadAttention(num_heads=num_head, key_dim=embed_dim)(x, x)
    x = Add()([x, attention_out])
    x = LayerNormalization()(x)

    ff = Dense(ff_dim, activation="relu")(x)
    ff = Dense(embed_dim)(ff)
    x = Add()([x, ff])
    x = LayerNormalization()(x)

    return Model(inputs=inputs, outputs=x)


# === HGNN Layer ===
def generate_sparse_incidence_matrix(num_nodes, num_edges, num_ones):
    H = np.zeros((num_nodes, num_edges), dtype=np.float32)
    indices = set()
    while len(indices) < num_ones:
        i = np.random.randint(0, num_nodes)
        j = np.random.randint(0, num_edges)
        indices.add((i, j))
    for (i, j) in indices:
        H[i, j] = 1.0
    return H


def hgnn_layer(node_features, incidence_matrix):
    H = tf.constant(incidence_matrix, dtype=tf.float32)
    HT = tf.transpose(H)
    dv = tf.reduce_sum(H, axis=1) + tf.keras.backend.epsilon()
    de = tf.reduce_sum(H, axis=0) + tf.keras.backend.epsilon()

    DV_inv_sqrt = tf.linalg.tensor_diag(tf.math.rsqrt(dv))
    DE_inv = tf.linalg.tensor_diag(1.0 / de)

    theta = tf.Variable(tf.random.normal((node_features.shape[-1], 128)), trainable=True)
    result = DV_inv_sqrt @ H @ DE_inv @ HT @ DV_inv_sqrt @ node_features @ theta
    return tf.nn.relu(result)


# === Fusion Attention ===
def hybrid_attention_block(seq, graph):
    self_attn = Attention()([seq, seq])
    mha = MultiHeadAttention(num_heads=2, key_dim=128)(self_attn, graph)
    fused = Concatenate()([self_attn, mha])
    fused = GlobalAveragePooling1D()(fused)
    return Dense(128, activation='relu')(fused)


# === Full Model ===
def build_full_model():
    input_seq = Input(shape=(1024, 4), name="onehot_input")

    dit = diffusion_transformer(input_shape=(1024, 4))
    seq_output = dit(input_seq)

    seq_pooled = GlobalAveragePooling1D()(seq_output)
    seq_reshaped = Reshape((1, 128))(seq_pooled)

    node_features = tf.random.normal((10, 128))
    incidence_matrix = generate_sparse_incidence_matrix(num_nodes=10, num_edges=5, num_ones=10)
    graph_out = hgnn_layer(node_features, incidence_matrix)
    graph_out = tf.expand_dims(graph_out, axis=0)
    graph_out = Lambda(lambda x: tf.tile(x[0], [tf.shape(x[1])[0], 1, 1]))([graph_out, input_seq])

    fused = hybrid_attention_block(seq_reshaped, graph_out)
    output = Dense(3, activation='softmax')(fused)

    return Model(inputs=input_seq, outputs=output)


# === Load One-hot Data ===
# X = np.load("dataset/onehot_cluster_output/onehot_sequences_reshaped.npy")  # (N, 1024, 4)
# Y = np.load("dataset/onehot_cluster_output/Zea_mays_labels.npy")  # (N,)

# print("Loaded:", X.shape, Y.shape)

def proposed_model2(x_train, x_test, y_train, y_test, train_percent, DB, epochs,with_smote):
    if with_smote:
        import os
        from sklearn.utils.class_weight import compute_class_weight
        from sklearn.metrics import classification_report, confusion_matrix
        from Sub_Functions.Evaluate import compute_binary_metrics

        # === Model Setup
        model = build_full_model()
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.summary()

        # === Class Weights
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weights_dict = dict(enumerate(class_weights))

        # === Directories
        ep=epochs
        Checkpoint_dir = f"Checkpoints/With_smote/{DB}/TP_{train_percent}"
        os.makedirs(Checkpoint_dir, exist_ok=True)
        metric_path = f"Analysis/Performance_Analysis/With_smote/{DB}/"
        os.makedirs(metric_path, exist_ok=True)

        base_epochs = [1, 2, 3, 4, 5]
        prev_epoch = 0

        # === Load Previous Checkpoint (if exists)
        for ep in reversed(base_epochs):
            ckt_path = os.path.join(Checkpoint_dir, f"model_epoch_{ep}.weights.h5")
            metrics_path = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{ep}.npy")
            if os.path.exists(ckt_path) and os.path.exists(metrics_path):
                print(f"Found existing full checkpoint and metrics for epoch {ep}, loading and resuming...")
                model.load_weights(ckt_path)
                prev_epoch = ep
                break

        metrics_all = {}
        for end_epochs in base_epochs:
            if end_epochs <= prev_epoch:
                continue

            print(f"\nTraining from epoch {prev_epoch + 1} to {end_epochs} for TP={train_percent}%...")

            ckt_path = os.path.join(Checkpoint_dir, f"model_epoch_{end_epochs}.weights.h5")
            metrics_path = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{end_epochs}.npy")

            # === Continue Training
            model.fit(
                x_train, y_train,
                epochs=end_epochs,
                initial_epoch=prev_epoch,
                batch_size=32,
                validation_split=0.2,
                class_weight=class_weights_dict
            )
            plot_model(model,
                       to_file='model_architecture.png',  # Output file
                       show_shapes=True,  # Show tensor shapes
                       show_layer_names=True,  # Show layer names
                       expand_nested=True,  # Show nested models if any
                       dpi=800)
            # === Save Checkpoint
            model.save_weights(ckt_path)
            print(f"Checkpoint saved at: {ckt_path}")

            # === Predict and Evaluate
            preds = model.predict(x_test)
            # pred = (preds > 0.5).astype(int)
            pred=np.argmax(preds,axis=1)
            if y_test.ndim > 1:
                y_true = np.argmax(y_test, axis=1)
            else:
                y_true = y_test

            metrics = compute_metrics(y_true, pred)
            metrics_all[end_epochs] = metrics

            # Save metrics if needed
            np.save(metrics_path, metrics)

            prev_epoch = end_epochs

        return metrics_all
    else:

        import os
        from sklearn.utils.class_weight import compute_class_weight
        from sklearn.metrics import classification_report, confusion_matrix
        from Sub_Functions.Evaluate import compute_binary_metrics

        # === Model Setup
        model = build_full_model()
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.summary()

        # === Class Weights
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weights_dict = dict(enumerate(class_weights))

        # === Directories
        ep = epochs
        Checkpoint_dir = f"Checkpoints/Without_smote/{DB}/TP_{train_percent}"
        os.makedirs(Checkpoint_dir, exist_ok=True)
        metric_path = f"Analysis/Performance_Analysis/Withou=p_smote/{DB}/"
        os.makedirs(metric_path, exist_ok=True)

        base_epochs = [1, 2, 3, 4, 5]
        prev_epoch = 0

        # === Load Previous Checkpoint (if exists)
        for ep in reversed(base_epochs):
            ckt_path = os.path.join(Checkpoint_dir, f"model_epoch_{ep}.weights.h5")
            metrics_path = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{ep}.npy")
            if os.path.exists(ckt_path) and os.path.exists(metrics_path):
                print(f"Found existing full checkpoint and metrics for epoch {ep}, loading and resuming...")
                model.load_weights(ckt_path)
                prev_epoch = ep
                break

        metrics_all = {}
        for end_epochs in base_epochs:
            if end_epochs <= prev_epoch:
                continue

            print(f"\nTraining from epoch {prev_epoch + 1} to {end_epochs} for TP={train_percent}%...")

            ckt_path = os.path.join(Checkpoint_dir, f"model_epoch_{end_epochs}.weights.h5")
            metrics_path = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{end_epochs}.npy")

            # === Continue Training
            model.fit(
                x_train, y_train,
                epochs=end_epochs,
                initial_epoch=prev_epoch,
                batch_size=32,
                validation_split=0.2,
                class_weight=class_weights_dict
            )
            plot_model(model,
                       to_file='model_architecture2.png',  # Output file
                       show_shapes=True,  # Show tensor shapes
                       show_layer_names=True,  # Show layer names
                       expand_nested=True,  # Show nested models if any
                       dpi=800)
            # === Save Checkpoint
            model.save_weights(ckt_path)
            print(f"Checkpoint saved at: {ckt_path}")

            # === Predict and Evaluate
            preds = model.predict(x_test)
            # pred = (preds > 0.5).astype(int)
            pred = np.argmax(preds, axis=1)
            if y_test.ndim > 1:
                y_true = np.argmax(y_test, axis=1)
            else:
                y_true = y_test

            metrics = compute_metrics(y_true, pred)
            metrics_all[end_epochs] = metrics

            # Save metrics if needed
            np.save(metrics_path, metrics)

            prev_epoch = end_epochs

        return metrics_all
