from collections import defaultdict

from Comparitive_models.KNN import KNN1
from Comparitive_models.CNN import CNN
from Comparitive_models.DiT import Diffusion_transformer
from Comparitive_models.SVM import SVM
from Comparitive_models.CNN_Resnet import CNN_Resnet
from Comparitive_models.proposed_model import proposed_model
from Comparitive_models.HGNN import HGNN
from Comparitive_models.Without_Attention import Without_Attention
import numpy as np
from sklearn.model_selection import train_test_split
from Sub_Functions import Evaluate

def load_data(data): # Function used to load the data

    feat = np.load(f"data_loader/{data}_Features.npy")[:,:,:]  # Loads the encoded dna sequences in variable feat
    label = np.load(f"data_loader/{data}_labels.npy")  # Loads the categorical label in the variable label
    return feat,label


def train_test_split1(data,percent):
    feat = np.load(f"data_loader/{data}_Features.npy")[:,:,:]  #Loads the encoded dna sequences in variable feat
    label = np.load(f"data_loader/{data}_labels.npy")  # Loads the categorical label in the variable label
    # We are doing the below steps to take equal amount of data from all the classes
    class_0_indices = np.where(label == 0)[0]  # this line chooses all the 0-label index in the label data
    class_1_indices = np.where(label == 1)[0]  # this line chooses all the 1-label index in the label data
    class_2_indices = np.where(label == 2)[0]  # this line chooses all the 2-label index in the label data

    np.random.seed(42)
    selected_class_0 = np.random.choice(class_0_indices, 100,
                                        replace=False)  # randomly chooses 1000 indices from the class_0_indices
    selected_class_1 = np.random.choice(class_1_indices, 100,
                                        replace=False)  # randomly chooses 1000 indices from the class_1_indices
    selected_class_2 = np.random.choice(class_2_indices, 50,
                                        replace=False)  # randomly chooses 1000 indices from the class_2_indices

    selected_indices = np.concatenate(
        [selected_class_0, selected_class_1,selected_class_2])  # joining all the classes together
    np.random.shuffle(selected_indices)  # randomly shuffles the  selected indices

    balanced_feat = feat[selected_indices]  # getting the original data from the feat
    balanced_label = label[selected_indices]  # getting the original data from the labels
    data_size = balanced_feat.shape[0]  # Checks the shape of balanced_feat to convert the training_percentage to integer
    actual_percentage = int((data_size / 100) * percent)  # Converted the float training percentage to integer
    training_sequence = balanced_feat[:actual_percentage]  # splitting the training data
    training_labels = balanced_label[:actual_percentage]  # splitting the training label
    testing_sequence = balanced_feat[actual_percentage:]   # splitting the testing sequence
    testing_labels = balanced_label[actual_percentage:]     # splitting the Testing labels

    return training_sequence,testing_sequence,training_labels,testing_labels   #The function  train_test_split1 return the training and testing data



def train_test_split2(data,percent):
    feat = np.load(f"data_loader/{data}_Features.npy")  # Loads the encoded dna sequences in variable feat
    label = np.load(f"data_loader/{data}_labels.npy")  # Loads the categorical label in the variable label
    # We are doing the below steps to take equal amount of data from all the classes
    class_0_indices = np.where(label == 0)[0]  # this line chooses all the 0-label index in the label data
    class_1_indices = np.where(label == 1)[0]  # this line chooses all the 1-label index in the label data
    class_2_indices = np.where(label == 2)[0]  # this line chooses all the 2-label index in the label data

    np.random.seed(42)
    selected_class_0 = np.random.choice(class_0_indices, 300,
                                        replace=False)  # randomly chooses 1000 indices from the class_0_indices
    selected_class_1 = np.random.choice(class_1_indices, 300,
                                        replace=False)  # randomly chooses 1000 indices from the class_1_indices
    # selected_class_2 = np.random.choice(class_2_indices, 300,
    #                                     replace=False)  # randomly chooses 1000 indices from the class_2_indices

    selected_indices = np.concatenate(
        [selected_class_0, selected_class_1])  # joining all the classes together
    np.random.shuffle(selected_indices)  # randomly shuffles the  selected indices

    balanced_feat = feat[selected_indices]  # getting the original data from the feat
    balanced_label = label[selected_indices]  # getting the original data from the labels
    data_size = balanced_feat.shape[0]  # Checks the shape of balanced_feat to convert the training_percentage to integer
    actual_percentage = int(data_size * percent)  # Converted the float training percentage to integer
    training_sequence = balanced_feat[:actual_percentage]  # splitting the training data
    training_labels = balanced_label[:actual_percentage]  # splitting the training label
    testing_sequence = balanced_feat[actual_percentage:]   # splitting the testing sequence
    testing_labels = balanced_label[actual_percentage:]     # splitting the Testing labels

    return training_sequence,testing_sequence,training_labels,testing_labels   #The function  train_test_split1 return the training and testing data



def models_return_metrics(data, epochs, ok=True, percents=None, force_retrain=False):
    import os
    from Comparitive_models.proposed_model import proposed_model

    training_percentages = percents if percents is not None else [40, 50, 60, 70, 80, 90]

    # model_registry = {
    #     "BBO_CFAT": BBO_CFAT_1,
    #     "CNN": CNN_1,
    #     "CNN_LSTM": CNN_LSTM_1,
    #     "EAI": ELAI_1,
    #     "PM_WA": PM_WA_1,
    #     "RNN": RNN_1,
    #     "SAE_CNN": SAE_CNN
    # }


    model_registry = {
        # "KNN": KNN1,
        # "CNN": CNN,
        # "CNN_Resnet": CNN_Resnet,
        # "SVM": SVM,
        # "DiT": Diffusion_transformer,
        # "HGNN": HGNN,
        "WA": Without_Attention
    }

    if ok:
        for model_name, model_fn in model_registry.items():
            print(f"\n==== Training model: {model_name} ====")
            all_metrics = []

            for percent in training_percentages:
                print(f"  → Training {model_name} with {percent}% training data...")

                # Load and preprocess data
                # feat1, label1 = load_data(data)
                # feat, label = balance2(data, feat1, label1)
                x_train, x_test, y_train, y_test = train_test_split1(data=data, percent=percent)

                # Train and evaluate model
                metrics = model_fn(x_train, x_test, y_train, y_test, epochs)

                # Collect metrics
                all_metrics.append(metrics)

            # Save after all percentages
            save_path = f"Temp/{data}/Comp/{model_name}/all_metrics.npy"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, np.array(all_metrics, dtype=object))

            print(f"✔ Saved all metrics for {model_name} to {save_path}")

            # return (BBO_CFAT_metrics_all, CNN_metrics_all,CNN_LSTM_metrics_all,
            #         EAI_metrics_all, PM_WA_metrics_all,RNN_metrics_all,SAE_CNN_metrics_all) # returning all the metrics

    else:
        A=["KNN", "CNN", "CNN_Resnet", "SVM", "DiT", "HGNN", "WA", "proposed_model"]
        model_registry = {
            "KNN": KNN1,
        "CNN": CNN,
        "CNN_Resnet": CNN_Resnet,
        "SVM": SVM,
        "DiT": Diffusion_transformer,
        "HGNN": HGNN,
        "WA": Without_Attention
        }

        for model_name, model_fn in model_registry.items():
            print(f"\n==== Training model: {model_name} ====")
            all_metrics = []


            print(f"  → Training {model_name} with  training data...")

            # Load and preprocess data
            feat1, label1 = load_data(data)
            # feat, label = balance(data, feat1, label1)
            x_train, x_test, y_train, y_test = train_test_split1(data=data ,percent=percents)

            # Train and evaluate model
            metrics = model_fn(x_train, x_test, y_train, y_test, epochs)

            # Collect metrics
            all_metrics.append(metrics)

            # Save after all percentages
            save_path = f"Temp/{data}/KF/{model_name}/all_metrics.npy"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, np.array(all_metrics, dtype=object))

            print(f"✔ Saved all metrics for {model_name} to {save_path}")
        # return (BBO_metrics1,CNN_metrics1,CNN_LSTM_metrics1,
        #         ELAI_metrics1,PM_WA_metrics1,RNN_metrics1,SAE_CNN_metrics1,PM_metrics_1)




def train_test_splitter(feat, label, test_size=0.2, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)

    feat = np.array(feat)
    label = np.array(label)

    assert len(feat) == len(label)

    # Group data by class
    class_data = defaultdict(list)
    for f, l in zip(feat, label):
        class_data[l].append(f)

    filtered_feats = []
    filtered_labels = []

    for cls, items in class_data.items():
        items = np.array(items)
        n = len(items)
        if n > 200:
            selected_indices = np.random.choice(n, 200, replace=False)
            selected = items[selected_indices]
        else:
            selected = items

        filtered_feats.extend(selected)
        filtered_labels.extend([cls] * len(selected))

    # Convert to array and shuffle together
    filtered_feats = np.array(filtered_feats)
    filtered_labels = np.array(filtered_labels)

    indices = np.arange(len(filtered_feats))
    np.random.shuffle(indices)

    filtered_feats = filtered_feats[indices]
    filtered_labels = filtered_labels[indices]

    # Train/test split
    split_point = int(len(filtered_feats) * (1 - test_size))

    X_train = filtered_feats[:split_point]
    X_test = filtered_feats[split_point:]
    y_train = filtered_labels[:split_point]
    y_test = filtered_labels[split_point:]

    return X_train, X_test, y_train, y_test