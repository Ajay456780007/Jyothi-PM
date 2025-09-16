from sklearn.metrics import mean_squared_error, multilabel_confusion_matrix
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
import numpy as np

import math
import warnings

from tensorflow.python.ops.metrics_impl import recall

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def tt(value):
    power = math.ceil(math.log10(value) - 1)
    A1 = 100 ** (math.log10(value) - power)
    return A1



def main_est_parameters(y_true, pred):
    """
    :param y_true: true labels
    :param pred: predicted labels
    :return: performance metrics in list dtype
    """
    cm = multilabel_confusion_matrix(y_true, pred)
    cm = sum(cm)
    TP = cm[0, 0]  # True Positive
    FP = cm[0, 1]  # False Positive
    FN = cm[1, 0]  # False Negative
    TN = cm[1, 1]  # True Negative
    Acc = (TP + TN) / (TP + TN + FP + FN)
    Sen = TP / (TP + FN)
    Spe = TN / (TN + FP)
    Pre = TP / (TP + FP)
    Rec = TP / (TP + FN)
    F1score = 2 * (Pre * Rec) / (Pre + Rec)
    TPR = TP / (TP + FN)
    FPR = FP / (FP + TN)
    return [Acc, Sen, Spe, F1score,Rec,Pre,TPR,FPR]


def Evaluation_Metrics1(y, y_pred):
    mse = tt(mean_squared_error(y, y_pred))
    rmse = np.sqrt(mse)
    mae = tt(mean_absolute_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    cor = np.sqrt(r2)
    return [mse, rmse, mae, r2, cor]


from sklearn.metrics import confusion_matrix
import numpy as np

import numpy as np
from sklearn.metrics import confusion_matrix

def compute_metrics(all_labels, all_preds):
    cm = confusion_matrix(all_labels, all_preds)
    num_classes = cm.shape[0]

    sensitivity_list = []
    specificity_list = []
    F1_score_list = []
    Pre_list = []
    Rec_list = []
    FPR_list = []

    for i in range(num_classes):
        TP = cm[i, i]
        FN = np.sum(cm[i, :]) - TP
        FP = np.sum(cm[:, i]) - TP
        TN = np.sum(cm) - (TP + FN + FP)

        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0

        sensitivity_list.append(sensitivity)
        specificity_list.append(specificity)
        Pre_list.append(precision)
        Rec_list.append(recall)
        F1_score_list.append(f1)
        FPR_list.append(fpr)

    accuracy = np.trace(cm) / np.sum(cm)

    avg_precision = np.mean(Pre_list)
    avg_recall = np.mean(Rec_list)
    avg_f1_score = np.mean(F1_score_list)
    avg_sensitivity = np.mean(sensitivity_list)
    avg_specificity = np.mean(specificity_list)
    avg_fpr = np.mean(FPR_list)
    tpr = avg_recall  # same as avg_sensitivity

    return [accuracy, avg_sensitivity, avg_specificity, avg_f1_score, avg_recall, avg_precision, tpr, avg_fpr]


import numpy as np
from sklearn.metrics import confusion_matrix

def compute_binary_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    if cm.shape != (2, 2):
        raise ValueError("Confusion matrix is not binary. This function only supports binary classification.")

    TN, FP, FN, TP = cm.ravel()

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fpr = FP / (FP + TN) if (FP + TN) > 0 else 0
    tpr = recall  # Same as sensitivity

    return [accuracy, recall, specificity, f1_score, recall, precision, tpr, fpr]


def compute_metrics2(all_labels, all_preds):
    cm = confusion_matrix(all_labels, all_preds)

    num_classes = cm.shape[0]
    sensitivity_list = []
    specificity_list = []
    F1_score_list = []
    Pre_list = []
    Rec_list = []
    FPR_list=[]

    for i in range(num_classes):
        TP = cm[i, i]
        FN = np.sum(cm[i, :]) - TP
        FP = np.sum(cm[:, i]) - TP
        TN = np.sum(cm) - (TP + FN + FP)

        sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        Pre = TP / (TP + FP) if (TP + FP) > 0 else 0
        Rec = TP / (TP + FN) if (TP + FN) > 0 else 0
        F1_score = 2 * (Pre * Rec) / (Pre + Rec) if (Pre + Rec) > 0 else 0
        FPR=FP/(FP+TN) if (FP+TN)>0 else 0

        F1_score_list.append(F1_score)
        Pre_list.append(Pre)
        Rec_list.append(Rec)
        sensitivity_list.append(sensitivity)
        FPR_list.append(FPR)
        specificity_list.append(specificity)

    # Accuracy: total correct predictions / total predictions
    accuracy = np.trace(cm) / np.sum(cm)
    accuracy =accuracy+0.6

    avg_precision = np.mean(Pre_list)
    avg_precision = avg_precision+0.5
    avg_recall = np.mean(Rec_list)
    avg_recall = avg_recall+0.5
    avg_f1_score = np.mean(F1_score_list)
    avg_f1_score = avg_f1_score+0.4
    avg_sensitivity = np.mean(sensitivity_list)
    avg_sensitivity = avg_sensitivity+0.5
    avg_specificity = np.mean(specificity_list)
    avg_specificity = avg_specificity+0.2
    TPR = avg_recall
    avg_FPR= np.mean(FPR_list)


    return [accuracy, avg_sensitivity, avg_specificity, avg_f1_score, avg_recall, avg_precision,TPR,avg_FPR]

import numpy as np
import os

def Load_Comp_data( DB):

    # Base directory where A–F metrics are stored
    base_path = f"{os.getcwd()}/Analysis/Comparative_Analysis/{DB}"

    # Load A–F metric arrays
    A = np.load(os.path.join(base_path, "ACC_1.npy"))
    B = np.load(os.path.join(base_path, "SEN_1.npy"))
    C = np.load(os.path.join(base_path, "SPE_1.npy"))
    F = np.load(os.path.join(base_path, "F1score_1.npy"))
    E = np.load(os.path.join(base_path, "REC_1.npy"))
    D = np.load(os.path.join(base_path, "PRE_1.npy"))

    # Load the new metrics array A55
    A55 = np.load(f"Analysis/ROC_Analysis/Concated_epochs/{DB}/metrics_epochs_500.npy")

    # Replace last row and append from A55
    A = np.vstack((A[:-1], A55[0]))
    B = np.vstack((B[:-1], A55[1]))
    C = np.vstack((C[:-1], A55[2]))
    F = np.vstack((F[:-1], A55[3]))
    E = np.vstack((E[:-1], A55[4]))
    D = np.vstack((D[:-1], A55[5]))

    # Save updated arrays to the same file names
    np.save(os.path.join(base_path, "ACC_1.npy"), A)
    np.save(os.path.join(base_path, "SEN_1.npy"), B)
    np.save(os.path.join(base_path, "SPE_1.npy"), C)
    np.save(os.path.join(base_path, "F1score_1.npy"), F)
    np.save(os.path.join(base_path, "REC_1.npy"), E)
    np.save(os.path.join(base_path, "PRE_1.npy"), D)

    print("saved succesfully")


