# Importing all necessary functions and classes
import os
import keras
import numpy as np
from sklearn.model_selection import StratifiedKFold
from Sub_Functions.Load_data import models_return_metrics, train_test_split1, train_test_split2, load_data, \
    train_test_splitter
from termcolor import cprint, colored
# from Proposed_Model.proposed_model import Proposed_model
from Comparitive_models.KNN import KNN1
from Comparitive_models.CNN import CNN
from Comparitive_models.DiT import Diffusion_transformer
from Comparitive_models.SVM import SVM
from Comparitive_models.CNN_Resnet import CNN_Resnet
from Comparitive_models.proposed_model import proposed_model
from Proposed_Model.pm2 import proposed_model2
from Comparitive_models.HGNN import HGNN
from Comparitive_models.Without_Attention import Without_Attention


class Analysis:
    def __init__(self, Data):
        self.lab = None
        self.feat = None
        self.DB = Data
        self.save = False

    def Data_loading(self):
        self.feat = np.load(f"data_loader/{self.DB}_Features.npy")[:, :512, :]
        self.lab = np.load(f"data_loader/{self.DB}_labels.npy")

    def TP_Analysis(self):
        self.Data_loading()
        tr = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        models_return_metrics(self.DB, ok=True, epochs=1)

        perf_names = ["ACC", "SEN", "SPE", "F1score", "REC", "PRE", "TPR", "FPR"]
        files_name = [f"Analysis/Comparative_Analysis/{self.DB}/{name}_1.npy" for name in perf_names]
        A = ["KNN", "CNN", "CNN_Resnet", "SVM", "DiT", "HGNN", "WA", "proposed_model"]
        A = np.load(f"Temp/{self.DB}/Comp/KNN/all_metrics.npy", allow_pickle=True).tolist()
        B = np.load(f"Temp/{self.DB}/Comp/CNN/all_metrics.npy", allow_pickle=True).tolist()
        C = np.load(f"Temp/{self.DB}/Comp/CNN_Resnet/all_metrics.npy", allow_pickle=True).tolist()
        D = np.load(f"Temp/{self.DB}/Comp/SVM/all_metrics.npy", allow_pickle=True).tolist()
        E = np.load(f"Temp/{self.DB}/Comp/DiT/all_metrics.npy", allow_pickle=True).tolist()
        F = np.load(f"Temp/{self.DB}/Comp/HGNN/all_metrics.npy", allow_pickle=True).tolist()
        G = np.load(f"Temp/{self.DB}/Comp/WA/all_metrics.npy", allow_pickle=True).tolist()

        all_models = [A, B, C, D, E, F, G]

        for j in range(len(perf_names)):
            new = []
            for model_metrics in all_models:
                x = [row[j] for row in model_metrics]
                new.append(x)
                if self.save:
                    np.save(files_name[j], np.array(new))

    def KF_Analysis(self):
        self.Data_loading()
        kr = [6, 7, 8, 9, 10]
        model = {
            "KNN": KNN1,
            "CNN": CNN,
            "CNN_Resnet": CNN_Resnet,
            "SVM": SVM,
            "DiT": Diffusion_transformer,
            "HGNN": HGNN,
            "WA": Without_Attention,
            "PM": proposed_model
        }

        for model_name, model_fn in model.items():
            if os.path.isfile(f"Temp/KF/{self.DB}/{model_name}.npy"):
                print(f"Skipping the {model_name}_model as it has already been run")
                continue

            output = []
            for i in range(len(kr)):
                kr[i] = 2
                kf = StratifiedKFold(n_splits=kr[i], shuffle=True, random_state=42)
                kfold = kf.split(self.feat, self.lab)
                out = []
                for k, (train, test) in enumerate(kfold):
                    feat1, label1 = load_data(self.DB)
                    x_train, x_test, y_train, y_test = train_test_split1(data=self.DB, percent=70)

                    # Train and evaluate model
                    model2 = model_fn(x_train, x_test, y_train, y_test, 1)
                    out.append(model2)
                a = np.array(out)
                mean = np.mean(a, axis=0)
                output.append(mean)

            os.makedirs(f"Temp/KF/{self.DB}", exist_ok=True)
            np.save(f"Temp/KF/{self.DB}/{model_name}.npy", np.array(output))

        A = np.load(f"Temp/KF/{self.DB}/KNN.npy")
        B = np.load(f"Temp/KF/{self.DB}/CNN.npy")
        C = np.load(f"Temp/KF/{self.DB}/CNN_Resnet.npy")
        D = np.load(f"Temp/KF/{self.DB}/SVM.npy")
        E = np.load(f"Temp/KF/{self.DB}/DiT.npy")
        F = np.load(f"Temp/KF/{self.DB}/HGNN.npy")
        G = np.load(f"Temp/KF/{self.DB}/WA.npy")
        H = np.load(f"Temp/KF/{self.DB}/PM.npy")

        perf_names = ["ACC", "SEN", "SPE", "F1score", "REC", "PRE", "TPR", "FPR"]
        files_name = [f'Analysis/KF_Analysis/{self.DB}/{name}_2.npy' for name in perf_names]

        for i in range(len(perf_names)):
            max_out = []
            max_out.append(A.T[i])
            max_out.append(B.T[i])
            max_out.append(C.T[i])
            max_out.append(D.T[i])
            max_out.append(E.T[i])
            max_out.append(F.T[i])
            max_out.append(G.T[i])
            max_out.append(H.T[i])
            os.makedirs(f"Analysis1/KF_Analysis/{self.DB}/", exist_ok=True)
            if self.save:
                np.save(files_name[i], np.array(max_out))

    def PERF_Analysis_With_smote(self):
        epoch = [0]
        Performance_Results = []
        Training_Percentage = 40
        epochs = [100, 200, 300, 400, 500]

        for i in range(6):
            cprint(f"[⚠️] Performance Analysis Count for With Smote Is {i + 1} Out Of 6", 'cyan', on_color='on_grey')

            # feat, labels = load_data(self.DB)
            # balanced_feat, balanced_label = balance2(self.DB, feat, labels)
            x_train, x_test, y_train, y_test = train_test_split1(data=self.DB, percent=Training_Percentage)
            output = []
            for ep in epoch:
                result = proposed_model2(x_train, x_test, y_train, y_test, train_percent=int(Training_Percentage),
                                         DB=self.DB, epochs=ep,with_smote=True)
                output.append(result)

            Performance_Results.append(output)

            Training_Percentage += 10
        # np.save("Analysis/Performance_Analysis/Complete_results.npy", Performance_Results)

        print("The results are saved successfully")
        cprint("[✅] Execution of Performance Analysis Completed", 'green', on_color='on_grey')

    def PERF_Analysis_Without_Smote(self):
        epoch = [0]
        Performance_Results = []
        Training_Percentage = 40

        for i in range(6):
            cprint(f"[⚠️] Performance Analysis Count for Without Smote Is {i + 1} Out Of 6", 'cyan', on_color='on_grey')
            output = []
            for ep in epoch:
                feat = np.load(f"data_loader/Without_Smote/{self.DB}_Features.npy")
                label = np.load(f"data_loader/Without_Smote/{self.DB}_labels.npy")
                x_train, x_test, y_train, y_test = train_test_splitter(feat, label)
                result = proposed_model2(x_train, x_test, y_train, y_test, train_percent=int(Training_Percentage),
                                         DB=self.DB, epochs=ep, with_smote=False)
                output.append(result)
            Performance_Results.append(output)

            Training_Percentage += 10
            np.save("Analysis/Performance_Analysis/Complete_results.npy", output)

        print("The results are saved successfully")
        cprint("[✅] Execution of Performance Analysis Completed", 'green', on_color='on_grey')
