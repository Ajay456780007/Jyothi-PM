import numpy as np
import os
from Sub_Functions.ED_ANALYSIS import Apply_smote


# if needed use this function to convert the sequence to integers
def integer_encode(seq):
    mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    return [mapping.get(base.upper(), 4) for base in seq]


def read_and_preprocess_data(data, imbalance=True):
    if data == "Zea_mays":
        import numpy as np
        from collections import Counter
        from Bio import SeqIO
        import os
        all_seqs = []  # empty list to store all sequence
        all_lab = []  # empty list to store all  tpm values
        raw_label = []  # empty list to store all raw 23 tpm values
        with open(f"dataset/{data}.fa", "r") as fasta_file:  # opening the dataset file
            for record in SeqIO.parse(fasta_file, "fasta"):  # assigning each sequence in the name of record
                tpm = record.description.split(
                    '|')  # since we have 23 tpm values each separated by | , so to remove | and make list of all 23 tpm values
                tpm.pop(0)  # Since id is the first remove id from description parts
                tpm_values = list(map(float, tpm))  # making the tpm values a proper list and in float
                tpm_mean = np.mean(tpm_values)  # taking mean of 23 tpm values
                all_seqs.append(record.seq)  # append the sequence in the all_seqs
                all_lab.append(tpm_mean)  # append the mean tpm value in the all_label
                raw_label.append(
                    tpm_values)  # Instead of repeating the entire process again to read the labels along with sequence , store the 23 labels separately in a file , for that we are appending the raw 23 tpm values in raw_label

        print(
            f"Loaded {data} Dataset Successfully ")  # This line prints How many lines of Dna sequence is read from the dataset

        os.makedirs("data_loader",
                    exist_ok=True)  # this creates the directory data_loader if not already created to store the raw_labels.npy
        np.save("data_loader/Raw_labels.npy", raw_label)

        def one_hot_encode(seq):
            mapping = {'A': [1, 0, 0, 0],
                       'C': [0, 1, 0, 0],
                       'G': [0, 0, 1, 0],
                       'T': [0, 0, 0, 1],
                       'N': [0, 0, 0, 0]}  # Unknown nucleotide
            return np.array([mapping.get(nuc, [0, 0, 0, 0]) for nuc in seq])

        all_feat = [one_hot_encode(seq) for seq in
                    all_seqs]  # This line converts the raw sequence #ATGC into equivalent one-hot-code
        all_feat = np.array(all_feat)  # Convert the sequence to array
        all_label = np.array(all_lab)  # Converting the labels inton array

        print("Shape of Sequence:", all_feat.shape)  # This line prints the shape of sequence
        print("Shape of labels:", all_label.shape)  # This line prints the shape of Lbels

        # Function used to categorize the labels for classification task
        def categorize_tpm(tpm):
            if tpm <= 1:
                return 0  # Low
            if tpm > 1 and tpm < 5:
                return 1
            else:
                return 2  # High

        labels = np.array([categorize_tpm(tpm) for tpm in
                           all_label])  # This line categorizes all the labels as 0,1,2 . 0 for low,1 for medium and 2 for high

        print("Class distribution:", Counter(labels))  # This line prints how much sequence each class have

        os.makedirs("data_loader",
                    exist_ok=True)  # this creates the directory data_loader if not created already to save the sequence and labels
        np.save(f"data_loader/{data}_Features.npy", all_feat)  # save the encoded sequence # one-hot-encoded
        np.save(f"data_loader/{data}_labels.npy", labels)  # Save the categorized labels

        print("Data saved successfully")  # This line indicates the data saved successfully

        from collections import Counter
        import numpy as np

        # Load labels
        labels = np.load("data_loader/Zea_mays_labels.npy")

        # Count occurrences of each class
        class_counts = Counter(labels)
        print("Class counts:", class_counts)

        # Extract counts
        values = list(class_counts.values())
        min_class = min(values)
        max_class = max(values)

        # Define imbalance threshold (e.g., if one class is < 40% of another)
        imbalance_threshold = 0.7  # adjust as needed

        # Logic to detect imbalance
        is_imbalanced = (min_class / max_class) < imbalance_threshold

        # Output

        smote = False
        if is_imbalanced:
            print("⚠️ Class imbalance detected.")
            smote = True
        else:
            print("✅ No significant class imbalance.")

        if smote:
            print("Since Class Imbalance is detected applying smote on the imbalanced dataset...")

            Apply_smote()  # this will applying the smote algorithm for current dataset

    if data == "Solanum_pennellii":
        import gzip
        import os
        from Bio import SeqIO
        import numpy as np

        # Paths
        cdna_file = "dataset/data_Spenn_v2.0-cdna.fasta.gz"
        cds_file = "dataset/data_Spenn_v2.0-cds.fasta.gz"
        save_dir = "data_loader/"
        os.makedirs(save_dir, exist_ok=True)

        # One-hot encoding map
        base_map = {"A": [1, 0, 0, 0], "T": [0, 1, 0, 0], "G": [0, 0, 1, 0], "C": [0, 0, 0, 1]}
        SEQ_LEN = 1024
        MAX_SEQ_LEN = 2000  # Only accept sequences up to 2000

        def one_hot_encode(seq, encode_len=SEQ_LEN):
            # Only use the first `encode_len` bases
            arr = [base_map.get(b, [0, 0, 0, 0]) for b in seq[:encode_len] if b in base_map]
            pad = [[0, 0, 0, 0]] * (encode_len - len(arr))
            return np.array(arr + pad, dtype=np.uint8)

        # Step 1: Read CDS and extract gene ID -> label
        cds_label_map = {}
        with gzip.open(cds_file, "rt") as f:
            for record in SeqIO.parse(f, "fasta"):
                desc = record.description.lower()
                label = 0 if "hypothetical protein" in desc else 1
                gene_id = record.id.split('.')[0]
                cds_label_map[gene_id] = label

        # Step 2: Read cDNA and match labels from CDS
        sequences = []
        labels = []
        skipped_no_label = 0
        skipped_too_long = 0
        kept = 0

        with gzip.open(cdna_file, "rt") as f:
            for record in SeqIO.parse(f, "fasta"):
                gene_id = record.id.split('.')[0]
                if gene_id not in cds_label_map:
                    skipped_no_label += 1
                    continue
                label = cds_label_map[gene_id]
                seq = str(record.seq).upper()
                if len(seq) > MAX_SEQ_LEN:
                    skipped_too_long += 1
                    continue
                one_hot = one_hot_encode(seq)  # Only first 1024 bases will be encoded
                sequences.append(one_hot)
                labels.append(label)
                kept += 1

        sequences = np.array(sequences, dtype=np.uint8)
        labels = np.array(labels, dtype=np.uint8)

        # Save
        np.save(os.path.join(save_dir, "Solanum_pennellii_Features.npy"), sequences)
        np.save(os.path.join(save_dir, "Solanum_pennellii_labels.npy"), labels)

        # print("total_sequences_kept", kept)
        # print("skipped_no_label", skipped_no_label)
        # print("skipped_too_long", skipped_too_long)
        # print("label_distribution", dict(zip(*np.unique(labels, return_counts=True))))
        # print("sequence_shape", sequences.shape)

        import numpy as np
        from sklearn.cluster import KMeans
        from imblearn.over_sampling import SMOTE
        import os

        # === Step 1: Load Original Data ===
        if imbalance:
            print("IMBALANCE in the solanum dataset is detected and applying smote")
            data_path = "data_loader/Solanum_pennellii_Features.npy"
            X = np.load(data_path)  # shape: (samples, 512, 4)

            # === Step 2: Flatten for SMOTE ===
            X_flat = X.reshape(X.shape[0], -1)  # shape: (samples, 2048)

            # Labels ===
            kmeans = KMeans(n_clusters=3, init='k-means++', n_init=20, random_state=42)
            cluster_labels = kmeans.fit_predict(X_flat)
            os.makedirs("data_loader/Without_smote/", exist_ok=True)
            np.save("data_loader/Without_smote/Solanum_pennellii_Features.npy", X)
            np.save("data_loader/Without_smote/Solanum_pennellii_labels.npy", cluster_labels)
            # print("Label distribution before SMOTE:", np.bincount(cluster_labels))

            # === Step 4: Apply SMOTE on Flattened Features ===
            smote = SMOTE(random_state=42)
            X_resampled_flat, y_resampled = smote.fit_resample(X_flat, cluster_labels)

            # === Step 5: Reshape Features Back to Original Format ===
            X_resampled = X_resampled_flat.reshape(-1, 1024, 4)  # shape: (new_samples, 512, 4)
            # print("After SMOTE:", X_resampled.shape, y_resampled.shape)

            # === Step 6: Save Augmented Data and Labels ===
            save_dir = "data_loader/"
            os.makedirs(save_dir, exist_ok=True)

            np.save(os.path.join(save_dir, "Solanum_pennellii_Features.npy"), X_resampled)
            np.save(os.path.join(save_dir, "Solanum_pennellii_labels.npy"), y_resampled)

            print(" Smote features and SMOTE-balanced labels saved.")
