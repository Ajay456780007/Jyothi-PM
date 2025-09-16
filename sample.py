import os
import gzip
from Bio import SeqIO
import pandas as pd

# Paths
zea_path = "dataset/Zea_mays.fa"
solanum_path = "dataset/data_Spenn_v2.0-cdna.fasta.gz"

# Output directories
zea_output_dir = "Test_data/Zea_mays"
solanum_output_dir = "Test_data/Solanum_pennellii"

# Ensure output directories exist
os.makedirs(zea_output_dir, exist_ok=True)
os.makedirs(solanum_output_dir, exist_ok=True)

# Function to extract and save 50 sequences to CSV
def extract_and_save_sequences(file_path, output_dir, num_samples=50, compressed=False):
    if compressed:
        handle = gzip.open(file_path, "rt")
    else:
        handle = open(file_path, "r")

    count = 0
    for record in SeqIO.parse(handle, "fasta"):
        sequence = str(record.seq)
        df = pd.DataFrame({'sequence': [sequence]})
        output_path = os.path.join(output_dir, f"Sample_{count+1}.csv")
        df.to_csv(output_path, index=False)

        count += 1
        if count >= num_samples:
            break

    handle.close()

# Extract and save for each dataset
extract_and_save_sequences(zea_path, zea_output_dir, num_samples=50, compressed=False)
extract_and_save_sequences(solanum_path, solanum_output_dir, num_samples=50, compressed=True)

print("✅ Done! 50 sequences from each dataset saved in CSV format.")
