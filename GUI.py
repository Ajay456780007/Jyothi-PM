import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import numpy as np


# Dummy prediction function (replace this with your real model)
def predict_expression(dna_seq):
    length = len(dna_seq)
    gc_content = (dna_seq.count('G') + dna_seq.count('C')) / length if length > 0 else 0
    # Simulated prediction using GC content
    return round(0.2 + gc_content * 0.6 + np.random.uniform(-0.05, 0.05), 4)


# Function to clean and validate DNA input
def clean_dna_sequence(seq):
    valid = {'A', 'T', 'C', 'G'}
    return ''.join([c.upper() for c in seq if c.upper() in valid])


# GUI logic
class DNAExpressionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("DNA Expression Predictor")

        # Upload button
        tk.Button(root, text="Upload DNA File", command=self.upload_file).grid(row=0, column=0, pady=5)

        # Manual input
        tk.Label(root, text="Or paste DNA sequence below:").grid(row=1, column=0, sticky="w", padx=5)
        self.input_box = scrolledtext.ScrolledText(root, height=6, width=60)
        self.input_box.grid(row=2, column=0, padx=5)

        # Predict button
        tk.Button(root, text="Predict Expression", command=self.predict).grid(row=3, column=0, pady=10)

        # Output
        self.result_label = tk.Label(root, text="Prediction: ", font=("Helvetica", 12, "bold"))
        self.result_label.grid(row=4, column=0, pady=5)

    def upload_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("FASTA or Text Files", "*.txt *.fasta *.fa")])
        if file_path:
            with open(file_path, 'r') as file:
                lines = file.readlines()
                # Skip FASTA header
                if lines[0].startswith(">"):
                    lines = lines[1:]
                sequence = clean_dna_sequence(''.join(lines))
                self.input_box.delete(1.0, tk.END)
                self.input_box.insert(tk.END, sequence)

    def predict(self):
        seq = self.input_box.get("1.0", tk.END).strip()
        clean_seq = clean_dna_sequence(seq)
        if len(clean_seq) == 0:
            messagebox.showerror("Invalid Input", "Please enter a valid DNA sequence.")
            return
        expression_value = predict_expression(clean_seq)
        self.result_label.config(text=f"Prediction: {expression_value} (normalized)")


# Run the app
if __name__ == "__main__":
    root = tk.Tk()
    app = DNAExpressionGUI(root)
    root.mainloop()

