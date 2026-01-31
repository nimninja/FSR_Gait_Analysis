import pandas as pd

# Load the tab-separated file
file_path = r"C:\Users\nimay\Downloads\REALANKITWALK2.txt"  # replace with your file path
df = pd.read_csv(file_path, sep="\t", header=None)

# Sum columns 2-9 (index 1-8) and 10-17 (index 9-16)
df['sum_2_9'] = df.iloc[:, 1:9].sum(axis=1)
df['sum_10_17'] = df.iloc[:, 9:17].sum(axis=1)

# Save to a new file
df.to_csv(r"C:\Users\nimay\Downloads\walk2ankit.txt", sep="\t", index=False, header=False)
print("Done! New file with sums saved as 'output_file.txt'")
