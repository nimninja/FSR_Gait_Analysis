import csv

input_tsv = r"C:\Users\nimay\Downloads\Copy of NIMAYWALK1 - NIMAYWALK1 (2).tsv"
output_txt = "orrewrutput.txt"

with open(input_tsv, "r", newline="", encoding="utf-8") as tsv_file, \
     open(output_txt, "w", encoding="utf-8") as txt_file:

    reader = csv.reader(tsv_file, delimiter="\t")
    for row in reader:
        txt_file.write("\t".join(row) + "\n")
