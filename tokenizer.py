# fetch all the char from the training dataset and tokenize the data
import numpy as np

with open("./trainingdataraw/shakespear.txt", "r", encoding='utf-8') as file:
    file_content = file.read()
    chars = sorted(set(file_content))
    char_to_id = {c : i for i, c in enumerate(chars)}
    id_to_char = {i : c for i, c in enumerate(chars)}
    print(char_to_id)
    print("\n\n\n")
    print(id_to_char)
    np.save("tokenized_data.npy", np.array([char_to_id[c] for c in file_content]))
