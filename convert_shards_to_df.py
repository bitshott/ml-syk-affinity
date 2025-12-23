import pickle as pkl
import pandas as pd
import glob
from tqdm import tqdm
import gc 
import h5py


def read_stream(path):
    with open(path, 'rb') as f:
        return pkl.load(f)
        
df_path = './data/df_vec.pkl'
vectors_list = glob.glob('./data/vectors_*.pkl')
rows = []

for path in tqdm(vectors_list, total=len(vectors_list)):
    vectors = read_stream(path)
    for vec in vectors:
        row = {'chembl_id': vec['chembl_id']}
        row.update(vec['result'])
        rows.append(row)
    del vectors
    gc.collect()

df_file = pd.DataFrame(rows)
print(df_file.head())
with open(df_path, 'wb') as f:
    pkl.dump(df_file, f)

