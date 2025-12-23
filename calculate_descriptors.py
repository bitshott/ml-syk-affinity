import numpy as np
import autogluon
import sklearn
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

import itertools
import gc

import rdkit
from rdkit.Avalon import pyAvalonTools
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem import rdMolDescriptors as rdMD
from rdkit.Chem import MACCSkeys

from mordred import Calculator, descriptors
from tqdm import tqdm
import pickle as pkl

with open('./data/mordred_columns.pkl', 'rb') as f:
    mordred_columns = pkl.load(f)

calculate_rdkit_desc = lambda smiles: {nm: func(rdkit.Chem.MolFromSmiles(smiles)) for nm, func in Descriptors._descList if nm not in mordred_columns}

def calculate_mordred_desc(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    calc = Calculator(descriptors, ignore_3D=True)
    vec = calc(mol)
    return {nm: value for nm, value in zip(mordred_columns, vec)}

def calculate_morgan_fp(smiles: str, radius: int = 1, fpSize: int = 512, useBondTypes: bool = True) -> dict:
        mol = Chem.MolFromSmiles(smiles)
        generator = AllChem.GetMorganGenerator(radius=radius, fpSize=fpSize, useBondTypes=useBondTypes)
        vec = generator.GetFingerprint(mol)
        return {idx: int(bit) for idx, bit in enumerate(vec)}

def calculate_pharmbase(smiles: str, length: int):
    from rdkit.Chem.Pharm2D import Gobbi_Pharm2D
    from rdkit.Chem.Pharm2D import Generate
    mol = Chem.MolFromSmiles(smiles)
    sig_factory = Gobbi_Pharm2D.factory
    pharm2d_fp = Generate.Gen2DFingerprint(mol, sig_factory)
    return {length + idx: np.int64(bit) for idx, bit in enumerate(pharm2d_fp.ToBitString()[:256])}


def calculate_maccs(smiles: str, length: int):
    mol = Chem.MolFromSmiles(smiles)
    vec = Chem.rdMolDescriptors.GetMACCSKeysFingerprint(mol)
    return {length + idx: int(bit) for idx, bit in enumerate(vec)}

def calculate_layered_fp(smiles: str, length: int, fpSize: int = 512, maxPath: int = 1):
    mol = Chem.MolFromSmiles(smiles)
    vec = Chem.LayeredFingerprint(mol, fpSize=fpSize, maxPath=maxPath) 
    return {length + idx: int(bit) for idx, bit in enumerate(vec)}

calculate_avalon_fp = lambda smiles, nBits, length: {length + idx: bit for idx, bit in enumerate(pyAvalonTools.GetAvalonFP(Chem.MolFromSmiles(smiles), nBits=nBits).ToBitString())}

def calculate_rdkit_fp(smiles: str, length: int, fpSize: int = 512, maxPath: int = 1):
    mol = Chem.MolFromSmiles(smiles)
    generator = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=fpSize, maxPath=maxPath)
    vec = generator.GetFingerprint(mol)
    return {length + idx: int(bit) for idx, bit in enumerate(vec)}

def calculate_atompair_fp(smiles: str, length: int, fpSize: int = 512):
    mol = Chem.MolFromSmiles(smiles)
    generator = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=fpSize)
    vec = generator.GetFingerprint(mol)
    return {length + idx: int(bit) for idx, bit in enumerate(vec)}

def calculate_topological_fp(smiles: str, length: int, fpSize: int = 512):
    mol = Chem.MolFromSmiles(smiles)
    generator = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=fpSize)
    vec = generator.GetFingerprint(mol)
    return {length + idx: int(bit) for idx, bit in enumerate(vec)}


def calculate_all(smiles: str, 
                  radius_list=[1,2,3,4], 
                  fpSize_list=[512, 1024, 2048], 
                  useBondTypes_list=[True], 
                  maxPath_list=[1,3,6,7]):
    result: dict = {}
    
    combinations = list(itertools.product(radius_list, fpSize_list, useBondTypes_list, maxPath_list))
    for radius, fpSize, useBondTypes, maxPath in combinations:
        result.update(calculate_morgan_fp(smiles, radius=radius, fpSize=fpSize, useBondTypes=useBondTypes))
        result.update(calculate_layered_fp(smiles, length=len(result), fpSize=fpSize, maxPath=maxPath))
        result.update(calculate_rdkit_fp(smiles, length=len(result), fpSize=fpSize, maxPath=maxPath))
        result.update(calculate_atompair_fp(smiles, length=len(result), fpSize=fpSize))
        result.update(calculate_avalon_fp(smiles, nBits=fpSize, length=len(result)))
        result.update(calculate_topological_fp(smiles, length=len(result), fpSize=fpSize))
    
    result.update(calculate_pharmbase(smiles, length=len(result)))
    result.update(calculate_maccs(smiles, length=len(result)))
    result.update(calculate_rdkit_desc(smiles))
    result.update(calculate_mordred_desc(smiles))
    return result

class PickleStreamWriter:
    def __init__(self, path):
        self.file = open(path, 'wb')
        self.pickler = pkl.Pickler(self.file, protocol=5)

    def write(self, obj):
        self.pickler.dump(obj)
        self.file.flush()

    def close(self):
        self.file.close()

def chunked(iterable, n):
    for i in range(0, len(iterable), n):
        yield iterable[i:i+n]
    
def batch_worker(smiles_batch, id_batch, shard_idx):
    writer = PickleStreamWriter(f'data/vectors_{shard_idx}.pkl')
    out = []
    for smiles, chembl_id in zip(smiles_batch, id_batch):
        result = calculate_all(smiles)
        out.append({
                        "chembl_id": chembl_id,
                        "result": result
                })
        del chembl_id, result
    
    gc.collect()
    writer.write(out)
    writer.close()

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import os
    import traceback
    import multiprocessing as mp

    with open('data/df.pkl', 'rb') as f:
        df = pkl.load(f)
    
    mp.set_start_method("spawn", force=True)
    context = mp.get_context("spawn")
    
    smiles_list = df['processed_smiles'].tolist()
    id_list = df['chembl_id'].tolist()
    
    batch_size = 64

    smiles_batches = list(chunked(smiles_list, batch_size))
    id_batches = list(chunked(id_list, batch_size))
    shard_indexes = [i for i in range(0, len(smiles_batches), 1)]

    with ProcessPoolExecutor(max_workers=40, mp_context=context) as executor:
        futures = [
                    executor.submit(batch_worker, smiles_batch, id_batch, shard_idx) 
                    for smiles_batch, id_batch, shard_idx in zip(smiles_batches, id_batches, shard_indexes)
                ]
        
        for future in tqdm(as_completed(futures), total=len(smiles_batches)):
            pass                 
    
    
