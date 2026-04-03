#!/usr/bin/env python3
import os
import sys
import numpy as np
import torch

from monai.transforms import LoadImage, Flip, SaveImage
from monai.data.meta_tensor import MetaTensor


home = "/media/user/DATA/IADOC/"
work_dir   = os.path.join(home, "RAW")
output_dir = os.path.join(home, "SELECT")


# Liste des fichiers attendus
EXPECTED_FILES = [
    "_T2_labels_repaired_left.nii.gz",
    "_T2_labels_repaired_right.nii.gz",
    "_T2_cropped_left.nii.gz",
    "_T2_cropped_right.nii.gz",
]

def flip_left_right(input_file: str, outFolder: str, toFlip: bool, threshold_active: bool, filename):
    """
    Charge un NIfTI avec MONAI, effectue une symétrie gauche-droite (axe 0),
    puis en option un seuillage binaire, et sauvegarde le résultat.
    Compatible MONAI 1.5.
    """
    # 1) Chargement (tensor + meta)
    loader = LoadImage(image_only=False, ensure_channel_first=True)
    data, meta = loader(input_file)  # data est un MetaTensor (torch)

    # 2) Flip gauche-droite (axe 0 = X)
    if toFlip:
        # flipper = Flip(spatial_axis=0)
        # data2 = flipper(data)
        vox = data.as_tensor().clone()          # enlève la méta, garde juste les valeurs
        vox_flipped = torch.flip(vox, dims=[1]) # 1 = axe D (tes 200)
        data2 = MetaTensor(vox_flipped, affine=data.affine, meta=data.meta)
    else:
        data2 = data

    # 3) Seuillage éventuel (faire en torch si tensor, sinon en numpy)
    if threshold_active:
        if isinstance(data2, torch.Tensor):
            data3 = (data2 >= 0.5).to(torch.float32)
        else:
            data3 = (data2 >= 0.5).astype(np.float32)
    else:
        data3 = data2

    # 4) Sauvegarde (désactiver resample pour ne pas toucher à la grille/affine)
    saver = SaveImage(
        output_ext="nii.gz",            # on garde l'extension du 'filename='
        separate_folder=False,
        print_log=True,
        resample=False            # important pour une simple copie géométrique
    )
    filename = os.path.join(outFolder, filename)
    saver(data3, meta_data=meta, filename=filename)

def main():
 

    if not os.path.isdir(work_dir):
        print(f"Erreur : le répertoire de travail '{work_dir}' n’existe pas.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # Parcours des sujets
    for subj_dir in os.listdir(work_dir):
        subj_path = os.path.join(work_dir, subj_dir, "anat")
        print(subj_path)
        if not os.path.isdir(subj_path):
            continue

        files_set = set(os.listdir(subj_path))

        # Noms attendus pour ce sujet
        LL = [subj_dir + f for f in EXPECTED_FILES]

        # Vérifie la présence des fichiers attendus
        if sum(1 for f in LL if f in files_set) != 4:
            print(subj_dir + " incomplet")
            continue

        folder_local = os.path.join(output_dir, subj_dir)
        os.makedirs(folder_local, exist_ok=True)

        for i, f in enumerate(LL):
            src = os.path.join(subj_path, f)
            dst = folder_local

            # labels : right à flipper, et les 2 labels avec seuillage
            if i == 0:  # left labels -> pas de flip, seuillage
                flip_left_right(src, dst, toFlip=False, threshold_active=True,filename='labelLeft')
            if i == 1:  # right labels -> flip, seuillage
                flip_left_right(src, dst, toFlip=True, threshold_active=True,filename='labelRight')

            # volumes T2 : right à flipper, pas de seuillage
            if i == 2:  # left volume -> pas de flip, pas de seuillage
                flip_left_right(src, dst, toFlip=False, threshold_active=False,filename='volLeft')
            if i == 3:  # right volume -> flip, pas de seuillage
                flip_left_right(src, dst, toFlip=True, threshold_active=False,filename='volRight')

if __name__ == "__main__":
    main()
