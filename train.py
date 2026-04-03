# version ancienne IEVNET porté sur MONAI 1.5

import logging
import os
import shutil
import sys
import time
import tempfile
from glob import glob

#import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from matplotlib import pylab as plt


from monai.transforms import Compose, Activations, AsDiscrete
from monai.data import decollate_batch, Dataset

import monai
from monai.networks.layers import Norm
from monai.data import create_test_image_3d, list_data_collate, ITKReader
from monai.inferers import sliding_window_inference
from monai.inferers import SimpleInferer
from monai.metrics import DiceMetric
from monai.transforms import (EnsureChannelFirstd, AsChannelLastd, RandAdjustContrastd, Compose, DivisiblePadd, LoadImaged, RandCropByPosNegLabeld, RandRotated, RandZoomd,
    RandFlipd, RandShiftIntensityd, RandScaleIntensityd, RandAffined, Rand3DElasticd, RandGaussianNoised, ScaleIntensityd, SpatialPadd, ToTensord, DataStats, )
from monai.utils import first, set_determinism
from monai.visualize import plot_2d_or_3d_image

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")

# collect files for train/valid/test sets into lists
monai.config.print_config()
logging.basicConfig(stream=sys.stdout, level=logging.INFO)


#############################################
#
#     PARAMS
#
#############################################

dpath = '/home/projet/train'     
dpath = '/media/user/DATA/IADOC/SELECT'
data = []   # groupe de 4 fichiers 
n_epochs = 60 #120
val_fraction = 0.30
nb_threads = 10
batch_size_train = 1
accum_steps = 8   #simule batch sans charger RAM GPU



#############################################
#
#     SETS
#
#############################################

# create a list of volume/segmentation pairs in training data
img_path_pattern = os.path.join(dpath, "sub-*")

folderList = glob(img_path_pattern)
import random
random.seed(42)
random.shuffle(folderList)

for subject_base in (folderList) :
    imgL = os.path.join(subject_base, "volLeft.nii.gz")
    imgR = os.path.join(subject_base, "volRight.nii.gz")
    segL = os.path.join(subject_base, "labelLeft.nii.gz")
    segR = os.path.join(subject_base, "labelRight.nii.gz")
    data += [{"img": imgL, "seg": segL},
             {"img": imgR, "seg": segR}]

 


idx_val_split = int(len(data)*(1-val_fraction))
print('Number of subjects in train set: %d'%(len(data[:idx_val_split])))
print('Number of subjects in valid set: %d'%(len(data[idx_val_split:])))


# split training data into train/val
data_train = data[:idx_val_split]
data_val = data[idx_val_split:]

#############################################
#
#     DATA AUGMENTATION
#
#############################################



# determine max rot/trans limits in augmentation
vol_size = np.array([200, 150, 100])
rot_max = 20*np.pi/180.0
trans_max = tuple((vol_size*0.15).astype(int))

# define transforms for image and segmentation during training (augmentation)
train_transforms = Compose(
    [
        LoadImaged(keys=["img", "seg"]),
        EnsureChannelFirstd(keys=["img", "seg"]),
        SpatialPadd(keys=["img", "seg"],spatial_size=[208, 160, 112]),
        ScaleIntensityd(keys="img"),
        RandAdjustContrastd(keys="img", prob=0.9, gamma=(0.3, 1.5)),
        RandGaussianNoised(keys="img", prob=0.5),
        RandFlipd(keys=["img","seg"],prob=0.5, spatial_axis=[0]),
        ToTensord(keys=["img", "seg"]),
        Rand3DElasticd(
            keys=["img", "seg"],
            mode=("bilinear", "nearest"),
            prob=0.75,
            sigma_range=(5, 8),
            magnitude_range=(5, 100),
            translate_range=trans_max,
            rotate_range=(rot_max,rot_max,rot_max),
            scale_range=(0.15, 0.15, 0.15),
            padding_mode="border",
        ),
    ]
)

# define transforms for image and segmentation during validation/testing
val_transforms = Compose(
    [
        LoadImaged(keys=["img", "seg"]),
        EnsureChannelFirstd(keys=["img", "seg"]),
        SpatialPadd(keys=["img", "seg"],spatial_size=[208, 160, 112]),
        ScaleIntensityd(keys="img"),
        ToTensord(keys=["img", "seg"]),
    ]
)


#############################################
#
#      DATA LOADER
#
#############################################


train_ds = monai.data.CacheDataset(data=data_train,  transform=train_transforms, num_workers=nb_threads)   ###  4 !!!


 
############   num_workers=4,

train_loader = DataLoader(
    train_ds,
    batch_size=batch_size_train,
    shuffle=True,
    num_workers=nb_threads,   # XXXXXXXXXXXXXXXXXXX
    collate_fn=list_data_collate,
    pin_memory=False,   #torch.cuda.is_available(),
    persistent_workers=False
)


# create a validation data loader
val_ds = monai.data.CacheDataset(data=data_val, transform=val_transforms, num_workers=nb_threads)

val_loader = DataLoader(
    val_ds,
    batch_size=1,
    num_workers=nb_threads,  #4
    collate_fn=list_data_collate,
    pin_memory=False,
    persistent_workers=False
)


#############################################
#
#      METRIC + NETWORK
#
#############################################

dice_metric = DiceMetric(include_background=True, reduction="mean")
post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
post_label = Compose([AsDiscrete(threshold=0.5)])


#device = torch.device("cuda:1")
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cuda")

# using MONAI Unet implementation for cuda optimizations
# parametrize UNet like VNet (see: https://arxiv.org/abs/1606.04797):
#   - 4x downsampling
#   - 16/32/64/128/256 filter channels,
#   - down/up-convolutions with stride 2 instead of max-pooling/up-pooling
#   - number of residual units in each layer: 2
#   - Dice loss

print("Choisissez le modèle :")
print("1 - UNet")
print("2 - AttentionUNet")
print("3 - SegResNet")
print("4 - DynUNet")
print("5 - UNETR")

#choice = input("Entrez un numéro (1-5) : ")

################################################"

choix = "4"

################################################"


if choix == "1" : 
 
    '''
    model = monai.networks.nets.UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        dropout=0.5,           <<<< PROBLEME
        num_res_units=2,
    ).to(device)
    '''
    
    
    model = monai.networks.nets.UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,              # binaire → sigmoid
    channels=(32, 64, 128, 256, 512),
    strides=(2, 2, 2, 2),
    num_res_units=2,             # compromis stabilité/params
    dropout=0.2,                 # entre 0.5 et 0.2
    norm=Norm.INSTANCE           # batches 3D souvent petits → InstanceNorm
    ).to(device)
    
    
    """
    model = monai.networks.nets.UNet(
    spatial_dims=3,
    in_channels=1, out_channels=1,
    channels=(56, 112, 224, 512, 1024),
    strides=(2, 2, 2, 2),
    num_res_units=3,
    dropout=0.2,
    norm=Norm.INSTANCE, ).to(device)
    """

if choix == "2" :

    from monai.networks.nets import AttentionUnet

    model = AttentionUnet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        kernel_size=3,
        up_kernel_size=3,
        dropout=0.2,        # dispo aussi ici
    ).to(device)

if choix == "3" :

    from monai.networks.nets import SegResNet

    model = SegResNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        init_filters=16,          # augmente à 32 si tu as de la VRAM
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    ).to(device)

if choix == "4" :

    from monai.networks.nets import DynUNet
    model = DynUNet(
        spatial_dims=3, in_channels=1, out_channels=1,
        kernel_size=[[3,3,3]]*5,
        strides=[[1,1,1],[2,2,2],[2,2,2],[2,2,2],[2,2,2]],
        upsample_kernel_size=[[2,2,2]]*4,
        filters=[16,32,64,128,256],
        deep_supervision=False,
        res_block=True
    ).to(device)

if choix == "5":
    
    from monai.networks.nets import UNETR
    model = UNETR(
        in_channels=1, out_channels=1, img_size=(208,160,112),
        feature_size=16, hidden_size=768, mlp_dim=3072,
        num_heads=12, proj_type="perceptron", norm_name="instance",
        res_block=True, spatial_dims=3
    ).to(device)


loss_function = monai.losses.DiceLoss(include_background=True, sigmoid=True, squared_pred=True)#


# optimizer = torch.optim.Adam(model.parameters(), 3e-4)

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

base_lr = 3e-4
optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=3e-5)


#model.load_weights()


print("====================")
print("")
print(" MODEL : " + model.__class__.__name__)
print("")
print("train_loader workers =", train_loader.num_workers)
print("val_loader   workers =", val_loader.num_workers)
 

##############################################
#
#             TRAIN
#
##############################################


# start a typical PyTorch training
export_tag = 'best_metric_model'
val_interval = 1
best_metric = -1
best_metric_epoch = -1
epoch_loss_values = list()
metric_values = list()
writer = SummaryWriter()



for epoch in range(n_epochs):
    t0 = time.time()
    print("-" * 10)
    print(f"epoch {epoch + 1}/{n_epochs}")
    
    
    model.train()
    epoch_loss = 0.0
    step = 0
    optimizer.zero_grad(set_to_none=True)

    # gradient accumulator
    for batch_data in train_loader:
        step += 1
        inputs, labels = batch_data["img"].to(device), batch_data["seg"].to(device)

        # forward
        outputs = model(inputs)
        loss = loss_function(outputs, labels)

        # accumulation : on divise la loss pour que la somme sur accum_steps == loss normale
        loss = loss / accum_steps
        loss.backward()

        # on met à jour les poids toutes les 'accum_steps' itérations
        if step % accum_steps == 0:
            # (optionnel) clip des gradients pour la stabilité
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        # logging (on ré-affiche la loss "non divisée")
        epoch_loss += float(loss.item()) * accum_steps
        epoch_len = len(train_ds) // train_loader.batch_size
        print(f"{step}/{max(1, epoch_len)}, train_loss: {(loss.item() * accum_steps):.4f}")
        writer.add_scalar("train_loss", loss.item() * accum_steps, epoch_len * epoch + step)

    # si la dernière itération n'était pas un multiple exact de accum_steps, on fait un dernier step
    if step % accum_steps != 0:
        # (optionnel) clip
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    epoch_loss_values.append(epoch_loss / max(1, step))
    print(f"epoch {epoch + 1} average loss: {epoch_loss / max(1, step):.4f}")


    t1 = time.time()
    print('Elapsed time for epoch: %0.2f sec.'%(t1-t0))

    scheduler.step()
    print("LR actuel :", scheduler.get_last_lr()[0])


    ######################################          VALIDATION       #####################################

    print("validation")
    model.eval()
    with torch.no_grad():
        dice_metric.reset()

        # on garde les derniers tenseurs pour les plots
        last_val_images = None
        last_val_labels = None
        last_val_outputs_raw = None

        for val_data in val_loader:
            val_images, val_labels = val_data["img"].to(device), val_data["seg"].to(device)

            # inference (brut, sans activation) pour la loss/metric + plots
            val_outputs_raw = model(val_images)

            # post-proc pour le Dice: sigmoid -> binarisation
            val_outputs_pp = [post_pred(i) for i in decollate_batch(val_outputs_raw)]
            val_labels_pp  = [post_label(i) for i in decollate_batch(val_labels)]

            # accumulateur de metric (plus de value.item()/moyenne manuelle)
            dice_metric(y_pred=val_outputs_pp, y=val_labels_pp)

            # mémoriser pour plotting à la fin
            last_val_images = val_images
            last_val_labels = val_labels
            last_val_outputs_raw = val_outputs_raw

        # agrégation propre
        metric = dice_metric.aggregate().item()
        dice_metric.reset()
        metric_values.append(metric)

        if metric > best_metric:
            best_metric = metric
            best_metric_epoch = epoch + 1
            modelName = model.__class__.__name__
            torch.save(model.state_dict(), export_tag + "_" + modelName+ ".pth")
            print("saved new best metric model")

        print(
            "current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(
                epoch + 1, metric, best_metric, best_metric_epoch
            )
        )
        writer.add_scalar("val_mean_dice", metric, epoch + 1)

        # plots TensorBoard (on trace les derniers tenseurs bruts)
        plot_2d_or_3d_image(last_val_images, epoch + 1, writer, index=0, tag="image")
        plot_2d_or_3d_image(last_val_labels, epoch + 1, writer, index=0, tag="label")
        plot_2d_or_3d_image(last_val_outputs_raw, epoch + 1, writer, index=0, tag="output")

        t2 = time.time()
        print("Elapsed time for validation eval: %0.2f sec." % (t2 - t1))


print(f"train completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
writer.close()

##############################################################################################

 