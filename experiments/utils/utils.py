
import json
import os
import random
import re

import numpy as np
import torch
import pandas as pd


def create_folder_name(**kwargs):
    args_to_save = [
        "exp_name",
        "num_seeds",
        "non_labeled_fraction",
        "unl_fraction",
        "lr",
        "epochs",
        "b",
        "n",
        "m",
        "noises",
    ]

    folder_name = "_".join([f"{key}={kwargs[key]}" for key in args_to_save])
    if kwargs["exp_name"] == "groups" or kwargs["exp_name"] == "groups_feature" or kwargs["exp_name"] == "classification":
        folder_name = folder_name + f"_split={kwargs['split']}"
    if "use_val" in kwargs.keys() and kwargs["use_val"]:
        folder_name = folder_name + "_val"
    if kwargs["exp_name"] == "classification" and kwargs["group_indicator"]:
        folder_name = folder_name + "_g_indicator"
    folder_name = safe_folder_name(folder_name)
    return folder_name
def safe_folder_name(name):
    # Replace unsafe characters with underscores
    curr_name = re.sub(r'[^\w\-_.]', '_', name)
    curr_name = re.sub(r'name', '', curr_name)   
    curr_name = re.sub(r'__+', '_', curr_name)  # Remove consecutive underscores
    curr_name = re.sub(r'_$', '', curr_name)  # Remove trailing underscore
    curr_name = re.sub(r'^_', '', curr_name)  # Remove leading underscore

    return curr_name

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    
def save_config(config: dict, folder_name: str, filename="config.json"):
    os.makedirs(folder_name, exist_ok=True)
    config_path = os.path.join(folder_name, filename)
    config_to_save = {key: value for key, value in vars(config).items()}
    with open(config_path, "w") as f:
        json.dump(config_to_save, f, indent=4)
    print(f"Config saved to {config_path}")

    
def create_pseudo_labels(model,dataloader,device):
    model.eval()
    pseudo_labels = []
    with torch.no_grad():
        for img,_,_,_ in dataloader:
            inputs = img.to(device)
            outputs = model(inputs)
            pseudo_labels.append(outputs.cpu().numpy())
    return np.concatenate(pseudo_labels, axis=0)


def add_pseudo_labels_to_dataset(csv_file,teacher_name,model, dataloader, device,config):
    foldername = os.path.join(config['csv_dir'], create_folder_name(config))
    df = pd.read_csv(os.path.join(foldername,csv_file))
    pseudo_labels= create_pseudo_labels(model,dataloader,device)
    df[teacher_name] = pseudo_labels
    df.to_csv(os.path.join(foldername,csv_file), index=False)
    print(f"Pseudo labels added to {csv_file} with column name {teacher_name}")

