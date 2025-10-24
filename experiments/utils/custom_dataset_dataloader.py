import json
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from sklearn.model_selection import train_test_split
from PIL import Image
import pandas as pd
import os
import numpy as np
from pretrain import pretrain
import wandb
from utils import create_folder_name

from sklearn.model_selection import train_test_split

def controlled_age_splits(df, split_sizes, age_col='age', young_threshold=30, seed=42,young_frac=0.5,pretrain_young_frac=0.2):
    assert np.isclose(sum(split_sizes), 1.0), "Split sizes must sum to 1."
    
    # Split the data into young and old groups
    df_young = df[df[age_col] < young_threshold]
    df_old = df[df[age_col] >= young_threshold]
    print(f"Young samples: {len(df_young)}, Old samples: {len(df_old)}")

    # Compute absolute sizes for each split
    total_len = len(df)
    split_lengths = [int(total_len * frac) for frac in split_sizes]
    split_lengths[-1] = total_len - sum(split_lengths[:-1])  # fix rounding

    splits = []

    for i, length in enumerate(split_lengths):
        if len(df_young) == 0 or len(df_old) == 0:
            raise ValueError("Not enough samples in young/old split to continue.")
        print(f"Splitting {length} samples into young and old groups...")

        # 50% from each group (can change this ratio later)
        young_size = int(length* young_frac)
        remaining = length - young_size
        if i==0:
            partial_young_size = int(length * pretrain_young_frac)
            
        print(f"Young size: {young_size}, Old size: {remaining}, left in young:{len(df_young)}, left in old: {len(df_old)}")
        if  i == len(split_sizes) - 1:
            if remaining >= len(df_old):
                remaining = len(df_old)
                old_split = df_old
            else:
                old_split, df_old = train_test_split(df_old, train_size=remaining, random_state=seed+i)
            if young_size >= len(df_young):
                young_size = len(df_young)
                young_split = df_young
            else:
                young_split, df_young = train_test_split(df_young, train_size=young_size, random_state=seed+i)
        
        else:
            young_split, df_young = train_test_split(df_young, train_size=young_size, random_state=seed+i)
            old_split, df_old = train_test_split(df_old, train_size=remaining, random_state=seed+i)
            if i==0:
                young_split,_ = train_test_split(young_split, train_size=partial_young_size, random_state=seed+i)
        split = pd.concat([young_split, old_split]).sample(frac=1, random_state=seed+i).reset_index(drop=True)
        splits.append(split)

    return splits  # returns list: [df_pretrain, df_labeled, df_unlabeled, df_valid, df_test]


def recreate_dataset(config):
    # read csv that we created in `create_csv.py` file
    df = pd.read_csv(os.path.join(config['root_dir'],'csv_dataset/utkface_dataset.csv'))
    # assert np.isclose(sum(config['split_sizes']), 1.0), "Split sizes must sum to 1."
    # lengths = [int(len(df) * frac) for frac in config['split_sizes']] #pretrain,labeled, unlabeled, valid, test
    # # Fix rounding issue: make sure total matches len(df)
    # lengths[-1] = len(df) - sum(lengths[:-1])
    quantile = config['split']  # For example, lower 30% of ages = "young"
    young_threshold = df['age'].quantile(quantile)
    print(f"Quantile threshold at {quantile*100:.0f}% is age = {young_threshold:.2f}")
    df_pretrain, df_train, df_unl, df_valid, df_test = controlled_age_splits(
        df,
        split_sizes=config['split_sizes'],
        age_col='age',
        young_threshold=young_threshold,
        seed=config['seed'],
        young_frac=quantile,
        pretrain_young_frac=config['pretrain_c_frac']
    )
    df_test_young = df_test[df_test['age'] < young_threshold]
    df_test_old = df_test[df_test['age'] >= young_threshold]
    print(f"Pretrain set size: {len(df_pretrain)}")
    print(f"Train set size: {len(df_train)}")
    print(f"Unlabeled set size: {len(df_unl)}")
    print(f"Validation set size: {len(df_valid)}")
    print(f"Test set size: {len(df_test)}")
    print(f"Test set young size: {len(df_test_young)}, old size: {len(df_test_old)}")

   
    directory = os.path.join(config['csv_dir'],create_folder_name(config))
    if not os.path.exists(directory):
        os.makedirs(directory)
    df_train.to_csv(os.path.join(directory, 'train_set.csv'), index=False)
    df_valid.to_csv(os.path.join(directory, 'valid_set.csv'), index=False)
    df_test.to_csv(os.path.join(directory, 'test_set.csv'), index=False)
    df_pretrain.to_csv(os.path.join(directory, 'pretrain_set.csv'), index=False)
    df_unl.to_csv(os.path.join(directory, 'unlabeled_set.csv'), index=False)
    df_test_young.to_csv(os.path.join(directory, 'test_set_young.csv'), index=False)
    df_test_old.to_csv(os.path.join(directory, 'test_set_old.csv'), index=False)
    print('All CSV files created successfully.')

    # return df_pretrain, df_train, df_unl, df_valid, df_test, df_test_young, df_test_old

def is_data_exists(config):
    directory = os.path.join(config['csv_dir'],create_folder_name(config))
    if not os.path.exists(directory):
        return False
    for file in config.keys():
        if file.startswith('csv_file_'):
            file_path = os.path.join(directory, config[file])
            if not os.path.exists(file_path):
                print(f"File {file_path} does not exist.")
                return False
    # if not os.path.exists()
    # with open(os.path.join(config['root_dir'],config['datased_config_path']), "r") as f:
    #     saved_config = json.load(f)
    # for k,v in saved_config.items():
    #     if k is not "quantile":
    #         if k not in config.keys():
    #             print(f"Key {k} not found in config")
    #             return False
    #         if v != config[k]:
    #             print(f"Value for key {k} does not match. Expected {v}, got {config[k]}")
    #             return False
    print("All keys and values match.")
    return True

def create_dataloaders_from_csv(config):
    csv_directory = os.path.join(config['csv_dir'],create_folder_name(config))
    # Define transformations
    transform_train = T.Compose([T.Resize((config['img_width'], config['img_height'])),
                                T.RandomHorizontalFlip(),
                                T.RandomRotation(degrees=15),
                                T.ColorJitter(brightness=(0.5, 1.5), contrast=1, saturation=(0.5, 1.5), hue=(-0.1, 0.1)),
                                T.ToTensor(),
                                T.Normalize(mean=config['mean'], std=config['std'])
                                ])

    transform_test = T.Compose([T.Resize((config['img_width'], config['img_height'])),
                                T.ToTensor(),
                                T.Normalize(mean=config['mean'], std=config['std'])
                                ])

    # Utilize the UTKDataset class to instantiate dataset objects for the training, validation, and test sets.
    root_dir = '/home/noashoham/PPI_tabular/age_estimation/data/utkcropped'
    teacher_name = f"pseudo"
    # Define dataloader: Write dataloaders for the training, validation, and test sets.
    if config['pretrain']:
        # for pretrain 
        pretrain_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_pretrain']), transform_train)
        pretrain_loader = DataLoader(pretrain_set, batch_size=config['batch_size'], shuffle=True)
        # for creating pseudo labels 
        train_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_train']), transform_train)
        train_loader_init = DataLoader(train_set, batch_size=config['eval_batch_size'])
        unl_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_unl']), transform_train)
        unl_loader_init = DataLoader(unl_set, batch_size=config['eval_batch_size'])
        config.update({"pretrain_set_size": len(pretrain_set)})
    else:
        pretrain_loader = None
        train_loader_init = None
        unl_loader_init = None
    # for training 
    print("searching for csv file in directory {}".format(csv_directory))

    train_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_train']), transform_train)
    train_pseudo_set = UTKDatasetWPseudo(root_dir, os.path.join(csv_directory,config['csv_file_train']), transform_train, pseudo_name=teacher_name)
    unl_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_unl']), transform_train)
    unl_pseudo_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_unl']), transform_train, pseudo_name=teacher_name)
    

    valid_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_valid']), transform_test)
    test_set = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_test']), transform_test)
    test_A = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_test_A']), transform_test)
    test_B = UTKDataset(root_dir, os.path.join(csv_directory,config['csv_file_test_B']), transform_test)
    wandb.config.update({"train_set_size": len(train_set),
                     "unl_set_size": len(unl_set),
                     "valid_set_size": len(valid_set),
                     "test_set_size": len(test_set),
                     "test_set_A_size": len(test_A),
                     "test_set_B_size": len(test_B),})

    train_loader = DataLoader(train_set, batch_size=config['batch_size'], shuffle=True)
    train_pseudo_loader = DataLoader(train_pseudo_set, batch_size=config['batch_size'], shuffle=True)
    unl_loader = DataLoader(unl_set, batch_size=config['batch_size'], shuffle=True)
    unl_pseudo_loader = DataLoader(unl_pseudo_set, batch_size=config['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=config['eval_batch_size'])
    test_loader = DataLoader(test_set, batch_size=config['eval_batch_size'])
    # for testing
    test_A_loader = DataLoader(test_A, batch_size=config['eval_batch_size'])
    test_B_loader = DataLoader(test_B, batch_size=config['eval_batch_size'])
    return pretrain_loader, train_loader, unl_loader, valid_loader, test_loader, train_loader_init, unl_loader_init, test_A_loader, test_B_loader, train_pseudo_loader, unl_pseudo_loader


def create_datasets(config):
    if is_data_exists(config):
        #load from csv 
        return create_dataloaders_from_csv(config)
    else:
        recreate_dataset(config)
        return create_dataloaders_from_csv(config)


def get_y_from_dataloader(dataloader):
    y_list = []
    for data in dataloader:
        if len(data) == 4:
            _, y, _, _ = data
        elif len(data) == 5:
            _, _, _, _, y = data
        y_list.append(y)
    y = torch.cat(y_list, dim=0)
    return y.numpy()


# Custom dataset: A custom dataset class for UTKFace.
class UTKDataset(Dataset):

    def __init__(self, root_dir, csv_file, transform=None,pseudo_name=None):
        self.root_dir = root_dir
        self.transform = transform
        self.csv_file = csv_file
        self.data = pd.read_csv(self.csv_file) 
        self.pseudo_name = pseudo_name

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.pseudo_name is not None:
            self.data = pd.read_csv(self.csv_file)
        one_row = self.data.iloc[idx]#.values
        img_dir = os.path.join(self.root_dir, one_row['image_name'])

        image = Image.open(img_dir).convert('RGB')
        image = self.transform(image)
        age = torch.tensor([one_row['age']], dtype=torch.float32)

        gender = one_row['gender']
        ethnicity = one_row['ethnicity']
        if self.pseudo_name is not None:
            age = one_row[self.pseudo_name]

        return image, age, gender, ethnicity

# Custom dataset: A custom dataset class for UTKFace.
class UTKDatasetWPseudo(UTKDataset):

    def __init__(self, root_dir, csv_file, transform=None,pseudo_name=None):
        super().__init__(root_dir, csv_file, transform, pseudo_name)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.pseudo_name is not None:
            self.data = pd.read_csv(self.csv_file)
        one_row = self.data.iloc[idx]#.values
        img_dir = os.path.join(self.root_dir, one_row['image_name'])

        image = Image.open(img_dir).convert('RGB')
        image = self.transform(image)
        age = torch.tensor([one_row['age']], dtype=torch.float32)

        gender = one_row['gender']
        ethnicity = one_row['ethnicity']
        if self.pseudo_name is not None:
            pseudo = one_row[self.pseudo_name]

        return image, age, gender, ethnicity,pseudo




if __name__ == '__main__':
    # Test the dataloaders using next(iter())
    batch_train = next(iter(train_loader))
    print(f'img shape is: {batch_train[0].shape},\nages are {len(batch_train[1])}, \nethnicities are {len(batch_train[2])}, ' f'\ngender is {len(batch_train[3])}')
