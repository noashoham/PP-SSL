import argparse
import torch
from torch import nn, optim
import torchmetrics as tm
from lambda_opt import ppi_mean_pointestimate

import os
import wandb
from inference import inference
from datetime import datetime
import pandas as pd
from utils import set_seed, add_pseudo_labels_to_dataset
from model import AgeEstimationModel
from functions import train_one_epoch, validation, train_model_adapt
from custom_dataset_dataloader import create_datasets, get_y_from_dataloader

def override_config(config, overrides):
    for key, value in overrides.items():
        # Automatically handle types (int, float, bool, list, None, etc.)
        if key in config:
            original_type = type(config[key])
            if original_type == bool:
                config[key] = str(value).lower() == 'true'
            elif original_type == list:
                config[key] = [float(x) if '.' in x else int(x) for x in value.split(',')]
            elif original_type == type(None):
                config[key] = None if value.lower() == 'none' else value
            else:
                config[key] = original_type(value)
        else:
            print(f"Warning: {key} is not in the original config. It will be added.")
            config[key] = value
    return config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML config file')

    # Use 'nargs' to accept dynamic overrides (key=value style)
    parser.add_argument('--override', nargs='*', help='List of key=value to override config values')
    
    args = parser.parse_args()

    overrides = {}
    if args.override:
        for item in args.override:
            if '=' not in item:
                raise ValueError(f"Invalid override format: {item}. Expected key=value.")
            key, value = item.split('=', 1)
            overrides[key] = value

    return args.config, overrides

def main():
    wandb.init()
    config = wandb.config
    sizes_split = "_".join([f"{float(s):.2f}" for s in config['split_sizes']])
    wandb.run.name=f"{config['method']}_split_{config['split']}_lr{config['lr']}_b{config['batch_size']}_size{sizes_split}_ep{config['epochs']}_pretrain_c_frac{config['pretrain_c_frac']}"
    
    import sys
    if config['root_dir'] not in sys.path:
        sys.path.append(config['root_dir'])
    config['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    set_seed(config['seed'])
    pretrain_loader, train_loader, unl_loader, valid_loader, test_loader, train_loader_init, unl_loader_init, test_A_loader, test_B_loader, train_pseudo_loader, unl_pseudo_loader = create_datasets(config)

    train_loader_dict = {
        'labeled': [train_loader,None],
        'labeled_unl': [train_loader,unl_pseudo_loader],
        'ppi': [train_pseudo_loader,unl_pseudo_loader],
        'teacher': [pretrain_loader,None],
        'oracle': [train_loader,unl_loader],
        'ppi_adapt': [train_pseudo_loader,unl_pseudo_loader],
        'ppi++': [train_pseudo_loader,unl_pseudo_loader],
    }

    if 'loss_table' not in globals():
        loss_table = wandb.Table(columns=["step", "method", "test_loss","test_loss_A","test_loss_B","pretrain_c_frac","seed"])
    # make result folder with the date and the name of the run
    curr_date = datetime.fromtimestamp(wandb.run.start_time).strftime("%Y-%m-%d")

    result_folder = os.path.join(os.path.join(config['root_dir'],f"results{curr_date}"), wandb.run.name)
    if not os.path.exists(result_folder):
        os.makedirs(result_folder)
    print(f"Results will be saved in: {result_folder}")
    results = {
            'train_loss': [],
            'valid_loss': [],
            'train_metric': [],
            'valid_metric': [],
            'test_loss': [],
            'test_metric': [],
            'test_loss_A': [],
            'test_metric_A': [],
            'test_loss_B': [],
            'test_metric_B': [],
            'r2_test':[],
            'r2_test_A':[],
            'r2_test_B':[]
        } 
    method = config['method']
    print(f"----------- Training method: {method} ----------- ")
    curr_train_loader,curr_unl_loader = train_loader_dict[method]
    # Define model, define optimizer and Set learning rate and weight decay.
    model = AgeEstimationModel(input_dim=3, output_nodes=1, model_name='resnet', pretrain_weights='IMAGENET1K_V2').to(config['device'])
    loss_fn = nn.L1Loss() 
    # metric = tm.MeanAbsoluteError().to(config['device'])
    metric = tm.MeanSquaredError().to(config['device'])
    optimizer = optim.SGD(model.parameters(), lr=config['lr'], momentum=0.9, weight_decay=config['wd'])
    best_loss = torch.inf
    best_model = None
    patience = 10  # Number of epochs to wait for improvement
    counter = 0    # Counts epochs with no improvement

    loss_train_hist = []
    loss_valid_hist = []

    metric_train_hist = []
    metric_valid_hist = []
    if method =="ppi_adapt":
        model, loss_train, metric_val = train_model_adapt(config, model, curr_train_loader, curr_unl_loader, loss_fn, optimizer, config['device'], num_epochs=config['epochs'], name="ppi_adapt", test_loader=valid_loader, lambda_lr=0.0001, lambda_init=1.0,metric=metric)
        epoch = config['epochs']
    else:
        
        if method == 'ppi++':
            _, lambda_ = ppi_mean_pointestimate(get_y_from_dataloader(train_loader),get_y_from_dataloader(train_pseudo_loader),get_y_from_dataloader(unl_pseudo_loader))
            print(f"lambda_ for ppi++: {lambda_}")
        else:
            lambda_ = 1.0
        for epoch in range(config['epochs']):
            # Train
            model, loss_train, metric_train = train_one_epoch(config,
                                                            model,
                                                curr_train_loader,
                                                loss_fn,
                                                optimizer,
                                                metric,
                                                epoch,
                                                method=method,
                                                unl_loader=curr_unl_loader,lambda_=lambda_)
            # Validation
            loss_valid, metric_valid,_ = validation(config,
                                                model,
                                                valid_loader,
                                                loss_fn, 
                                                metric)

            loss_train_hist.append(loss_train)
            loss_valid_hist.append(loss_valid)

            metric_train_hist.append(metric_train)
            metric_valid_hist.append(metric_valid)
            wandb.log({f'train_loss':loss_train,f'validation_loss': loss_valid,f"Epoch":epoch,"train_metric":metric_train,"validation_metric":metric_valid})
            results['train_loss'].append(loss_train)
            results['valid_loss'].append(loss_valid)
            results['train_metric'].append(metric_train)
            results['valid_metric'].append(metric_valid)
            
            if epoch % 5 == 0:
                print()
                print(f'Method: {method} Epoch: {epoch}/{config["epochs"]}')
                print(f'Train: loss={loss_train:.3}')
                print(f'Valid: loss={loss_valid:.3}')
                print()

            if loss_valid < best_loss:
                best_loss = loss_valid
                counter = 0
                best_model = model.state_dict()
            else:
                counter += 1
                if counter >= patience:
                    print(f'\nEarly stopping at epoch: {epoch}')
                    break
    metric_r2 = tm.R2Score().to(config['device'])
    loss_test, metric_test,r2_test = validation(config,
                                        model,
                                            test_loader,
                                            loss_fn, 
                                            metric,metric_r2)
 

    loss_test_A, metric_test_A ,r2_test_A= validation(config,
                                            model,
                                        test_A_loader,
                                        loss_fn, 
                                        metric,metric_r2)
    loss_test_B, metric_test_B,r2_test_B = validation(config,
                                            model,
                                        test_B_loader,
                                        loss_fn, 
                                        metric,metric_r2)
    results['test_loss'].append(loss_test)
    results['test_metric'].append(metric_test)
    results['test_loss_A'].append(loss_test_A)
    results['test_metric_A'].append(metric_test_A)
    results['test_loss_B'].append(loss_test_B)
    results['test_metric_B'].append(metric_test_B)
    results['r2_test'].append(r2_test)
    results['r2_test_A'].append(r2_test_A)
    results['r2_test_B'].append(r2_test_B)
    loss_table.add_data(epoch, method, loss_test,loss_test_A,loss_test_B,config["pretrain_c_frac"],config["seed"])

    print(f'Method: {method} Test: loss={loss_test:.3}')
    wandb.log({f'test_loss': loss_test, f'test_loss_A': loss_test_A, f'test_loss_B': loss_test_B, f"Epoch":epoch,"test_metric":metric_test,"test_metric_A":metric_test_A,"test_metric_B":metric_test_B,"r2_test":r2_test,"r2_test_A":r2_test_A,"r2_test_B":r2_test_B})
    
    image_tensor = inference(model, config['image_path_test'], None)
    wandb.log({f"Output_test_image_{method}": wandb.Image(image_tensor)})
    # Save the model
    torch.save(best_model, f'{result_folder}/epoch-{epoch}-loss_valid-{best_loss:.3}-method-{method}.pt')
    if method == 'teacher':
        add_pseudo_labels_to_dataset(config['csv_file_train'],"pseudo",model, train_loader_init, config['device'],config)
        add_pseudo_labels_to_dataset(config['csv_file_unl'],"pseudo",model, unl_loader_init, config['device'],config)

    wandb.log({"all_test_losses": loss_table})
    records = []
    # for method, metrics in results.items():
    for i in range(len(results['train_loss'])):
        record = {
            'method': method,
            'epoch': i,
            'train_loss': results['train_loss'][i],
            'valid_loss': results['valid_loss'][i],
            'train_metric': results['train_metric'][i],
            'valid_metric': results['valid_metric'][i],

        }
        if i==len(results['train_loss'])-1:
            record['test_loss'] = results['test_loss'][0]
            record['test_metric'] = results['test_metric'][0]
            record['test_loss_A'] = results['test_loss_A'][0]
            record['test_metric_A'] = results['test_metric_A'][0]
            record['test_loss_B'] = results['test_loss_B'][0]
            record['test_metric_B'] = results['test_metric_B'][0]
            record['r2_test'] = results['r2_test'][0]
            record['r2_test_A'] = results['r2_test_A'][0]
            record['r2_test_B'] = results['r2_test_B'][0]
        records.append(record)

    df = pd.DataFrame(records)
    df.to_csv(f'{result_folder}/{method}_results.csv', index=False)
    # add all args to results
    if config is not None:
        for k,v in config.items():
            if isinstance(v, list):
                continue
            df[k] = v
    df.to_csv(f'{result_folder}/{method}_results_wParams.csv', index=False)
    wandb.finish()

if __name__ == "__main__":
    sweep_configuration = {
    "method": "grid",  
    "parameters": {
        # Swept parameters
        "method":{"values": ["teacher","ppi++","ppi_adapt","labeled_unl","labeled"]},
        "seed": {"values": [42]}, 
        "lr": {"values": [0.001]}, 
        "pretrain_c_frac": {"values": [0.01]},
        
        # Fixed parameters
        "img_width": {"value": 128},
        "img_height": {"value": 128},
        "img_size": {"value": 128},
        "mean": {"value": [0.485, 0.456, 0.406]},
        "std": {"value": [0.229, 0.224, 0.225]},
        "model_name": {"value": "resnet"},
        "split_sizes": {"value": [0.07, 0.03, 0.7, 0.1, 0.1]},
        "root_dir": {"value": "./"},
        "image_path_test": {"value": "./img_test/30_1_2.jpg"},
        "output_path_test": {"value": "./img_test/output.jpg"},
        "leaky_relu": {"value": False},
        "epochs": {"value": 100},
        "batch_size": {"value": 512},
        "eval_batch_size": {"value": 1024},
        "wd": {"value": 0.001},
        "pretrain": {"value": True},
        "split": {"value": 0.5},
        "split_parameter": {"value": "age"},
        "save_interval": {"value": 1},
        "reload_checkpoint": {"value": None},
        "finetune": {"value": "weights/FA_DOCS/crnn-fa-base.pt"},
        "weights_dir": {"value": "weights"},
        "log_dir": {"value": "logs"},
        "cpu_workers": {"value": 12},
        "csv_dir": {"value": "./csv_files"},
        "csv_file_train": {"value": "./train_set.csv"},
        "csv_file_valid": {"value": "./valid_set.csv"},
        "csv_file_test": {"value": "./test_set.csv"},
        "csv_file_pretrain": {"value": "./pretrain_set.csv"},
        "csv_file_unl": {"value": "./unlabeled_set.csv"},
        "csv_file_test_A": {"value": "./test_set_young.csv"},
        "csv_file_test_B": {"value": "./test_set_old.csv"},
    }
}

    wandb.login()
    sweep_id = wandb.sweep(sweep=sweep_configuration, project="age_estimation")
    wandb.agent(sweep_id, function=main, count=70)
