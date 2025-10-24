import argparse
import os
from sklearn.metrics import mean_squared_error,r2_score
from lambda_opt import lambda_opt_ppi, ppi_mean_pointestimate
from sklearn.model_selection import train_test_split
from mlp_models import L_UNL_Trainer, PPI_Trainer, PPIAdaptiveLossTrainer, PPIAdaptiveTrainer, Trainer
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch
import pandas as pd
import seaborn as sns
from utils import set_seed, create_folder_name



def run_exp(**kwargs):
    seed = kwargs.get("seed", 42)  # Default: 42
    non_labeled_fraction = kwargs.get("non_labeled_fraction", 0.99)
    unl_fraction = kwargs.get("unl_fraction", 0.5)
    lr = kwargs.get("lr", 0.001)
    epochs = kwargs.get("epochs", 3000)
    model_name = kwargs.get("model_name", "LinearModel")
    optimizer_name = kwargs.get("optimizer_name", "adam")
    b = kwargs.get("batch_size", 256)
    n = kwargs.get("n", 50)  # Number of features
    m = kwargs.get("m", 2000)  # Number of samples
    mus = kwargs.get("noises", [0,0.01,1,2])
    folder_name = kwargs.get("folder_name", "results")
    split = kwargs.get("split", 0.8)
    use_val = kwargs.get("use_val", False)
    set_seed(seed)


    results = {"seed": [], "noise": [], "mse_ppi_adapt": [], "r2_ppi_adapt": [], "mse_l": [], "r2_l": [],  "mse_teacher": [], "r2_teacher": [], 
            "lambda_practical": [], "lambda_pp": [], "lambda_theory": [],"lambda_loss": [],"mse_l_unl": [], "r2_l_unl": [],"sigma": [],"sigma_e": [],
            "mse_ppi_init": [], "r2_ppi_init": [],"mse_ppi_adapt_g1": [], "r2_ppi_adapt_g1": [],"mse_ppi_adapt_g2": [], "r2_ppi_adapt_g2": [],
            "mse_l_unl_g1": [], "r2_l_unl_g1": [],"mse_l_unl_g2": [], "r2_l_unl_g2": [],
            "mse_teacher_g1": [], "r2_teacher_g1": [],"mse_teacher_g2": [], "r2_teacher_g2": [],"mse_l_g1": [], "r2_l_g1": [],"mse_l_g2": [], "r2_l_g2": [],
            "mse_ppi_init_g1": [], "r2_ppi_init_g1": [],"mse_ppi_init_g2": [], "r2_ppi_init_g2": []}
    
    X = np.random.randn(m, n) 
    w = np.random.randn(n) 
    quantile = np.quantile(np.dot(X,w),split)
    bias = np.random.randn(m)
    y = (np.dot(X,w)+bias).squeeze()

    # Split the data
    X_train, X_temp, Y_train, Y_temp = train_test_split(X, y, test_size=non_labeled_fraction, random_state=seed)
    X_test, X_unl, y_test, Y_unlabeled = train_test_split(X_temp, Y_temp, test_size=unl_fraction, random_state=seed)

    if use_val:
        print("Using validation set")
        X_test,x_val, y_test,y_val = train_test_split (X_test, y_test, test_size=0.2, random_state=seed)
        x_val = torch.tensor(x_val).float()
        y_val = torch.tensor(y_val).float()
    else:
        x_val, y_val = None, None
    train_group_a = np.dot(X_train,w)<=quantile
    Y_train_A , Y_train_B_c = Y_train[train_group_a], Y_train[~train_group_a]
    unl_group_a = np.dot(X_unl,w)<=quantile
    Y_unlabeled_A , Y_unlabeled_B_c = Y_unlabeled[unl_group_a], Y_unlabeled[~unl_group_a]
    test_group_a = np.dot(X_test,w)<=quantile
    X_test_A , X_test_B = X_test[test_group_a], X_test[~test_group_a]
    Y_test_A , Y_test_B_c = y_test[test_group_a], y_test[~test_group_a]
    X_test = torch.tensor(X_test).float()
    X_test_A = torch.tensor(X_test_A).float()
    X_test_B = torch.tensor(X_test_B).float()
    X_unl = torch.tensor(X_unl).float()
    X_train = torch.tensor(X_train).float()

    # print data sizes 
    print(f"X_train: {X_train.shape}, Y_train: {Y_train.shape}, X_test: {X_test.shape}, y_test: {y_test.shape}, X_unl: {X_unl.shape}, Y_unlabeled: {Y_unlabeled.shape}")
    print(f"test_A: {Y_test_A.shape}, test_B: {Y_test_B_c.shape}")
    for mu in mus:
        Y_train_B = torch.from_numpy(Y_train_B_c + np.random.normal(mu, 1, len(Y_train_B_c))).float()
        Y_unlabeled_B = torch.from_numpy(Y_unlabeled_B_c + np.random.normal(mu, 1, len(Y_unlabeled_B_c))).float()
        Y_test_B = torch.from_numpy(Y_test_B_c + np.random.normal(mu, 1, len(Y_test_B_c))).float()
        Y_train[~train_group_a] = Y_train_B
        Y_unlabeled[~unl_group_a] = Y_unlabeled_B
        y_test[~test_group_a] = Y_test_B 
        y_test = torch.tensor(y_test).float()
        # Number of labeled data
        r = len(Y_train) / len(Y_unlabeled)
    
        criterion = nn.MSELoss(reduction='mean')
        Y_hat = np.dot(X_train,w)
        Y_hat_unlabeled = np.dot(X_unl,w)
        y_l_test_pseudo = np.dot(X_test,w)
        Y_hat = torch.tensor(Y_hat).float()
        Y_train = torch.tensor(Y_train).float()
        Y_unlabeled = torch.tensor(Y_unlabeled).float()
        Y_hat_unlabeled = torch.tensor(Y_hat_unlabeled).float()
        y_l_test_pseudo = torch.tensor(y_l_test_pseudo).float()
        
        mse_teacher =  mean_squared_error(y_test, y_l_test_pseudo)
        r2_teacher = r2_score(y_test, y_l_test_pseudo) 
        if r2_teacher<0:
            print(f"R2 score is negative, skipping this noise level: {mu}")
            continue
        mse_teacher_g1 = mean_squared_error(Y_test_A, np.dot(X_test_A,w))
        r2_teacher_g1 = r2_score(Y_test_A, np.dot(X_test_A,w))
        mse_teacher_g2 = mean_squared_error(Y_test_B, np.dot(X_test_B,w))
        r2_teacher_g2 = r2_score(Y_test_B, np.dot(X_test_B,w))
    
        model_l = Trainer(model_name, optimizer_name, criterion, n, lr, b)
        mse_l, r2_l = model_l.train(X_train, Y_train, epochs, X_test, y_test, x_val, y_val)
        mse_l_g1,r2_l_g1 = model_l.eval(X_test_A, Y_test_A)
        mse_l_g2,r2_l_g2 = model_l.eval(X_test_B, Y_test_B)
        # Train labeled + unlabeled model
        model_l_unl = L_UNL_Trainer(model_name, optimizer_name, criterion, n, lr, b)
        mse_l_unl, r2_l_unl = model_l_unl.train([X_train, X_unl], [Y_train, Y_hat_unlabeled],
                                                epochs, X_test, y_test, x_val, y_val)
        mse_l_unl_g1,r2_l_unl_g1 = model_l_unl.eval(X_test_A, Y_test_A)
        mse_l_unl_g2,r2_l_unl_g2 = model_l_unl.eval(X_test_B, Y_test_B)
        # # # Train ppi model
        # model_ppi = PPI_Trainer(model_name, optimizer_name, criterion,  n, lr, b)
        # mse_ppi, r2_ppi = model_ppi.train([X_train, X_unl],
        #                                 [Y_train, Y_hat_unlabeled, Y_hat], epochs,X_test, y_test, x_val, y_val)
        # mse_ppi_g1,r2_ppi_g1 = model_ppi.eval(X_test_A, Y_test_A)
        # mse_ppi_g2,r2_ppi_g2 = model_ppi.eval(X_test_B, Y_test_B)
        
        print(f"mse_teacher {mse_teacher}, r2_teacher: {r2_teacher}, mse_teacher_g1: {mse_teacher_g1}, r2_teacher_g1: {r2_teacher_g1}, mse_teacher_g2: {mse_teacher_g2}, r2_teacher_g2: {r2_teacher_g2}")
        # # Train PPI Adaptive model
        model_ppi_adapt = PPIAdaptiveTrainer(model_name, optimizer_name, criterion, n, lr, b)
        mse_ppi_adapt, r2_ppi_adapt = model_ppi_adapt.train([X_train, X_unl],
                                                            [Y_train, Y_hat_unlabeled, Y_hat], epochs,X_test, y_test, x_val, y_val)
        mse_ppi_adapt_g1,r2_ppi_adapt_g1 = model_ppi_adapt.eval(X_test_A, Y_test_A)
        mse_ppi_adapt_g2,r2_ppi_adapt_g2 = model_ppi_adapt.eval(X_test_B, Y_test_B)

        _, lambda_pp = ppi_mean_pointestimate(Y_train.numpy(), Y_hat.numpy(), Y_hat_unlabeled.numpy())
        model_ppi_init = PPI_Trainer(model_name, optimizer_name, criterion,  n, lr, b,lambda_=lambda_pp)
        mse_ppi_init, r2_ppi_init = model_ppi_init.train([X_train, X_unl],
                                        [Y_train, Y_hat_unlabeled, Y_hat], epochs,X_test, y_test)
        mse_ppi_init_g1,r2_ppi_init_g1 = model_ppi_init.eval(X_test_A, Y_test_A)
        mse_ppi_init_g2,r2_ppi_init_g2 = model_ppi_init.eval(X_test_B, Y_test_B)

        pred = model_ppi_adapt.predict(X_test).squeeze().detach().numpy()
        lambda_val,sigma,sigma_e = lambda_opt_ppi(pred,X_test,y_test,y_l_test_pseudo,r)
        print(f"Noise: {mu}, lambda_pp: {lambda_pp},\n mse_ppi_adapt: {mse_ppi_adapt}, r2_ppi_adapt: {r2_ppi_adapt},\n final_lambda: {model_ppi_adapt.pp_weight.item()}, theroetical_lambda: {lambda_val}")
        print(f"mse_l: {mse_l}, r2_l: {r2_l}")
        # Append results to the results dictionary
        results["seed"].append(seed)
        results["noise"].append(mu)
        results["mse_ppi_adapt"].append(mse_ppi_adapt)
        results["r2_ppi_adapt"].append(r2_ppi_adapt)
        results["mse_l"].append(mse_l)
        results["r2_l"].append(r2_l)
        results["lambda_practical"].append(model_ppi_adapt.pp_weight.item())
        results["lambda_pp"].append(lambda_pp)
        results["lambda_theory"].append(lambda_val)
        results["mse_teacher"].append(mse_teacher)
        results["r2_teacher"].append(r2_teacher)
        results["mse_l_unl"].append(mse_l_unl)
        results["r2_l_unl"].append(r2_l_unl)
        results["sigma"].append(sigma)
        results["sigma_e"].append(sigma_e)
        results["mse_ppi_init"].append(mse_ppi_init)
        results["r2_ppi_init"].append(r2_ppi_init)
        results["mse_ppi_adapt_g1"].append(mse_ppi_adapt_g1)
        results["r2_ppi_adapt_g1"].append(r2_ppi_adapt_g1)
        results["mse_ppi_adapt_g2"].append(mse_ppi_adapt_g2)
        results["r2_ppi_adapt_g2"].append(r2_ppi_adapt_g2)
        results["mse_l_unl_g1"].append(mse_l_unl_g1)
        results["r2_l_unl_g1"].append(r2_l_unl_g1)
        results["mse_l_unl_g2"].append(mse_l_unl_g2)
        results["r2_l_unl_g2"].append(r2_l_unl_g2)
        results["mse_teacher_g1"].append(mse_teacher_g1)
        results["r2_teacher_g1"].append(r2_teacher_g1)
        results["mse_teacher_g2"].append(mse_teacher_g2)
        results["r2_teacher_g2"].append(r2_teacher_g2)
        results["mse_l_g1"].append(mse_l_g1)
        results["r2_l_g1"].append(r2_l_g1)
        results["mse_l_g2"].append(mse_l_g2)
        results["r2_l_g2"].append(r2_l_g2)
        results["mse_ppi_init_g1"].append(mse_ppi_init_g1)
        results["r2_ppi_init_g1"].append(r2_ppi_init_g1)
        results["mse_ppi_init_g2"].append(mse_ppi_init_g2)
        results["r2_ppi_init_g2"].append(r2_ppi_init_g2)

    # After the loop, save results to a CSV file
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"results_groups_{seed}.csv", index=False)
    return results_df

def plot_res(results_df,folder_name,num_seeds):
    os.makedirs(folder_name, exist_ok=True)
    # Create a new DataFrame for plotting with hue
    mse_plot_data = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=["mse_ppi_adapt", "mse_l", "mse_teacher", "mse_l_unl","mse_ppi_init"],
        var_name="MSE_Type",
        value_name="MSE_Value"
    )

    # Create a box plot with hue for MSE types
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=mse_plot_data, x="noise", y="MSE_Value", hue="MSE_Type")
    plt.title("MSE vs Noise")
    plt.xlabel("Noise")
    plt.ylabel("MSE")
    plt.legend(title="MSE Type")
    plt.grid()
    plt.savefig(os.path.join(folder_name,f"boxplot_mse_vs_noise_{num_seeds}.png"))

    r2_plot_data = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=["r2_ppi_adapt", "r2_l", "r2_teacher", "r2_l_unl", "r2_ppi_init"],
        var_name="R2_Type",
        value_name="R2_Value"
    )

    # Create a box plot with hue for MSE types
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=r2_plot_data, x="noise", y="R2_Value", hue="R2_Type")
    plt.title("R2 vs Noise")
    plt.xlabel("Noise")
    plt.ylabel("R2")
    plt.legend(title="R2 Type")
    plt.grid()
    plt.savefig(os.path.join(folder_name,f"boxplot_r2_vs_noise_{num_seeds}_groups.png"))

    lambda_df = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=["lambda_practical", "lambda_theory", "lambda_pp"],
        var_name="Lambda_Type",
        value_name="Lambda_Value"
    )
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=lambda_df, x="noise", y="Lambda_Value",hue="Lambda_Type")
    plt.title("Lambda Values vs Noise (Boxplot)")
    plt.xlabel("Noise")
    plt.ylabel("Lambda Values")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(folder_name,f"boxplot_lambda_practical_vs_noise_{num_seeds}_groups.png"))
    df_sigma = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=["sigma", "sigma_e"],
        var_name="Sigma_Type",
        value_name="Sigma_Value"
    )
    # Plot sigma and sigma_e as noise
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_sigma, x="noise", y="Sigma_Value",hue="Sigma_Type")
    # sns.boxplot(data=results_df, x="noise", y="sigma_e",label="sigma_e")
    plt.xlabel('Noise')
    plt.ylabel('Sigma Values')
    plt.title('Sigma and Sigma_e vs Noise')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(folder_name,f"sigma_vs_noise_{num_seeds}_groups.png"))

    # Define MSE columns for Group 1 and Group 2
    mse_columns_g1 = ["mse_ppi_adapt_g1","mse_l_g1","mse_teacher_g1", "mse_l_unl_g1", "mse_ppi_init_g1"]
    mse_columns_g2 = ["mse_ppi_adapt_g2","mse_l_g2","mse_teacher_g2", "mse_l_unl_g2","mse_ppi_init_g2"]

    # Melt data for Group 1
    mse_plot_data_g1 = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=mse_columns_g1,
        var_name="MSE_Type",
        value_name="MSE_Value"
    )
    mse_plot_data_g1["Group"] = "Group 1"
    mse_plot_data_g1["MSE_Type"] = mse_plot_data_g1["MSE_Type"].str.replace("_g1", "")

    # Melt data for Group 2
    mse_plot_data_g2 = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=mse_columns_g2,
        var_name="MSE_Type",
        value_name="MSE_Value"
    )
    mse_plot_data_g2["Group"] = "Group 2"
    mse_plot_data_g2["MSE_Type"] = mse_plot_data_g2["MSE_Type"].str.replace("_g2", "")

    # Create subplots with 2 axes
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Plot for Group 1
    sns.boxplot(data=mse_plot_data_g1, x="noise", y="MSE_Value", hue="MSE_Type", ax=ax[0])
    ax[0].set_title("MSE vs Noise (Group 1)")
    ax[0].set_xlabel("Noise")
    ax[0].set_ylabel("MSE Value")
    ax[0].grid()

    # Plot for Group 2
    sns.boxplot(data=mse_plot_data_g2, x="noise", y="MSE_Value", hue="MSE_Type", ax=ax[1])
    ax[1].set_title("MSE vs Noise (Group 2)")
    ax[1].set_xlabel("Noise")
    ax[1].grid()

    # Adjust legend placement
    ax[0].legend(title="MSE Type", loc="upper right")
    # ax[1].legend(title="MSE Type", loc="upper right")

    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(folder_name,f"boxplot_groups_mse_vs_noise_{num_seeds}.png"))

    # Define R2 columns for Group 1 and Group 2
    r2_columns_g1 = ["r2_ppi_adapt_g1", "r2_teacher_g1", 
                    "r2_l_g1", "r2_l_unl_g1","r2_ppi_init_g1"]
    r2_columns_g2 = ["r2_ppi_adapt_g2", "r2_teacher_g2", 
                    "r2_l_g2", "r2_l_unl_g2","r2_ppi_init_g2"]

    # Melt data for Group 1
    r2_plot_data_g1 = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=r2_columns_g1,
        var_name="R2_Type",
        value_name="R2_Value"
    )
    r2_plot_data_g1["Group"] = "Group 1"
    r2_plot_data_g1["R2_Type"] = r2_plot_data_g1["R2_Type"].str.replace("_g1", "")

    # Melt data for Group 2
    r2_plot_data_g2 = pd.melt(
        results_df,
        id_vars=["seed", "noise"],
        value_vars=r2_columns_g2,
        var_name="R2_Type",
        value_name="R2_Value"
    )
    r2_plot_data_g2["Group"] = "Group 2"
    r2_plot_data_g2["R2_Type"] = r2_plot_data_g2["R2_Type"].str.replace("_g2", "")

    # Create subplots with 2 axes
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Plot for Group 1
    sns.boxplot(data=r2_plot_data_g1, x="noise", y="R2_Value", hue="R2_Type", ax=ax[0])
    ax[0].set_title("R² vs Noise (Group 1)")
    ax[0].set_xlabel("Noise")
    ax[0].set_ylabel("R² Value")
    ax[0].grid()

    # Plot for Group 2
    sns.boxplot(data=r2_plot_data_g2, x="noise", y="R2_Value", hue="R2_Type", ax=ax[1])
    ax[1].set_title("R² vs Noise (Group 2)")
    ax[1].set_xlabel("Noise")
    ax[1].grid()

    # Adjust legend placement
    ax[0].legend(title="R² Type", loc="upper right")
    # ax[1].legend(title="R² Type", loc="upper right")

    # Save the figure
    plt.tight_layout()
    plt.savefig(os.path.join(folder_name,f"boxplot_groups_r2_vs_noise_{num_seeds}.png"))

def parse_args():
    parser = argparse.ArgumentParser(description="Run experiment")
    parser.add_argument("--exp_name", type=str, default="groups", help="experiment name")
    parser.add_argument("--num_seeds", type=int, default=2, help="Number of seeds for experiments")
    parser.add_argument("--non_labeled_fraction", type=float, default=0.99, help="Fraction of unlabeled data")
    parser.add_argument("--unl_fraction", type=float, default=0.5, help="Fraction of unlabeled split")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3000, help="Number of epochs")
    parser.add_argument("--model_name", type=str, default="LinearModel", help="Model name")
    parser.add_argument("--optimizer_name", type=str, default="adam", help="Optimizer name")
    parser.add_argument("--b", type=int, default=256, help="Batch size")
    parser.add_argument("--n", type=int, default=10, help="Number of features")
    parser.add_argument("--m", type=int, default=2000, help="Number of samples")
    parser.add_argument("--folder_name", type=str, default="results", help="Folder to save results")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--split", type=float, default=0.8, help="Split ratio for 2 groups")
    parser.add_argument("--noises", type=float, nargs='+', default=[0,0.01,0.1,0.2], help="List of noise levels")
    parser.add_argument("--use_val", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    results_list = []
    args = parse_args()
    folder_name = create_folder_name(**vars(args))
    if hasattr(args, 'exp_name'):
        delattr(args, 'exp_name')
    args.folder_name = folder_name
    num_seeds = args.num_seeds
    if hasattr(args, 'num_seeds'):
        delattr(args, 'num_seeds')
    os.makedirs(folder_name, exist_ok=True)
    for seed in range(num_seeds):
        args.seed = seed
        results_list.append(run_exp(**vars(args)))
    # Combine all results into a single DataFrame
    results_df = pd.DataFrame({})
    for result_ in results_list:
        results_df = pd.concat([results_df, result_])
    results_df.to_csv(os.path.join(folder_name,f"results.csv"), index=False)
    plot_res(results_df, folder_name,num_seeds)