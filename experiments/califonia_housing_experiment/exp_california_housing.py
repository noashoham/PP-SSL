import argparse
import datetime
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler

from create_dataset import split_data
from linear_reg_models import CustomLinearRegression, PPILinearRegression, PPIAdaptiveLinearRegression, \
    LUnlLinearRegression
from train_eval import train_and_evaluate_model, evaluate_model
from lambda_opt import ppi_mean_pointestimate
import pandas as pd
import seaborn as sns

def parse_args():
    parser = argparse.ArgumentParser(description='Train TABULAR DATA unstable')

    # parser.add_argument('--batch_size', help='batch size', type=int, default=256)
    parser.add_argument('--lr', help='learning rate', type=float, default=1e-3)
    parser.add_argument('--label_frac', help='unlabeled fraction', type=float, default=0.1)
    parser.add_argument('--pretrain_frac', help='pretrain fraction', type=float, default=0.2)
    parser.add_argument('--epochs', help='number of epochs', type=int, default=1000)
    # parser.add_argument('--max_pretrain_frac', help='max pretrain fraction', type=float, default=0.2)
    parser.add_argument('--num_seeds', help='number of random seeds', type=int, default=2)
    parser.add_argument('--y_split', help='y percentage to split', type=float, default=0.5)
    # parser.add_argument('--loss_type', help='loss type', type=str, default='labeled')
    parser.add_argument('--alg', help='model type', type=str, default='mlp')
    parser.add_argument('--b', help='batch size', type=int, default=256)
    args = parser.parse_args()
    return args


def save_results(results, output_name):
    # Convert dictionary into a list of rows (one row per Nb value)
    rows = []
    for Nb, values in results.items():
        row = values.copy()  # Copy all scalar values
        row["Nb"] = Nb  # Store Nb as a column

        # Convert lists into separate rows per seed
        num_seeds = len(values["MSE_pre_1"])  # Assuming all lists have the same length
        for i in range(num_seeds):
            row_copy = row.copy()
            row_copy["MSE_pre_1"] = values["MSE_pre_1"][i]
            row_copy["MSE_pre_2"] = values["MSE_pre_2"][i]
            row_copy["MSE_pre"] = values["MSE_pre"][i]
            row_copy["MSE_labeled"] = values["MSE_labeled"][i]
            row_copy["MSE_l_1"] = values["MSE_l_1"][i]
            row_copy["MSE_l_2"] = values["MSE_l_2"][i]
            row_copy["MSE_l_unl"] = values["MSE_l_unl"][i]
            row_copy["MSE_l_unl_1"] = values["MSE_l_unl_1"][i]
            row_copy["MSE_l_unl_2"] = values["MSE_l_unl_2"][i]
            row_copy["MSE_ppi"] = values["MSE_ppi"][i]
            row_copy["MSE_ppi_1"] = values["MSE_ppi_1"][i]
            row_copy["MSE_ppi_2"] = values["MSE_ppi_2"][i]
            row_copy["MSE_ppiA"] = values["MSE_ppiA"][i]
            row_copy["MSE_ppiA_1"] = values["MSE_ppiA_1"][i]
            row_copy["MSE_ppiA_2"] = values["MSE_ppiA_2"][i]
            row_copy["ppi_pp_mse"] = values["ppi_pp_mse"][i]
            row_copy["ppi_pp_r2"] = values["ppi_pp_r2"][i]
            row_copy["ppi_pp_mse_1"] = values["ppi_pp_mse_1"][i]
            row_copy["ppi_pp_mse_2"] = values["ppi_pp_mse_2"][i]
            row_copy["ppi_pp_r2_1"] = values["ppi_pp_r2_1"][i]
            row_copy["ppi_pp_r2_2"] = values["ppi_pp_r2_2"][i]
            row_copy["seed"] = i
            rows.append(row_copy)
    df = pd.DataFrame(rows)
    df.to_csv(f"{output_name}.csv", index=False)

def plt_from_res(output_name):
    # Load results from CSV
    import ast
    columns_extend = ["MSE_pre_1", "MSE_pre_2", "MSE_pre", "MSE_labeled", "MSE_l_1",
                      "MSE_l_2", "MSE_ppi_1", "MSE_ppi", "MSE_ppi_2", "MSE_ppiA_1",
                      "MSE_ppiA", "MSE_ppiA_2", "MSE_l_unl", "MSE_l_unl_1", "MSE_l_unl_2"]
    df = pd.read_csv(f"{output_name}.csv")
    if "MSE_pre" not in df.columns:
        list_columns = ["MSE_pre_1", "MSE_pre_2", "MSE_pre", "MSE_labeled", "MSE_l_1",
        "MSE_l_2", "MSE_ppi_1", "MSE_ppi", "MSE_ppi_2", "MSE_ppiA_1",
        "MSE_ppiA", "MSE_ppiA_2", "MSE_l_unl", "MSE_l_unl_1", "MSE_l_unl_2",
        "Nb/Na", "y_split", "labeled_size", "pretrain_size", "lr", "epochs", "num_seeds", "Na", "Nb"]
        new_df = df.T
        new_df.columns = list_columns
        for i,col in enumerate(list_columns):
            new_df[col] = new_df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x)

        df_expanded = new_df.explode(list_columns)  # Expand all list columns
        df_expanded.reset_index(drop=True, inplace=True)  # Reset index for clean DataFrame
        df = df_expanded
            # Convert data into long format for boxplot
    df["Nb/Na"]=df["Nb/Na"].round(2)
    df_long = df.melt(id_vars=["Nb/Na"],
              value_vars=columns_extend,
              var_name="MSE_Type", value_name="MSE_Value")
    df_test = df.melt(id_vars=["Nb/Na"],
              value_vars=["MSE_pre", "MSE_labeled", "MSE_ppi", "MSE_ppiA", "MSE_l_unl"],
              var_name="MSE_Type", value_name="MSE_Value")
    df_group1 =df.melt(id_vars=["Nb/Na"],
              value_vars=["MSE_pre_1", "MSE_l_1", "MSE_ppi_1", "MSE_ppiA_1", "MSE_l_unl_1"],
              var_name="MSE_Type", value_name="MSE_Value")
    df_group2 =df.melt(id_vars=["Nb/Na"],
              value_vars=["MSE_pre_2", "MSE_l_2", "MSE_ppi_2", "MSE_ppiA_2", "MSE_l_unl_2"],
              var_name="MSE_Type", value_name="MSE_Value")

    plt.figure(figsize=(12, 8))
    sns.boxplot(x="Nb/Na", y="MSE_Value", hue="MSE_Type", data=df_test, palette="muted")
    plt.xlabel("Nb/Na")
    plt.ylabel("MSE Value")
    plt.title("Boxplot of MSE Types by Nb/Na")
    plt.legend(title="MSE Type", loc="upper right")
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.savefig(f"{output_name}_test_boxplot.png")


    plt.figure(figsize=(12, 8))
    sns.boxplot(x="Nb/Na", y="MSE_Value", hue="MSE_Type", data=df_group1, palette="muted")
    plt.xlabel("Nb/Na")
    plt.ylabel("MSE Value")
    plt.title("Boxplot of MSE Types On Group A by Nb/Na")
    plt.legend(title="MSE Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.savefig(f"{output_name}_group1_boxplot.png")


    plt.figure(figsize=(12, 8))
    sns.boxplot(x="Nb/Na", y="MSE_Value", hue="MSE_Type", data=df_group2, palette="muted")
    plt.xlabel("Nb/Na")
    plt.ylabel("MSE Value")
    plt.title("Boxplot of MSE Types On Group B by Nb/Na")
    plt.legend(title="MSE Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.savefig(f"{output_name}_group2_boxplot.png")

if __name__ == '__main__':
    arg = parse_args()
    date = datetime.datetime.now().strftime("%Y%m%d_%H")
    folder_name = f"results_{date}"
    os.makedirs(folder_name, exist_ok=True)
    output_name = f"results_alg-{arg.alg}_lr-{arg.lr}_label-{arg.label_frac}_pre-{arg.pretrain_frac}_ep-{arg.epochs}_split-{arg.y_split}_b-{arg.b}"
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    y = df["MedHouseVal"]
    X = df.drop(columns=["MedHouseVal"])
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    split_value = np.quantile(y, arg.y_split)

    # Split into two groups based on the median value of y
    group_1_mask = y <= split_value
    group_2_mask = y > split_value

    X_group1, y_group1 = X[group_1_mask], y[group_1_mask]
    X_group2, y_group2 = X[group_2_mask], y[group_2_mask]

    tot_pretain = int(arg.pretrain_frac * (len(X_group1) + len(X_group2)))

    results = {}
    Na = int(tot_pretain / 2)
    Nb_values = [int(Na), int(3 * Na / 4), int(Na / 2), int(Na / 4), int(Na / 5), int(Na / 10)]
    for Nb in Nb_values:
        print(f"Running for Nb = {Nb}")
        results.setdefault(Nb, {"MSE_pre_1": [], "MSE_pre_2": [], "MSE_pre": [], "MSE_labeled": [], "MSE_l_1": [],
                                "MSE_l_2": [], "MSE_ppi_1": [], "MSE_ppi": [], "MSE_ppi_2": [], "MSE_ppiA_1": [],
                                "MSE_ppiA": [], "MSE_ppiA_2": [], "MSE_l_unl": [], "MSE_l_unl_1": [], "MSE_l_unl_2": [],
                                "ppi_paper_val": [], "lambda_paper_val": [], "lambda_ppiA_val": [], "ppi_pp_mse": [], "ppi_pp_r2": [], "ppi_pp_mse_1": [], "ppi_pp_mse_2": [],
                                "ppi_pp_r2_1": [], "ppi_pp_r2_2": [],
                                "Nb/Na": Nb / Na, "y_split": split_value, "labeled_size": arg.label_frac,
                                "pretrain_size": tot_pretain, "lr": arg.lr, "epochs": arg.epochs,
                                "num_seeds": arg.num_seeds, "Na": Na, "Nb": Nb})
        for seed in range(1, arg.num_seeds + 1):
            np.random.seed(seed)
            random.seed(seed)

            # Split data
            X_pretrain, X_labeled_unl, X_labeled, X_test, X_test1, X_test2, y_pretrain, y_labeled_unl, y_labeled, y_test, y_test1, y_test2 = split_data(
                X_group1, y_group1, X_group2, y_group2, Na, Nb, split_value, test_size=0.2, labeled_size=arg.label_frac,
                seed=seed
            )

            if arg.alg == "linear":
                # Train pretrain
                model_p = CustomLinearRegression(learning_rate=arg.lr, epochs=arg.epochs)
                mse_p, r2_p = train_and_evaluate_model(model_p, X_pretrain, y_pretrain, X_test, y_test)
                # Train labeled model
                model_l = CustomLinearRegression(learning_rate=arg.lr, epochs=arg.epochs)
                mse_l, r2_l = train_and_evaluate_model(model_l, X_labeled, y_labeled, X_test, y_test)
                # Train labeled + unlabeled model
                y_unl_pseudo = model_p.predict(X_labeled_unl)
                model_l_unl = LUnlLinearRegression(learning_rate=arg.lr, epochs=arg.epochs)
                mse_l_unl, r2_l_unl = train_and_evaluate_model(model_l_unl, X_labeled, y_labeled, X_test, y_test,
                                                               X_labeled_unl,
                                                               y_unl_pseudo)
                # Train ppi model
                y_l_pseudo = model_p.predict(X_labeled)
                model_ppi = PPILinearRegression(learning_rate=arg.lr, epochs=arg.epochs)
                mse_ppi, r2_ppi = train_and_evaluate_model(model_ppi, X_labeled, y_labeled, X_test, y_test,
                                                           X_labeled_unl,
                                                           y_unl_pseudo, y_l_pseudo)
                model_ppi_adapt = PPIAdaptiveLinearRegression(learning_rate=arg.lr, epochs=arg.epochs)
                mse_ppi_adapt, r2_ppi_adapt = train_and_evaluate_model(model_ppi_adapt, X_labeled, y_labeled, X_test,
                                                                       y_test,
                                                                       X_labeled_unl, y_unl_pseudo, y_l_pseudo)
                lambda_val,lambda_pp = ppi_mean_pointestimate(y_labeled, y_l_pseudo, y_unl_pseudo)
                model_ppi_pp = PPILinearRegression(learning_rate=arg.lr, epochs=arg.epochs,pp_weight=lambda_pp)
                mse_ppi_pp, r2_ppi_pp = train_and_evaluate_model(model_ppi_pp, X_labeled, y_labeled, X_test, y_test,
                                                           X_labeled_unl,
                                                           y_unl_pseudo, y_l_pseudo)
            else:
                raise ValueError(f"Unknown algorithm: {arg.alg}")

            # test pretrain
            mse_p1, r2_p1 = evaluate_model(model_p, X_test1, y_test1)
            mse_p2, r2_p2 = evaluate_model(model_p, X_test2, y_test2)

            # test labeled
            mse_l1, r2_l1 = evaluate_model(model_l, X_test1, y_test1)
            mse_l2, r2_l2 = evaluate_model(model_l, X_test2, y_test2)

            # test labeled unlabeled
            mse_lunl1, r2_lunl1 = evaluate_model(model_l_unl, X_test1, y_test1)
            mse_lunl2, r2_lunl2 = evaluate_model(model_l_unl, X_test2, y_test2)

            # test ppi
            mse_ppi1, r2_ppi1 = evaluate_model(model_ppi, X_test1, y_test1)
            mse_ppi2, r2_ppi2 = evaluate_model(model_ppi, X_test2, y_test2)

            # test ppi++
            mse_ppi_pp1, r2_ppi_pp1 = evaluate_model(model_ppi_pp, X_test1, y_test1)
            mse_ppi_pp2, r2_ppi_pp2 = evaluate_model(model_ppi_pp, X_test2, y_test2)


            # test labeled unlabeled
            mse_ppi1_adapt, r2_ppi1_adapt = evaluate_model(model_ppi_adapt, X_test1, y_test1)
            mse_ppi2_adapt, r2_ppi2_adapt = evaluate_model(model_ppi_adapt, X_test2, y_test2)

            # Store results
            results[Nb]["MSE_pre_1"].append(mse_p1)
            results[Nb]["MSE_pre_2"].append(mse_p2)
            results[Nb]["MSE_pre"].append(mse_p)
            results[Nb]["MSE_labeled"].append(mse_l)
            results[Nb]["MSE_l_1"].append(mse_l1)
            results[Nb]["MSE_l_2"].append(mse_l2)
            results[Nb]["MSE_ppi"].append(mse_ppi)
            results[Nb]["MSE_ppi_1"].append(mse_ppi1)
            results[Nb]["MSE_ppi_2"].append(mse_ppi2)
            results[Nb]["MSE_ppiA"].append(mse_ppi_adapt)
            results[Nb]["MSE_ppiA_1"].append(mse_ppi1_adapt)
            results[Nb]["MSE_ppiA_2"].append(mse_ppi2_adapt)
            results[Nb]["MSE_l_unl"].append(mse_l_unl)
            results[Nb]["MSE_l_unl_1"].append(mse_lunl1)
            results[Nb]["MSE_l_unl_2"].append(mse_lunl2)
            results[Nb]["ppi_paper_val"].append(lambda_pp)
            results[Nb]["lambda_paper_val"].append(lambda_val)
            results[Nb]["lambda_ppiA_val"].append(model_ppi_adapt.pp_weight.item())
            results[Nb]["ppi_pp_mse"].append(mse_ppi_pp)
            results[Nb]["ppi_pp_r2"].append(r2_ppi_pp)
            results[Nb]["ppi_pp_mse_1"].append(mse_ppi_pp1)
            results[Nb]["ppi_pp_mse_2"].append(mse_ppi_pp2)
            results[Nb]["ppi_pp_r2_1"].append(r2_ppi_pp1)
            results[Nb]["ppi_pp_r2_2"].append(r2_ppi_pp2)

    save_results(results, os.path.join(folder_name, output_name))
    plt_from_res(output_name)

