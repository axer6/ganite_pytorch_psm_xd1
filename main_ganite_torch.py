"""GANITE Codebase. by PyTorch
Reference: Jinsung Yoon, James Jordon, Mihaela van der Schaar,
"GANITE: Estimation of Individualized Treatment Effects using Generative Adversarial Nets",
International Conference on Learning Representations (ICLR), 2018.

Paper link: https://openreview.net/forum?id=ByKWUeWA-
-----------------------------

main_ganite.py

(1) Import data
(2) Train GANITE & Estimate potential outcomes
(3) Evaluate the performances
  - PEHE
  - ATE
"""

import argparse
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from ganite_torch import ganite_torch
from data_loading import data_loading_twin, data_loading_custom
from metrics_all import *
from utils import create_result_dir
import pandas as pd
import torch

def main (args):
    """Main function for GANITE experiments.

    Args:
    - data_name: twin
    - train_rate: ratio of training data
    - Network parameters (should be optimized for different datasets)
        - h_dim: hidden dimensions
        - iteration: number of training iterations
        - batch_size: the number of samples in each batch
        - alpha: hyper-parameter to adjust the loss importance

    Returns:
    - test_y_hat: estimated potential outcomes
    - metric_results: performance on testing data
    """
    ## Data loading
    use_psm = args.use_psm
    ps_clip = args.ps_clip
    has_ground_truth = True
    all_x = None
    all_t = None
    all_y = None
    csv_path = None
    
    if args.data_name == 'custom':
        # Load custom dataset (no ground truth counterfactuals)
        has_ground_truth = False
        csv_path = args.csv_path if hasattr(args, 'csv_path') and args.csv_path else "data/selected_columns.csv"
        
        if use_psm:
            train_x, train_t, train_y, train_potential_y, test_x, test_potential_y, train_ps, test_ps, all_x, all_t, all_y = \
                data_loading_custom(csv_path, args.train_rate, use_psm=True, ps_clip=ps_clip,
                                    t_col_name=args.t_col_name, y_col_name=args.y_col_name)
            print('Custom dataset is ready with PSM enabled (Generator and Inference Network).')
        else:
            train_x, train_t, train_y, train_potential_y, test_x, test_potential_y, all_x, all_t, all_y = \
                data_loading_custom(csv_path, args.train_rate, use_psm=False,
                                    t_col_name=args.t_col_name, y_col_name=args.y_col_name)
            train_ps = None
            test_ps = None
            print('Custom dataset is ready.')
    else:
        # Load twin dataset (with ground truth)
        if use_psm:
            train_x, train_t, train_y, train_potential_y, test_x, test_potential_y, train_ps, test_ps = \
                data_loading_twin(args.train_rate, use_psm=True, ps_clip=ps_clip)
            print(args.data_name + ' dataset is ready with PSM enabled (Generator and Inference Network).')
        else:
            train_x, train_t, train_y, train_potential_y, test_x, test_potential_y = \
                data_loading_twin(args.train_rate, use_psm=False)
            train_ps = None
            test_ps = None
            print(args.data_name + ' dataset is ready.')

    ## Potential outcome estimations by GANITE
    # Set newtork parameters
    parameters = dict()
    parameters['h_dim'] = args.h_dim
    parameters['iteration'] = args.iteration
    parameters['batch_size'] = args.batch_size
    parameters['alpha'] = args.alpha
    parameters['beta'] = args.beta
    parameters['lr'] = args.lr
    flags = {}
    flags['dropout'] = args.dropout
    flags['adamw'] = args.adamw
    flags['ps_clip'] = ps_clip
    name = args.name

    create_result_dir(name, parameters)

    test_y_hat, inference_net = ganite_torch(train_x, train_t, train_y, test_x, train_potential_y, test_potential_y, 
                                               parameters, name, flags, train_ps, test_ps, has_ground_truth)
    print('Finish GANITE training and potential outcome estimations')

    ## Performance metrics (only if ground truth is available)
    metric_results = dict()
    if has_ground_truth and test_potential_y is not None:
        # 1. PEHE
        test_PEHE, interval = PEHE(test_potential_y, test_y_hat)
        metric_results['PEHE'] = test_PEHE
        metric_results['PEHE_interval'] = interval

        # 2. ATE
        test_ATE, interval = ATE(test_potential_y, test_y_hat)
        metric_results['ATE'] = test_ATE
        metric_results['ATE_interval'] = interval

        ## Print performance metrics on testing data
        print(metric_results)
        with open(f"results/{name}/results.txt", "w") as f:
            f.write(str(metric_results))
    else:
        print("No ground truth counterfactuals available. Skipping PEHE and ATE calculation.")
        metric_results['note'] = 'No ground truth available'

    ## ITE Prediction and Export (for custom dataset)
    if args.data_name == 'custom' and all_x is not None:
        print("Predicting ITE for all samples...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        all_x_tensor = torch.tensor(all_x, dtype=torch.float32).to(device)
        
        # Set inference network to evaluation mode
        inference_net.eval()
        with torch.no_grad():
            all_y_hat = inference_net(all_x_tensor).cpu().detach().numpy()
        
        # Extract predicted potential outcomes
        y_hat_0 = all_y_hat[:, 0]  # Predicted outcome under T=0
        y_hat_1 = all_y_hat[:, 1]  # Predicted outcome under T=1
        ite_pred = y_hat_1 - y_hat_0  # Individual Treatment Effect
        
        # Create output DataFrame
        # Load original data to preserve column names
        df_original = pd.read_csv(csv_path)
        n_cols = len(df_original.columns)
        x_cols = df_original.columns[:-2]
        
        # Create output DataFrame
        output_df = pd.DataFrame(all_x, columns=x_cols)
        output_df['Treatment'] = all_t
        output_df['Observed_Outcome'] = all_y
        output_df['Predicted_Y0'] = y_hat_0
        output_df['Predicted_Y1'] = y_hat_1
        output_df['Predicted_ITE'] = ite_pred
        
        # Save to CSV
        output_path = f"results/{name}/ite_prediction_results.csv"
        output_df.to_csv(output_path, index=False)
        print(f"ITE predictions saved to {output_path}")
        print(f"ITE statistics: mean={ite_pred.mean():.4f}, std={ite_pred.std():.4f}")
        print(f"ITE range: [{ite_pred.min():.4f}, {ite_pred.max():.4f}]")

    return test_y_hat, metric_results


if __name__ == '__main__':
    # Inputs for the main function
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data_name',
        choices=['twin', 'custom'],
        default='twin',
        type=str,
        help='dataset name: twin (with ground truth) or custom (observational data)')
    parser.add_argument(
        '--csv_path',
        help='path to custom CSV file (only used when data_name=custom)',
        default='data/selected_columns.csv',
        type=str)
    parser.add_argument(
        '--t_col_name',
        help='column name to use as treatment indicator (optional)',
        default=None,
        type=str)
    parser.add_argument(
        '--y_col_name',
        help='column name to use as outcome (optional)',
        default=None,
        type=str)
    parser.add_argument(
        '--train_rate',
        help='the ratio of training data',
        default=0.8,
        type=float)
    parser.add_argument(
        '--h_dim',
        help='hidden state dimensions (should be optimized)',
        default=30,
        type=int)
    parser.add_argument(
        '--iteration',
        help='Training iterations (should be optimized)',
        default=100,
        type=int)
    parser.add_argument(
        '--batch_size',
        help='the number of samples in mini-batch (should be optimized)',
        default=256,
        type=int)
    parser.add_argument(
        '--alpha',
        help='hyper-parameter to adjust the loss importance (should be optimized)',
        default=1,
        type=float)
    parser.add_argument(
        '--beta',
        help='hyper-parameter to adjust the loss importance (should be optimized)',
        default=1,
        type=float)
    parser.add_argument(
        '--name',
        help='name of the experiment',
        default='test01',
        type=str)
    parser.add_argument(
        '--lr',
        help='learning rate',
        default=5e-4,
        type=float)
    parser.add_argument(
        '--adamw',
        help='use adamw optimizer',
        default=False,
        type=bool)
    parser.add_argument(
        '--dropout',
        help='use dropout',
        default=False,
        type=bool)
    parser.add_argument(
        '--use_psm',
        help='use Propensity Score Matching to reduce selection bias in Inference Network',
        default=False,
        action='store_true')
    parser.add_argument(
        '--ps_clip',
        help='clipping value for propensity scores to avoid extreme weights',
        default=0.01,
        type=float)


    args = parser.parse_args()

    # Calls main function
    test_y_hat, metrics = main(args)
