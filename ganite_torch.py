import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from model import *
from utils import *
from metrics_all import *

random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Helper function to compute PSM weights
def compute_psm_weights(t, ps, ps_clip=0.01):
    """
    Compute Propensity Score Matching weights to balance selection bias.
    For T=1 samples: weight = 1/PS
    For T=0 samples: weight = 1/(1-PS)
    
    Args:
        t: treatment indicator (0 or 1)
        ps: propensity score
        ps_clip: clipping value to avoid extreme weights
    
    Returns:
        weights: normalized weights for each sample
    """
    ps_clipped = torch.clamp(ps, ps_clip, 1 - ps_clip)
    # For T=1: weight = 1/PS, for T=0: weight = 1/(1-PS)
    weights = torch.where(t > 0.5, 1.0 / ps_clipped, 1.0 / (1.0 - ps_clipped))
    # Normalize weights to stabilize training
    weights = weights / weights.mean()
    return weights

# Weighted BCE loss function
def weighted_bce_loss(predictions, targets, weights=None):
    """
    Compute weighted BCE loss.
    
    Args:
        predictions: model predictions (already passed through Sigmoid, range [0,1])
        targets: true labels (should be in [0,1])
        weights: sample weights (optional)
    
    Returns:
        weighted loss
    """
    # Ensure inputs are in [0, 1] range
    predictions = torch.clamp(predictions, 1e-7, 1 - 1e-7)  # Avoid log(0)
    targets = torch.clamp(targets, 0.0, 1.0)
    
    # Use BCELoss because inputs are already probabilities (after Sigmoid)
    loss = nn.BCELoss(reduction='none')(predictions, targets)
    if weights is not None:
        loss = loss * weights
    return loss.mean()

# GANITE function
def ganite_torch(train_x, train_t, train_y, test_x, train_potential_y, test_potential_y, parameters, name, flags, train_ps=None, test_ps=None, has_ground_truth=True):

    # Unpack parameters
    h_dim = parameters['h_dim']
    batch_size = parameters['batch_size']
    iterations = parameters['iteration']
    alpha = parameters['alpha']
    beta = parameters['beta']

    # Convert numpy arrays to PyTorch tensors
    train_x = torch.tensor(train_x, dtype=torch.float32).to(device)
    train_t = torch.tensor(train_t, dtype=torch.float32).to(device)
    train_y = torch.tensor(train_y, dtype=torch.float32).to(device)
    train_y = torch.clamp(train_y, 0.0, 1.0)
    test_x = torch.tensor(test_x, dtype=torch.float32).to(device)
    
    # Convert propensity scores to tensors if available
    use_psm = (train_ps is not None) and (test_ps is not None)
    ps_clip = flags.get('ps_clip', 0.01)
    if use_psm:
        train_ps_tensor = torch.tensor(train_ps, dtype=torch.float32).to(device)
        test_ps_tensor = torch.tensor(test_ps, dtype=torch.float32).to(device)
        print(f"PSM enabled with clipping value: {ps_clip}")
    else:
        train_ps_tensor = None
        test_ps_tensor = None

    # Create PyTorch datasets and dataloaders
    if use_psm:
        train_dataset = TensorDataset(train_x, train_t, train_y, train_ps_tensor)
    else:
        train_dataset = TensorDataset(train_x, train_t, train_y)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Initialize models
    # generator = Generator(train_x.shape[1], h_dim, flags['dropout']).to(device)
    generator = GeneratorDeep(train_x.shape[1], h_dim, flags['dropout'], 15).to(device)
    discriminator = Discriminator(train_x.shape[1], h_dim, flags['dropout']).to(device)
    # inference_net = InferenceNet(train_x.shape[1], h_dim, flags['dropout']).to(device)
    inference_net = InferenceNetDeep(train_x.shape[1], h_dim, flags['dropout'], 15).to(device)

    # Optimizers
    if flags['adamw']:
        G_optimizer = optim.AdamW(generator.parameters(), lr=parameters['lr'], betas=(0.9, 0.999))
        D_optimizer = optim.AdamW(discriminator.parameters(), lr=parameters['lr'], betas=(0.9, 0.999))
        I_optimizer = optim.AdamW(inference_net.parameters(), lr=parameters['lr'], betas=(0.9, 0.999))
    else:
        G_optimizer = optim.Adam(generator.parameters(), lr=parameters['lr'], betas=(0.9, 0.999))
        D_optimizer = optim.Adam(discriminator.parameters(), lr=parameters['lr'], betas=(0.9, 0.999))
        I_optimizer = optim.Adam(inference_net.parameters(), lr=parameters['lr'], betas=(0.9, 0.999))

    # logs
    writer = SummaryWriter(log_dir=os.path.join(f"results/{name}/logs", "tensorboard_log"))
    model_dir = os.path.join(f"results/{name}/models")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # Training loop
    with tqdm(range(0, iterations)) as pbar_epoch:
        for epoch in pbar_epoch:
            pbar_epoch.set_description("[Epoch %d]" % (epoch))
            g_loss_list = []
            d_loss_list = []
            i_loss_list = []
            for batch in train_loader:
                if use_psm:
                    x, t, y, ps = batch
                else:
                    x, t, y = batch
                t = t.unsqueeze(1)
                y = y.unsqueeze(1)
                
                # Compute PSM weights if enabled
                psm_weights = None
                if use_psm:
                    ps = ps.unsqueeze(1)
                    psm_weights = compute_psm_weights(t, ps, ps_clip)

                # Compute losses
                # 1. Discriminator loss
                parameter_setting_discriminator(generator, discriminator, inference_net)

                for _ in range(2):
                    y_tilde = generator(x, t, y)
                    d_logit = discriminator(x, t, y, y_tilde)
                    D_loss = nn.BCEWithLogitsLoss()(d_logit, t)

                    D_optimizer.zero_grad()
                    D_loss.backward(retain_graph=True)
                    D_optimizer.step()

                # 2. Generator loss
                parameter_setting_generator(generator, discriminator, inference_net)
                y_tilde = generator(x, t, y)
                d_logit = discriminator(x, t, y, y_tilde)
                D_loss = nn.BCEWithLogitsLoss()(d_logit, t)
                # G_loss_GAN = D_loss
                G_loss_GAN = -D_loss # minus のほうが良い結果が出る
                y_est = t * y_tilde[:, 1].view(-1, 1) + (1 - t) * y_tilde[:, 0].view(-1, 1)
                
                # Apply PSM weights to Generator factual loss
                # Apply PSM weights to Generator factual loss
                # Apply PSM weights to Generator factual loss
                if use_psm:
                    G_loss_factual = weighted_bce_loss(y_est, y, psm_weights.view(-1, 1))
                else:
                    G_loss_factual = nn.BCELoss()(y_est, y)  # 改为 BCELoss，不是 BCEWithLogitsLoss
                G_loss = G_loss_factual + alpha * G_loss_GAN

                G_optimizer.zero_grad()
                G_loss.backward(retain_graph=True)
                G_optimizer.step()

                # 3. Inference loss
            # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            # for x, t, y in train_loader:
                # t = t.unsqueeze(1)
                # y = y.unsqueeze(1)
                parameter_setting_inference_net(generator, discriminator, inference_net)

                #y_hat = inference_net(x)
                #y_tilde = generator(x, t, y)
                y_hat = torch.sigmoid(inference_net(x))
                y_tilde = torch.sigmoid(generator(x, t, y))




                y_t0 = t * y + (1 - t) * y_tilde[:, 1].view(-1, 1)
                y_t1 = (1 - t) * y + t * y_tilde[:, 0].view(-1, 1)
                y_t0 = torch.clamp(y_t0, 0.0, 1.0)
                y_t1 = torch.clamp(y_t1, 0.0, 1.0)
                

                
                # Apply PSM weights to Inference Network loss
                # I_loss1: loss for Y(1) - use weights for T=1 samples (where we observe Y(1))
                # I_loss2: loss for Y(0) - use weights for T=0 samples (where we observe Y(0))
                if use_psm:
                    # Separate weights for T=0 and T=1 groups
                    # For I_loss1 (predicting Y(1)): weight samples where we observe Y(1), i.e., T=1
                    mask_t1 = (t > 0.5).float()
                    weights_t1 = psm_weights * mask_t1
                    # For I_loss2 (predicting Y(0)): weight samples where we observe Y(0), i.e., T=0
                    mask_t0 = (t < 0.5).float()
                    weights_t0 = psm_weights * mask_t0
                    
                    # Normalize weights within each group to maintain scale
                    # This ensures that the weighted loss has similar scale as unweighted loss
                    n_t1 = mask_t1.sum()
                    n_t0 = mask_t0.sum()
                    if n_t1 > 0:
                        weights_t1 = weights_t1 * n_t1 / (weights_t1.sum() + 1e-8)
                    if n_t0 > 0:
                        weights_t0 = weights_t0 * n_t0 / (weights_t0.sum() + 1e-8)
                    
                    I_loss1 = nn.BCELoss()(y_hat[:, 1].view(-1, 1), y_t0)
                    I_loss2 = nn.BCELoss()(y_hat[:, 0].view(-1, 1), y_t1)
                else:
                    I_loss1 = nn.BCELoss()(y_hat[:, 1].view(-1, 1), y_t0)
                    I_loss2 = nn.BCELoss()(y_hat[:, 0].view(-1, 1), y_t1)

                y_ate = torch.sum(t * y - (1 - t) * y)
                y_hat_ate = torch.sum(y_hat[:, 1] - y_hat[:, 0])
                supervised_loss = torch.nn.MSELoss()(y_hat_ate, y_ate)

                I_loss = I_loss1 + I_loss2 + beta * supervised_loss
                # Backward pass and optimize
                I_optimizer.zero_grad()
                I_loss.backward()
                I_optimizer.step()

                # logs
                g_loss_list.append(G_loss.item())
                d_loss_list.append(D_loss.item())
                i_loss_list.append(I_loss.item())
            writer.add_scalar('loss/D_loss_epoch', sum(d_loss_list) / len(d_loss_list), epoch)
            writer.add_scalar('loss/G_loss_epoch', sum(g_loss_list) / len(g_loss_list), epoch)
            writer.add_scalar('loss/I_loss_epoch', sum(i_loss_list) / len(i_loss_list), epoch)

            # calc metric (only if ground truth is available)
            parameter_setting_test(generator, discriminator, inference_net)
            train_y_hat = inference_net(train_x).cpu().detach().numpy()
            test_y_hat = inference_net(test_x).cpu().detach().numpy()

            if has_ground_truth and train_potential_y is not None and test_potential_y is not None:
                # 1. PEHE
                train_PEHE, interval = PEHE(train_potential_y, train_y_hat)
                writer.add_scalar('metrics/train_PEHE', train_PEHE, epoch)
                writer.add_scalar('metrics/train_PEHE_interval', interval[1], epoch)

                test_PEHE, interval = PEHE(test_potential_y, test_y_hat)
                writer.add_scalar('metrics/test_PEHE', test_PEHE, epoch)
                writer.add_scalar('metrics/test_PEHE_interval', interval[1], epoch)

                # 2. ATE
                train_ATE, interval = ATE(train_potential_y, train_y_hat)
                writer.add_scalar('metrics/train_ATE', train_ATE, epoch)
                writer.add_scalar('metrics/train_ATE_interval', interval[1], epoch)

                test_ATE, interval = ATE(test_potential_y, test_y_hat)
                writer.add_scalar('metrics/test_ATE', test_ATE, epoch)
                writer.add_scalar('metrics/test_ATE_interval', interval[1], epoch)


            # # 3. sqrt_PEHE # comment out for twin
            # test_sqrt_PEHE, interval = sqrt_PEHE(test_potential_y, test_y_hat)
            # writer.add_scalar('test_sqrt_PEHE', test_sqrt_PEHE, epoch)
            # print(f"test_sqrt_PEHE: {test_sqrt_PEHE} ({interval})")


            # Optionally print training progress
            if epoch % 1000 == 0 and epoch != 0:
                g_save_path = os.path.join(model_dir, f"epoch_{epoch}_g.pth")
                d_save_path = os.path.join(model_dir, f"epoch_{epoch}_d.pth")
                i_save_path = os.path.join(model_dir, f"epoch_{epoch}_i.pth")
                torch.save(generator.state_dict(), g_save_path)
                torch.save(discriminator.state_dict(), d_save_path)
                torch.save(inference_net.state_dict(), i_save_path)

    # Generate the potential outcomes for the test set
    g_save_path = os.path.join(model_dir, f"epoch_{epoch}_g.pth")
    d_save_path = os.path.join(model_dir, f"epoch_{epoch}_d.pth")
    i_save_path = os.path.join(model_dir, f"epoch_{epoch}_i.pth")
    torch.save(generator.state_dict(), g_save_path)
    torch.save(discriminator.state_dict(), d_save_path)
    torch.save(inference_net.state_dict(), i_save_path)

    test_y_hat = inference_net(test_x).cpu().detach().numpy()
    
    # Return both predictions and the trained inference network for ITE prediction
    return test_y_hat, inference_net
