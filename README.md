# Codebase for "GANITE" with PSM in Generator and Inference Network

This code is the algorithm of GANITE by PyTorch with **Propensity Score Matching (PSM) applied to both Generator (G) and Inference Network (I)**. The code is inspired by the official repository (https://github.com/jsyoon0823/GANITE).

Reference: Jinsung Yoon, James Jordon, Mihaela van der Schaar,
"GANITE: Estimation of Individualized Treatment Effects using Generative Adversarial Nets",
International Conference on Learning Representations (ICLR), 2018.

Paper link: https://openreview.net/forum?id=ByKWUeWA-

This directory contains implementations of GANITE framework for individualized treatment effect estimations using a real-world dataset.
-   Twin data: http://data.nber.org/data/linked-birth-infant-death-data-vital-statistics-data.html

## Requirements

See requirements.txt

## Different parts from the original code.

-   Enable to use PyTorch
-   Enable to use tensorboard for logging.
-   Enable to use experimental name in results dir
-   Different optimization algorithm from Adam to AdamW
-   Enable to use GPU
-   Enable to store the model parameters and results as text under `results` dir
-   **PSM (Propensity Score Matching) applied to both Generator and Inference Network**

### Command inputs:

-   name: experiment name
-   data_name: twin
-   train_rate: the proportion spliting data into training
-   h_dim: hidden dimensions
-   iterations: number of training iterations
-   batch_size: the number of samples in each batch
-   lr: step size for optimization in networks
-   alpha: hyper-parameter to adjust the loss importance
-   use_psm: enable PSM in Generator and Inference Network (default: False)
-   ps_clip: clipping value for propensity scores (default: 0.01)

Note that network parameters should be optimized.

### Example command

1. Run the experiments

```shell
# Without PSM
python main_ganite_torch.py --data_name twin --train_rate 0.8 --h_dim 50 --iteration 10000 --batch_size 4096 --alpha 1 --name baseline --lr 1e-5

# With PSM in both Generator and Inference Network
python main_ganite_torch.py --data_name twin --train_rate 0.8 --h_dim 50 --iteration 10000 --batch_size 4096 --alpha 1 --name psm_all --lr 1e-5 --use_psm --ps_clip 0.01
```

2. See log

```shell
tensorboard --logdir results/test01/logs
```

3. Test by trained model

```shell
python test_ganite_torch.py --name psm_all --epoch 10000 --h_dim 50
```

### Outputs

-   test_y_hat: estimated potential outcomes
-   metric_results: PEHE and ATE
-   model parameters for generator, discriminator, and inference_net

### PSM Implementation

In this version, PSM weights are applied to **both Generator and Inference Network**:

1. **Generator**: PSM weights are applied to `G_loss_factual` to balance selection bias during counterfactual generation.
2. **Inference Network**: PSM weights are applied separately to `I_loss1` (for Y(1)) and `I_loss2` (for Y(0)) to balance selection bias during ITE estimation.

The weights are computed based on propensity scores:
- For T=1 samples: weight = 1/PS
- For T=0 samples: weight = 1/(1-PS)

This comprehensive approach helps reduce selection bias at both the generation and inference stages.

### Citation

```
@software{GANITE_pytorch,
  author = {Yohei Nishimura},
  url = {https://github.com/YorkNishi999/ganite_pytorch},
  version = {1.0.0},
  year = {2023}
}
```
