"""
Central configuration for the S2UNet replication.

Every value below is traceable to the paper:

    Jia Liu, Yu Luo, Guanghui Yue, Jie Ling, Liang Liao, Chia-Wen Lin,
    Guangtao Zhai, Wei Zhou,
    "Self-Supervised Unfolding Network With Shared Reflectance Learning for
     Low-Light Image Enhancement",
    IEEE Transactions on Image Processing, vol. 35, pp. 800-815, 2026.
    DOI: 10.1109/TIP.2026.3652021

Each entry carries the exact place in the paper it comes from.  Values that the
paper does NOT state are marked "NOT IN PAPER" and are explained in
EXPLANATION.txt, section 6.
"""

from dataclasses import dataclass, field, asdict


@dataclass
class ModelConfig:
    """Architecture.  Sec. III-C / III-D / III-E, Fig. 2, Fig. 3, Fig. 4."""

    # Number of unfolding stages T.
    # Sec. IV-B1 ("we set T to 3 in our final model"), Fig. 5.
    num_stages: int = 3

    # Width of every feature map inside the ID module and the proximal nets.
    # Fig. 3 and Fig. 4 both annotate the feature maps as "32, H, W".
    base_channels: int = 32

    # Channels of the observed image.  RGB.
    image_channels: int = 3

    # Channels of the illumination component L.
    # 1, not 3.  See EXPLANATION.txt section 6.1 - this is the only value that
    # reproduces the paper's reported 0.1487 M parameters and 44.59 G FLOPs
    # (Table VI), and it is the only value for which the initial illumination
    # loss L_iie (Eq. 12) compares two tensors of equal shape, because its
    # target max_c I^(c) is a single-channel map.
    illum_channels: int = 1

    # Reduction ratio inside the two channel-attention MLPs (ID module, Fig. 3;
    # R-Prox CBAM channel attention, Fig. 4a).
    # NOT IN PAPER.  r=4 is the value that reproduces Table VI's 0.1487 M
    # exactly (148,684 parameters).  See EXPLANATION.txt section 6.2.
    attn_reduction: int = 4

    # Kernel of the spatial-attention convolution in the ID module.
    # Sec. III-D: "the spatial attention uses a 7x7 convolution layer".
    id_spatial_kernel: int = 7

    # Kernel of the spatial-attention convolution in R-Prox.
    # The paper cites CBAM (ref. [53]) for this block, which uses 7x7.
    refl_spatial_kernel: int = 7

    # Kernel of the convolutions in the illumination proximal network.
    # Sec. III-E2: "Each residual block consists of two 5x5 convolution layers".
    illum_prox_kernel: int = 5

    # Number of cascaded residual blocks in the illumination proximal network.
    # Sec. III-E2: "two cascaded residual blocks"; Fig. 2 marks it "x2".
    illum_prox_blocks: int = 2

    # Negative slope of every LeakyReLU.
    # Not stated in the paper.  The authors' released network code uses
    # nn.LeakyReLU(0.01) throughout, which is also the PyTorch default.
    leaky_slope: float = 0.01

    # Initial value of the learnable proximal-gradient step sizes lambda_k
    # of Eq. (7).  The paper says only that the step size is learnable; the
    # authors' released code builds the network with init_lambda = 0.2 and
    # keeps the step size positive with a softplus.
    step_size_init: float = 0.2

    # Ablation A4 (NOT IN PAPER): condition R-Prox on the noise-gain map 0.05 / (L + 0.05).
    use_gain_cond: bool = False
    # Ablation A5 (NOT IN PAPER): pixel-wise curve estimation in R-Prox (0 = off = paper)
    # and a global-context gate in the first residual block of each L-Prox.
    curve_iters: int = 0
    use_global_lprox: bool = False
    # Ablation A6 (NOT IN PAPER): Multinex analytic prior maps as extra inputs of R-Prox / L-Prox.
    use_priors: bool = False
    # Ablation A7 (NOT IN PAPER): analytic initial illumination L0 instead of the learned ID-module head.
    # "" = off (paper), "maxrgb" = max(R,G,B), "envelope" = max(db6 low-pass of max-RGB, max-RGB).
    analytic_L: str = ""
    wavelet_level: int = 3
    analytic_L_floor: float = 0.05

    # Zero-initialise the final convolution of each residual branch so that
    # every proximal network starts as the identity map.
    # NOT IN PAPER, inferred from the `is_last_conv` tags in the authors'
    # released code.  See EXPLANATION.txt section 6.3.
    zero_init_last: bool = True


@dataclass
class DegradationConfig:
    """Auxiliary-image generation and noise injection.  Sec. III-C / III-F."""

    # Gamma correction factor used to build the auxiliary image, Eq. (8).
    # Sec. III-C and Sec. IV-B5: "we set gamma to 0.8".
    gamma: float = 0.8

    # Ablation (NOT in the paper): 'gamma' = paper; 'adagamma'; 'adagamma_v'.
    # Used only without --checkerboard (three-view mode has no gamma image).
    aux_mode: str = "gamma"

    # Poisson scaling factor s of Eq. (9).
    # Sec. IV-A1 and Sec. IV-B2: "s = 1000".
    poisson_scale: float = 1000.0

    # Clamp P(s*I)/s back into [0, 1] after Poisson sampling.
    # NOT IN PAPER.  Left False so the pipeline matches Eq. (9) literally.
    clamp_noisy: bool = False

    # True  -> the auxiliary image is I_n = I_l ** gamma, as the paper does.
    # False -> the auxiliary image is I_l itself, so the two branches differ
    #          ONLY by their independent Poisson draw.
    #
    # This is the null control the paper never runs.  Sec. III-B claims the two
    # illumination-different images "provide additional information and
    # constraints from the same scene" and "reduce the ambiguity of the
    # solution space".  But I_n = I_l^gamma is a deterministic pointwise map of
    # the input, so it adds no information about the parameters; the only
    # genuinely independent second observation is the Poisson draw of Eq. (9).
    # Table III ablates four KINDS of auxiliary transform (gamma, HE, Laplacian,
    # log) but never the case of no transform at all.
    #
    # If performance holds with this set False, the method's gain comes from
    # Noise2Noise denoising rather than from illumination diversity.
    use_gamma_auxiliary: bool = True


@dataclass
class LossConfig:
    """Loss weights.  Sec. III-G, values from Sec. IV-A1."""

    # lambda_1: maximum-entropy term of L_R, Eq. (15).
    lambda1: float = 0.15
    # lambda_2: reflectance gradient regularisation of L_R, Eq. (15).
    lambda2: float = 0.05
    # lambda_3: structure-aware illumination smoothness, Eq. (16).
    lambda3: float = 0.1
    # theta: structure-aware weighting inside Eq. (16).
    theta: float = 0.1
    # mu: weight of the illumination estimation loss L_il, Eq. (13).
    mu: float = 0.01

    # omega_k of Eq. (15): 0.3 for k < T, 1.0 for k = T.
    # Sec. III-G2.
    omega_intermediate: float = 0.3
    omega_final: float = 1.0

    # Bin count of the histogram equalisation H(.) in Eq. (15).
    # NOT IN PAPER.  256 is standard 8-bit histogram equalisation.
    he_bins: int = 256
    # Ablation A3: target of the maximum-entropy term. "he" = paper (histogram equalisation).
    target_mode: str = "he"
    # A3 meangamma: mean brightness the target is steered to (0.5 = mean of a histogram-equalised image).
    target_mean: float = 0.4


@dataclass
class TrainConfig:
    """Training schedule.  Sec. IV-A1, Algorithm 1."""

    epochs: int = 120              # "trained for 120 epochs"
    batch_size: int = 16           # "with a batch size of 16"
    lr: float = 1e-3               # "a fixed learning rate of 0.001"
    betas: tuple = (0.9, 0.999)    # "default beta values (0.9, 0.999)"
    optimizer: str = "adamw"       # "The AdamW optimizer is used"
    weight_decay: float = 1e-2     # NOT IN PAPER; torch AdamW default.
    patch_size: int = 256          # "all images are resized to 256x256"
    augment: bool = False          # "no data augmentation strategy is used"
    init: str = "kaiming_normal"   # "initialized using the Kaiming normal method"

    num_workers: int = 4           # NOT IN PAPER; environment dependent.
    seed: int = 42                 # NOT IN PAPER; for reproducibility only.
    grad_clip: float = 0.0         # NOT IN PAPER; 0 disables (paper uses none).


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)


def get_config() -> Config:
    """Return the default configuration, i.e. the paper's configuration."""
    return Config()
