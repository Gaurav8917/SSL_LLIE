# rdm_phase: NSR-NET denoiser in place of wavelet cleaning

`dark image -> RDM denoiser -> same start state, same network (fixing_model_phase weights), same exposure hold`

| Item | Value |
|---|---|
| Denoiser | RDM of NSR-NET (Gao et al. 2026), 57,283 parameters; pair losses from ZS-N2N (Mansour and Heckel 2023) |
| Trained on | our485 low images only, separately; the main network is not retrained |
| Settings | 1001 epochs, batch 8, fixed order, native size, Adam 1e-4, weight decay 3e-4, weights 400 / 10 |
| Total parameters | 128,872 + 57,283 = 186,155 |

## Differences from the paper (must be stated in ours)
- The paper denoises its brightened Retinex start image; here the **dark input** is denoised.
- The paper trains RDM together with its curve module and also smooths the final image; here RDM is trained alone.
- Neighbouring noise in LOL is correlated (measured 0.07 to 0.34), while pair losses assume independent noise.

## Run (Kaggle, one cell)
```python
import os
if not os.path.exists("/kaggle/working/SSL_LLIE"):
    !git clone -q https://github.com/Gaurav8917/SSL_LLIE.git /kaggle/working/SSL_LLIE
%cd /kaggle/working/SSL_LLIE
!git pull -q
!pip install -q pyiqa
LOL = "/kaggle/input/datasets/soumikrakshit/lol-dataset/lol_dataset"
V2 = "/kaggle/input/datasets/tanhyml/lol-v2-dataset/LOL-v2"
U = "/kaggle/input/datasets/gaurav8658"
RDM = "/kaggle/working/rdm_out"
if not os.path.exists(f"{RDM}/rdm_config.json"):
    !python -m rdm_phase.train_rdm --lol_dir {LOL} --out_dir {RDM}
!python -m rdm_phase.evaluate --rdm_dir {RDM} --out_dir /kaggle/working/rdm_eval \
  --paired v1={LOL}/eval15/low,{LOL}/eval15/high Real={V2}/Real_captured/Test/Low,{V2}/Real_captured/Test/Normal Syn={V2}/Synthetic/Test/Low,{V2}/Synthetic/Test/Normal \
  --unpaired DICM={U}/dicm-lowlight LIME={U}/lime-lowlight MEF={U}/mem-lowlight NPE={U}/npe-lowlight VV={U}/vv-lowlight
```
Test on CPU: `python -m rdm_phase.smoke_test`. Not yet measured on real data.
