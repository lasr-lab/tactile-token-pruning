# Fast Touch Processing via Tactile Token Pruning

**Max Haufe, Christian Mayr, and Roberto Calandra**

![Tactile Token Pruning teaser](assets/teaser.png)

## Abstract

Vision Transformers (ViTs) are increasingly used for processing touch. A standard ViT processes an image as a sequence of patch tokens; however, not every patch contains useful tactile information. This motivates our work: can we accelerate ViTs by pruning uninformative tokens? To this end, we propose Tactile Token Pruning (TTP) for tactile ViTs. By subtracting the no-contact reference from the current image and applying Otsu's method, TTP automatically determines which tokens to prune or retain before the first transformer block. This avoids manually chosen thresholds or retention rates. We evaluate our approach on four tactile downstream tasks and across multiple ViT model sizes. Experimental results show that up to 88% of the input tokens can be pruned while largely retaining task performance, substantially reducing computation and end-to-end inference latency. On an NVIDIA Jetson AGX Xavier, TTP achieves an inference speedup of 3.5× on the largest evaluated ViT backbone compared with a standard, unpruned ViT. We envision touch processing in future robotic systems becoming increasingly local and decentralized, with TTP providing a step toward more efficient on-device tactile computation.

## Environment setup

Tested with Python 3.12.13 and CUDA 12.6 on an H100.

1. Create and activate a Python 3.12 environment (using `conda`, `mamba`, or
   `venv`):

   ```bash
   conda create -n ttp python=3.12 pip -y
   conda activate ttp
   ```

2. Install PyTorch (`torch==2.13.0`, `torchvision==0.28.0`) 
   ```bash
   python -m pip install torch==2.13.0 torchvision==0.28.0 \
     --index-url https://download.pytorch.org/whl/cu126
   ```

3. Install the remaining dependencies from [`requirements.txt`](requirements.txt):

   ```bash
   python -m pip install -r requirements.txt
   ```

## Quick start

TTP currently only supports `timm` `VisionTransformer` models. See [`getting_started.ipynb`](getting_started.ipynb) for an interactive walkthrough.

```python
import torch
from torchvision.io import read_image
from torchvision.transforms.functional import resize

from src.algorithm.scoring import Otsu, OtsuBeta
from src.model.vit import create_tactile_pruned_vit

# Load a tactile image and its no-contact background reference as (B, 3, H, W) floats in [0, 255].
sample = resize(read_image("path/to/contact.png"), [224, 224]).unsqueeze(0).float()
reference = resize(read_image("path/to/background.png"), [224, 224]).unsqueeze(0).float()

# Create a TTP-patched timm VisionTransformer; optional: (use OtsuBeta(beta=...) to adjust pruning strength).
model = create_tactile_pruned_vit(
    "vit_small_patch16_224",
    Otsu(),  # or for example OtsuBeta(beta=0.5) 
    pretrained=True,
    num_classes=10,
    # input_value_range=(0, 1),  # uncomment if inputs are scaled to [0, 1] and not [0,255]
)
model.eval()

with torch.no_grad():
    logits = model(sample, reference=reference)
```


## Reproducing Experiments

See [`viz/eval/README.md`](viz/eval/README.md) for reproducing the paper experiments and [`src/utils/README.md`](src/utils/README.md) for calibrating the pruning and ToMe budgets.

# License

Original project code is licensed under [MIT](LICENSE), with third-party
exceptions described in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
In particular, `src/algorithm/tome.py` retains **CC BY-NC 4.0** (noncommercial).

# Citation

If you find this work useful, please cite:

```bibtex
@article{haufe2026fast,
  title   = {Fast Touch Processing via Tactile Token Pruning},
  author  = {Haufe, Max and Mayr, Christian and Calandra, Roberto},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```


