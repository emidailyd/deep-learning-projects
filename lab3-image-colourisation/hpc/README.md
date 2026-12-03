# Image colourisation on HPC

A convolutional encoder-decoder converts grayscale landscape images into RGB images. The HPC variant uses four classes of the Intel Natural Scenes dataset: forest, glacier, mountain and sea. The classes are used for stratified splitting, not prediction.

## Setup

Install dependencies with `pip install -r requirements.txt`. Download the Intel Image Classification dataset (`puneet6060/intel-image-classification`) from Kaggle and extract it into `intel-image-classification/` here. Run:

```bash
python prepare_intel_landscapes.py --source intel-image-classification
python lab3_train.py
```

On a compatible Slurm cluster, configure `GPU_ENV` to point to your Python environment and run `sbatch run_lab3.sh` from this directory. Cluster-specific settings may need adjustment.

After training creates `models/colorization_model.pth`, launch the local demo with `uvicorn api:app --host 127.0.0.1 --port 8000`. Open http://localhost:8000. The `/colorize` endpoint accepts an uploaded image and returns PNG output.

## Recorded evaluation

The archived metrics report 9,220 training images and 2,303 test images, PSNR 23.7063 and SSIM 0.8287. The saved metrics and plots are included; datasets and model weights are not. These results have not been independently reproduced for this portfolio export.

![Loss](plots/loss.png)

![Sample predictions](plots/samples.png)
