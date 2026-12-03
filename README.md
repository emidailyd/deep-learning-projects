# Deep Learning Projects

These are the projects I worked on during the Deep Learning Methods course at Vilnius University in 2026. Most of the work was done using Python and PyTorch. I also used Google Colab and the university's HPC cluster.

## Projects

### [Lab 1 - Image classification](lab1-image-classification/)

I used a pretrained VGG16 model to classify images of pizzas, bananas and strawberries. I also tested how changing the classification threshold affected the results.

### [Lab 2 - Image classification and similarity search](lab2-similarity-search/)

I trained a neural network to classify images of bottles, cars and laptops. I then used the features extracted by the model and cosine similarity to find similar images.

### [Lab 3 - Image colourisation](lab3-image-colourisation/hpc/)

I trained a model to turn grayscale images into colour images. I used GPU resources on the university's HPC cluster and Slurm to run the training. I also created a FastAPI endpoint that takes an image as input and returns a colourised image.

The folder includes the training code, evaluation results and example images.

### [Vision-language model](vision-language-model/)

For the final group project, we worked with Qwen2.5-VL and a dataset of Lithuanian grocery store images. The goal was to fine-tune the model using LoRA so that it could describe the images in Lithuanian. The notebook contains the code for preparing the data and fine-tuning the model, but does not include the final training results.

## Technologies used

Python, PyTorch, Torchvision, NumPy, Pandas, Matplotlib, Hugging Face, Unsloth, LoRA, Jupyter Notebook, Google Colab, FastAPI, Linux and Slurm.

## Running the code

Some of the notebooks require a GPU and access to external datasets. Dataset paths may also need to be changed before running the code. I removed the saved notebook outputs, and the datasets and model weights are not included in this repository. I have not rerun the projects after making these changes.
