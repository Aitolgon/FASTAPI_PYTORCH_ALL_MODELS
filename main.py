from fastapi import FastAPI
import uvicorn
import torch
from torchvision import datasets
from torchvision import transforms
from mysite.api import mnist, fashionmnist, cifar


all_pytorch_models = FastAPI()

all_pytorch_models.include_router(mnist.mnist_router)
all_pytorch_models.include_router(fashionmnist.fashionmnist_router)
all_pytorch_models.include_router(cifar.cifar_router)


if __name__ == "__main__":
    uvicorn.run(all_pytorch_models, host="127.0.0.1", port=8001)

