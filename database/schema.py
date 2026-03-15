from pydantic import BaseModel
from typing import List


class MnistSchema(BaseModel):
    pixels: List[float]


class FashionSchema(BaseModel):
    pixels: List[float]

class CIFAR10Schema(BaseModel):
    pixels: List[float]