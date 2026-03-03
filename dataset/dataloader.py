import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.nn import init
import os
from tqdm.notebook import tqdm
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def dataloader(root,batch_size=32,img_size=224):
    transformer = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(size = (img_size,img_size)), # 剪裁
        transforms.Normalize([0.5094, 0.5094, 0.5094], [0.2355, 0.2355, 0.2355]), # 归一化
        transforms.GaussianBlur(kernel_size=3), # 滤波去噪
        transforms.RandomHorizontalFlip(),
    ])

    dataset = ImageFolder(root=root, transform=transformer)

    # 训练集和验证集划分
    train_indices, _ = train_test_split(list(range(len(dataset.targets))), test_size=0.20,
                                                   stratify=dataset.targets)
    _, test_indices = train_test_split(list(range(len(dataset.targets))), test_size=0.2, stratify=dataset.targets)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)

    # Dataloader
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size= batch_size, shuffle=True, drop_last = True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size= batch_size, shuffle=True, drop_last = True)

    return train_dataloader,test_dataloader,train_dataset