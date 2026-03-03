import torch

from dataset.dataloader import dataloader
from model.efficient_Attention import EfficientNetAttention
import torchvision.transforms as transforms
import argparse
from PIL import Image
import cv2
from core.Siamese_Trainer import SiameseTrainer

args = argparse.ArgumentParser(description='Train_master')
args.add_argument('--root',default='data/Dataset_BUSI_with_GT')
args.add_argument('--learning_rate',default=0.0001)
args.add_argument('--epochs',default=3)
args.add_argument('--batch_size',default=32)
args.add_argument('--img_size',default=224)
args.add_argument('--n_classes',default=3)
args.add_argument('--version',default='b0')
args.add_argument('--device',default='cuda:0')
args.add_argument('--model_path',default='checkpoints/best.pt')
args = args.parse_args()

def init_weight(args):
    hparams = {"learning_rate": args.learning_rate, "margin": 0.8, "mode": "batch all", "batch_size": args.batch_size,
               "epochs": args.epochs}

    train_dataloader,test_dataloader,train_dataset = dataloader(args.root,args.batch_size,args.img_size)
    device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')
    model = EfficientNetAttention(args.version,int(args.n_classes))
    model.to(device)
    model.load_state_dict(torch.load(args.model_path, map_location = device))
    return model, train_dataloader, hparams, device

def predict(model,path,args):
    img = Image.open(path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')
    train_dataloader, test_dataloader, train_dataset = dataloader(args.root, args.batch_size, args.img_size)
    optimizer = torch.optim.AdamW(model.parameters(), args.learning_rate)
    transformer = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(size=(args.img_size, args.img_size)),  # 剪裁
        transforms.Normalize([0.5094, 0.5094, 0.5094], [0.2355, 0.2355, 0.2355]),  # 归一化
        transforms.GaussianBlur(kernel_size=3),  # 滤波去噪
        transforms.RandomHorizontalFlip(),
    ])
    img = transformer(img)
    img = img.unsqueeze(0)
    img = img.to(device)

    # 进行初始化和推理测试
    ST = SiameseTrainer(optimizer, device)
    preds_class = ST.test_img(model, train_dataloader, [img])
    class2label = {
        0:'benign',
        1:'malignant',
        2:'normal'
    }
    return [class2label[class_id] for class_id in preds_class]

if __name__ == '__main__':
    #读入图片
    img_path = r'data/Dataset_BUSI_with_GT/benign/benign (4).png'
    model, train_dataloader, hparams, device = init_weight(args)
    preds_class = predict(model, img_path, args)

    print(preds_class)





