import numpy as np
import torch
from model.efficient_Attention import EfficientNetAttention
import argparse
from core.Siamese_Trainer import SiameseTrainer
from dataset.dataloader import dataloader
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from model.metaformer import metaformer_id_s12
from model.resnet import resnet50
from model.mobilenetv3 import mobilenet_v3_small
from model.swin_transformer import swin_small_patch4_window7_224
from model.efficientnet import EfficientNet
from model.poolformer import poolformer_s12
# 绘制曲线工具
from model.transnext import transnext_base


def plot_p_r_f1_acc(accuracy_s, p_s, r_s, f1_s, title):
  plt.figure()
  plt.title(title)
  plt.xlabel('epoch')
  plt.ylabel('score')
  plt.ylim(0,1)
  legends = ['accuracy','precision','recall','f1_score']
  x = np.arange(len(accuracy_s))
  list = [accuracy_s, p_s, r_s, f1_s]
  color_map = ['g','m','r','b']
  for i in range(len(legends)):
    plt.plot(x, list[i], color = color_map[i],label=legends[i])
  plt.legend(loc='best')
  plt.savefig(f'images/{title}.jpg',dpi=300)
  plt.show()

def plot_loss_graphs(training_loss_list,validation_loss_list, title):
  df_stats = pd.DataFrame(training_loss_list, columns = ['epoch','training_loss'])
  df_stats_val = pd.DataFrame(validation_loss_list, columns = ['epoch','validation_loss'])
  df_stats = pd.merge(df_stats, df_stats_val, on = 'epoch', how = 'inner')

  plt.plot(df_stats['epoch'],df_stats['training_loss'], 'c-o', label="Training")
  plt.plot(df_stats['epoch'],df_stats['validation_loss'], 'r-o', label="Validation")

  plt.title(title)
  plt.xlabel("Epoch")
  plt.ylabel("Loss")
  plt.legend()
  plt.savefig(f'images/{title}.jpg', dpi=500)
  plt.show()

args = argparse.ArgumentParser(description='Train_master')
args.add_argument('--root',default='data/cowface')
args.add_argument('--learning_rate',default=0.001)
args.add_argument('--epochs',default=50)
args.add_argument('--batch_size',default=32)
args.add_argument('--img_size',default=224) #目前只支持224，因为预训练模型只有224作为输入的
args.add_argument('--n_classes',default=80)
args.add_argument('--version',default='b0') #目前只支持224，因为预训练模型只有224作为输入的
args.add_argument('--device',default='cuda:0')
args.add_argument('--loss_type',default='arcface')


args = args.parse_args()
train_dataloader,test_dataloader,train_dataset = dataloader(args.root,args.batch_size,args.img_size)

device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')

model = EfficientNet(args.version,int(args.n_classes))
# model = resnet50(num_classes=int(args.n_classes))
# model = mobilenet_v3_small(num_classes=int(args.n_classes))
# model = mobilenet_v3_small(num_classes=int(args.n_classes))
# model = transnext_base(pretrained=True)
# model = poolformer_s12(pretrained=True)
# model = metaformer_id_s12(pretrained=True)
model.to(device)
"""
超参数设置
"""
hparams = {"learning_rate": args.learning_rate, "margin": 0.8, "mode": "batch all", "batch_size": args.batch_size,
           "epochs": args.epochs}
steps_per_epoch = len(train_dataset) // hparams["batch_size"]
hparams["steps_per_epoch"] = steps_per_epoch
optimizer = torch.optim.AdamW(model.parameters(), hparams['learning_rate'])

"""
孪生网络训练器:不加arcface
"""
siamese_trainer = SiameseTrainer(optimizer,device,args,if_adms=False)

train_loss_list, validation_loss_list, accuracy_s, p_s, r_s, f1_s = siamese_trainer.fit(model, train_dataloader, test_dataloader, hparams)

plot_p_r_f1_acc(accuracy_s, p_s, r_s, f1_s, f"Siamese Network- performance Curve")
plot_loss_graphs(train_loss_list,validation_loss_list, f"Siamese Network- Loss Curve")
model.load_state_dict(torch.load('model.pt', map_location = device))

"""
计算保存的最佳模型的指标
"""
siamese_trainer.test(model, test_dataloader)
siamese_trainer.test_with_accuracy(model, train_dataloader, test_dataloader,if_confusion=True)

