import os

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from collections import Counter
from sklearn.manifold import TSNE
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from confusion_matrix import plot_confusion_matrix
from loss_functions import AngularPenaltySMLoss

class_list = os.listdir('data/cowface')
class SiameseTrainer():
    def __init__(self, optimizer,device,args, if_adms=True):
        self.optimizer = optimizer
        self.device = device
        # 添加arcface以及其对比loss
        self.adms_loss = AngularPenaltySMLoss(args.n_classes, args.n_classes, loss_type=args.loss_type)
        self.adms_loss =self.adms_loss.to(device)
        self.adms = if_adms

    def train_one_batch(self, model, x, y, hparams):
        x = x.to(self.device)
        y = y.to(self.device)
        batch_embeddings = model(x)
        loss_triplet = self.batch_triplet_loss(batch_embeddings, y, hparams)
        if self.adms:
            loss_face = self.adms_loss(batch_embeddings, y)
            loss = loss_triplet+loss_face
        else:
            loss = loss_triplet
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def validation_one_batch(self, model, x, y, hparams):
        model.eval()
        x = x.to(self.device)
        y = y.to(self.device)
        batch_embeddings = model(x)
        loss_triplet = self.batch_triplet_loss(batch_embeddings, y, hparams)
        if self.adms:
            loss_face = self.adms_loss(batch_embeddings, y)
            loss = loss_triplet+loss_face
        else:
            loss = loss_triplet
        return loss.item()

    def fit(self, model, trainloader, validationloader, hparams):
        train_losses = []
        valid_losses = []
        accuracy_s, p_s, r_s, f1_s = [],[],[],[]
        steps_per_epoch = hparams["steps_per_epoch"]
        valid_min_loss = np.Inf
        for epoch in range(1, hparams["epochs"] + 1):
            print('-' * 10)
            print('Epoch {}/{}\t{} batches'.format(epoch, hparams["epochs"], steps_per_epoch))
            model.train()
            curr_loss = []
            for step, (x, y) in enumerate(trainloader):
                loss = self.train_one_batch(model, x, y, hparams)
                curr_loss.append(loss)
                print(
                    '\rprogress {:6.1f} %\tloss {:8.4f}'.format(100 * (step + 1) / steps_per_epoch, np.mean(curr_loss)),
                    end="")

            train_losses.append([epoch, np.mean(curr_loss)])
            print('\rprogress {:6.1f} %\tloss {:8.4f}'.format(100 * (step + 1) / steps_per_epoch, np.mean(curr_loss)))

            model.eval()
            curr_val_loss = []
            for step, (x, y) in enumerate(validationloader):
                loss = self.validation_one_batch(model, x, y, hparams)
                curr_val_loss.append(loss)
                print('\r Validation loss {:8.4f}'.format(np.mean(curr_val_loss)), end="")
            avg_valid_loss = np.mean(curr_val_loss)
            valid_losses.append([epoch, avg_valid_loss])
            print('\r Validation loss {:8.4f}'.format(np.mean(curr_val_loss)))

            if avg_valid_loss <= valid_min_loss:
                print("Valid loss decreased {} --> {}".format(valid_min_loss, avg_valid_loss))
                torch.save(model.state_dict(), "model.pt")
                valid_min_loss = avg_valid_loss
            accuracy,p,r,f1,_ = self.test_with_accuracy(model, trainloader, validationloader,False)
            accuracy_s.append(accuracy)
            p_s.append(p)
            r_s.append(r)
            f1_s.append(f1)
        return train_losses, valid_losses, accuracy_s, p_s, r_s, f1_s

    def test(self, model, validation_dataloader):
        model.eval()
        X = []
        labels = []
        for x, label in validation_dataloader:
            batch_embedings = model(x.to(self.device))
            X.append(batch_embedings.cpu().detach().numpy())
            labels.append(label.numpy())

        X = np.concatenate(X)
        labels = np.concatenate(labels)

        X_reduced = TSNE(n_components=2).fit_transform(X)
        palette = np.array(sns.color_palette("hls", 80))
        plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=palette[labels])
        # plt.legend()
        name='TSNE Visulization'
        plt.savefig(f'images/{name}.jpg',dpi=300)
        plt.show()

    def euclidean_dist(self, train_enc, test_enc):
        dist = np.sqrt(np.dot(train_enc - test_enc, (train_enc - test_enc).T))
        return dist

    def get_accuracy(self, x_train, y_train, x_test, y_test, if_confusion=False):
        predicted_label = []
        print("Calculating Euclidean Distance")
        for i in tqdm(range(len(x_test))):
            distance = []
            for j in range(len(x_train)):
                dist = self.euclidean_dist(x_test[i], x_train[j])
                distance.append(dist)
            closest_idx = np.argsort(distance)
            top_20_closest = []
            for i in range(20):
                top_20_closest.append(y_train[closest_idx[i]])
            most_common_value = Counter(top_20_closest).most_common()[0][0]
            # test_distance.append([i,closest_idx[0],distance[closest_idx[0]],y_train[closest_idx[0]],y_test[i]])
            predicted_label.append(most_common_value)
        predicted_label = np.asarray(predicted_label)
        accuracy,p,r,f1 = 0,0,0,0
        if y_test is not None:
            accuracy = accuracy_score(y_test, predicted_label)
            p = precision_score(y_test, predicted_label,average="weighted")
            r = recall_score(y_test, predicted_label,average="weighted")
            f1 = f1_score(y_test, predicted_label, average="weighted")
            print("Test Accuracy: ", accuracy * 100)
            print("Classification Report:")
            print(classification_report(y_test, predicted_label,
                                        target_names=class_list))
            print("F1 Score: {:.4f}".format(f1))
        if if_confusion:
            plot_confusion_matrix(y_test, predicted_label)
        return accuracy,p,r,f1,predicted_label

    def test_with_accuracy(self, model, train_dataloader, validation_dataloader,if_confusion=False):
        model.eval()
        X_train = []
        Y_labels = []
        print("Fetching Embeddings")
        for x, label in tqdm(train_dataloader):
            batch_embedings = model(x.to(self.device))
            X_train.append(batch_embedings.cpu().detach().numpy())
            Y_labels.append(label.numpy())
        X_train_numpy = np.concatenate(X_train)
        Y_labels = np.concatenate(Y_labels)

        X_test_emb = []
        Y_test_labels = []
        for x, label in tqdm(validation_dataloader):
            batch_embedings = model(x.to(self.device))
            X_test_emb.append(batch_embedings.cpu().detach().numpy())
            Y_test_labels.append(label.numpy())

        X_test_emb = np.concatenate(X_test_emb)
        Y_test_labels = np.concatenate(Y_test_labels)
        # print(X_train_numpy.shape, Y_labels.shape, X_test_emb.shape, Y_test_labels.shape)
        accuracy,p,r,f1,labels = self.get_accuracy(X_train_numpy, Y_labels, X_test_emb, Y_test_labels, if_confusion) # 获得训练集和测试集上的预测类别分数（未经过argmax）

        return accuracy,p,r,f1,labels

    def test_img(self, model, train_dataloader, imgs, if_confusion=False):
        model.eval()
        X_train = []
        Y_labels = []
        print("Fetching Embeddings")
        for x, label in tqdm(train_dataloader):
            batch_embedings = model(x.to(self.device))
            X_train.append(batch_embedings.cpu().detach().numpy())
            Y_labels.append(label.numpy())
        X_train_numpy = np.concatenate(X_train)
        Y_labels = np.concatenate(Y_labels)

        X_test_emb = []
        Y_test_labels = None
        for x in tqdm(imgs):
            batch_embedings = model(x.to(self.device))
            X_test_emb.append(batch_embedings.cpu().detach().numpy())

        X_test_emb = np.concatenate(X_test_emb)
        # print(X_train_numpy.shape, Y_labels.shape, X_test_emb.shape, Y_test_labels.shape)
        accuracy,p,r,f1,labels = self.get_accuracy(X_train_numpy, Y_labels, X_test_emb, Y_test_labels, if_confusion) # 获得训练集和测试集上的预测类别分数（未经过argmax）

        return labels


    def get_anchor_positive_mask(self, labels):
        indices_equal = torch.eye(labels.size(0), device="cuda").bool()
        indices_not_equal = ~indices_equal
        labels_equal = labels.unsqueeze(0) == labels.unsqueeze(1)

        return labels_equal & indices_not_equal

    def get_anchor_negative_mask(self, labels):
        return ~(labels.unsqueeze(0) == labels.unsqueeze(1))

    def get_triplet_mask(self, labels):
        mask_anchor_positive = self.get_anchor_positive_mask(labels)
        mask_anchor_negative = self.get_anchor_negative_mask(labels)

        return mask_anchor_positive.unsqueeze(2) & mask_anchor_negative.unsqueeze(1)

    def batch_triplet_loss(self, embeddings, labels, hparams):

        pairwise_dist = torch.cdist(embeddings, embeddings, p=1) # 欧几里得

        if hparams["mode"] == 'batch hard':
            mask_anchor_positive = self.get_anchor_positive_mask(labels).float()
            anchor_positive_dist = pairwise_dist * mask_anchor_positive
            hardest_positive_dist, _ = anchor_positive_dist.max(1, keepdim=True)
            mask_anchor_negative = self.get_anchor_negative_mask(labels).float()
            anchor_negative_dist = pairwise_dist + 999. * (1.0 - mask_anchor_negative)
            hardest_negative_dist, _ = anchor_negative_dist.min(1, keepdim=True)

            triplet_loss = hardest_positive_dist - hardest_negative_dist + hparams["margin"]

        elif hparams["mode"] == 'batch all':
            anchor_positive_dist = pairwise_dist.unsqueeze(2)
            anchor_negative_dist = pairwise_dist.unsqueeze(1)
            triplet_loss = anchor_positive_dist - anchor_negative_dist + hparams["margin"]
            valid_mask = self.get_triplet_mask(labels).float()
            triplet_loss = valid_mask * triplet_loss
        else:
            raise TypeError("invalid mode")

        triplet_loss[triplet_loss < 0] = 0
        return torch.mean(triplet_loss)