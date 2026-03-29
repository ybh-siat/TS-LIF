import torch
import torch.nn as nn
import torchvision
import torch.utils.data as Data

import numpy as np
import random
import torchvision.transforms as transforms

import time
from autoaugment import CIFAR10Policy, Cutout

import model_ours as model
# import model_vanilla as model
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

_seed_ = 666
torch.manual_seed(_seed_)
np.random.seed(_seed_)
random.seed(_seed_)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


batch_size = 64  
num_epochs = 400  
T = 4 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    CIFAR10Policy(),
    transforms.ToTensor(),
    Cutout(n_holes=1, length=16),
    transforms.Normalize(
            np.array([125.3, 123.0, 113.9]) / 255.0,
            np.array([63.0, 62.1, 66.7]) / 255.0),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
            np.array([125.3, 123.0, 113.9]) / 255.0,
            np.array([63.0, 62.1, 66.7]) / 255.0),
])
train_dataset = torchvision.datasets.CIFAR100(
    root='your_path',
    train=True,
    download=True,
    transform=transform_train
)

test_dataset = torchvision.datasets.CIFAR100(
    root='your_path',
    train=False,
    download=True,
    transform=transform_test
)


train_loader = Data.DataLoader(
    dataset=train_dataset,
    shuffle=True,
    batch_size=batch_size,
    worker_init_fn=np.random.seed(_seed_)
)
test_loader = Data.DataLoader(
    dataset=test_dataset,
    shuffle=False,
    batch_size=batch_size
        )

model = model.spiking_resnet20(T=T).to(device)
loss_fun = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, eta_min=0, T_max=num_epochs)

best_accuracy = 0.0 
best_model_state = None 
print(model)

with open('results_sewnet_T=4.txt', 'w') as file:    
   

    for epoch in range(0, num_epochs):
        model.train() 
        t1 = time.time()
        train_loss = 0
        correct = 0
        total = 0

        for i, (data, target) in enumerate(train_loader):

            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            output= model(data)

            loss = loss_fun(output, target)
 

            train_loss += loss.item()
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
        scheduler.step()
        avg_loss = train_loss / total
        accuracy = 100. * correct / total
        file.write(f"Epoch {epoch+1}: Average Training Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        print(f"Epoch {epoch+1}: Average Training Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
        t2 = time.time()
        file.write(f"training time is: {t2-t1}")
        print("training time is:",t2-t1)

        model.eval()

        with torch.no_grad():           
            test_loss = 0
            correct = 0
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output= model(data)
                test_loss += (loss_fun(output, target)).item() 
                pred = output.data.max(1, keepdim=True)[1] 
                correct += pred.eq(target.data.view_as(pred)).sum().item()
            test_loss /= len(test_loader.dataset)
            test_accuracy = correct / len(test_loader.dataset)
            t3 = time.time()
            print('Test set: Average loss: {:.4f}, Accuracy: {:.4f},time:{:.4f}\n'.format(test_loss, test_accuracy, t3-t2))
            file.write(f'Test set: Average loss: {test_loss:.4f}, Accuracy: {test_accuracy:.4f}, Time: {t3-t2}\n')
            file.flush()
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            best_model_state = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler': scheduler.state_dict()
                }
            torch.save(best_model_state, f'checkpoint_sew_resnet20_T=4.pth')

        print('bestacc{:.4f}\n'.format(best_accuracy))
        file.write('bestacc{:.4f}\n'.format(best_accuracy))


