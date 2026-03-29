import torch
import torch.nn as nn
from spikingjelly.activation_based import layer
import numpy as np
import random


_seed_ = 666
torch.manual_seed(_seed_)
np.random.seed(_seed_)
random.seed(_seed_)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

decay=0.25
class MultiSpike4(nn.Module):  

    class quant4(torch.autograd.Function):

        @staticmethod
        def forward(ctx, input):
            ctx.save_for_backward(input)
            return torch.round(torch.clamp(input, min=0, max=1))

        @staticmethod
        def backward(ctx, grad_output):
            input, = ctx.saved_tensors
            grad_input = grad_output.clone()
            #             print("grad_input:",grad_input)
            grad_input[input < 0] = 0
            grad_input[input > 1] = 0
            return grad_input

    def forward(self, x):
        return self.quant4.apply(x)


class mem_update(nn.Module):
    def __init__(self, channel, act=False,T =2):
        super(mem_update, self).__init__()

        self.act = act
        self.qtrick = MultiSpike4()  
        self.shortcutt = 2
        self.refresh = 3
        self.bn = nn.GroupNorm(num_groups=min(32, channel), num_channels=channel)
        self.alpha = nn.Parameter(torch.ones(T - self.shortcutt))
        self.decay = nn.Parameter(torch.tensor(decay))


    def forward(self, x):
#         print("=================")

        mem = torch.zeros_like(x[0]).to(x.device)
        spike = torch.zeros_like(x[0]).to(x.device)
        output = torch.zeros_like(x)
        mem_old = 0
        time_window = x.shape[0]
        mem_hist = []
        
        for i in range(time_window):
            if i >= 1:
                decay = self.decay.clamp(min=0.0, max=1.0)
                mem = (mem_old - spike.detach()) * decay + x[i]
                if (i+1) % self.refresh == 0:
                    mem = x[i]
                if i >= self.shortcutt:
                    coeff = self.alpha[i-self.shortcutt]
                    mem = mem + coeff*mem_hist[i-self.shortcutt]
                    mem = self.bn(mem)
            else:
                mem = x[i]
            
            mem_hist.append(mem.clone())
            spike = self.qtrick(mem)

            mem_old = mem.clone()
            output[i] = spike

        return output



class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, T=2):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('MemAddBasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in MemAddBasicBlock")

        self.conv1 = layer.SeqToANNContainer(
            nn.Conv2d(inplanes, planes, kernel_size=3, padding=1, stride=stride, bias=False),
            nn.BatchNorm2d(planes)
        )
        self.sn1 = mem_update(channel=planes, T=T)
        self.conv2 = layer.SeqToANNContainer(
            nn.Conv2d(planes, planes, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(planes)
        )
        self.sn2 = mem_update(channel=planes, T=T)
        self.downsample = downsample
        if downsample is not None:
            self.downsample_neuron = mem_update(channel = planes, T=T)
        self.stride = stride

    def forward(self, x):
        
        identity = x
        out = self.conv1(x)
        out = self.sn1(out)
        
        out = self.conv2(out)
        out = self.sn2(out)

        if self.downsample is not None:
            identity = self.downsample_neuron(self.downsample(x))
        out = out + identity
        return out 
    
def zero_init_blocks(net: nn.Module):
    for m in net.modules():
        if isinstance(m, BasicBlock):
            nn.init.constant_(m.conv2.module[1].weight, 0)


class SpikingResNet(nn.Module):

    def __init__(self, block, layers, num_classes=100, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None, T=4):
        super(SpikingResNet, self).__init__()
        self.T = T
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 128
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group

        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.sn = mem_update(channel=self.inplanes, T=T)

        self.layer1 = self._make_layer(block, 128, layers[0])
        self.layer2 = self._make_layer(block, 256, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 512, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        
        self.flatten = layer.SeqToANNContainer(nn.Flatten())
        self.avgpool = layer.SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        if zero_init_residual:
            zero_init_blocks(self)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = layer.SeqToANNContainer(
                    nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                    norm_layer(planes * block.expansion),
                )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer, self.T))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer, T=self.T))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x.unsqueeze_(0)
        out = x.repeat(self.T, 1, 1, 1, 1)
        out = self.sn(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        out = self.avgpool(out)
        out = self.flatten(out)
        out = self.fc(out.mean(0))
        return out

    def forward(self, x):
        return self._forward_impl(x)
    
class SpikingResNet_modified(nn.Module):

    def __init__(self, block, layers, num_classes=100, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None, T=4):
        super(SpikingResNet_modified, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.T = T

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.sn1 = mem_update(channel = self.inplanes, T=T)
        
        self.conv2 = layer.SeqToANNContainer(nn.Conv2d(self.inplanes, self.inplanes, kernel_size=3, stride=1, padding=1,
                               bias=False))
        self.bn2 = layer.SeqToANNContainer(nn.BatchNorm2d(self.inplanes))
        self.sn2 = mem_update(channel= self.inplanes, T=T)

        self.conv3 = layer.SeqToANNContainer(nn.Conv2d(self.inplanes, self.inplanes, kernel_size=3, stride=1, padding=1,
                               bias=False))
        self.bn3 = layer.SeqToANNContainer(nn.BatchNorm2d(self.inplanes))
        self.sn3 = mem_update(channel= self.inplanes, T=T)

        self.maxpool = layer.SeqToANNContainer(nn.MaxPool2d(2))
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        self.flatten = layer.SeqToANNContainer(nn.Flatten())
        self.avgpool = layer.SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        if zero_init_residual:
            zero_init_blocks(self)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = layer.SeqToANNContainer(
                    nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                    norm_layer(planes * block.expansion),
                )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer, self.T))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer, T=self.T))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x.unsqueeze_(0)
        x = x.repeat(self.T, 1, 1, 1, 1)
        out = self.sn1(x)
        out = self.bn2(self.conv2(out))
        out = self.sn2(out)
        out = self.bn3(self.conv3(out))
        out = self.sn3(out)


        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = self.flatten(out)
        out = self.fc(out.mean(0))
        return out

    def forward(self, x):
        return self._forward_impl(x)
    

def _spiking_resnet(block, layers, **kwargs):
    model = SpikingResNet(block, layers, **kwargs)
    return model

def _spiking_resnet20(block, layers, **kwargs):
    model = SpikingResNet_modified(block, layers, **kwargs)
    return model


def spiking_resnet19(**kwargs):

    return _spiking_resnet(BasicBlock, [3, 3, 2], **kwargs)


def spiking_resnet20(**kwargs):

    return _spiking_resnet20(BasicBlock, [2, 2, 2, 2], **kwargs)


if __name__ == "__main__":

    model = spiking_resnet20(num_classes=100, T=4)

    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(model)
    print(f"Total params: {total_params}")
    print(f"Trainable params: {trainable_params}")
    print(f"Total params (M): {total_params / 1e6:.4f}M")
    print(f"Trainable params (M): {trainable_params / 1e6:.4f}M")