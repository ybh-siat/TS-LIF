# Resolving the Timestep Scaling Paradox in Spiking Neural Networks with a Timestep-Scalable Neuron Model (ICML 2026)

[Binghao Ye](https://scholar.google.hk/citations?user=ZQLwkfAAAAAJ), [Wenjuan Li](), [Dengfeng Xue](), [Bing Li](https://scholar.google.hk/citations?user=tddnkNYAAAAJ), [Weiming Hu](https://scholar.google.hk/citations?user=Wl4tl4QAAAAJ), [Dong Liang](https://scholar.google.hk/citations?user=3cAJWoIAAAAJ), and [Kun Shang](https://scholar.google.hk/citations?user=N3ZIPaoAAAAJ)

Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences

Institute of Automation, Chinese Academy of Sciences

---

:rocket:  :rocket:  :rocket: **News**:

- **May. 1, 2026**: Accepted by ICML2026.
- **August. 1, 2026**: Upload code.



## Abstract

Spiking Neural Networks (SNNs) have garnered attention for their biological plausibility, energy efficiency, and temporal modeling capability. Due to the non-differentiability of spike generation, a widely used training method for SNNs is backpropagation through time with surrogate gradients, achieving competitive performance with few timesteps. Intuitively, scaling timesteps should improve performance by enriching temporal dynamics. However, we observe timestep scaling paradox (TSP), a counter-intuitive accuracy degradation when scaling timesteps. We investigate TSP and link it to long-term temporal gradient vanishing and weakened cross-timestep dependencies. To address this, we propose the Timestep-Scalable (TS) neuron model. It introduces long-term memory reconsolidation to enhance cross-timestep information flow and enable effective learning with more timesteps. In parallel, a temporal forgetting mechanism periodically truncates the accumulation path, suppressing excessive temporal buildup and improving training stability. Supported by theoretical analysis and extensive experiments, TS consistently improves performance when scaling timesteps. In addition, it attains state-of-the-art results on time-series and event-based tasks, while remaining strong on static image classification and object detection.

![image](picture/figure1.png)



For help or issues using this git, please submit a GitHub issue.

For other communications related to this git, please contact `bh.ye@siat.ac.cn`.

## Get Started 

### 1. CIFAR100 Example:

cd ./CIFAR100/SEW_Resnet

python train.py

### 2. SHD Example:

cd ./SHD/Ours/SHD 

python SNN_MLP_3.py

### 3. Sleep-EDF Example:

cd ./Sleep-EDF 

python sleep_spike_eegnet_optimized.py



