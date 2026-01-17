---
title: "[Pruning & Quantization] Pruning Filters for Efficient ConvNets: 가중치가 아니라 필터를 통째로 잘라야 빨라진다"
date: 2025-11-29 13:05:00 +0900
categories: [Neural Network, Lightweight]
tags: [pruning, filter-pruning, structured-pruning, l1-norm, channel-pruning, resnet, vgg, flops, lightweight]
description: "Pruning Filters for Efficient ConvNets(ICLR 2017) 논문 리뷰. ℓ1 노름이 작은 필터를 다음 층의 대응 커널과 함께 통째로 제거해 희소 라이브러리 없이 VGG-16 FLOP 34%, ResNet-110 38%를 줄인 구조적 가지치기를 층별 민감도 분석, ResNet의 제약, 실험 수치와 실제 추론 시간, 구현 디테일과 함께 정리하고, 작은 CNN으로 ℓ1 기준과 무작위·최대 기준을 비교한다."
math: true
---

> - **논문**: Pruning Filters for Efficient ConvNets
> - **저자**: Hao Li, Asim Kadav, Igor Durdanovic, Hanan Samet, Hans Peter Graf (University of Maryland, NEC Labs America)
> - **학회**: ICLR 2017 · [arXiv:1608.08710](https://arxiv.org/abs/1608.08710)
{: .prompt-tip }

> [Deep Compression]({% post_url 2025-11-21-deep-compression %})은 가중치를 개별적으로 잘라 저장 용량을 크게 줄였지만, 잘린 자리가 불규칙해서 희소 연산 라이브러리 없이는 빨라지지 않는다. 게다가 잘려 나간 파라미터의 대부분은 FC 층에 있고, 연산량은 conv 층이 지배한다(VGG-16의 FC는 파라미터의 90%, FLOP의 1% 미만). **Pruning Filters for Efficient ConvNets**는 conv 층의 **필터를 통째로** 제거한다. 결과는 그냥 더 작은 밀집 네트워크라서 기존 BLAS로 바로 빨라진다. 정확도는 거의 잃지 않으면서 VGG-16은 FLOP을 34%, ResNet-110은 38% 줄인다.

## 1. 문제: 비정형 희소성은 가속이 아니다

크기 기반 가중치 가지치기는 세 가지 한계가 있다.

- 희소 커널은 전용 라이브러리나 하드웨어가 필요하고 희소도가 낮으면 오히려 느리다. 저정밀 가중치에서는 희소 인덱스를 저장하는 오버헤드도 무시할 수 없다.
- 임계값을 아무리 조절해도 몇 개의 필터가 실제로 사라질지 예측하기 어렵다.
- 층별로 자르고 재학습하기를 반복하면 깊은 네트워크에서는 너무 오래 걸린다.

필터 가지치기는 제거 개수가 곧 가속 비율이라 목표 속도에 맞춰 조절하기 쉽고, 희소성이 생기지 않는다.

## 2. 방법

### 필터와 feature map을 함께 제거

$$i$$번째 conv 층이 $$n_i$$개 입력 채널을 $$n_{i+1}$$개 출력 채널로 바꾸고 커널이 $$k \times k$$일 때, 연산량은 $$n_{i+1} n_i k^2 h_{i+1} w_{i+1}$$이다. 필터 $$F_{i,j}$$를 하나 제거하면 그 출력 feature map $$x_{i+1,j}$$가 사라지고($$n_i k^2 h_{i+1} w_{i+1}$$ 절감), **다음 층에서 그 feature map에 적용되던 커널도** 사라진다($$n_{i+2} k^2 h_{i+2} w_{i+2}$$ 추가 절감). 층 $$i$$에서 $$m$$개를 자르면 층 $$i$$와 $$i+1$$ 모두 $$m / n_{i+1}$$만큼 비용이 줄어든다.

![필터 하나를 제거할 때 함께 사라지는 것](/assets/img/posts/pruning-filters/fig1.webp)
_Figure 1. 커널 행렬에서 필터 하나(파란 열)를 제거하면 다음 층 입력 feature map 한 장이 사라지고, 다음 층 커널 행렬에서 그 feature map에 대응하는 행(파란 행)도 함께 사라진다. (출처: Li et al., 2017)_

### 어떤 필터를 자를 것인가: ℓ1 노름

필터의 중요도를 **절댓값 합** $$s_j = \sum \lvert F_{i,j} \rvert$$로 잰다. 같은 층의 필터는 입력 채널 수가 같으므로 이 값은 커널 가중치의 평균 크기이고, 출력 feature map의 크기를 예상하는 값이기도 하다. 절차는 간단하다. 필터별 $$s_j$$를 계산해 정렬하고, 가장 작은 $$m$$개와 그 feature map, 다음 층의 대응 커널을 제거한다. 그런 다음 새 커널 행렬을 만들어 남은 가중치를 복사한다. 그룹 희소 정규화(ℓ2,1)와 비교해도 선택 결과에 큰 차이가 없었다. 중요한 필터는 ℓ1과 ℓ2가 모두 크기 때문이다.

### 층별 민감도

층마다 따로 잘라 보고 재학습 없이 정확도를 재면 **민감도**가 나온다. 필터 노름 분포의 기울기가 큰 층(노름이 넓게 퍼진 층)은 잘라도 괜찮고, 평평한 층은 민감하다. 같은 단계(같은 feature map 크기)의 층은 민감도가 비슷해서 **단계별로 같은 비율**을 쓰고, 민감한 층은 덜 자르거나 건너뛴다.

![VGG-16 층별 필터 노름 분포와 민감도](/assets/img/posts/pruning-filters/fig2.webp)
_Figure 2. CIFAR-10 VGG-16. (a) 층별 필터의 ℓ1 합을 정렬해 최댓값으로 나눈 분포, (b) ℓ1이 작은 필터부터 잘랐을 때 재학습 없는 정확도, (c) 층 하나씩 자르고 재학습한 뒤의 정확도. 512채널 층(conv 8~13, 점선)은 많이 잘라도 버틴다. (출처: Li et al., 2017)_

### 여러 층을 한 번에

- **독립 가지치기**는 각 층을 다른 층과 무관하게 평가하고, **탐욕 가지치기**는 앞 층에서 이미 제거된 feature map에 대응하는 커널은 노름 계산에서 빼고 평가한다. 많이 자를수록 탐욕 쪽이 정확하다.
- **ResNet**은 제약이 있다. residual block의 첫 층은 자유롭게 자를 수 있지만 둘째 층의 출력은 identity와 더해지므로 shortcut의 projection 층이 선택한 인덱스를 그대로 따라야 한다. identity 쪽 feature map이 residual보다 중요하므로 shortcut 기준으로 정한다. CIFAR용 ResNet은 projection이 없어 첫 층만 자른다.
- **재학습 전략**은 "한 번에 자르고 재학습"이다. 민감하지 않은 층은 상당량을 한 번에 잘라도 짧은 재학습(CIFAR 40 epoch, ImageNet 20 epoch, 원래 학습의 1/4)으로 복구된다. 민감한 층을 많이 자를 때는 반복 가지치기가 낫지만 비용이 크다.

![연속한 두 층을 자를 때의 노름 계산](/assets/img/posts/pruning-filters/fig3.webp)
_Figure 3. 앞 층에서 feature map 하나(파랑)가 이미 제거된 상태에서 다음 층 필터(초록 열)의 절댓값 합을 구하는 방식. 독립 가지치기는 이미 사라진 feature map에 걸린 커널(노랑)까지 더하고, 탐욕 가지치기는 그 커널을 빼고 계산한다. (출처: Li et al., 2017)_

![projection shortcut이 있는 residual block 가지치기](/assets/img/posts/pruning-filters/fig4.webp)
_Figure 4. residual block의 첫 층(파랑)은 자유롭게 자른다. 둘째 층에서 자를 필터(초록)는 shortcut projection 층에서 고른 인덱스를 그대로 따른다. 두 출력을 더하려면 채널이 맞아야 하기 때문이다. (출처: Li et al., 2017)_

## 3. 코드로 보기: ℓ1 기준 대 무작위·최대 기준

합성 4클래스 이미지로 작은 CNN을 학습한 뒤 conv1의 16개 필터 중 8개를 **물리적으로 제거**한다(conv2의 대응 입력 커널 포함). 자를 필터는 ℓ1이 가장 작은 순, 가장 큰 순, 무작위로 고르고, 재학습 전후 정확도와 FLOP을 비교한다.

```python
import torch, torch.nn as nn, torch.nn.functional as F, copy
torch.manual_seed(0); torch.set_num_threads(1)
# synthetic 4-class 16x16 images: a class template, randomly shifted, plus noise
templates = F.avg_pool2d(torch.randn(4, 1, 20, 20), 3, stride=1, padding=1)[:, :, :20, :20]
def make(n):
    y = torch.randint(0, 4, (n,)); dx, dy = torch.randint(0, 4, (2, n))
    x = torch.stack([templates[c, :, i:i + 16, j:j + 16] for c, i, j in zip(y, dx, dy)])
    return x + 0.6 * torch.randn_like(x), y
Xtr, Ytr = make(3000); Xte, Yte = make(1000)

def build(c1=16, c2=32):
    return nn.Sequential(nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c2, 4))
def train(net, steps, lr=3e-3):
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(steps):
        i = torch.randint(0, 3000, (128,)); loss = F.cross_entropy(net(Xtr[i]), Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
def acc(net):
    with torch.no_grad(): return (net(Xte).argmax(1) == Yte).float().mean().item() * 100
def flops(net):
    tot = []
    def hook(m, i, o): tot.append(o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1])
    hs = [m.register_forward_hook(hook) for m in net if isinstance(m, nn.Conv2d)]
    with torch.no_grad(): net(Xte[:1])
    for h in hs: h.remove()
    return sum(tot)

net = build(); train(net, 600)
base_acc, base_flops = acc(net), flops(net)
print(f"baseline: acc {base_acc:.1f}%, conv FLOPs {base_flops/1e6:.2f}M")

def prune_conv1(net, keep):                       # physically remove filters of conv1 and the matching input kernels of conv2
    small = build(len(keep), 32)
    small[0].weight.data = net[0].weight.data[keep].clone(); small[0].bias.data = net[0].bias.data[keep].clone()
    small[3].weight.data = net[3].weight.data[:, keep].clone(); small[3].bias.data = net[3].bias.data.clone()
    small[7].load_state_dict(net[7].state_dict()); return small

l1 = net[0].weight.detach().abs().sum((1, 2, 3))
order = l1.argsort()
m = 8                                              # prune 8 of 16 filters
print(f"conv1 filter L1 norms (sorted): " + " ".join(f"{v:.2f}" for v in l1[order]))
print()
print("prune 8/16 conv1 filters   acc (no retrain)   acc (retrain 150 steps)   conv FLOPs")
for name, keep in [("smallest L1 removed", order[m:]), ("largest L1 removed", order[:m]), ("random removed", torch.randperm(16)[:m])]:
    s = prune_conv1(net, keep.sort().values); a0 = acc(s); train(s, 150, 1e-3)
    print(f"{name:<26} {a0:>12.1f}%   {acc(s):>18.1f}%   {flops(s)/1e6:>8.2f}M ({flops(s)/base_flops:.2f}x)")
print()
print("FLOP accounting: conv1 loses m/n = 8/16 of its cost and conv2 loses the same 8/16 share of its input kernels")
```

```text
baseline: acc 95.5%, conv FLOPs 0.33M
conv1 filter L1 norms (sorted): 2.88 3.20 3.20 3.30 3.58 3.59 3.71 3.83 3.86 3.95 3.98 4.24 4.40 5.01 5.14 5.24

prune 8/16 conv1 filters   acc (no retrain)   acc (retrain 150 steps)   conv FLOPs
smallest L1 removed                55.9%                 95.0%       0.17M (0.50x)
largest L1 removed                 44.7%                 93.5%       0.17M (0.50x)
random removed                     40.0%                 94.7%       0.17M (0.50x)

FLOP accounting: conv1 loses m/n = 8/16 of its cost and conv2 loses the same 8/16 share of its input kernels
```

- 재학습 없이 절반을 자르면 ℓ1이 작은 필터를 제거한 쪽(55.9%)이 큰 필터(44.7%)나 무작위(40.0%)보다 훨씬 덜 망가진다. 논문 Figure 8의 관찰과 같다.
- 짧은 재학습으로 세 경우 모두 93~95%까지 돌아오지만 ℓ1 기준이 baseline(95.5%)에 가장 가깝다. 자르는 기준에 따른 차이가 재학습 뒤에도 남는다.
- FLOP은 정확히 절반이다. conv1은 출력 채널이 절반이 되어 $$m / n_{i+1} = 1/2$$, conv2는 입력 커널이 절반이 되어 역시 $$1/2$$이기 때문이다. 네트워크는 그냥 더 작은 밀집 CNN이라 희소 연산이 필요 없다.

## 4. 실험

Table 1 전체를 옮긴다(오류는 재학습 중 최고 테스트·검증 정확도 기준, ResNet-34는 ImageNet top-1 검증 오류).

| 모델 | 오류 | FLOP | FLOP 절감 | 파라미터 | 파라미터 절감 |
|---|---|---|---|---|---|
| VGG-16 (CIFAR-10) | 6.75% | 3.13×10⁸ | | 1.5×10⁷ | |
| VGG-16-pruned-A | 6.60% | 2.06×10⁸ | 34.2% | 5.4×10⁶ | 64.0% |
| VGG-16-pruned-A (처음부터 학습) | 6.88% | | | | |
| ResNet-56 | 6.96% | 1.25×10⁸ | | 8.5×10⁵ | |
| ResNet-56-pruned-A | 6.90% | 1.12×10⁸ | 10.4% | 7.7×10⁵ | 9.4% |
| ResNet-56-pruned-B | 6.94% | 9.09×10⁷ | 27.6% | 7.3×10⁵ | 13.7% |
| ResNet-56-pruned-B (처음부터 학습) | 8.69% | | | | |
| ResNet-110 | 6.47% | 2.53×10⁸ | | 1.72×10⁶ | |
| ResNet-110-pruned-A | 6.45% | 2.13×10⁸ | 15.9% | 1.68×10⁶ | 2.3% |
| ResNet-110-pruned-B | 6.70% | 1.55×10⁸ | 38.6% | 1.16×10⁶ | 32.4% |
| ResNet-110-pruned-B (처음부터 학습) | 7.06% | | | | |
| ResNet-34 (ImageNet) | 26.77% | 3.64×10⁹ | | 2.16×10⁷ | |
| ResNet-34-pruned-A | 27.44% | 3.08×10⁹ | 15.5% | 1.99×10⁷ | 7.6% |
| ResNet-34-pruned-B | 27.83% | 2.76×10⁹ | 24.2% | 1.93×10⁷ | 10.8% |
| ResNet-34-pruned-C | 27.52% | 3.37×10⁹ | 7.5% | 2.01×10⁷ | 7.2% |

**VGG-16(CIFAR-10).** 512채널 층(conv 8~13)은 4×4, 2×2 feature map에서 동작해 **재학습 없이도 60%, 재학습하면 90%의 필터를 제거**할 수 있다. 첫 층은 CIFAR에서는 둔감하지만(80%를 잘라도 남은 12개가 입력 채널 3보다 많음) 둘째 층은 민감하다. conv1과 conv 8~13을 50%씩 자르면 FLOP이 34% 줄고 오류는 오히려 내려간다.

**ResNet-56/110(CIFAR-10).** 대부분의 층이 둔감하고, ResNet-110은 일부 층을 자르면 재학습 없이도 나아진다. 민감한 층은 feature map 수가 바뀌는 지점 근처(각 단계의 첫·마지막 블록)에 있고, 깊은 단계일수록 민감하다. 그래서 단계별 비율을 다르게 잡는다(ResNet-56-B: 60% / 30% / 10%, 층 16, 18, 20, 34, 38, 54 건너뜀. ResNet-110-B: 50% / 40% / 30%, 층 36, 38, 74 건너뜀). pruned-A는 더 보수적인 설정이다. ResNet-56-A는 민감한 층을 건너뛰고 10%만 잘랐는데 오류가 6.96%에서 6.90%로 내려갔다. 블록이 많은 ResNet-110은 가운데 블록이 중복이라 더 자르기 쉽다.

**ResNet-34(ImageNet).** 민감한 블록(각 단계의 처음과 끝, 층 2, 8, 14, 16, 26, 28, 30, 32)을 건너뛰고 앞 세 단계의 블록 첫 층을 A(30% / 30% / 30%) 또는 B(50% / 60% / 40%)로 자른다. 첫 층만 자르는 B는 FLOP을 24% 줄이면서 정확도를 약 1% 잃는다. 둘째 층과 shortcut까지 자르면(pruned-C) 7.5%를 줄이는 데 0.75%를 잃어 효율이 나쁘다. residual block의 첫 층을 자르는 쪽이 더 효과적이라는 결과는 깊은 ResNet의 bottleneck 설계(먼저 줄이고 나중에 늘림)와 통한다.

**기준 비교.** ℓ1이 가장 큰 필터를 제거하면 정확도가 급락한다. ℓ1이 가장 작은 필터를 제거하는 쪽은 거의 모든 층과 비율에서 무작위보다 낫고, 90%를 자르는 경우에는 모든 층에서 무작위보다 좋았다.

![세 가지 제거 기준 비교](/assets/img/posts/pruning-filters/fig8.webp)
_Figure 8. CIFAR-10 VGG-16에서 층별로 ℓ1이 가장 작은 필터(왼쪽), 무작위 필터(가운데), ℓ1이 가장 큰 필터(오른쪽)를 잘랐을 때 재학습 없는 정확도. (출처: Li et al., 2017)_

활성값 통계 기반 기준(평균, 표준편차, ℓ1, ℓ2, 분산)과 비교하면 mean-std가 60%까지는 비슷하지만 그 이상에서 급락한다. ℓ1은 **데이터 없이** 계산하면서도 전반적으로 좋다.

**처음부터 학습 vs 가지치기 후 재학습.** 잘린 구조를 처음부터 학습하면(VGG 6.88%, ResNet-56-B 8.69%, ResNet-110-B 7.06%) 재학습한 모델보다 나쁘다. 용량이 작은 네트워크는 직접 학습하기 어렵다는 뜻이다.

**실제 시간.** 마스크나 희소성 없이 더 작은 밀집 모델을 새로 만드는 방식이라 실제 추론 시간도 줄어든다. 논문은 절감 시간이 FLOP 절감에 "가깝다"고 하지만, 표를 보면 모델마다 차이가 꽤 난다. FLOP은 conv와 FC만 세고 BN 등은 빠져 있기 때문이다(Table 3, Titan X Pascal, cuDNN v5.1, 배치 128).

| 모델 | FLOP 절감 | 추론 시간 | 시간 절감 |
|---|---|---|---|
| VGG-16 → pruned-A (CIFAR-10 테스트 1만 장) | 34.2% | 1.23초 → 0.73초 | 40.7% |
| ResNet-56 → pruned-B | 27.6% | 1.31초 → 0.99초 | 24.4% |
| ResNet-110 → pruned-B | 38.6% | 2.38초 → 1.86초 | 21.8% |
| ResNet-34 → pruned-B (ImageNet 검증 5만 장) | 24.2% | 36.02초 → 22.93초 | 28.0% |

### 구현 디테일

| 항목 | 값 |
|---|---|
| 프레임워크 | Torch7. 필터를 자르면 더 작은 새 모델을 만들고 남은 가중치를 복사, 뒤따르는 BN 가중치도 함께 제거 |
| VGG-16 (CIFAR-10) | Zagoruyko(2015)의 변형, conv 13층 + FC 2층, 각 conv와 첫 FC 뒤에 BN, Dropout 없음 |
| 기준 모델 학습 | ResNet 논문과 같은 전처리·하이퍼파라미터로 처음부터 학습 |
| 재학습 | 고정 lr 0.001, CIFAR-10 40 epoch, ImageNet 20 epoch (원래 학습의 1/4) |
| 활성값 기준 비교 | CIFAR-10 학습셋 전체(N = 50,000)로 BN·활성 함수 이전 feature map 통계 계산 |
| 시간 측정 | Titan X (Pascal), cuDNN v5.1, 미니배치 128 |

## 5. 해석

**1. "무엇을 줄이는가"를 명확히 했다.** 파라미터 수, 저장 용량, FLOP, 실제 시간은 다른 지표이다. 이 논문은 FLOP과 시간을 목표로 삼고, 그에 맞는 단위(필터)를 골랐다. 이후 채널 가지치기(ThiNet, Network Slimming, He et al.의 LASSO 기반)가 모두 이 틀 안에 있다.

**2. 민감도 분석은 구조 이해의 도구이다.** ResNet에서 단계 경계의 블록이 민감하고 가운데 블록이 중복이라는 발견은 가지치기를 넘어 "ResNet은 얕은 네트워크의 앙상블처럼 동작한다"는 해석과 맞닿는다. [Loss Landscape]({% post_url 2025-08-28-loss-landscape %})의 skip connection 분석과 함께 읽으면 좋다.

**3. 데이터 없는 기준의 가치.** ℓ1 노름은 보정 데이터 없이 가중치만 보고 계산된다. 활성값 기반 기준이 더 정교해 보이지만 결과는 비슷하거나 나빴다. ℓ1 기준이 널리 쓰이게 된 것은 이 단순함 때문이다. [양자화 입문]({% post_url 2025-07-24-pruning-and-quantization %})의 "크기 기반 기준이 의외로 강하다"는 메시지와 같다.

**4. 구조적 가지치기의 한계도 보인다.** 절감률(30% 안팎)은 비정형 가지치기의 90%보다 훨씬 작고, ResNet처럼 연결 제약이 있으면 자를 수 있는 층이 제한된다. [주파수 영역 가지치기]({% post_url 2025-09-01-fdnp %})처럼 다른 축에서 중복을 찾거나 하드웨어가 필터보다 세밀한 단위의 구조적 희소성을 지원하는 쪽(2:4 희소성)으로 발전한 배경에는 이런 한계가 있다.

**5. 평가를 읽을 때 주의할 점.** 보고된 값은 재학습 과정의 **최고** 테스트 정확도라 낙관적이다. 단계별 비율과 건너뛸 층은 민감도 분석을 보고 수동으로 정한 것이지 자동화된 것이 아니다. ImageNet 결과는 ResNet-34 하나뿐이고 손실이 1% 안팎이라 "손실 없음"이라고 하기 어렵다. 위 toy 실험의 과제는 쉬워서 정확도 격차가 실제보다 작을 수 있다.

## 6. 정리

| 항목 | 내용 |
|---|---|
| 문제 | 가중치 가지치기는 FC에 집중되고 비정형 희소성이라 conv 가속이 안 됨 |
| 단위 | 필터 + 그 feature map + 다음 층의 대응 커널, 층 $$i$$와 $$i+1$$ 모두 $$m / n_{i+1}$$ 절감 |
| 기준 | 필터의 ℓ1 노름(데이터 불필요), 작은 것부터 제거 |
| 전략 | 층별 민감도 → 단계별 동일 비율, 민감한 층 건너뜀, 한 번에 자르고 재학습(원래의 1/4) |
| ResNet | 블록 첫 층은 자유, 둘째 층은 shortcut projection의 선택을 따름 |
| 결과 | VGG-16 FLOP -34%(오류 6.75 → 6.60%, 시간 -40.7%), ResNet-110 -38.6%(6.47 → 6.70%, 시간 -21.8%), ResNet-34 -24%(약 1% 손실) |

## References

- Li, Kadav, Durdanovic, Samet, Graf, "Pruning Filters for Efficient ConvNets," ICLR 2017. [arXiv:1608.08710](https://arxiv.org/abs/1608.08710)
- Han, Pool, Tran, Dally, "Learning both Weights and Connections for Efficient Neural Networks," NeurIPS 2015. [arXiv:1506.02626](https://arxiv.org/abs/1506.02626)
- Wen et al., "Learning Structured Sparsity in Deep Neural Networks," NeurIPS 2016. [arXiv:1608.03665](https://arxiv.org/abs/1608.03665)
- Liu et al., "Learning Efficient Convolutional Networks through Network Slimming," ICCV 2017. [arXiv:1708.06519](https://arxiv.org/abs/1708.06519)
- He, Zhang, Sun, "Channel Pruning for Accelerating Very Deep Neural Networks," ICCV 2017. [arXiv:1707.06168](https://arxiv.org/abs/1707.06168)
