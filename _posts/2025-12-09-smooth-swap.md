---
title: "[Face Swapping] Smooth-Swap(A Simple Enhancement for Face-Swapping with Smoothness): 매끄러운 신원 임베딩으로 얼굴 형태까지"
date: 2025-12-09 14:24:00 +0900
categories: [Generative AI, Face Swapping]
tags: [face-swapping, identity-embedding, supervised-contrastive, smoothness, u-net, ncsn, simple-design, cvpr]
description: "Smooth-Swap: A Simple Enhancement for Face-Swapping with Smoothness(CVPR 2022) 논문 리뷰. 얼굴 형태 변화의 어려움을 판별 학습된 ArcFace 임베딩의 비매끄러움에서 찾고, 지도 대조 손실로 학습한 매끄러운 신원 임베더와 NCSN++ 기반 U-Net, 손실 세 개만으로 교체하는 방법을 그림과 FF++ 수치, 임베더 비교, 구현 디테일과 함께 정리한다. 작은 실험에서 매끄러움 주장이 재현되지 않았음도 그대로 보고한다."
math: true
---

> - **논문**: Smooth-Swap: A Simple Enhancement for Face-Swapping with Smoothness
> - **저자**: Jiseob Kim, Jihoon Lee, Byoung-Tak Zhang (Seoul National University, Kakao Brain)
> - **학회**: CVPR 2022 · [arXiv:2112.05907](https://arxiv.org/abs/2112.05907)
{: .prompt-tip }

> 최신 교체 모델은 구조와 손실이 복잡하다. [FaceShifter]({% post_url 2025-10-12-faceshifter %})의 마스크 기반 혼합과 2단계, [HifiFace]({% post_url 2025-10-31-hififace %})의 3D 형상 모델처럼 손수 만든 부품과 대여섯 개의 손실 사이에서 균형을 세심하게 잡아야 한다. **Smooth-Swap**은 그 복잡성의 원인을 되묻는다. 어려운 것은 얼굴 형태 변화이다. 형태 변화가 어려운 이유는 신원을 바꾸라는 조건(C1)과 목표를 유지하라는 조건(C2)의 충돌을 등방성 픽셀 손실이 조정하지 못하기 때문이다. 그 충돌에서 생성기를 올바른 방향으로 밀어 줄 **신원 임베더의 기울기가 잡음투성이**라는 것도 이유이다. 판별 과제로만 학습된 ArcFace의 임베딩 공간은 매끄럽지 않다. 그렇다면 부품을 더하기보다 매끄러운 임베더를 쓰면 된다. 결과적으로 일반 U-Net 생성기와 손실 세 개로 충분했다. 아래 Figure 2가 그 대비를 보여 준다.

![생성기 구조와 손실 비교](/assets/img/posts/smooth-swap/fig2.webp)
_Figure 2. Smooth-Swap, FaceShifter, HifiFace의 생성기 구조와 손실. 빗금 친 보라색 테두리는 마스크 기반 혼합, 보라색 블록은 3D 얼굴 모델이다. Smooth-Swap은 둘 다 없고 손실이 셋뿐이다. (출처: Kim et al., 2022)_

## 1. 문제 정식화

교체 결과 $$x_{swap}$$은 (C1) 소스의 신원을 지니고, (C2) 그 외에는 목표와 같고, (C3) 사실적이어야 한다. 모델은 고정 임베더 $$f^*_{emb}$$, 생성기 $$f_{gen}$$, 판별기 $$f_{dis}$$로 구성된다. C1은 $$x_{swap}$$을 목표에서 밀어내고 C2는 붙잡는다. 신원과 무관한 변화만 골라 벌하는 C2 손실을 설계할 수 없어 지각·픽셀 손실 같은 **등방성** 손실을 쓰면, 기하 변환을 수반하는 **얼굴 형태**가 가장 먼저 희생된다. 선행 연구는 3D 모델이나 마스크로 형태를 따로 다뤘다.

## 2. 왜 매끄러움인가

생성기가 틀린 신원을 내면 임베더가 교정 방향을 줘야 하고, 그 기울기는 정확하고 일관되어야 한다. 그렇지 않으면 C2 손실이 결과를 목표로 되돌린다. 기울기는 연속 공간에서만 잘 정의되는데, 판별 임베더는 같은 신원의 나이·체형 변화 정보를 공격적으로 지워 임베딩을 정렬한다. 분류에는 좋지만 노년에서 청년으로, 둥근 턱에서 뾰족한 턱으로 가는 경로가 **불연속 점프**가 된다(Figure 3). 지도 대조 학습(SupCon)은 임베딩이 **최대 정보**를 유지하게 하므로(Wang & Isola), 정렬을 조금 희생하더라도 신원 사이의 경로가 매끄럽고 좋은 기울기를 준다.

![매끄러운 임베딩과 매끄럽지 않은 임베딩](/assets/img/posts/smooth-swap/fig3.webp)
_Figure 3. 왼쪽 매끄러운 공간에서는 남성에서 여성으로 신원이 바뀔 때 임베딩도 곡선을 따라 연속으로 움직여 기울기 방향이 분명하다. 오른쪽 매끄럽지 않은 공간에서는 임베딩이 띄엄띄엄 튀어 생성기가 받을 기울기 방향이 불분명하다. (출처: Kim et al., 2022)_

$$
\mathcal{L}(f_{emb}) = \mathbb{E}\Big[-\log \frac{e^{\langle z_i, z_p \rangle / \tau}}{e^{\langle z_i, z_p \rangle / \tau} + \sum_n e^{\langle z_i, z_n \rangle / \tau}}\Big]
$$

임베더는 ResNet50 + FC 2층 + 단위 정규화이고, 자세한 학습 설정은 아래 구현 디테일 표에 모았다.

## 3. 생성기와 손실

점수 기반 생성 모델의 NCSN++를 가져와 시간 임베딩 자리에 **신원 임베딩**을 넣고(잔차 블록마다 브로드캐스트해 더함), 점수가 이미지의 차이에 가깝다는 점을 살려 **입력-출력 스킵**을 더한다. 채널은 절반으로 줄인다. 3D 모델도 마스크도 없는 범용 U-Net이다. 손실은 셋뿐이다.

$$
\mathcal{L}_{id} = 1 - \cos(z_{swap}, z_{src}), \qquad
\mathcal{L}_{chg} = \lVert x_{swap} - x_{tgt} \rVert_2^2 / D, \qquad
\mathcal{L}_{adv} = -\log f_{dis}(x_{swap})
$$

$$\lambda_{id} = 4$$, $$\lambda_{chg} = \lambda_{adv} = 1$$. FaceShifter와 거의 같되 특징 수준 속성 손실 대신 **픽셀 변화 손실**을 쓴다. 미니배치마다 $$(x_{tgt}, x_{tgt})$$ 쌍 하나를 넣어 재구성 손실 역할을 하게 한다. $$D$$는 이미지 차원 수이다.

## 4. 구현 디테일

| 항목 | 값 |
|---|---|
| 임베더 데이터 | VGGFace2 9천 명·330만 장, FFHQ와 같은 방식으로 crop·정렬, 256×256 |
| 임베더 구조 | ResNet50 → 평균 풀링 특징 → FC 2층 → 단위 정규화 |
| 임베더 학습 | 지도 대조 손실, $$\tau = 0.07$$, 배치 128(32신원 × 4장), Adam lr 0.001을 전체 10.1만 step의 60·75·90%에서 1/10씩 감소 |
| 생성기 데이터 | FFHQ 7만 장 중 90% 학습, 10% 테스트, 256×256 |
| 생성기 구조 | NCSN++에서 채널 절반, 시간 임베딩 → 신원 임베딩, 입력-출력 스킵 |
| 판별기 | StyleGAN2 판별기, non-saturating 손실 + R1 정규화 |
| 손실 가중치 | $$\lambda_{id} = 4$$, $$\lambda_{chg} = 1$$, $$\lambda_{adv} = 1$$ |
| Optimizer | Adam, lr 생성기 0.001, 판별기 0.004 |
| 학습 길이 | 80만 step, 배치 8 (HifiFace가 본 이미지 수와 같음) |

하드웨어와 학습 시간은 논문 본문에 없다.

## 5. 코드로 보기: 매끄러움이 재현되는가

2차원 합성 데이터(8개 신원 클러스터 + 모든 신원이 공유하는 "나이" 방향)에서 같은 MLP 임베더를 교차 엔트로피와 지도 대조 손실로 각각 학습한 뒤 신원 정확도, 나이 정보의 선형 프로브 $$R^2$$, 논문의 매끄러움 지표(두 신원 임베딩의 slerp 중점과 가장 가까운 실제 임베딩 사이의 정규화 간격)를 비교한다.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)
# 2-D 'faces': identity = which cluster, plus an intra-identity factor (age / weight) that moves the point along a line
n_id, per = 8, 60
centres = torch.randn(n_id, 2) * 3
ids = torch.arange(n_id).repeat_interleave(per)
intra = torch.linspace(-1, 1, per).repeat(n_id)[:, None] * torch.tensor([[1.0, 0.3]])     # shared 'age' direction
X = centres[ids] + intra + 0.1 * torch.randn(n_id * per, 2)
def embedder(): return nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8))
def train(loss_type):
    torch.manual_seed(1); net = embedder(); head = nn.Linear(8, n_id); opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 3e-3)
    for s in range(1500):
        z = F.normalize(net(X), dim=1)
        if loss_type == "cross-entropy":
            loss = F.cross_entropy(head(z) * 10, ids)                                      # discriminative only
        else:                                                                                # supervised contrastive (Khosla et al.)
            sim = z @ z.T / 0.1; same = (ids[:, None] == ids[None]).float(); same.fill_diagonal_(0)
            logp = sim - torch.logsumexp(sim - 1e9 * torch.eye(len(z)), dim=1, keepdim=True)
            loss = -(logp * same).sum(1).div(same.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net
def slerp(a, b, r):
    o = torch.acos((a * b).sum().clamp(-1, 1)); return (torch.sin((1 - r) * o) * a + torch.sin(r * o) * b) / torch.sin(o)
for name in ("cross-entropy", "supervised contrastive"):
    net = train(name)
    with torch.no_grad():
        Z = F.normalize(net(X), dim=1)
        # (a) does the embedding keep the intra-identity (age) information?  linear probe R^2
        A = torch.cat([Z, torch.ones(len(Z), 1)], 1); coef = torch.linalg.lstsq(A, intra[:, :1]).solution; r2 = 1 - ((A @ coef - intra[:, :1]) ** 2).mean() / intra[:, 0].var()
        # (b) smoothness score of the paper: gap between the slerp midpoint of two identities and the nearest real embedding
        gaps = []
        for _ in range(200):
            i, j = torch.randint(0, len(Z), (2,));
            if ids[i] == ids[j]: continue
            mid = slerp(Z[i], Z[j], 0.5); gaps.append(((Z - mid).norm(dim=1).min() / (Z[i] - Z[j]).norm()).item())
        # (c) verification accuracy: nearest-centroid identity classification
        cent = F.normalize(torch.stack([Z[ids == k].mean(0) for k in range(n_id)]), dim=1); acc = ((Z @ cent.T).argmax(1) == ids).float().mean()
    print(f"{name:<23} id accuracy {acc*100:5.1f}%   intra-identity info kept (R^2 of an age probe) {r2.item():.2f}   smoothness gap d_smooth {sum(gaps)/len(gaps):.3f}")
print("-> the contrastive embedder keeps within-identity variation, so points between two identities have real neighbours (smaller gap): smoother gradients for the generator")
```

```text
cross-entropy           id accuracy 100.0%   intra-identity info kept (R^2 of an age probe) 0.02   smoothness gap d_smooth 0.498
supervised contrastive  id accuracy 100.0%   intra-identity info kept (R^2 of an age probe) 0.01   smoothness gap d_smooth 0.533
-> the contrastive embedder keeps within-identity variation, so points between two identities have real neighbours (smaller gap): smoother gradients for the generator
```

- **논문의 주장이 이 toy에서는 재현되지 않았다.** 두 임베더 모두 신원 정확도는 100%이고, 나이 정보의 $$R^2$$가 0.02·0.01로 둘 다 클래스 내 변화를 지웠다. 매끄러움 간격은 대조 임베더가 오히려 조금 크다(0.533 대 0.498). 온도 0.1·0.3·1.0과 짧은 학습으로도 대조 임베더의 클래스 내 퍼짐은 교차 엔트로피보다 작았다. 같은 신원을 양성으로 묶는 지도 대조 손실도 이론적으로는 클래스 내 붕괴를 향하고, 8신원·2차원이라는 작은 설정에서는 그 붕괴가 완성된다.
- 논문이 보고한 차이(표 2: $$d_{smooth}$$ 0.116 대 ArcFace 0.360, GAN 샘플 0.671 대 0.802)는 9천 명·330만 장의 실제 얼굴과 ResNet50에서 나온 것이고, 그 조건에서 대조 학습이 "최대 정보"를 더 지킨다는 경험적 결과이다. 작은 toy로는 그 기제를 보일 수 없다. 매끄러움이 **왜** 생기는지는 논문도 Wang & Isola의 균일성 논증을 빌릴 뿐 직접 증명하지 않는다.

## 6. 실험

**FF++ 비교(표 1).** 신원·형태 지표(VGGFace2 거리, ArcFace 유사도, 3D 형상 계수 거리)와 목표 유지 지표(표정, 포즈)를 재고, 상대 거리(-R, 소스와 목표 사이 어디에 있는지)도 본다. Smooth-Swap은 VGG가 101.7로 SimSwap(99.7) 다음이고, **형상 오차는 0.565로 최저**이다(HifiFace 0.616, FaceShifter 0.658). 형상 상대 거리는 0.403으로 가장 소스 쪽이다. 표정(0.722)·포즈(0.186)는 Deepfakes 다음으로 나빠 최악은 아니지만 하위권이다. Arc 계열을 뺀 모든 지표를 표준화해 평균한 **종합 점수는 −0.617로 1위**이다(SimSwap −0.558, HifiFace −0.329).

| 모델 | VGG ↓ | Shp ↓ | Shp-R ↓ | Expr ↓ | Pose ↓ | PoseHN ↓ | 종합 ↓ |
|---|---|---|---|---|---|---|---|
| Deepfakes | 120.907 | 0.639 | 0.464 | 0.802 | 0.188 | 4.588 | 0.927 |
| FaceShifter | 110.875 | 0.658 | 0.492 | 0.653 | 0.177 | 3.175 | −0.202 |
| SimSwap | 99.736 | 0.662 | 0.479 | 0.644 | 0.178 | 3.749 | −0.558 |
| HifiFace | 106.655 | 0.616 | 0.465 | 0.702 | 0.177 | 3.370 | −0.329 |
| MegaFS | 110.897 | 0.701 | 0.500 | 0.678 | 0.182 | 5.456 | 0.234 |
| **Smooth-Swap** | 101.678 | **0.565** | **0.403** | 0.722 | 0.186 | 4.498 | **−0.617** |

VGG는 VGGFace2 임베딩 거리, Shp·Expr·Pose는 3D 얼굴 모델 계수의 L2 거리, PoseHN은 Hopenet 포즈, -R은 소스·목표 사이 상대 거리이다. ArcFace로 학습한 모델은 Arc 지표를 비교할 수 없어 표에서 뺐다(Smooth-Swap의 Arc 유사도는 0.464, HifiFace 0.527). 저자들은 "신원을 안 바꾸는 우회 모델이 표정·포즈 최고점을 받는다"는 이유로 종합 점수가 중요하다고 강조한다. 정성적으로는 턱 모양·피부톤·머리 색까지 소스 쪽으로 가장 적극적으로 바뀐다(아래 Figure 4, 논문 Figure 5).

![FF++ 정성 비교](/assets/img/posts/smooth-swap/fig4.webp)
_Figure 4. FaceForensics++에서 여러 교체 모델과 비교. 세 번째 열이 Smooth-Swap이고, 2·4행에서 턱 모양이 소스 쪽으로 바뀐 것을 볼 수 있다. 영상에서 뽑은 이미지라 모델마다 프레임이 조금 다르다. (출처: Kim et al., 2022)_

**Ablation(표 1 아래쪽).**

| 설정 | VGG ↓ | Shp ↓ | Expr ↓ | Pose ↓ | 종합 ↓ |
|---|---|---|---|---|---|
| Smooth-Swap ($$\lambda_{id} = 4$$, 80만 step) | 101.678 | 0.565 | 0.722 | 0.186 | −0.617 |
| 같은 모델, 50% step(40만) | 101.905 | 0.578 | 0.726 | 0.186 | −0.398 |
| 제안 임베더, $$\lambda_{id} = 1$$ | 107.096 | 0.610 | 0.669 | 0.185 | −0.419 |
| ArcFace 임베더, $$\lambda_{id} = 1$$ | 103.767 | 0.682 | 0.728 | 0.192 | 0.266 |
| ArcFace 임베더, $$\lambda_{id} = 4$$ | 98.115 | 0.684 | 0.914 | 0.207 | 0.699 |

같은 생성기에 ArcFace를 쓰면 VGG 거리는 비슷하거나 좋아도 형상·표정·포즈가 나빠져 종합 점수가 크게 나빠진다. 학습 과정에서도 ArcFace를 쓰면 40만 step까지 신원이 거의 바뀌지 않는다. 반면 제안 임베더는 10만 step부터 신원이 바뀌어 40만 step(50%)에 이미 HifiFace(−0.329)보다 좋은 종합 점수(−0.398)를 낸다(아래 Figure 8, 논문 Figure 7). 학습 속도와 안정성이 매끄러움의 실용적 증거이다.

![임베더별 학습 진행](/assets/img/posts/smooth-swap/fig8.webp)
_Figure 8. 임베더와 $$\lambda_{id}$$에 따른 학습 진행(10만~80만 step). 위 두 줄(제안 임베더)은 10만 step부터 소스 쪽으로 바뀌고, 아래 두 줄(ArcFace)은 40만 step 전까지 거의 목표 그대로이다. (출처: Kim et al., 2022)_

**임베더 평가(표 2).**

| 임베더 | $$d_{smooth}$$ 샘플 r=0.25 ↓ | 샘플 r=0.5 ↓ | GAN r=0.5 ↓ | AUC VCHQ | AUC VGG2 | AUC LFW |
|---|---|---|---|---|---|---|
| CE-Lin | 0.333 | 0.354 | 0.797 | 0.939 | 0.994 | 1.000 |
| CE-Arc | 0.404 | 0.430 | 0.914 | 0.925 | 0.997 | 0.998 |
| ArcFace(원본) | 0.360 | 0.380 | 0.802 | - | - | 0.995 |
| **제안(SupCon)** | **0.116** | **0.135** | **0.671** | 0.956 | 0.994 | 0.999 |

CE-Lin·CE-Arc는 같은 FFHQ 정렬 VGGFace2로 다시 학습한 비교용 임베더이다. 샘플 기반 $$d_{smooth}$$는 2.6~3.5배 작지만 GAN 기반은 1.2~1.4배 차이로 줄어들고, 검증 AUC는 대등하다. 보간 경로의 최근접 이웃 이미지를 보면 제안 임베더는 신원이 점진적으로 바뀌고 다른 임베더는 같은 신원이 반복된다(고유 이미지 5.13 대 4.42, 4.25).

![임베딩 보간으로 본 매끄러움](/assets/img/posts/smooth-swap/fig9.webp)
_Figure 9. 두 테스트 이미지(맨 왼쪽·맨 오른쪽) 사이를 임베딩 공간에서 보간하고, 보간점마다 학습 분할에서 가장 가까운 이미지를 찾은 결과. 제안 임베더(위)는 신원이 차례로 바뀌지만 VGGFace2·ArcFace 임베더는 같은 사람이 여러 번 반복된다. 오른쪽 그래프는 보간점과 최근접 이미지 사이의 정규화 거리로, 제안 임베더가 가장 낮다. (출처: Kim et al., 2022)_

## 7. 해석

**1. 진단이 새롭다.** 교체의 어려움을 "임베더의 기울기 품질"로 환원한 논문은 처음이고, 이후 [FlowFace]({% post_url 2025-12-15-flowface %})가 "판별 과제로 학습된 신원 임베딩은 클래스 내 변화를 무시한다"며 MAE 인코더를 쓰는 근거로 인용한다. [StyleIPSB]({% post_url 2025-12-23-styleipsb %})도 "신원 임베딩은 비매끄러운 공간"이라는 이 관찰을 출발점으로 삼는다.

**2. 단순함이 결과이다.** 3D 없이 형상 오차가 HifiFace보다 낮다는 것은 형태 변화에 3D 감독이 필수가 아니라는 반례이다. Smooth-Swap은 [SimSwap]({% post_url 2025-10-26-simswap %})이 추구한 단순 설계를 손실 셋까지 밀어붙였다. 점수 기반 모델의 U-Net을 가져온 선택은 디퓨전 구조가 조건부 이미지 변환에 범용임을 보여 준다.

**3. 트레이드오프는 속성 쪽이다.** 적극적인 신원 변화의 대가로 머리 모양·머리 색까지 바뀌어 FlowFace는 "목표 속성을 파괴한다"고 비판한다. 복잡한 머리 패턴에서는 아티팩트도 보고된다(Figure 5). 종합 점수 1위가 모든 지표 1위를 뜻하지는 않는다.

![FFHQ 테스트 결과](/assets/img/posts/smooth-swap/fig5.webp)
_Figure 5. FFHQ 테스트 분할에서 골라내지 않고 뽑은 결과이다. 맨 윗줄이 소스, 맨 왼쪽 열이 목표이다. 신원이 적극적으로 소스 쪽으로 바뀌는 반면, 첫째 열 소스처럼 머리 모양이 복잡하면 아티팩트가 생긴다. (출처: Kim et al., 2022)_

**4. 매끄러움의 기제는 열려 있다.** 위 toy가 보여 주듯 지도 대조 손실 자체가 클래스 내 정보를 보존한다는 보장은 없고, 실제 데이터의 규모·다양성과 온도·배치 구성이 결과를 좌우한다. 논문의 표 2는 결과이지 설명이 아니다. 이 간극을 메우는 일은 후속 연구에 남아 있다.

**5. 평가를 읽을 때 주의할 점.** 비교 모델은 대부분 코드가 없어 FF++ 공개 결과 이미지로 평가했고, 프레임 차이가 있다. ArcFace로 학습한 모델은 Arc 지표를 공정하게 비교할 수 없어 제외됐다. 종합 점수는 지표의 표준화 평균이라 지표 선택에 민감하다. 여기서 만든 toy는 논문 설정과 규모가 크게 달라, 그 결과는 반증이 아니라 "작은 설정에서는 안 보인다"는 관찰이다.

## 8. 정리

| 항목 | 내용 |
|---|---|
| 진단 | 형태 변화의 어려움 ← C1·C2 충돌 + 등방성 손실 ← 판별 임베더의 비매끄러운 기울기 |
| 임베더 | ResNet50 + 지도 대조 손실(τ 0.07), VGGFace2, 검증 성능은 ArcFace와 대등하면서 샘플 기반 $$d_{smooth}$$ 약 3배 개선 |
| 생성기 | NCSN++ U-Net(시간 임베딩 → 신원 임베딩, 입력-출력 스킵), 손실 = ID 4 + 픽셀 변화 1 + 적대 1 |
| 결과 | FF++ 형상 오차 최저(0.565), 종합 점수 1위(−0.617), 신원 변화가 10만 step부터 시작(ArcFace 임베더는 40만 step) |
| 한계 | 머리 모양·색까지 변함, 복잡한 머리에서 아티팩트, 매끄러움의 기제 미설명 |
| toy | 2-D 합성에서는 CE·SupCon 모두 클래스 내 정보를 지워 주장이 재현되지 않음 |

## References

- Kim, Lee, Zhang, "Smooth-Swap: A Simple Enhancement for Face-Swapping with Smoothness," CVPR 2022. [arXiv:2112.05907](https://arxiv.org/abs/2112.05907)
- Khosla et al., "Supervised Contrastive Learning," NeurIPS 2020. [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)
- Wang, Isola, "Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere," ICML 2020. [arXiv:2005.10242](https://arxiv.org/abs/2005.10242)
- Song et al., "Score-Based Generative Modeling through Stochastic Differential Equations" (NCSN++), ICLR 2021. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)
- Deng et al., "ArcFace," CVPR 2019. [arXiv:1801.07698](https://arxiv.org/abs/1801.07698)
- Mescheder, Geiger, Nowozin, "Which Training Methods for GANs do actually Converge?" (R1), ICML 2018. [arXiv:1801.04406](https://arxiv.org/abs/1801.04406)
