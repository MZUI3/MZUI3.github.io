---
title: "[Face Swapping] StyleIPSB(Identity-Preserving Semantic Basis of StyleGAN for High Fidelity Face Swapping): 모공 수준 세부를 지키는 얼굴 교체"
date: 2025-12-23 14:19:00 +0900
categories: [Generative AI, Face Swapping]
tags: [face-swapping, stylegan, semantic-basis, identity-preserving, 3dmm, hessian, w-plus-subspace, pore-level-detail, cvpr]
description: "StyleIPSB: Identity-Preserving Semantic Basis of StyleGAN for High Fidelity Face Swapping(CVPR 2023) 논문 리뷰. 속성 변화를 신원 손실로 나눈 메트릭의 헤시안으로 신원 보존 의미 기저를 만들고, 3DMM 매핑·잔차 속성 전이·마스크 특징 변환의 3단계로 얼굴을 교체하는 방법과 FaceForensics++·CelebA-HQ 수치를 그림과 함께 정리하고, 작은 실험으로 신원 인식 기저와 PCA형 기저의 차이를 확인한다."
math: true
---

> - **논문**: StyleIPSB: Identity-Preserving Semantic Basis of StyleGAN for High Fidelity Face Swapping
> - **저자**: Diqiong Jiang, Dan Song, Ruofeng Tong, Min Tang (Zhejiang University, Tianjin University)
> - **학회**: CVPR 2023 · [코드](https://github.com/a686432/StyleIPSB)
{: .prompt-tip }

> StyleGAN을 디코더로 쓰면 모공 수준 세부가 가능해야 하는데, [MegaFS]({% post_url 2025-11-02-megafs %})·[FSLSD]({% post_url 2025-11-15-fslsd %}) 같은 방법의 결과는 흐리고, 어려운 경우에는 신원이 밀린다(Figure 1). **StyleIPSB**의 진단은 둘이다. 흐림은 인코더가 회귀한 스타일 코드가 $$\mathcal{W}+$$ 공간 밖으로 나가기 때문이다. 신원 이동은 신원 임베딩이 비매끄러운 공간이라([Smooth-Swap]({% post_url 2025-12-09-smooth-swap %})) 신원을 보존하는 최적화 방향을 찾기 어렵기 때문이다. 해법은 회귀를 **신원 보존 의미 기저(StyleIPSB)**로 제약하는 것이다. 기저는 $$\mathcal{W}+$$의 선형 부분 공간이라 그 안의 코드는 선명하게 렌더링되고, 좌표를 바꿔도 신원이 유지되며, 다양한 포즈·표정·조명을 표현한다. 3DMM이 잡는 큰 의미 변화를 기저 좌표로 번역하는 매핑망이 둘을 잇는다.

![기존 방법과의 비교](/assets/img/posts/styleipsb/fig1.webp)
_Figure 1. 목표·소스와 MegaFS, FSLSD, StyleIPSB의 교체 결과. 오른쪽 위 확대 영역에서 MegaFS·FSLSD는 피부가 매끈하게 뭉개지지만 StyleIPSB는 모공과 주름 같은 세부를 유지한다. (출처: Jiang et al., 2023)_

## 1. StyleIPSB 구성

기저가 만족해야 할 세 조건은 **$$\mathcal{W}+$$ 부분 공간**, **신원 보존**, **표현력**이다. GANSpace·SeFa는 신원을 고려하지 않고, InterFaceGAN은 분류기에 묶여 다양한 표정·조명을 못 다루며, GIF는 $$\mathcal{W}+$$ 밖으로 나가 왜곡된다(표 1).

두 스타일 코드 $$w_1, w_2$$의 거리는 3DMM 피팅 네트워크 $$M$$(DECA)로 구한 포즈·표정·조명 파라미터 차이를 신원 손실로 나눈 값으로 정의한다.

$$
D_p(w_1, w_2) = \frac{\lVert M(G(w_1))_p - M(G(w_2))_p \rVert^2}{L_{id}(G(w_1), G(w_2))}, \qquad L_{id} = 1 - \cos(ID(I_1), ID(I_2))
$$

표정 $$D_e$$, 조명 $$D_i$$도 같다. 속성 차이가 크고 신원 변화가 작을수록 커지는 메트릭이므로, 이 메트릭이 가장 빨리 변하는 방향이 원하는 기저이다. 이미지 다양체의 국소 거리를 2차 근사한 **헤시안** $$D^2(w_0, w_0 + \delta w) \approx \delta w^\top H(w_0)\delta w$$를 분해해 상위 $$m$$개 고유벡터를 취한다. StyleGAN의 층별 의미에 따라 포즈 기저는 앞 3층, 표정은 4~10층, 조명은 11층 이후에서 만든다. $$w_0$$를 100번 샘플해 평균한 뒤 Gram-Schmidt로 직교화해 $$V = [V_p, V_e, V_i]$$를 얻는다.

## 2. 3단계 교체

![StyleIPSB 전체 구조](/assets/img/posts/styleipsb/fig2.webp)
_Figure 2. 아래 왼쪽: 헤시안 분해로 기저 $$V$$를 만드는 과정. 위: 1단계 3DMM-StyleGAN 매핑. 아래 가운데: 2단계 DAT-MLP의 세부 속성 전이. 아래 오른쪽: 3단계 VGG 특징을 섞는 블렌딩. (출처: Jiang et al., 2023)_

**1단계: 3DMM-StyleGAN 매핑.** 소스·목표의 3DMM 파라미터 $$\alpha_s, \alpha_t$$를 6층 MLP 세 개가 포즈·표정·조명의 기저 좌표 $$\beta_{s \to t}$$로 바꾸고, StyleGAN 인코더가 만든 소스 코드에 더한다: $$w_{s \to t} = w_s + \beta_{s \to t} V$$. 손실은 신원 $$L_{id}$$와 속성 $$L_{attr}$$이다. 속성 손실은 전이 결과의 3D 기하가 목표 표정·포즈와 같은지 보는 메시 L2에, 같은 형상·알베도로 렌더링한 이미지의 L1을 더해 구한다. 형상 파라미터는 소스 것으로 고정해 속성 차이만 비교한다.

**2단계: 세부 속성 전이.** 3DMM이 못 잡는 세부 속성(머리카락 등)을 옮기는 단계이다. DAT-MLP가 목표 코드 $$w_t$$와 $$w_{s \to t}$$에서 $$\lambda \in [0,1]^{18 \times 512}$$를 회귀해 $$w'_{s \to t} = \lambda w_{s \to t} + (1 - \lambda) w_t$$로 섞는다. 두 코드의 속성이 가까우므로 그 사이의 상자는 대부분 $$\mathcal{W}+$$ 부분 공간 안에 있어 세부가 유지된다고 본다. 손실로는 신원 손실, 목표와의 지각 손실, 속성 손실을 더해 쓴다.

**3단계: 블렌딩.** VGGFace 특징을 StyleGAN 특징에 **마스크 공간 특징 변환(MSFT)**으로 섞는다. 가우시안 블러한 얼굴 마스크 안에는 StyleGAN 특징을, 밖에는 VGG 특징과 섞은 것을 쓴다. 배경 손실 $$\lVert M \odot (I_r - I_t) \rVert$$과 지각 손실로 학습한다. 세 단계를 따로 사전학습한 뒤 함께 학습한다.

| 항목 | 값 |
|---|---|
| 학습 데이터 | FFHQ 7만 장(1024×1024) |
| 평가 데이터 | CelebAMask-HQ(ablation: 무작위 1만 쌍, Table 4: RAFS를 따라 10만 장), FaceForensics++(885명) |
| 3DMM 피팅 | DECA. 학습의 신원 임베딩은 ArcFace, 평가에는 CosFace와 D3FR |
| 인코더 | 사전학습된 StyleGAN 인코더(e4e)로 $$w_s$$, $$w_t$$ 추출 |
| 매핑망·DAT-MLP | 각각 6층 MLP(매핑망은 포즈·표정·조명별 3개), $$\lambda$$는 sigmoid로 $$[0, 1]$$ |
| 기저 | 포즈 1~3층, 표정 4~10층, 조명 11층 이후, $$w_0$$ 100개 평균 후 Gram-Schmidt |
| Optimizer | Adam, weight decay 5e-5, batch 2 |
| 학습률 | 단계별 사전학습 2e-4, 마지막 공동 학습 2e-5 |
| 하드웨어 | GTX 3090(논문 표기) 1장, PyTorch |

## 3. 코드로 보기: 신원 인식 기저 대 PCA형 기저

12차원 toy 잠재 공간에 숨겨진 선형 포즈 맵과 신원 맵을 둔다(두 축은 신원 중립). 비교 대상은 포즈 변화량을 신원 변화량으로 나눈 메트릭이 가장 빨리 커지는 방향을 일반화 고유문제로 구한 기저, 포즈 변화만 최대화하는 PCA형 기저, 무작위 방향이다. 각각 1단위 움직여 포즈 변화와 신원 손실을 비교하고, 목표 3DMM 포즈를 기저 좌표로 회귀해 전이한다.

```python
import numpy as np
rng = np.random.default_rng(0)
# a toy latent space w in R^12: a (hidden) linear map gives the 3DMM attribute (pose) and another gives the identity embedding
D = 12
A_pose = rng.standard_normal((2, D)); A_id = rng.standard_normal((4, D))
A_id[:, :2] = 0.0                                              # make the first two latent axes identity-neutral so a clean solution exists
def pose(w): return A_pose @ w
def id_loss(w1, w2): a, b = A_id @ w1, A_id @ w2; return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
w0 = rng.standard_normal(D)
# StyleIPSB metric D_p = ||pose change||^2 / L_id. Near w0 both numerator and denominator are quadratic forms in dw, so the
# directions along which D_p grows fastest are the generalised eigenvectors of (A_pose^T A_pose) w.r.t. (A_id^T A_id + eps I):
# maximal pose change per unit identity change. (The paper takes the Hessian of the metric; this is its quadratic-form equivalent.)
from scipy.linalg import eigh
Hp = A_pose.T @ A_pose; Hid = A_id.T @ A_id + 1e-2 * np.eye(D)
vals, vecs = eigh(Hp, Hid); basis = vecs[:, ::-1][:, :2]
# compare with plain PCA-style directions (largest pose change regardless of identity) and random directions
U, S, Vt = np.linalg.svd(A_pose); pca_dirs = Vt[:2].T
def evaluate(dirs, name):
    step = 1.0; dp, di = [], []
    for k in range(dirs.shape[1]):
        w1 = w0 + step * dirs[:, k] / np.linalg.norm(dirs[:, k]); dp.append(np.linalg.norm(pose(w1) - pose(w0))); di.append(id_loss(w0, w1))
    print(f"  {name:<34} pose change {np.mean(dp):.2f}   identity loss {np.mean(di):.3f}")
print("moving 1 unit along two basis directions from a random w0:")
evaluate(basis, "StyleIPSB (identity-aware Hessian)"); evaluate(pca_dirs, "largest pose change only (PCA-like)"); evaluate(rng.standard_normal((D, 2)), "random directions")
# the 3DMM-StyleGAN mapping: regress basis coordinates beta from 3DMM parameters, then w_{s->t} = w_s + beta V
target_pose = pose(rng.standard_normal(D)); Bp = basis
beta = np.linalg.lstsq(A_pose @ Bp, target_pose - pose(w0), rcond=None)[0]; w_st = w0 + Bp @ beta
print(f"\nmapping 3DMM pose -> basis coordinates: residual pose error {np.linalg.norm(pose(w_st) - target_pose):.3f}, identity loss of the transferred code {id_loss(w0, w_st):.3f}")
print("-> constrained to the basis, the code stays in a W+ subspace the generator renders sharply, and the pose moves without touching identity")
```

```text
moving 1 unit along two basis directions from a random w0:
  StyleIPSB (identity-aware Hessian) pose change 2.41   identity loss 0.000
  largest pose change only (PCA-like) pose change 2.92   identity loss 0.018
  random directions                  pose change 1.48   identity loss 0.005

mapping 3DMM pose -> basis coordinates: residual pose error 0.000, identity loss of the transferred code 0.000
-> constrained to the basis, the code stays in a W+ subspace the generator renders sharply, and the pose moves without touching identity
```

- PCA형 방향은 포즈를 2.92 바꾸지만 신원 손실 0.018을 내고, 신원 인식 기저는 포즈를 2.41 바꾸면서 신원 손실이 0.000이다. 메트릭의 분모(신원 손실)가 기저를 신원 중립 부분 공간 쪽으로 돌리기 때문이다. 논문 Figure 5에서 StyleIPSB가 포즈 편집 시 GANSpace보다 신원 손실이 작고 지도 학습인 InterFaceGAN과 대등한 결과를 내는 것도 같은 원리이다. 무작위 방향은 포즈도 신원도 어중간하다.
- 목표 포즈를 기저 좌표로 회귀하면 포즈 오차 0, 신원 손실 0이다. 기저에 갇힌 코드는 신원을 건드리지 않고 속성만 옮긴다. 논문의 표 2(기저 있음: FID 26.1 → 22.2, 표정 3.73 → 3.37, ID 유사도 0.65 → 0.67)가 실제 모델에서 이 성질에 대응하는 결과이다. 이 toy의 "헤시안"을 두 2차 형식의 일반화 고유문제로 바꾼 것은 메트릭이 비율이라 $$\delta w = 0$$ 근방의 유한차분 헤시안이 불안정했기 때문이다.

## 4. 실험

**기저의 성질.** StyleIPSB는 pitch·yaw 회전, 색·방향·세기가 다른 조명, 입·눈 개폐, 안구 방향, 눈썹 올리기를 표현한다(Figure 4). 포즈 편집 시 yaw 각도 대비 신원 손실(Figure 5)은 비지도 GANSpace보다 낮고 지도 InterFaceGAN과 대등하다. 메트릭에 신원 손실을 넣지 않으면 나빠진다. 표정(미소) 편집에서 다른 방법은 얼굴 형태가 변형되지만 StyleIPSB는 유지한다(Figure 6). FLAME 3DMM 파라미터로 생성 이미지의 속성을 제어하는 예(Figure 7)로 3DMM과 호환된다는 것을 보인다.

![기저 좌표로 속성 편집](/assets/img/posts/styleipsb/fig4.webp)
_Figure 4. 기저 좌표를 바꿔 속성을 편집한 결과. 위 줄은 포즈·조명 기저, 아래 줄은 표정 기저를 움직인 것이다. 포즈, 조명, 눈·입 모양이 바뀌어도 같은 사람으로 보인다. (출처: Jiang et al., 2023)_

![포즈 편집 시 신원 손실](/assets/img/posts/styleipsb/fig5.webp)
_Figure 5. yaw 각도를 바꿀 때의 신원 손실. GANSpace(파랑)는 각도가 커질수록 신원 손실이 가장 빨리 커지고, 신원 손실을 메트릭에 넣은 StyleIPSB(빨강)는 InterFaceGAN(주황)과 비슷하거나 낮다. 메트릭에서 신원 손실을 뺀 경우(초록)는 그 사이이다. (출처: Jiang et al., 2023)_

![미소 편집 비교](/assets/img/posts/styleipsb/fig6.webp)
_Figure 6. 미소를 줄여 가는 표정 편집. GANSpace와 InterFaceGAN은 표정을 바꾸는 동안 얼굴형까지 변하지만, StyleIPSB(Ours)는 얼굴형을 유지한다. (출처: Jiang et al., 2023)_

**Ablation(1단계, Table 2).** 기저 없이 매핑망이 $$w_{s \to t}$$를 직접 회귀하면 모공 수준 세부가 사라진다(Figure 8). CelebAMask-HQ 1만 쌍으로 잰 수치이다.

| 1단계 | FID ↓ | 표정 오차 ↓ | 포즈 오차 ↓ | ID 유사도 ↑ |
|---|---|---|---|---|
| 기저 없음 | 26.06 | 3.73 | **0.074** | 0.65 |
| **기저 사용** | **22.15** | **3.37** | 0.078 | **0.67** |

포즈만 기저가 없는 쪽이 조금 낫고 나머지는 기저를 쓴 쪽이 좋다.

![기저 유무 ablation](/assets/img/posts/styleipsb/fig8.webp)
_Figure 8. 1단계 ablation. 기저 없이 $$w_{s \to t}$$를 직접 회귀하면(No basis) 피부가 뭉개지고 흐려지지만, 기저 좌표를 회귀하면(With basis) 모공 수준 세부가 남는다. (출처: Jiang et al., 2023)_

**교체 비교.** 저자들은 Figure 1에서 MegaFS와 FSLSD보다 모공 수준 세부와 신원 보존이 좋다고 주장한다. FaceForensics++ 정량 비교(Table 3)는 다음과 같다. ID 검색은 885명 중 소스와 top-1로 맞는 비율이다.

| FaceForensics++ | ID 검색(%) ↑ | 표정 오차 ↓ | 포즈 오차 ↓ |
|---|---|---|---|
| FaceSwap | 72.69 | 2.89 | 2.58 |
| Deepfakes | 88.39 | 3.33 | 4.64 |
| FaceShifter | 90.68 | 2.82 | 2.55 |
| MegaFS | 90.83 | 2.92 | 2.64 |
| FSLSD | 90.05 | 2.79 | **2.46** |
| **StyleIPSB** | **95.05** | **2.23** | 3.58 |

CelebA-HQ(Table 4, 교체 이미지 10만 장)에서는 StyleGAN 기반 방법과 비교한다.

| CelebA-HQ | FID ↓ | 표정 오차 ↓ | 포즈 오차 ↓ | ID 유사도 ↑ |
|---|---|---|---|---|
| MegaFS | 22.03 | 2.85 | **0.043** | 0.4837 |
| RAFS | 13.25 | 3.15 | − | 0.5232 |
| FSLSD | 10.01 | 2.99 | 0.053 | 0.4761 |
| **StyleIPSB** | **9.37** | **2.75** | 0.078 | **0.5378** |

신원·표정·화질은 모두 가장 좋고 포즈만 가장 나쁘다. 저자들은 포즈 기저가 yaw와 pitch 두 방향뿐이라 정확한 포즈를 표현하기 어렵기 때문으로 보고, 오차가 몇 도 수준이라 눈으로는 정확해 보인다고 덧붙인다. 사용자 연구는 없다.

![어려운 조건에서의 비교](/assets/img/posts/styleipsb/fig9.webp)
_Figure 9. 과장된 표정, 큰 포즈, 가림, 유화 같은 어려운 조건에서 FSLSD, MegaFS와 비교한 결과. StyleIPSB(Ours)는 표정과 포즈를 따라가면서 소스의 신원과 피부 세부를 유지한다. (출처: Jiang et al., 2023)_

## 5. 해석

**1. "선명함 = 부분 공간 안에 있기"라는 진단이 유용하다.** 역변환·회귀가 $$\mathcal{W}+$$ 밖으로 나가면 StyleGAN은 흐릿하거나 왜곡된 이미지를 내므로, 편집을 생성기가 아는 부분 공간으로 제한하는 것이 세부 보존의 조건이다. MegaFS·FSLSD가 코드를 자유롭게 조합해 흐려진 것과 대비되고, GAN 역변환 연구의 "분포 안 편집"(e4e)과는 문제의식이 같다.

**2. 신원 보존을 메트릭의 분모로 넣은 설계.** 속성 변화를 신원 변화로 나눈 비율의 헤시안이라는 발상은 GANSpace의 PCA(변화량만), InterFaceGAN의 분류 경계(라벨 필요)와 달리 비지도이면서 신원을 명시한다. 위 toy의 2.41/0.000 대 2.92/0.018이 그 차이이다. [FSLSD]({% post_url 2025-11-15-fslsd %})의 구조 전이 방향이 신원을 건드릴 수 있다는 문제를 기저 수준에서 해결한 셈이다.

**3. 3DMM과 StyleGAN의 다리.** StyleRig(생성 이미지만), PIE(느린 최적화), GIF(아티팩트)와 달리 매핑망 하나로 실제 이미지의 포즈·표정·조명을 3DMM 파라미터로 제어하고, 세부 속성은 DAT-MLP가 보충한다. [FaceInpainter]({% post_url 2025-10-29-faceinpainter %})가 3DMM 코드를 StyleGAN에 직접 넣은 것보다 분리가 명시적이다.

**4. 한계는 3DMM과 소스 지향 구조이다.** 3DMM이 잡는 포즈·표정·조명 외의 변화(가림, 머리 모양 변화)는 2단계 혼합에 의존한다. 소스를 목표 속성으로 "재연기"한 뒤 배경을 섞는 구조라 [FSGAN]({% post_url 2025-10-07-fsgan %})류의 얼굴 형태 문제(목표 윤곽과의 불일치)를 블렌딩이 떠안는다. 기저는 StyleGAN 하나, 층 분할 하나에 묶여 있다. 논문이 직접 꼽은 한계(Figure 10)는 셋이다. 가림 처리가 마스크에 묶여 있고, 소스 이미지의 안경을 지우지 못하며, 복잡한 조명에서 빛과 그림자를 완전히 복원하지 못한다.

![한계 사례](/assets/img/posts/styleipsb/fig10.webp)
_Figure 10. 논문이 꼽은 한계. 머리카락 같은 가림은 얼굴 마스크에 묶여 처리가 제한되고, 소스의 선글라스가 그대로 옮겨지며, 복잡한 조명의 빛과 그림자가 결과에 재현되지 않는다. (출처: Jiang et al., 2023)_

**5. 평가를 읽을 때 주의할 점.** 교체의 정량 비교는 FaceForensics++·CelebA-HQ 두 표뿐이고 사용자 연구는 없다. 두 표 모두에서 포즈 오차는 대부분의 비교 방법보다 크다(FaceForensics++에서는 Deepfakes만 더 큼). 기저 구성의 $$w_0$$ 100개 평균·직교화가 비선형 다양체에서 얼마나 안정적인지는 논의되지 않았다. 위 toy는 선형 잠재 공간이라 헤시안 근사의 어려움(비율 메트릭)을 일반화 고유문제로 우회했고, 실제 StyleGAN 다양체의 곡률은 반영하지 않는다.

## 6. 정리

| 항목 | 내용 |
|---|---|
| 진단 | 흐림 = 회귀 코드가 $$\mathcal{W}+$$ 밖, 신원 이동 = 비매끄러운 신원 공간에서 방향 찾기 실패 |
| StyleIPSB | 속성 변화/신원 손실 메트릭의 헤시안 상위 고유벡터, 포즈(1~3층)·표정(4~10)·조명(11~18) 기저, 100개 $$w_0$$ 평균 + 직교화 |
| 1단계 | 3DMM 파라미터 → MLP → 기저 좌표 $$\beta$$, $$w_{s \to t} = w_s + \beta V$$, 신원 + 메시·렌더 속성 손실 |
| 2단계 | DAT-MLP의 $$\lambda$$로 $$w_{s \to t}$$와 $$w_t$$ 혼합(세부 속성) |
| 3단계 | 마스크 공간 특징 변환으로 VGGFace 배경 특징과 StyleGAN 특징 혼합 |
| 결과 | 기저로 FID 26.1 → 22.2, 포즈 편집 시 신원 손실 GANSpace보다 작음, 모공 수준 세부 유지 |
| 한계 | 3DMM 속성에 한정, 소스 지향 블렌딩의 형태 문제, 포즈 오차가 대부분의 비교 방법보다 큼 |

## References

- Jiang, Song, Tong, Tang, "StyleIPSB: Identity-Preserving Semantic Basis of StyleGAN for High Fidelity Face Swapping," CVPR 2023. [DOI:10.1109/CVPR52729.2023.00042](https://doi.org/10.1109/CVPR52729.2023.00042)
- Härkönen, Hertzmann, Lehtinen, Paris, "GANSpace: Discovering Interpretable GAN Controls," NeurIPS 2020. [arXiv:2004.02546](https://arxiv.org/abs/2004.02546)
- Shen, Gu, Tang, Zhou, "Interpreting the Latent Space of GANs for Semantic Face Editing" (InterFaceGAN), CVPR 2020. [arXiv:1907.10786](https://arxiv.org/abs/1907.10786)
- Tewari et al., "StyleRig: Rigging StyleGAN for 3D Control over Portrait Images," CVPR 2020. [arXiv:2004.00121](https://arxiv.org/abs/2004.00121)
- Feng, Feng, Black, Bolkart, "Learning an Animatable Detailed 3D Face Model from In-The-Wild Images" (DECA), SIGGRAPH 2021. [arXiv:2012.04012](https://arxiv.org/abs/2012.04012)
- Tov et al., "Designing an Encoder for StyleGAN Image Manipulation" (e4e), SIGGRAPH 2021. [arXiv:2102.02766](https://arxiv.org/abs/2102.02766)
