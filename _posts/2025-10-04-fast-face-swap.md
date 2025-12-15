---
title: "[Face Swapping] Fast Face-swap(Fast Face-swap Using Convolutional Neural Networks): 얼굴 교체를 스타일 전이로 보고 다중 이미지 스타일 손실로 풀기"
date: 2025-10-04 22:34:00 +0900
categories: [Generative AI, Face Swapping]
tags: [face-swapping, style-transfer, multi-image-style-loss, patch-loss, lighting-loss, cagenet, korshunova, iccv]
description: "Fast Face-swap Using Convolutional Neural Networks(Korshunova et al., ICCV 2017) 논문 리뷰. 얼굴 교체를 「입력의 포즈·표정은 콘텐츠, 목표 인물의 신원은 스타일」로 정의하고, 같은 위치의 패치를 여러 스타일 이미지에서 찾는 다중 이미지 스타일 손실과 조명 네트워크 손실로 순전파 변환망을 학습해 준실시간 교체(CageNet, SwiftNet)를 만든 과정을 그림·학습 설정·속도와 함께 정리한다. 작은 실험으로 다중 이미지 손실의 필요성을 확인한다."
math: true
---

> - **논문**: Fast Face-swap Using Convolutional Neural Networks
> - **저자**: Iryna Korshunova, Wenzhe Shi, Joni Dambre, Lucas Theis (Twitter, IDLab Ghent University)
> - **학회**: ICCV 2017 · [arXiv:1611.09577](https://arxiv.org/abs/1611.09577)
{: .prompt-tip }

> [Bitouk 등]({% post_url 2025-06-01-face-swapping-2008 %})의 교체는 출력 신원을 고를 수 없고 입력의 표정이 사라졌다. 영상용 방법(Dale 등)은 두 사람의 비슷한 연기 영상이 필요했고, Suwajanakorn 등의 3D 재구성은 수백 장이 필요했다. **Fast Face-swap Using Convolutional Neural Networks**는 문제를 다르게 정의한다. 한 장의 입력에서 인물 A의 신원을 B로 바꾸되 **포즈, 표정, 시선, 머리, 조명은 그대로** 두는 문제로 보고, 이를 [Perceptual Losses]({% post_url 2025-10-01-perceptual-losses %})의 순전파 스타일 전이로 푼다. 입력의 포즈·표정이 콘텐츠, B의 신원이 스타일이다. Gram 행렬은 공간 배치를 못 담아 사진에 쓰면 왜곡이 생기므로, Li & Wand의 패치 손실을 여러 스타일 이미지로 확장한 것이 이 논문의 중심이다.

## 1. 시스템

![전체 파이프라인](/assets/img/posts/fast-face-swap/fig2.webp)
_Figure 2. 입력 → 랜드마크 기반 정렬 → 변환 네트워크 → 정렬 되돌리기 → 피부 분할 마스크로 원본에 붙이기. 위 줄은 정렬에 쓰는 랜드마크와 붙이기에 쓰는 마스크이다. (출처: Korshunova et al., 2017)_

위 Figure 2처럼 입력 얼굴을 68개 랜드마크(dlib)로 정면 기준 얼굴에 아핀 정렬하고 변환 네트워크 $$f_W$$로 바꾼다. 그 뒤 정렬을 되돌리고, 분할 마스크(피부 영역)를 써서 OpenCV의 seamless cloning으로 원본에 붙인다. 변환 네트워크는 Ulyanov 등의 다중 스케일 구조(128·64·32·16·8 해상도 가지를 최근접 업샘플과 채널 연결로 합침)이다. 128×128에서 100만 파라미터이고, 256×256은 가지를 하나 더 붙인 뒤 나머지를 고정한 채 학습한다. 스타일 이미지 집합 $$Y = \{y_1, \dots, y_N\}$$은 **학습 때만** 쓰이므로 추론은 순전파 한 번이다.

![변환 네트워크 구조](/assets/img/posts/fast-face-swap/fig3.webp)
_Figure 3. 128×128용 변환 네트워크. 입력을 8×8부터 128×128까지 다섯 해상도로 줄여 각각 block에 넣고, 작은 해상도 가지부터 업샘플해 다음 가지와 채널 방향으로 이어 붙인다. block은 3×3, 3×3, 1×1 합성곱 세 개로 이루어진다. (출처: Korshunova et al., 2017)_

## 2. 손실

**콘텐츠**: VGG-19 relu4_2 특징의 정규화된 L2를 쓴다.

**스타일(다중 이미지 패치 손실)**: 층 $$l$$의 특징에서 $$k \times k$$ 패치를 모든 위치에서 뽑고, 출력의 $$i$$번째 패치를 **같은 위치 $$i$$의** 스타일 패치 중 가장 가까운 것과 코사인 거리로 비교한다.

$$
\mathcal{L}_{\text{style}} = \frac{1}{M}\sum_{i=1}^{M} d_c\big(\Psi_i(\Phi_l(\hat x)),\, \Psi_i(\Phi_l(y_{NN(i)}))\big), \qquad NN(i) = \arg\min_{j \le N_{best}} d_c(\cdot)
$$

Li & Wand는 한 장의 스타일 이미지에서 모든 위치를 뒤졌지만, 여기서는 위치를 고정하고 이미지들 사이에서 찾는다. 스타일 이미지를 입력과 랜드마크 거리가 가까운 순으로 정렬해 상위 $$N_{best} = 16$$장만 쓰면 더 좋았다. 학습 이미지마다 비슷한 포즈·표정의 스타일 집합이 맞춤으로 주어지는 셈이다. 논문은 이를 두고 하나의 참조점이 아니라 **신원 다양체**를 근사한다고 표현한다. 패치 크기는 $$k = 1$$, 층은 relu3_1과 relu4_1이다.

**조명**: VGG 손실만으로는 입력의 조명이 보존되지 않는다. 물체 분류용 VGG는 조명에 둔감하기 때문이다. 그래서 Extended Yale B(9포즈 × 64조명)로 **샴 네트워크**를 학습해 같은 포즈에서 조명이 같으면 가깝고 다르면 멀도록 만든 뒤, 그 마지막 층 특징 $$\Gamma$$의 L2를 휘도 이미지에 대한 조명 손실로 쓴다. 가중치를 $$\beta = 10^{-22}$$라는 극단적인 값으로 둔 것은 특징 스케일을 맞추기 위해서이다.

조명 네트워크는 3×3 합성곱(8채널, ReLU) 6개 사이에 2×2 max pooling 2개를 끼우고 16유닛 FC로 끝나는 작은 구조이다. 입력은 모두 변환 네트워크와 같은 기준 얼굴에 정렬한다. 손실은 출력과 입력의 휘도(단일 채널) 이미지로 계산한다.

![조명 네트워크](/assets/img/posts/fast-face-swap/fig4.webp)
_Figure 4. 샴 구조의 조명 네트워크. 두 입력이 같은 가중치의 합성곱·max pooling 층을 거쳐 16차원 특징 $$\Gamma$$가 된다. 포즈와 조명이 같은 A·B는 신원이 달라도 가깝게, 조명만 다른 A·C는 멀게 학습한다. (출처: Korshunova et al., 2017)_

**총변동**: Johnson 등과 같이 공간 평활화에 쓴다. 총 손실은 $$\mathcal{L}_c + \alpha \mathcal{L}_s + \beta \mathcal{L}_{light} + \gamma \mathcal{L}_{TV}$$이다($$\gamma = 0.3$$). $$\alpha$$는 가장 중요한 하이퍼파라미터였고, 0에서 20까지 서서히 올린다.

## 3. 코드로 보기: 같은 위치 다중 이미지 매칭과 조명 손실

고정 무작위 합성곱 2층을 "VGG"로 삼고, 신원 B의 사진 60장(줄무늬 질감 + 포즈별로 이동한 blob)을 스타일 집합으로 둔다. 신원 A의 사진 한 장으로 같은 위치 최근접 코사인 거리를 $$N_{best}$$별로 재고, 한 장에서 모든 위치를 뒤지는 Li & Wand 방식과 비교한다. 측면광을 더했을 때 VGG류 특징과 조명 특징의 상대 변화도 비교한다.

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
# a fixed random "VGG": 2 conv layers; a target identity has an appearance pattern plus per-photo pose/expression variation
conv = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(8, 16, 3, padding=1), torch.nn.ReLU()).eval()
for p in conv.parameters(): p.requires_grad_(False)
yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
def face(identity_freq, pose):                           # a stripe texture (identity) over a shifted blob (pose/expression)
    return torch.exp(-((xx - pose) ** 2 + yy ** 2) * 4) + 0.3 * torch.sin(identity_freq * (xx + pose))
style_set = torch.stack([face(9.0, p) for p in torch.linspace(-0.5, 0.5, 60)])[:, None]      # 60 photos of identity B
content = face(5.0, 0.12)[None, None]                                                        # one photo of identity A
feats = conv(style_set); fc = conv(content)
def patch_style_loss(fx, fy_set, nbest):
    # for every spatial location, cosine distance to the best-matching style image AT THE SAME LOCATION (k = 1 patches)
    fx_n = F.normalize(fx, dim=1); fy_n = F.normalize(fy_set, dim=1)
    cos = (fx_n * fy_n).sum(1)                           # [N, H, W]
    return (1 - cos.max(0).values).mean().item() if nbest is None else (1 - cos[:nbest].max(0).values).mean().item()
# style images sorted by landmark (here: pose) distance to the content, as the paper does before taking the N_best
order = torch.argsort((torch.linspace(-0.5, 0.5, 60) - 0.12).abs()); feats_sorted = feats[order]
print("multi-image style loss: mean cosine distance of the content features to the best same-location match")
for nb in (1, 4, 16, 60):
    print(f"  N_best = {nb:>2} style images: {patch_style_loss(fc, feats_sorted, nb):.4f}")
# Li & Wand: a single style image, but search over all locations of that one image
fy = F.normalize(feats_sorted[:1], dim=1).flatten(2)[0]; fxn = F.normalize(fc, dim=1).flatten(2)[0]
print(f"  single image, best match over ALL locations (Li & Wand): {(1 - (fxn.T @ fy).max(1).values).mean().item():.4f}")
print("-> many style images at the same location approximate the identity manifold; one image needs a spatial search that can copy layout")
# lighting: does a VGG-like feature react less to a smooth illumination gradient than a dedicated lighting feature?
lit = content * (1 + 0.6 * xx)                           # side light
vgg_rel = (conv(lit) - fc).norm().item() / fc.norm().item()
light_feat = lambda img: torch.stack([img.mean(), (img * xx).mean(), (img * yy).mean()])      # a 3-number 'lighting network'
light_rel = (light_feat(lit) - light_feat(content)).norm().item() / light_feat(content).norm().item()
print(f"\nside light added: relative change of the VGG-like features {vgg_rel:.3f}, of the lighting features {light_rel:.3f}")
print("-> with random weights the VGG-like features react more than the lighting features, so this toy does not reproduce the paper's claim")
```

```text
multi-image style loss: mean cosine distance of the content features to the best same-location match
  N_best =  1 style images: 0.1327
  N_best =  4 style images: 0.1130
  N_best = 16 style images: 0.0430
  N_best = 60 style images: 0.0036
  single image, best match over ALL locations (Li & Wand): 0.0056
-> many style images at the same location approximate the identity manifold; one image needs a spatial search that can copy layout

side light added: relative change of the VGG-like features 0.181, of the lighting features 0.036
-> with random weights the VGG-like features react more than the lighting features, so this toy does not reproduce the paper's claim
```

- $$N_{best}$$가 1에서 60으로 늘면 같은 위치 최근접 거리가 0.133에서 0.004로 줄어든다. 한 장으로는 포즈가 맞는 패치가 없지만 여러 장이면 위치마다 맞는 것이 있다는 뜻이다. 논문이 포즈 순으로 정렬해 상위 16장을 쓰는 이유가 여기에 있다. 한 장에서 모든 위치를 뒤지는 방식도 0.006으로 낮지만, **다른 위치의 패치**를 가져오기 때문에 얼굴 배치를 망칠 수 있다.
- 측면광을 더하면 VGG류 특징은 18%, 조명 전용 특징은 4% 바뀌었다. 논문의 예상과 반대이다. 이 toy의 "조명 특징"은 밝기의 1차 모멘트라 논문의 샴 네트워크와 다르고, 분류용 특징이 조명을 잘 못 본다는 경향도 나타나지 않았다. 실제로 이 toy에서는 무작위 합성곱이 조명에 더 민감하게 나왔다. 논문의 주장(VGG는 조명에 둔감)은 ImageNet 학습으로 생기는 불변성에 관한 것이라 무작위 가중치로는 재현되지 않는다. 결과는 그대로 싣는다.

## 4. 실험

**CageNet·SwiftNet.** 이 논문에는 정량 지표가 없다. 학습 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 스타일 이미지 | 인터넷에서 모은 니콜라스 케이지 사진 약 60장, 좌우 반전으로 두 배 |
| 콘텐츠 이미지 | CelebA (20만 장 이상) |
| 1단계 | 128×128, Adam, 1만 반복, 배치 16, lr 0.001 → 0.0001 (수동 스케줄), orthogonal 초기화 |
| 1단계 시간 | Tesla M40 1장 2.5시간 (Theano + Lasagne) |
| 2단계 | 256×256 가지를 추가해 나머지는 고정하고 학습, $$\alpha = 80$$, 256×256용 조명 네트워크 |
| 전체 | 학습 12시간, 약 200만 파라미터(절반은 2단계에서 학습) |
| 손실 층 | content relu4_2, style relu3_1·relu4_1, 패치 $$k = 1$$, $$N_{best} = 16$$ |
| 가중치 | $$\alpha$$: 0 → 20 (1단계), 80 (2단계), $$\beta = 10^{-22}$$, $$\gamma = 0.3$$ |

결과는 코, 눈, 눈썹, 입술, 주름을 바꾸면서 시선·포즈·입 모양을 유지한다(아래 Figure 5). 테일러 스위프트 약 60장으로 학습한 SwiftNet도 같은 하이퍼파라미터로 비슷한 품질이다.

![CageNet·SwiftNet 결과](/assets/img/posts/fast-face-swap/fig5.webp)
_Figure 5. (a) 원본. (b) 위: 니콜라스 케이지로 교체, 아래: 테일러 스위프트로 교체. (c) 붙이기 전 변환 네트워크의 원래 출력(위 CageNet, 아래 SwiftNet). (출처: Korshunova et al., 2017)_

**관찰.** 머리 형태 같은 거친 특징은 바뀌지 않아 신원 변화가 약해 보일 때가 있고, 피부색이 다르면 seamless cloning과 VGG의 색 민감성 때문에 중간 톤이 된다. 조명 손실을 빼면 결과가 평평하고 그림자가 없다(아래 Figure 6). 256×256에서 $$\alpha$$를 80에서 120으로 올리면 입력 신원의 흔적은 더 지워지지만 **표정이 바뀌어** 바람직하지 않다(Figure 7).

![조명 손실의 효과](/assets/img/posts/fast-face-swap/fig6.webp)
_Figure 6. 왼쪽부터 원본, 조명 손실을 넣고 학습한 CageNet, 빼고 학습한 CageNet. 조명 손실이 없으면 얼굴의 음영이 사라져 평평해 보인다. (출처: Korshunova et al., 2017)_

![스타일 가중치에 따른 변화](/assets/img/posts/fast-face-swap/fig7.webp)
_Figure 7. 왼쪽부터 원본, $$\alpha = 80$$, $$\alpha = 120$$으로 학습한 256×256 CageNet. 오른쪽 열에서 표정이 바뀐다. (출처: Korshunova et al., 2017)_

정면이 측면보다 잘 되는데, 저자들은 CelebA와 스타일 이미지 모두 정면 사진이 훨씬 많은 데이터 불균형 때문일 수 있다고 본다(Figure 9). 안경 같은 가림은 지워져 아티팩트가 된다(Figure 10).

![포즈에 따른 결과](/assets/img/posts/fast-face-swap/fig9.webp)
_Figure 9. 위는 원본, 아래는 CageNet 결과이다. 측면에서 정면으로 갈수록 니콜라스 케이지의 신원이 뚜렷해진다. 일부 이미지에서는 측면광이 오히려 과장된다. (출처: Korshunova et al., 2017)_

![실패 사례](/assets/img/posts/fast-face-swap/fig10.webp)
_Figure 10. 실패 사례. 위는 원본, 가운데는 교체 결과, 아래는 붙이기 전 네트워크 출력이다. 왼쪽 두 열은 안경이 지워지고(가운데 열은 감은 눈도 제대로 바뀌지 않는다), 오른쪽 열은 어려운 포즈·표정·머리 모양 때문에 품질이 떨어진다. (출처: Korshunova et al., 2017)_

**베이스라인.** 변환 네트워크 대신 랜드마크가 가장 가까운 스타일 이미지를 고르는 Bitouk식 교체는 선명하지만 표정·시선이 바뀌고 블렌딩이 나쁘다(Figure 8).

![베이스라인 비교](/assets/img/posts/fast-face-swap/fig8.webp)
_Figure 8. 위는 원본, 가운데는 이 논문의 SwiftNet 결과, 아래는 랜드마크가 가장 가까운 스타일 이미지의 얼굴을 붙인 베이스라인이다. 베이스라인은 표정·시선·얼굴 방향이 입력과 달라지고 경계가 어색하다. (출처: Korshunova et al., 2017)_

**속도.**

| 단계 | 시간 | 장비 |
|---|---|---|
| 변환 네트워크 순전파 (256×256) | 40ms | GTX Titan X |
| 자동 분할 네트워크 | 약 5ms | (논문 결과에는 손으로 만든 마스크 사용) |
| 얼굴 정렬 (dlib 랜드마크) | 약 5ms | CPU (i7-5500U) |
| seamless cloning (OpenCV) | 평균 35ms | - |

합치면 한 장에 약 85ms로 준실시간이다. 추론 때는 스타일 이미지가 필요 없어 메모리도 적게 쓴다.

## 5. 해석

**1. 얼굴 교체를 학습 문제로 바꾼 첫 논문 중 하나이다.** arXiv 공개(2016년 11월)가 2017년 말 Reddit의 DeepFakes보다 1년 가까이 앞서고, 접근도 다르다. DeepFakes가 두 사람의 영상으로 오토인코더를 학습한다면([DeepFaceLab]({% post_url 2025-10-24-deepfacelab %})), 이 논문은 **신원당 네트워크 하나**를 스타일 손실로 학습한다. 둘 다 "주체 특정"이라 [FaceShifter]({% post_url 2025-10-12-faceshifter %})와 [SimSwap]({% post_url 2025-10-26-simswap %})이 주체 비의존 교체로 넘어갈 때의 대조군이 된다.

**2. 스타일 전이의 한계를 드러낸다.** Gram 행렬이 사진에 안 맞는다는 진단, 패치 손실이 레이아웃을 복사할 위험, VGG가 조명을 못 본다는 관찰은 모두 [Neural Style Transfer]({% post_url 2025-09-30-neural-style-transfer %}) 계열을 사진 편집에 쓸 때의 공통 문제이다. [AdaIN]({% post_url 2025-10-02-adain %})이 통계만 옮기는 것과 반대로, 여기서는 위치별 최근접 패치를 옮긴다.

**3. 정량 평가가 없다는 점을 저자들이 인정한다.** 손실 값은 비교 지표가 못 되고 사용자 연구도 없다. 이후 [Nirkin 등]({% post_url 2025-10-06-face-segmentation-swapping %})이 얼굴 인식기로 정량 평가하는 프로토콜을 처음 만들고, FaceShifter가 ID 검색·포즈·표정 오차를 표준으로 정착시킨다.

**4. 표정 보존과 신원 강도의 트레이드오프가 처음 명시됐다.** $$\alpha$$를 올리면 표정이 바뀐다는 Figure 7의 관찰은 이후 모든 주체 비의존 방법이 ID 손실과 속성 손실 사이에서 겪는 갈등을 먼저 보여 준다. SimSwap의 약한 특징 매칭, HifiFace의 3D 형상 손실은 모두 이 트레이드오프의 다른 해법이다.

**5. 평가를 읽을 때 주의할 점.** 결과는 두 신원(케이지, 스위프트)에 한정되고 정성적이다. 분할 마스크는 손으로 만들었다. 측면광을 오히려 증폭하는 실패가 보고되는데(Figure 9), 저자들은 조명 네트워크의 학습 데이터(Yale B)에 강한 조명 이미지가 많기 때문일 수 있다고 본다. 위 toy의 조명 실험이 논문 주장을 재현하지 못했다는 점은 앞에 적어 두었다.

## 6. 정리

| 항목 | 내용 |
|---|---|
| 문제 정의 | 한 장의 입력에서 신원만 B로, 포즈·표정·시선·머리·조명은 유지 |
| 관점 | 포즈·표정 = 콘텐츠, 신원 = 스타일(순전파 스타일 전이) |
| 핵심 손실 | 같은 위치에서 $$N_{best}$$장의 스타일 이미지 중 최근접 패치의 코사인 거리 |
| 보조 손실 | Yale B로 학습한 샴 조명 네트워크의 특징 L2, 총변동 |
| 결과 | 256² 40ms, CageNet·SwiftNet이 눈·코·입·주름을 바꾸고 표정·시선 유지 |
| 한계 | 신원당 학습, 머리 형태 불변, 피부색 혼합, 가림 소실, 정량 평가 없음 |

## References

- Korshunova, Shi, Dambre, Theis, "Fast Face-swap Using Convolutional Neural Networks," ICCV 2017. [arXiv:1611.09577](https://arxiv.org/abs/1611.09577)
- Li, Wand, "Combining Markov Random Fields and Convolutional Neural Networks for Image Synthesis," CVPR 2016. [arXiv:1601.04589](https://arxiv.org/abs/1601.04589)
- Ulyanov, Lebedev, Vedaldi, Lempitsky, "Texture Networks," ICML 2016. [arXiv:1603.03417](https://arxiv.org/abs/1603.03417)
- Johnson, Alahi, Fei-Fei, "Perceptual Losses for Real-Time Style Transfer and Super-Resolution," ECCV 2016. [arXiv:1603.08155](https://arxiv.org/abs/1603.08155)
- Dale et al., "Video Face Replacement," SIGGRAPH Asia 2011.
