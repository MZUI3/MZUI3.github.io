---
title: "[Face Swapping] DeepFaceLab(Integrated, flexible and extensible face-swapping framework): 추출·학습·변환 파이프라인과 DF/LIAE 구조"
date: 2025-10-24 21:41:00 +0900
categories: [Generative AI, Face Swapping]
tags: [face-swapping, deepfacelab, autoencoder, shared-encoder, liae, trueface, xseg, subject-specific, open-source]
description: "DeepFaceLab: Integrated, flexible and extensible face-swapping framework(arXiv 2020) 논문 리뷰. 공유 인코더·신원별 디코더 구조를 추출·학습(DF/LIAE, DSSIM+MSE, TrueFace)·변환(역정렬, 색 전이, 포아송 블렌딩, 초해상도) 파이프라인으로 정리한 공개 프레임워크를, FF++ 정량 비교와 ablation 수치, 학습 설정과 함께 그림으로 정리한다."
math: true
---

> - **논문**: DeepFaceLab: Integrated, flexible and extensible face-swapping framework
> - **저자**: Ivan Petrov, Daiheng Gao, Nikolay Chervoniy, Kunlin Liu, Sugasa Marangonda, Chris Umé, Jian Jiang, Luis RP, Sheng Zhang, Pingyu Wu, Weiming Zhang (프리랜서, USTC, VFX Chris Ume, 008 Tech)
> - **학회**: arXiv preprint, 2020 · [arXiv:2005.05535](https://arxiv.org/abs/2005.05535) · [코드](https://github.com/iperov/DeepFaceLab)
{: .prompt-tip }

> 2018년 Reddit의 DeepFakes는 두 사람의 영상으로 오토인코더를 학습해 얼굴을 바꾸는 파이프라인을 대중화했지만 결과는 거칠었고 작업 흐름은 불투명했다. **DeepFaceLab**은 그 파이프라인을 느슨하게 결합된 **추출 → 학습 → 변환** 모듈로 다시 설계한 공개 프레임워크이다. 연구 논문이라기보다 시스템 보고서이지만, 영화 VFX와 유튜브(1억 조회)에서 가장 널리 쓰인 교체 도구이고 DFDC 데이터셋의 일부가 이것으로 만들어졌다. 저자들은 "최선의 방어는 공격"이라는 입장이다. 탐지 연구에 고품질 가짜를 공급하고 대중이 딥페이크의 존재를 알게 하는 것이 탐지만큼 중요하다고 본다. 이 글은 왜 공유 인코더가 교체를 가능하게 하는지, DF와 LIAE가 무엇이 다른지에 집중한다.

## 1. 추출

- **검출**: 기본은 S3FD이고 RetinaFace로 바꿀 수 있다.
- **정렬**: 랜드마크가 시간 안정성을 좌우한다. 표준 포즈에는 히트맵 기반 2DFAN을, 큰 오일러 각에는 3D 사전을 가진 PRNet을 쓴다. 연속 프레임의 랜드마크를 시간 평활화하는 옵션도 있다. Umeyama의 점 패턴 정합으로 기준 템플릿에 맞추는 **유사 변환**을 구한다. 이 변환은 가역이므로 변환 단계에서 되돌린다. 추출 범위에는 half/full/whole-face가 있다.
- **분할**: TernausNet으로 머리카락·손가락·안경을 제외한 얼굴 마스크를 만들고, 특정 영상에서 실패하면 **XSeg**로 사용자가 몇 장만 라벨링해 전용 분할 모델을 few-shot 학습한다.

![추출 단계](/assets/img/posts/deepfacelab/fig2.webp)
_Figure 2. 추출 단계. 입력 프레임에서 얼굴을 검출하고, 랜드마크를 프레임마다 따로(Single) 또는 시간 평활화해(Temporal Smooth) 구해 정렬한 뒤, 분할 네트워크로 정렬된 얼굴의 마스크를 만든다. (출처: Petrov et al., 2020)_

![XSeg 편집기와 학습 미리보기](/assets/img/posts/deepfacelab/fig8.webp)
_Figure 8. XSeg. 왼쪽 편집기에서 사용자가 몇 장의 얼굴 마스크를 직접 그리면, 오른쪽처럼 그 영상 전용 분할 모델이 학습되며 마스크를 예측한다. (출처: Petrov et al., 2020)_

## 2. 학습: DF와 LIAE

![DF 구조와 LIAE 구조](/assets/img/posts/deepfacelab/fig3.webp)
_Figure 3. 학습 단계의 두 구조. 위 DF는 Encoder와 Inter를 공유하고 디코더가 신원마다 하나씩, 아래 LIAE는 Encoder와 Decoder를 공유하고 InterAB·InterB 두 개를 둔다. 판별기는 선택 사항이다. (출처: Petrov et al., 2020)_

**DF 구조**는 DeepFakes와 같다. src와 dst가 Encoder + Inter를 공유하고 Decoder는 신원마다 하나씩 둔다. 각 디코더는 자기 신원만 재구성하도록 학습되므로 표정을 짝지을 필요가 없다. 추론 때 dst 얼굴을 src 디코더에 넣으면 디코더가 이를 "왜곡된 src"로 착각해 src 신원에 dst 포즈·표정을 한 얼굴을 낸다([SimSwap]({% post_url 2025-10-26-simswap %})이 분석하듯 신원 정보가 디코더 가중치에 들어 있어 일반화는 안 된다). dst의 **조명** 같은 정보를 충분히 물려받지 못하는 것이 약점이다.

**LIAE 구조**는 Encoder와 Decoder를 공유하고 Inter를 두 개(InterAB, InterB) 둔다. InterAB는 src·dst 모두의 잠재를, InterB는 dst의 잠재만 만든다. src는 $$F^{AB}_{src} \Vert F^{AB}_{src}$$, dst는 $$F^{AB}_{dst} \Vert F^{B}_{dst}$$를 채널 연결해 디코더에 넣는다. $$F^B_{dst}$$는 잠재의 방향을 필요한 클래스 쪽으로 옮기려고 붙인다. 또 InterAB가 두 신원의 **정렬된 공통 표현**을 갖게 된다. LIAE를 만든 동기는 DF가 dst의 조명을 충분히 물려받지 못하는 문제였다. ablation(아래 Figure 6)은 LIAE가 dst의 얼굴 형태를 더 잘 물려받아 DF의 얼굴형 불일치 문제를 줄인다는 것을 보여 준다.

![구조별 ablation](/assets/img/posts/deepfacelab/fig6.webp)
_Figure 6. 같은 src·dst 쌍을 LIAE, DF, LIAEHD, DFHD로 학습한 결과. 후처리 영향을 빼려고 변환 결과 대신 학습 미리보기를 보여 준다. (출처: Petrov et al., 2020)_

**손실과 기법**: 손실은 DSSIM + MSE를 섞어 쓴다(DSSIM은 얼굴을 빨리 일반화하고 MSE는 선명도를 맡는다). 여기에 눈 영역에 가중치를 둔 마스크 SSIM, GAN 옵션(세부·주름·점이 살아난다), **TrueFace**(LIAE에서 $$F^{AB}_{src} \approx F^{AB}_{dst}$$, DF에서 $$F_{src} \approx F_{dst}$$가 되도록 강제해 변환 결과가 src를 더 닮게 한다), 합성곱 인식 초기화, 학습률 드롭아웃을 쓴다. 다중 GPU와 반정밀도로 돌릴 수 있고 2GB VRAM에서도 동작한다.

![GAN 유무 비교](/assets/img/posts/deepfacelab/fig7.webp)
_Figure 7. 왼쪽은 원본 얼굴, 가운데는 GAN 없이 학습한 모델의 재구성, 오른쪽은 GAN을 더한 모델의 재구성이다. 확대한 눈가·입술·주름을 보면 GAN을 쓴 쪽이 세부가 더 선명하고 덜 뭉개진다. (출처: Petrov et al., 2020)_

## 3. 변환

생성된 얼굴과 마스크를 Umeyama 역변환으로 원래 위치에 놓는다. 그다음 피부톤을 맞추는 **색 전이 알고리즘 5종**(RCT, IDT 등) 중 하나를 적용하고 **포아송 블렌딩**으로 경계를 이은 뒤, 마지막으로 사전학습 얼굴 초해상도 네트워크로 선명하게 한다. 저자들은 현존 방법의 결과가 대체로 매끈하고 세부(점, 주름)가 없다는 점을 들어 이 단계가 무시되어 왔다고 지적한다.

![변환 단계](/assets/img/posts/deepfacelab/fig4.webp)
_Figure 4. 변환 단계. 정렬된 얼굴을 공유 Encoder·Inter와 반대쪽 신원의 Decoder에 통과시키고, Umeyama 역변환으로 원위치에 놓은 뒤 블렌딩과 선명화를 거친다. (출처: Petrov et al., 2020)_

## 4. 코드로 보기: 공유 인코더 교체와 잠재 정렬

두 "신원"을 1차원 32샘플 얼굴(고유 질감 × 포즈에 따라 이동하는 봉우리 + 입 열림 봉우리)로 만들고, 공유 인코더(6차원 병목)와 신원별 디코더를 DF식으로 학습한다. dst 얼굴을 src 디코더에 넣은 결과를 "이상적 교체"(src 질감, dst 포즈·입)와 비교하고, TrueFace처럼 두 신원의 잠재 평균·표준편차를 맞추는 항을 더하면 어떻게 달라지는지 본다.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(1)
# two 'identities' as 1-D faces of 32 samples: identity = a fixed texture pattern, pose/expression = a shift and a mouth-opening scalar
x = torch.linspace(-1, 1, 32)
tex = {"src": 0.6 + 0.25 * torch.sin(7 * x), "dst": 0.4 + 0.25 * torch.cos(4 * x)}
def face(who, shift, mouth):
    return tex[who] * torch.exp(-((x - shift) ** 2) * 2) + mouth * torch.exp(-((x - 0.5 - shift) ** 2) * 30)
def data(who, n): sh, mo = torch.rand(n) * 0.6 - 0.3, torch.rand(n) * 0.5; return torch.stack([face(who, s, m) for s, m in zip(sh, mo)]), sh, mo
def pose_of(f): return (f * x).sum(1) / f.sum(1)
def texcorr(f, who): return torch.corrcoef(torch.stack([f.mean(0), tex[who]]))[0, 1].item()
def run(trueface):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 6))                     # shared Encoder + Inter (DF structure)
    dec = {w: nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 32)) for w in tex}  # one Decoder per identity
    opt = torch.optim.Adam(list(enc.parameters()) + [p for d in dec.values() for p in d.parameters()], 3e-3)
    for s in range(3000):
        loss, lat = 0, {}
        for w in tex:
            b, _, _ = data(w, 32); z = enc(b + 0.05 * torch.randn_like(b)); lat[w] = z
            loss = loss + F.mse_loss(dec[w](z), b)                                           # each decoder reconstructs ONLY its own identity
        if trueface:   # DFL 'TrueFace': pull the two identities' latent distributions together (here: match mean and std per dim)
            loss = loss + 2.0 * ((lat["src"].mean(0) - lat["dst"].mean(0)) ** 2).sum() + 2.0 * ((lat["src"].std(0) - lat["dst"].std(0)) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        b_dst, sh, mo = data("dst", 300); swapped = dec["src"](enc(b_dst))
        ideal = torch.stack([face("src", s, m) for s, m in zip(sh, mo)])                     # source identity at the destination's pose
        print(f"{'with' if trueface else 'without'} latent alignment (TrueFace):")
        print(f"  own-identity reconstruction MSE: src {F.mse_loss(dec['src'](enc(data('src',300)[0])), data('src',300)[0]).item():.4f}, dst {F.mse_loss(dec['dst'](enc(b_dst)), b_dst).item():.4f}")
        print(f"  swap dst -> src decoder: MSE to the ideal swap {F.mse_loss(swapped, ideal).item():.4f}, MSE to the dst input {F.mse_loss(swapped, b_dst).item():.4f}")
        print(f"  pose kept |centre(swap) - centre(dst)| = {(pose_of(swapped) - pose_of(b_dst)).abs().mean().item():.3f}  (dst vs a random src face: {(pose_of(b_dst) - pose_of(data('src',300)[0])).abs().mean().item():.3f})")
run(False); run(True)
print("-> a shared encoder can still smuggle identity through the latent; forcing the two identities' latents onto one distribution leaves identity to the decoders")
```

```text
without latent alignment (TrueFace):
  own-identity reconstruction MSE: src 0.0259, dst 0.0000
  swap dst -> src decoder: MSE to the ideal swap 0.0061, MSE to the dst input 0.0181
  pose kept |centre(swap) - centre(dst)| = 0.028  (dst vs a random src face: 0.135)
with latent alignment (TrueFace):
  own-identity reconstruction MSE: src 0.0256, dst 0.0003
  swap dst -> src decoder: MSE to the ideal swap 0.0006, MSE to the dst input 0.0293
  pose kept |centre(swap) - centre(dst)| = 0.036  (dst vs a random src face: 0.135)
-> a shared encoder can still smuggle identity through the latent; forcing the two identities' latents onto one distribution leaves identity to the decoders
```

- 정렬 없이도 교체는 어느 정도 된다(MSE가 이상적 교체와는 0.006, dst 입력과는 0.018). 포즈(봉우리 중심)는 0.03 이내로 유지되어 공유 인코더가 포즈를 공통으로 담는다는 것을 알 수 있다.
- 그러나 병목이 6차원인데도 인코더는 신원을 일부 흘린다. 잠재 분포를 맞추는 항을 더하면 이상적 교체와의 MSE가 0.0006으로 10배 줄고 dst 입력과는 더 멀어진다. 두 신원의 잠재가 같은 분포를 가져야만 "신원은 디코더가, 포즈는 잠재가" 담는 분업이 완성된다. TrueFace와 LIAE의 InterAB가 이 역할을 한다. DeepFakes가 입력에 워핑 노이즈를 넣는 것도 같은 목적이다.

## 5. 평가

FaceForensics++의 처음 500개 영상에서 시간축으로 균등하게 100프레임씩 뽑아 DeepFakes, Nirkin 등과 비교한다. 실험 설정은 다음과 같다.

| 항목 | 값 |
|---|---|
| 모델 | Quick96: DF 구조 기반 경량 모델, 출력 96×96, GAN·TrueFace 없음 |
| Optimizer | Adam, lr 5e-5, $$\beta_1 = 0.5$$, $$\beta_2 = 0.999$$ |
| 학습 시간 | 평균 3시간으로 제한 |
| 하드웨어 | GTX 1080Ti 1장, Intel Core i7-8700 |
| 지표 | SSIM, 지각 손실, dlib 얼굴 검증 거리(신원), 2DFAN 랜드마크 거리(표정), FSA-Net 오일러 각 거리(포즈) |

아래 Figure 5는 FF++에 실린 기존 방법들과의 정성 비교이다.

![FF++ 정성 비교](/assets/img/posts/deepfacelab/fig5.webp)
_Figure 5(a). FaceForensics++ 얼굴에서 DeepFakes, FaceSwap, Face2Face와 DFL의 결과 비교. 맨 왼쪽이 source, 두 번째가 destination이다. (출처: Petrov et al., 2020)_

정량 결과(Table 1, 평균만 옮김)는 다음과 같다.

| 방법 | SSIM ↑ | 지각 손실 ↓ | 검증 거리 ↓ | 랜드마크 ↓ | 포즈 ↓ |
|---|---|---|---|---|---|
| DeepFakes | 0.71 | 0.41 | 0.69 | 1.15 | 4.75 |
| Nirkin 등 | 0.65 | 0.50 | 0.66 | **0.35** | 6.01 |
| DFL | **0.73** | **0.39** | **0.61** | 0.73 | **1.12** |

DFL은 포즈와 신원(dlib 검증 거리)에서 가장 좋고 랜드마크는 Nirkin 등이 더 좋다. 본문은 "DFL이 포즈와 표정을 더 잘 유지한다"고 쓰지만, 표정 지표인 랜드마크 거리는 Nirkin 등(0.35)이 DFL(0.73)보다 낫다. 포즈 오차의 표준편차도 1.07로 평균(1.12)과 비슷해 영상마다 편차가 크다.

Ablation(Table 2)은 거의 같은 설정에서 구조와 GAN·TrueFace 사용 여부를 바꿨다. DFHD와 LIAEHD는 특징 추출 층과 residual block을 더한 버전이다.

| 구조 | SSIM ↑ | 검증 거리 ↓ | 랜드마크 ↓ | 포즈 ↓ |
|---|---|---|---|---|
| DF | 0.73 | 0.61 | 0.73 | 1.12 |
| DFHD | 0.75 | 0.61 | 0.71 | 1.06 |
| DFHD (GAN) | 0.72 | 0.61 | 0.79 | 1.33 |
| DFHD (GAN + TrueFace) | 0.77 | 0.61 | 0.70 | 0.99 |
| LIAE | 0.76 | 0.58 | 0.66 | 0.91 |
| LIAEHD | 0.78 | 0.58 | 0.65 | 0.90 |
| LIAEHD (GAN) | 0.79 | 0.58 | 0.69 | 1.00 |
| **LIAEHD (GAN + TrueFace)** | **0.80** | **0.58** | **0.65** | **0.83** |

- GAN 없이 DF → DFHD → LIAE → LIAEHD로 가면 SSIM이 0.73 → 0.78로 오른다. 검증 거리는 구조 계열 안에서는 같고(DF 계열 0.61, LIAE 계열 0.58), LIAE 쪽이 더 낮다.
- GAN만 더하면 랜드마크·포즈 오차가 커지고, DFHD에서는 SSIM도 0.75 → 0.72로 떨어진다. TrueFace를 함께 쓰면 GAN의 불안정이 줄어 두 계열 모두 가장 좋은 값이 나온다(최고 SSIM 0.80, 포즈 0.83).

저자들은 초해상도로 살아난 눈·치아 같은 세부가 얼굴에서 차지하는 면적이 작아 SSIM류 지표에 반영되지 않는다고 적는다.

## 6. 해석

**1. 주체 특정 교체의 원리를 가장 명확히 보여 주는 시스템이다.** 공유 인코더가 "표정·포즈"를, 신원별 디코더가 "얼굴"을 담당한다. 이 분업을 [Disney의 comb 네트워크]({% post_url 2025-10-25-hires-face-swapping %})는 P명으로 확장하고, SimSwap은 "신원이 디코더에 박혀 있어 일반화가 안 된다"는 진단 끝에 ID 주입 모듈로 대체한다. 위 toy의 잠재 정렬이 보여 주듯 이 분업은 저절로 완성되지 않는다.

**2. 파이프라인의 완성도가 품질을 정한다.** 랜드마크 시간 평활화, 색 전이, 포아송 블렌딩, 초해상도는 어느 것도 새롭지 않지만 연구 논문들이 무시한 이 단계들이 "영화급"을 만든다. [FSGAN]({% post_url 2025-10-07-fsgan %})·[FaceShifter]({% post_url 2025-10-12-faceshifter %})가 종단간 학습으로 이 단계를 흡수하려 한 것과 대비되는 공학적 접근이다.

**3. 데이터 규모를 전제로 한다.** 최대 10만 장의 src 데이터셋을 지원하고 "데이터가 많을수록 좋다"고 명시한다. 인물마다 학습이 필요하다는 한계 때문에 주체 비의존 방법들이 나왔지만, 데이터와 시간이 충분하면 품질은 여전히 높아 [MobileFaceSwap]({% post_url 2025-12-07-mobilefaceswap %})은 "고정 신원 경량 모델이 더 좋다"는 관찰을 DFL에서 빌려 온다.

**4. "방어로서의 공개"라는 입장.** 탐지기에 데이터를 공급하고 대중의 식별력을 높인다는 주장은 [DeeperForensics]({% post_url 2025-10-17-deeperforensics %})·AOT의 "탐지를 위한 생성"과 같은 논리이지만 가장 강력한 도구를 누구나 쓸 수 있게 한다는 점에서 논쟁적이다. 논문 자체는 이 긴장을 길게 다루지 않는다.

**5. 평가를 읽을 때 주의할 점.** 비교는 96×96 경량 설정이고 기준선은 FF++에 수록된 오래된 결과이다. 지표는 dlib 검증·SSIM처럼 거칠다. 주체 특정 방법과 비의존 방법을 같은 표에 놓는 것은 공정하지 않다(DFL은 두 영상으로 3시간 학습). 저자 다수가 프리랜서이고 동료 심사를 거친 출판도 아니다. 위 toy의 "TrueFace"는 평균·분산 매칭이라 실제 구현의 손실과 같지 않다.

## 7. 정리

| 항목 | 내용 |
|---|---|
| 성격 | 주체 특정(src↔dst) 교체의 공개 프레임워크, 추출·학습·변환 3단계 |
| 추출 | S3FD 검출, 2DFAN/PRNet 랜드마크 + 시간 평활화, Umeyama 정렬, TernausNet/XSeg 분할 |
| 학습 | DF(공유 Enc+Inter, 디코더 2) / LIAE(공유 Enc+Dec, InterAB+InterB), DSSIM+MSE, 눈 가중 마스크, GAN, TrueFace |
| 변환 | 역정렬, 색 전이 5종, 포아송 블렌딩, 얼굴 초해상도 |
| 결과 | FF++에서 포즈 1.12, 검증 0.61로 DeepFakes·Nirkin보다 우수(랜드마크는 Nirkin이 우세), LIAEHD+GAN+TrueFace SSIM 0.80 |
| 한계 | 인물마다 학습, 대량 데이터 필요, 거친 지표, 공개의 양면성 |

## References

- Petrov et al., "DeepFaceLab: Integrated, flexible and extensible face-swapping framework," 2020. [arXiv:2005.05535](https://arxiv.org/abs/2005.05535)
- Umeyama, "Least-Squares Estimation of Transformation Parameters Between Two Point Patterns," TPAMI 1991.
- Bulat, Tzimiropoulos, "How far are we from solving the 2D & 3D Face Alignment problem?" (2DFAN), ICCV 2017. [arXiv:1703.07332](https://arxiv.org/abs/1703.07332)
- Iglovikov, Shvets, "TernausNet: U-Net with VGG11 Encoder Pre-Trained on ImageNet for Image Segmentation," 2018. [arXiv:1801.05746](https://arxiv.org/abs/1801.05746)
- Reinhard, Ashikhmin, Gooch, Shirley, "Color Transfer between Images," IEEE CG&A 2001.
- Dolhansky et al., "The DeepFake Detection Challenge (DFDC) Dataset," 2020. [arXiv:2006.07397](https://arxiv.org/abs/2006.07397)
