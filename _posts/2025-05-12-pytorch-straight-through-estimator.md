---
title: "[PyTorch] Straight-Through Estimator: 양자화·이산 연산을 역전파하는 방법"
date: 2025-05-12 23:07:00 +0900
last_modified_at: 2026-11-12 23:59:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, autograd, straight-through-estimator, quantization, qat, lsq, binary-neural-network, gumbel-softmax]
description: "round·sign·argmax처럼 기울기가 0이거나 없는 연산을 지나 학습하는 Straight-Through Estimator를 detach 트릭과 autograd.Function으로 구현하고, MNIST MLP를 4bit·2bit·1bit로 학습해 identity·clipped STE와 LSQ를 비교한다."
math: true
---

> - **먼저 읽을 글**: [torch.autograd.Function으로 커스텀 forward/backward]({% post_url 2025-04-24-pytorch-custom-autograd-function %})
> - **다루는 API**: `torch.round`, `Tensor.detach`, `torch.autograd.Function`, `torch.fake_quantize_per_tensor_affine`, `F.gumbel_softmax`
{: .prompt-tip }

> 가중치를 4bit로 반올림하는 fake quantization 층을 넣고 학습을 돌렸다. loss는 내려가는데 첫 층 가중치를 학습 전후로 비교하니 한 원소도 바뀌지 않았다. `torch.round`의 기울기가 0이라서 그 앞의 파라미터에는 아무 신호도 가지 않았던 것이다. 이산 연산을 지나서도 학습하려면 backward에서 기울기를 "지어내야" 한다.

## 1. 문제 재현: 이산 연산의 기울기는 0이다

`round`, `sign`, `argmax`는 학습 경로에 자주 들어간다. 양자화 인지 학습(Quantization-Aware Training, QAT)은 가중치·활성값을 반올림하고, 이진 신경망(BNN)은 `sign`을 쓰고, 이산 선택은 `argmax`를 쓴다. 세 연산의 backward를 직접 확인한다.

```python
import torch
torch.manual_seed(0)

# 1) round·sign·argmax의 기울기
x = torch.tensor([0.3, 1.7, -0.6, 2.5], requires_grad=True)
y = torch.round(x)
y.sum().backward()
print("round(x)      :", y.detach())
print("d round / dx  :", x.grad)
print("grad_fn       :", y.grad_fn)

x.grad = None
torch.sign(x).sum().backward()
print("d sign / dx   :", x.grad)

idx = torch.argmax(x)
print("argmax requires_grad:", idx.requires_grad, idx.dtype)
try:
    idx.float().backward()
except RuntimeError as e:
    print("argmax backward error:", str(e).splitlines()[0])
```

```text
round(x)      : tensor([ 0.,  2., -1.,  2.])
d round / dx  : tensor([0., 0., 0., 0.])
grad_fn       : <RoundBackward0 object at 0x00000195156C6290>
d sign / dx   : tensor([0., 0., 0., 0.])
argmax requires_grad: False torch.int64
argmax backward error: element 0 of tensors does not require grad and does not have a grad_fn
```

`round`와 `sign`은 그래프에 연결되기는 하지만(`RoundBackward0`) backward 공식이 0이다. PyTorch의 미분 공식 표 `tools/autograd/derivatives.yaml`에는 `round`, `sign`, `floor`, `ceil`의 기울기가 `zeros_like(grad)`로 적혀 있다. 계단 함수는 거의 모든 점에서 평평하고 계단 경계에서는 미분이 정의되지 않으므로 수학적으로 맞는 값이다. `argmax`는 정수 텐서를 돌려주므로 그래프에서 아예 끊긴다.

이 0이 학습을 어떻게 막는지 세 원소짜리 회귀로 본다. `round(w)`가 목표 정수에 맞도록 `w`를 학습한다.

```python
w = torch.tensor([0.4, -1.2, 2.9], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1)
target = torch.tensor([3.0, 1.0, -2.0])
for step in range(3):
    loss = ((torch.round(w) - target) ** 2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"step {step}: loss={loss.item():.1f} w={[round(v, 2) for v in w.tolist()]} grad={w.grad.tolist()}")
```

```text
step 0: loss=38.0 w=[0.4, -1.2, 2.9] grad=[0.0, 0.0, 0.0]
step 1: loss=38.0 w=[0.4, -1.2, 2.9] grad=[0.0, 0.0, 0.0]
step 2: loss=38.0 w=[0.4, -1.2, 2.9] grad=[0.0, 0.0, 0.0]
```

loss가 38인데 기울기는 0이다. optimizer는 아무것도 하지 않는다. 실제 신경망에서는 증상이 덜 드러난다. 양자화하지 않은 마지막 층과 bias는 계속 학습되므로 loss가 내려가고 그 앞의 양자화된 층만 초기값에 멈춘다. 5장의 MNIST 실험에서 STE 없이 4bit 반올림을 넣으면 첫 층 가중치 변화량이 정확히 0.0이고 정확도는 랜덤 특징 위에서 마지막 층과 bias만 학습한 수준(89.81%)에 머문다.

## 2. STE 아이디어: forward는 이산, backward는 항등

Straight-Through Estimator(STE)는 forward에서는 이산 연산을 그대로 쓰고 backward에서는 그 연산을 다른 함수로 바꿔 미분한다. 가장 단순한 형태는 이산 연산을 항등 함수로 보고 기울기를 그대로 통과시키는 것이다.

$$y = \mathrm{round}(x), \qquad \frac{\partial \mathcal{L}}{\partial x} := \frac{\partial \mathcal{L}}{\partial y}$$

이름은 Bengio, Léonard, Courville(2013)이 확률적 이진 뉴런의 기울기 추정법들을 비교하면서 붙였다. 논문은 이 방법이 Hinton의 강의에서 소개됐다고 적고, 여러 추정법 가운데 STE가 실험에서 가장 좋았다고 보고한다. 이 추정량은 실제 기울기의 불편 추정량이 아니다. 계단 함수를 $$y = x$$로 근사했다고 가정하고 그 근사 함수의 기울기를 쓴다.

backward에 쓰는 대리 함수(surrogate)를 바꾸면 변형이 생긴다. 이진 신경망(BNN) 논문(Hubara et al., 2016)은 `sign`의 backward에 $$\mathbf{1}_{\lvert x \rvert \le 1}$$을 곱한다. 이 값은 $$\mathrm{hardtanh}(x) = \mathrm{clip}(x, -1, 1)$$의 미분과 같다. 이 글에서는 이 형태를 clipped STE라고 부른다.

$$\frac{\partial \mathcal{L}}{\partial x} := \frac{\partial \mathcal{L}}{\partial y} \cdot \mathbf{1}_{\lvert x \rvert \le 1}$$

![STE의 forward와 backward](/assets/img/posts/pytorch-straight-through-estimator/ste-forward-backward.webp)
_그림 1. 왼쪽: round의 forward는 계단이고 STE는 이를 y = x로 보고 미분한다. 가운데: 실제 미분은 0이고, identity STE는 1, clipped STE는 \|x\|≤1에서만 1이다. 오른쪽: sign의 clipped STE는 hardtanh를 대리 함수로 쓴 것과 같다. (출처: 직접 작성)_

clipped STE는 입력이 이미 포화된 경우에 필요하다. $$x = 3$$이든 $$x = 30$$이든 `sign`의 출력은 1이다. identity STE는 이 입력에도 기울기를 계속 보내므로 $$x$$가 커지는 쪽으로 밀려도 출력은 바뀌지 않는다. clipped STE는 이런 원소의 기울기를 끊는다. 활성값까지 이진화한 5장의 BNN에서는 이 차이가 3.5%p로 나타난다.

## 3. 구현 두 가지

### 3.1 detach 트릭

autograd는 `detach()`된 텐서를 상수로 본다. 이 성질을 쓰면 한 줄로 STE를 만든다.

```python
def round_ste(x):
    return x + (x.round() - x).detach()
```

forward 값은 $$x + (\mathrm{round}(x) - x) = \mathrm{round}(x)$$이다. backward에서 괄호 안은 상수이므로 $$\partial y / \partial x = 1$$이다. 그래프에는 `AddBackward0` 하나만 남고 `RoundBackward0`은 들어가지 않는다. PyTorch 내장 함수 `F.gumbel_softmax`도 `hard=True`에서 같은 방식을 쓴다(`torch/nn/functional.py`의 `ret = y_hard - y_soft.detach() + y_soft`).

### 3.2 autograd.Function

backward를 직접 적으면 clipped STE처럼 입력에 따라 기울기를 바꾸는 규칙을 쉽게 넣을 수 있다. `torch.autograd.Function`의 구조와 `ctx.save_for_backward`는 [17번 글]({% post_url 2025-04-24-pytorch-custom-autograd-function %})에서 다룬다.

```python
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()
    @staticmethod
    def backward(ctx, g):
        return g

class SignClippedSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x >= 0, 1.0, -1.0)
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * (x.abs() <= 1).to(g.dtype)
```

두 구현의 출력과 기울기를 비교한다(전체 코드는 `e2_ste_impl.py`, 위 정의와 import는 줄였다).

```python
x = torch.tensor([0.3, 1.7, -0.6, 2.5], requires_grad=True)
a = round_ste(x); a.sum().backward(); ga = x.grad.clone(); x.grad = None
b = RoundSTE.apply(x); b.sum().backward(); gb = x.grad.clone(); x.grad = None
print("detach trick  out:", a.detach(), "grad:", ga, "grad_fn:", a.grad_fn.name())
print("Function      out:", b.detach(), "grad:", gb, "grad_fn:", b.grad_fn.name())

x2 = torch.tensor([-1.5, -0.4, 0.0, 0.8, 1.3], requires_grad=True)
s = SignClippedSTE.apply(x2); (s * torch.arange(1., 6.)).sum().backward()
print("clipped sign  out:", s.detach(), "grad:", x2.grad)
```

```text
detach trick  out: tensor([ 0.,  2., -1.,  2.]) grad: tensor([1., 1., 1., 1.]) grad_fn: AddBackward0
Function      out: tensor([ 0.,  2., -1.,  2.]) grad: tensor([1., 1., 1., 1.]) grad_fn: RoundSTEBackward
clipped sign  out: tensor([-1., -1.,  1.,  1.,  1.]) grad: tensor([0., 2., 3., 4., 0.])
```

두 구현은 같은 값과 같은 기울기를 낸다. clipped sign은 $$\lvert x \rvert > 1$$인 첫 원소(-1.5)와 마지막 원소(1.3)의 기울기를 0으로 만들고, 나머지는 위에서 온 기울기(1, 2, 3, 4, 5 중 2~4)를 그대로 넘긴다. `sign(0)`은 PyTorch에서 0이므로 여기서는 `torch.where(x >= 0, 1, -1)`로 0을 +1에 붙였다. BNN에서 0이 섞이면 출력이 3값이 되기 때문이다.

1장의 회귀를 `round_ste`로 다시 돌린다.

```python
w = torch.tensor([0.4, -1.2, 2.9], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1)
target = torch.tensor([3.0, 1.0, -2.0])
for step in range(12):
    loss = ((round_ste(w) - target) ** 2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 1, 2, 5, 11):
        print(f"step {step:2d}: loss={loss.item():4.1f} w={[round(v, 2) for v in w.tolist()]}")
```

```text
step  0: loss=38.0 w=[1.0, -0.8, 1.9]
step  1: loss=24.0 w=[1.4, -0.4, 1.1]
step  2: loss=14.0 w=[1.8, -0.2, 0.5]
step  5: loss= 6.0 w=[2.4, 0.4, -0.9]
step 11: loss= 0.0 w=[2.6, 0.6, -1.5]
```

`w`가 움직이고 `round(w)`가 [3, 1, -2]에 도달하면 loss가 0이 되어 멈춘다. 마지막 `w`가 2.6, 0.6, -1.5처럼 반올림 경계 근처에 남는 점은 7.1절에서 다시 본다.

### 3.3 detach 트릭의 forward 값은 정확한가

`x + (round(x) - x)`는 부동소수점 연산 두 번을 거친다. 반올림 오차 때문에 `round(x)`와 비트 단위로 달라질 수 있는지 100만 개 원소로 확인했다(`e3_exactness.py`).

```python
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    for scale in (1.0, 100.0, 1e4):
        x = (torch.randn(1_000_000) * scale).to(dtype)
        a = round_ste(x); b = x.round()
        n_bad = (a != b).sum().item()
        print(f"{str(dtype):15s} scale={scale:>7g}: mismatch {n_bad:7d} / 1000000  max|diff|={(a.float()-b.float()).abs().max().item():g}")
```

```text
torch.float32   scale=      1: mismatch       0 / 1000000  max|diff|=0
torch.float32   scale=    100: mismatch       0 / 1000000  max|diff|=0
torch.float32   scale=  10000: mismatch       0 / 1000000  max|diff|=0
torch.float16   scale=      1: mismatch       0 / 1000000  max|diff|=0
torch.float16   scale=    100: mismatch       0 / 1000000  max|diff|=0
torch.float16   scale=  10000: mismatch       0 / 1000000  max|diff|=0
torch.bfloat16  scale=      1: mismatch       0 / 1000000  max|diff|=0
torch.bfloat16  scale=    100: mismatch       0 / 1000000  max|diff|=0
torch.bfloat16  scale=  10000: mismatch       0 / 1000000  max|diff|=0
```

세 dtype 모두 차이가 없었다. $$x$$와 $$\mathrm{round}(x)$$는 차이가 0.5 이하라서 뺄셈이 정확하게 표현되고, 다시 더하면 원래 표현 가능한 값인 $$\mathrm{round}(x)$$로 돌아오는 것으로 보인다. 이 글에서 확인한 범위는 이 표의 dtype과 크기이다.

### 3.4 PyTorch 내장 fake quantization

`torch.ao.quantization`의 QAT도 STE를 쓴다. `FakeQuantize` 모듈은 `torch.fake_quantize_per_tensor_affine`을 부르고(`torch/ao/quantization/fake_quantize.py`), 이 연산의 backward는 양자화 범위 안에서는 항등이고 밖에서는 0이다.

```python
x = torch.tensor([-3.0, -0.26, 0.1, 0.74, 2.5], requires_grad=True)
y = torch.fake_quantize_per_tensor_affine(x, scale=0.5, zero_point=0, quant_min=-4, quant_max=3)
y.sum().backward()
print("out :", y.detach())
print("grad:", x.grad)
print("grad_fn:", y.grad_fn.name())
```

```text
out : tensor([-2.0000, -0.5000,  0.0000,  0.5000,  1.5000])
grad: tensor([0., 1., 1., 1., 0.])
grad_fn: FakeQuantizePerTensorAffineCachemaskBackward0
```

표현 범위는 $$[-4 \times 0.5,\ 3 \times 0.5] = [-2, 1.5]$$이다. 범위를 넘은 -3.0과 2.5는 잘리고 기울기도 0이다. grad_fn 이름의 `Cachemask`는 forward에서 이 범위 마스크를 저장해 두었다가 backward에 쓴다는 뜻이다. 이 형태는 round에 identity STE를 쓰고 clamp에는 원래 미분을 쓴 것과 같다. 아래 5장의 구현도 `clamp` 뒤에 detach 트릭으로 만든 round를 붙여 같은 규칙을 만든다. PTQ·QAT 워크플로 전체는 [49번 글]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %})에서 다룬다.

## 4. 이산 샘플링: Gumbel-softmax와 비교

`argmax`로 범주 하나를 고르는 경우에도 같은 생각을 쓴다. forward에는 one-hot을, backward에는 softmax의 기울기를 쓰면 된다. 여기에 확률적 샘플링을 더한 것이 Gumbel-softmax(Jang et al., 2017; Maddison et al., 2017의 Concrete 분포)이다. logits에 Gumbel 잡음을 더한 뒤 argmax를 취하면 정확히 $$\mathrm{softmax}(\text{logits})$$ 분포의 표본이 나온다. `hard=True`는 이 argmax를 one-hot으로 내보내고 backward에는 온도 $$\tau$$의 softmax를 쓴다. 이 방식을 straight-through Gumbel-softmax라고 부른다.

```python
import torch.nn.functional as F
logits = torch.tensor([1.0, 0.0, -1.0, 2.0], requires_grad=True)

# 1) hard=True 출력은 one-hot, 그래도 기울기는 흐른다
y = F.gumbel_softmax(logits, tau=1.0, hard=True)
print("hard sample :", y.detach(), "grad_fn:", y.grad_fn.name())
(y * torch.tensor([1., 2., 3., 4.])).sum().backward()
print("grad logits :", logits.grad)

# 2) 표본 빈도는 softmax(logits)와 같다
with torch.no_grad():
    ys = F.gumbel_softmax(logits.expand(200_000, 4), tau=1.0, hard=True)
print("freq        :", [round(v, 3) for v in ys.mean(0).tolist()])
print("softmax     :", [round(v, 3) for v in logits.softmax(0).tolist()])
```

```text
hard sample : tensor([0., 0., 0., 1.]) grad_fn: AddBackward0
grad logits : tensor([-0.3203, -0.1766, -0.0127,  0.5096])
freq        : [0.238, 0.087, 0.032, 0.644]
softmax     : [0.237, 0.087, 0.032, 0.644]
```

`grad_fn`이 `AddBackward0`인 것은 3.1의 detach 트릭을 쓰기 때문이다. 20만 번 뽑은 빈도는 softmax 확률과 거의 같다.

이산 선택을 학습하는 장난감 문제로 세 방식을 비교한다. 범주 4개에 비용 [3, 1, 0, 2]가 있고, 고른 범주의 비용을 줄이도록 logits를 학습한다. 정답은 2번 범주이다.

```python
cost = torch.tensor([3.0, 1.0, 0.0, 2.0])
for mode in ("argmax(no grad)", "softmax-ST", "gumbel-ST"):
    torch.manual_seed(0)
    lg = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([lg], lr=0.1)
    for step in range(200):
        if mode == "argmax(no grad)":
            y = F.one_hot(lg.argmax(), 4).float()
        elif mode == "softmax-ST":
            soft = lg.softmax(0)
            hard = F.one_hot(soft.argmax(), 4).float()
            y = hard - soft.detach() + soft
        else:
            y = F.gumbel_softmax(lg, tau=1.0, hard=True)
        loss = (y * cost).sum()
        opt.zero_grad()
        if loss.requires_grad:
            loss.backward(); opt.step()
    p = lg.detach().softmax(0)
    print(f"{mode:16s} argmax={lg.argmax().item()}  softmax={[round(v, 3) for v in p.tolist()]}")
```

```text
argmax(no grad)  argmax=0  softmax=[0.25, 0.25, 0.25, 0.25]
softmax-ST       argmax=2  softmax=[0.001, 0.001, 0.998, 0.0]
gumbel-ST        argmax=2  softmax=[0.0, 0.0, 0.999, 0.0]
```

`argmax`만 쓰면 loss가 그래프에 연결되지 않아 logits가 처음 값(모두 0)에 머문다. 결정적 softmax-ST와 Gumbel-ST는 둘 다 2번 범주를 찾았다. 이 문제는 비용이 선형이라 결정적 STE로도 충분하다. Gumbel 잡음은 forward에서 여러 범주를 실제로 뽑아 보게 하므로, 선택 결과에 따라 loss가 비선형으로 바뀌는 문제(예: VAE의 이산 잠재 변수)에서 탐색 역할을 한다. 이 장난감 문제로는 그 차이를 보이지 못했다.

## 5. 실전 적용: MNIST MLP를 4bit·2bit·1bit로 학습

### 5.1 실험 설정

- 데이터: MNIST(LeCun et al.), `torchvision.datasets.MNIST`로 받았다. 학습 60,000장 전체를 GPU에 올려 두고 배치를 인덱싱한다.
- 모델: 784-512-512-10 MLP. 은닉층 두 개의 가중치만 양자화하고 마지막 층과 bias, 활성값은 FP32로 둔다(마지막 층을 남기는 것은 BNN·QAT 논문의 일반적인 관례이다). BNN 설정에서만 활성값도 `sign`으로 이진화하고 그 앞에 `BatchNorm1d`를 넣는다.
- 학습: Adam lr 1e-3, cosine schedule, batch 256, 5 epoch, seed 0·1·2. 표는 평균 ± 표준편차이다.
- 양자화: per-tensor 대칭 양자화이다. $$b$$ bit의 정수 범위를 $$[-Q_P, Q_P]$$, $$Q_P = 2^{b-1}-1$$로 둔다. 그래서 4bit는 15단계, 2bit는 {-1, 0, 1}의 3단계(ternary)이다. 1bit는 XNOR-Net(Rastegari et al., 2016)처럼 $$\mathrm{sign}(w) \cdot \mathrm{mean}\lvert w \rvert$$이다.

스케일 $$s$$를 정하는 방법은 두 가지를 비교한다.

- STE(max-abs): $$s = \max\lvert w \rvert / Q_P$$를 매 step 계산하고 `detach`한다. round에만 STE를 쓴다.
- LSQ(Learned Step Size Quantization, Esser et al., 2020): $$s$$를 파라미터로 학습한다. 초기값은 논문대로 $$2\,\mathrm{mean}\lvert w \rvert / \sqrt{Q_P}$$이고, $$s$$의 기울기에 $$g = 1/\sqrt{N_W Q_P}$$를 곱한다($$N_W$$는 가중치 원소 수).

$$\hat{w} = s \cdot \mathrm{round}\!\left(\mathrm{clip}\!\left(\frac{w}{s}, -Q_P, Q_P\right)\right)$$

LSQ에서 $$s$$의 기울기는 STE를 거쳐 계산된다. $$w/s$$가 범위 안이면 $$\partial \hat{w} / \partial s = \mathrm{round}(w/s) - w/s$$이고, 범위 밖이면 $$\pm Q_P$$이다. 이 식은 autograd가 `ste_round`와 `clamp`의 미분을 조합해 자동으로 만든다.

양자화 층의 핵심 부분은 다음과 같다(`qat_mnist.py`, 학습 루프와 데이터 준비는 줄였다).

```python
def ste_round(x):
    return x + (x.round() - x).detach()

class SignSTE(torch.autograd.Function):
    """forward sign, backward: identity 또는 |x|<=1에서만 통과(clipped)"""
    @staticmethod
    def forward(ctx, x, clipped):
        ctx.save_for_backward(x); ctx.clipped = clipped
        return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        if ctx.clipped:
            g = g * (x.abs() <= 1).to(g.dtype)
        return g, None

def grad_scale(x, s):  # LSQ: 값은 그대로, 기울기만 s배
    return (x - x * s).detach() + x * s

class QLinear(nn.Linear):
    ...
    def qweight(self):
        w = self.weight
        if self.mode == "fp":
            return w
        if self.bits == 1:  # XNOR-Net식: sign(w) * mean|w|
            alpha = w.abs().mean().detach()
            return SignSTE.apply(w, self.clipped) * alpha
        if self.mode == "ste":  # max-abs 스케일 고정, round에 STE
            s = w.abs().max().detach() / self.Qp
            return ste_round(torch.clamp(w / s, -self.Qp, self.Qp)) * s
        if self.mode == "lsq":
            if not self.s_init:
                self.s.data = 2 * w.abs().mean().detach() / self.Qp ** 0.5
                self.s_init = True
            g = 1.0 / (w.numel() * self.Qp) ** 0.5
            s = grad_scale(self.s, g)
            return ste_round(torch.clamp(w / s, -self.Qp, self.Qp)) * s

    def forward(self, x):
        return F.linear(x, self.qweight(), self.bias)
```

`grad_scale`도 detach 트릭이다. forward 값은 $$x$$ 그대로이고 backward에서만 기울기가 $$g$$배가 된다. STE와 같은 원리로 "forward와 backward를 따로 정하는" 도구로 쓸 수 있다.

### 5.2 결과

```text
FP32                     acc  98.26 ± 0.07 %  (  9.0s for 3 seeds)
4bit STE                 acc  98.26 ± 0.04 %  ( 12.2s for 3 seeds)
4bit LSQ                 acc  98.25 ± 0.06 %  (  9.9s for 3 seeds)
2bit STE                 acc  97.00 ± 0.22 %  (  9.4s for 3 seeds)
2bit LSQ                 acc  98.15 ± 0.07 %  ( 11.5s for 3 seeds)
1bit W, identity STE     acc  97.61 ± 0.02 %  (  8.7s for 3 seeds)
1bit W, clipped STE      acc  97.61 ± 0.02 %  ( 10.3s for 3 seeds)
BNN W+A, identity STE    acc  93.71 ± 0.18 %  ( 11.3s for 3 seeds)
BNN W+A, clipped STE     acc  97.21 ± 0.13 %  ( 14.6s for 3 seeds)
```

비교 기준으로 재학습 없는 양자화(PTQ)와 STE를 뺀 반올림도 쟀다(`e5_ptq_curves.py`). PTQ는 FP32로 학습한 같은 seed의 가중치를 그대로 양자화한 것이다.

```text
first-layer weight change (no STE): 0.0
PTQ 4bit               acc  98.25 ± 0.04 %
PTQ 2bit               acc  26.91 ± 0.27 %
PTQ 1bit               acc  95.80 ± 0.55 %
4bit round, STE 없음     acc  89.81 ± 0.41 %
```

| 설정 | 가중치 단계 수 | PTQ (재학습 없음) | QAT (STE로 학습) |
|---|---|---|---|
| FP32 | - | - | 98.26 ± 0.07 % |
| 4bit, max-abs 스케일 | 15 | 98.25 ± 0.04 % | **98.26 ± 0.04 %** |
| 4bit, LSQ | 15 | - | 98.25 ± 0.06 % |
| 4bit, STE 없음 | 15 | - | 89.81 ± 0.41 % |
| 2bit(ternary), max-abs 스케일 | 3 | 26.91 ± 0.27 % | 97.00 ± 0.22 % |
| 2bit(ternary), LSQ | 3 | - | **98.15 ± 0.07 %** |
| 1bit 가중치, identity STE | 2 | 95.80 ± 0.55 % | 97.61 ± 0.02 % |
| 1bit 가중치, clipped STE | 2 | (위와 같음) | 97.61 ± 0.02 % |
| BNN 가중치+활성값, identity STE | 2 | - | 93.71 ± 0.18 % |
| BNN 가중치+활성값, clipped STE | 2 | - | **97.21 ± 0.13 %** |

![MNIST QAT 정확도](/assets/img/posts/pytorch-straight-through-estimator/qat-accuracy.webp)
_그림 2. 막대는 STE로 학습한 QAT 정확도이고, 빨간 선은 같은 비트 수의 PTQ이다. PTQ 2bit는 26.9%로 세로축 아래에 있다. (출처: 직접 작성)_

결과에서 읽을 점은 네 가지이다.

첫째, 4bit에서는 MNIST MLP 정도면 PTQ도 FP32와 거의 같다(98.25%). STE가 필요한 것은 비트 수가 더 낮을 때이다. 같은 4bit라도 STE를 빼면 89.81%로 떨어진다. 첫 층 가중치 변화량이 0.0이므로 양자화된 두 층의 가중치는 초기값에 고정되고 마지막 층과 bias만 학습된 결과이다.

둘째, 2bit에서는 스케일 선택이 결과를 가른다. max-abs 스케일로 PTQ를 하면 26.91%이다. 학습된 FP32 첫 층은 $$\max\lvert w \rvert = 0.1939$$, $$\mathrm{mean}\lvert w \rvert = 0.0219$$이다. ternary에서 0이 아닌 값이 되려면 $$\lvert w \rvert > 0.5\max\lvert w \rvert$$여야 하는데, 이 조건을 만족하는 원소는 0.23%뿐이다(`e6_overhead.py`).

```text
2bit ste: zero fraction of layer0 weights = 0.997, levels=3
2bit lsq: zero fraction of layer0 weights = 0.836, levels=3
FP32 trained layer0: max|w|=0.1939, mean|w|=0.0219, frac |w|>0.5max = 0.0023
```

같은 max-abs 스케일로 QAT를 하면 0 비율이 99.7%인 채로도 97.00%까지 올라간다. 남은 0.3%의 가중치와 FP32 마지막 층이 STE를 거쳐 그 구조에 맞춰 학습된 결과로 보인다. LSQ는 스케일을 학습해 0 비율을 83.6%로 낮추고 98.15%를 얻는다. QAT의 정확도는 STE뿐 아니라 무엇을 반올림하는지(스케일)에도 크게 좌우된다.

셋째, 가중치만 1bit로 만들 때는 identity STE와 clipped STE의 결과가 seed별로 소수 넷째 자리까지 같았다. 잠재 가중치(latent weight)가 $$\lvert w \rvert \le 1$$ 안에 있어서 clipped STE의 마스크가 모두 1이기 때문이다. `nn.Linear` 초기값은 $$\lvert w \rvert \le 1/\sqrt{784} \approx 0.036$$이고, seed 0으로 5 epoch를 학습한 뒤에도 두 층의 $$\max\lvert w \rvert$$는 0.3035와 0.242였다(`e8_latent.py`). 잠재 가중치가 커지는 긴 학습에서는 결과가 갈릴 수 있다.

넷째, 활성값까지 `sign`으로 이진화하면 clipped STE가 3.5%p 높다. 활성값 입력은 BatchNorm 뒤라서 표준정규에 가깝고, 상당한 비율이 $$\lvert x \rvert > 1$$에 있다.

### 5.3 BNN에서 clipped STE가 하는 일

seed 0으로 한 epoch씩 학습하면서 테스트 정확도와 첫 `sign` 입력 가운데 $$\lvert x \rvert > 1$$인 비율을 기록했다(이 실험만 epoch마다 cosine schedule을 새로 시작한다).

```text
identity [92.35, 93.16, 93.46, 93.7, 93.45] [0.312, 0.312, 0.311, 0.311, 0.31]
clipped [94.87, 96.27, 96.84, 97.05, 96.86] [0.319, 0.323, 0.329, 0.333, 0.34]
```

![BNN 학습 곡선](/assets/img/posts/pytorch-straight-through-estimator/bnn-curves.webp)
_그림 3. 왼쪽: 활성값까지 이진화한 BNN의 epoch별 정확도이다. 오른쪽: 첫 sign 입력 중 \|x\|>1인 비율로, clipped STE가 기울기를 0으로 만드는 원소의 몫이다. (출처: 직접 작성)_

활성값의 약 31~34%가 포화 구간에 있다. identity STE는 이 원소에도 기울기를 보낸다. 그런데 이 원소는 값을 조금 바꿔도 `sign` 출력이 바뀌지 않으므로, 보낸 기울기는 loss를 바꾸지 못하는 방향의 신호이다. clipped STE는 이 신호를 끊고 경계 근처($$\lvert x \rvert \le 1$$) 원소의 기울기만 남긴다. 이 해석은 Hubara et al.(2016)이 clipped STE를 제안한 근거와 같은 방향이다. 다만 이 실험은 결과 차이를 보였을 뿐 원인을 따로 분리해 검증하지는 않았다.

## 6. 측정: fake quantization의 학습 비용

fake quantization은 FP32 연산 위에 양자화·역양자화를 더하므로 학습은 오히려 느려진다. 은닉층을 2048로 키우고 batch 1024로 학습 step 하나(forward + backward + Adam)의 시간을 쟀다. 측정값은 워밍업 20 step 뒤 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=2.0)`의 중앙값이고, 최대 메모리는 `torch.cuda.max_memory_allocated`이다. 다른 GPU 작업이 없는 상태에서 쟀다.

```text
FP32       median  6.449 ms  (IQR 0.047 ms, n=31)  peak  360.2 MiB
4bit STE   median  8.505 ms  (IQR 0.075 ms, n=24)  peak  404.5 MiB
4bit LSQ   median  9.382 ms  (IQR 0.076 ms, n=22)  peak  420.5 MiB
1bit W     median  7.797 ms  (IQR 0.090 ms, n=26)  peak  376.2 MiB
BNN W+A    median  8.594 ms  (IQR 0.069 ms, n=24)  peak  392.6 MiB
```

| 설정 (784-2048-2048-10, batch 1024, FP32) | step 중앙값 | FP32 대비 | 최대 메모리 |
|---|---|---|---|
| FP32 | **6.449 ms** | 1.00× | **360.2 MiB** |
| 4bit STE (max-abs) | 8.505 ms | 1.32× | 404.5 MiB |
| 4bit LSQ | 9.382 ms | 1.45× | 420.5 MiB |
| 1bit 가중치 | 7.797 ms | 1.21× | 376.2 MiB |
| BNN 가중치+활성값 | 8.594 ms | 1.33× | 392.6 MiB |

추가 비용은 원소별 연산(나눗셈, clamp, round, 곱셈)과 그 backward에서 나온다. 4bit STE는 `w / s`, `clamp`, `round`, `* s`가 모두 가중치 크기의 임시 텐서를 만들고, `clamp`와 나눗셈은 backward를 위해 입력을 저장한다. LSQ는 여기에 스케일의 기울기 계산(가중치 전체에 대한 합)이 더해진다. 이 모델에서는 행렬곱이 작아서 원소별 연산의 몫이 크게 보인다. 큰 모델에서는 이 비율이 줄어들 것으로 예상하지만 이 글에서 재지는 않았다. 정수 연산으로 실제 속도 이득을 얻으려면 학습이 끝난 뒤 양자화 커널로 변환해야 한다. 이 과정은 [49번 글]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %})에서 다룬다.

## 7. 한계와 체크리스트

### 7.1 기울기 불일치(gradient mismatch)

STE의 기울기는 실제 loss의 기울기가 아니다. forward는 $$\mathrm{round}(x)$$를 계산하는데 backward는 $$x$$의 기울기를 쓰므로 두 함수가 다르다. Yin et al.(2019)은 활성값 양자화 신경망에서 STE 방향이 언제 "거친 기울기(coarse gradient)"로서 loss를 줄이는 하강 방향이 되는지 분석했다. 이 논문은 대리 함수에 따라 결과가 다르다고 보고한다. identity STE는 일부 설정에서 학습을 불안정하게 만들고 clipped ReLU 같은 대리 함수가 더 낫다는 것이다. 5.3의 BNN 결과도 같은 방향이다.

3.2의 회귀 실험에서 마지막 `w`가 [2.6, 0.6, -1.5]처럼 반올림 경계 근처에 멈춘 것도 이 불일치에서 나온다. `round(w)`가 목표에 맞는 순간 loss와 기울기가 0이 되므로, 잠재 값을 경계에서 멀리 떨어뜨리는 신호가 없다. 실제 QAT에서는 이런 잠재 가중치가 경계를 넘나들며 양자화 값이 매 step 진동할 수 있다. 이 글의 실험으로 진동을 재지는 않았다.

### 7.2 체크리스트

- 이산 연산 앞의 파라미터가 실제로 움직이는지 확인한다. loss가 내려가도 마지막 층만 학습되고 있을 수 있다. 학습 전후 가중치 차이나 `param.grad.abs().max()`를 본다.
- detach 트릭은 `x + (q(x) - x).detach()` 순서를 지킨다. `q(x).detach() + x`처럼 쓰면 forward 값이 $$q(x) + x$$가 되어 틀린다.
- 기울기 규칙이 입력에 의존하면(clipped STE, 범위 마스크) `autograd.Function`으로 쓰는 편이 읽기 쉽다. 이때 `backward`가 forward 입력 개수만큼 값을 돌려주는지 확인한다(위 `SignSTE`는 `clipped` 인자 몫으로 `None`을 돌려준다).
- `sign(0) = 0`이다. 이진화가 필요하면 `torch.where(x >= 0, 1, -1)`처럼 0의 처리를 정한다.
- 양자화 스케일을 고정할 때는 0으로 가는 가중치 비율을 확인한다. 낮은 비트에서 max-abs 스케일은 대부분의 가중치를 0으로 만든다. LSQ처럼 스케일을 학습하거나 percentile 기반 스케일을 쓴다.
- 활성값을 이진화할 때는 clipped STE를 기본으로 두고, 그 앞에 BatchNorm을 넣어 입력 분포를 경계 근처로 모은다.
- fake quantization은 학습을 느리게 한다(이 글의 MLP에서 1.2~1.45배). 실제 속도·메모리 이득은 정수 커널로 변환한 뒤에 생긴다.

## 8. 정리

`round`, `sign`, `argmax`의 기울기는 0이거나 정의되지 않아서 이 연산 앞의 파라미터는 일반 autograd로는 학습되지 않는다. STE는 forward에 이산 연산을 그대로 두고 backward에 항등이나 hardtanh 같은 대리 함수의 기울기를 넣는다. PyTorch에서는 `x + (q(x) - x).detach()` 한 줄이나 `autograd.Function`으로 구현한다. 내장 `fake_quantize_per_tensor_affine`과 `F.gumbel_softmax(hard=True)`도 같은 원리이다.

MNIST MLP 실험에서 STE를 쓴 QAT는 4bit에서 FP32와 같은 98.26%를 냈고, ternary 2bit에서 LSQ와 함께 98.15%를 냈다. STE를 빼면 4bit도 89.81%로 떨어졌다. 활성값까지 이진화한 BNN에서는 clipped STE가 identity STE보다 3.5%p 높았다. STE의 기울기는 근사이므로 스케일 선택, 대리 함수, 포화 구간 처리가 결과를 좌우한다.

커스텀 backward의 구조와 `gradcheck`는 [17번 글]({% post_url 2025-04-24-pytorch-custom-autograd-function %}), autograd 그래프와 `detach`의 동작은 [16번 글]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}), INT8 PTQ·QAT 워크플로는 [49번 글]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %})에서 이어진다. 양자화의 기본 개념은 [모델 압축 입문]({% post_url 2025-07-24-pruning-and-quantization %}), BNN 연구 흐름은 [이진 신경망(BNN) 총정리]({% post_url 2025-07-27-binary-neural-networks %})에 정리했다.

## 참고 자료

- Y. Bengio, N. Léonard, A. Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation," 2013. [arXiv:1308.3432](https://arxiv.org/abs/1308.3432)
- I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, Y. Bengio, "Binarized Neural Networks," NeurIPS 2016. [arXiv:1602.02830](https://arxiv.org/abs/1602.02830)
- M. Rastegari, V. Ordonez, J. Redmon, A. Farhadi, "XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks," ECCV 2016. [arXiv:1603.05279](https://arxiv.org/abs/1603.05279)
- S. K. Esser et al., "Learned Step Size Quantization," ICLR 2020. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153)
- E. Jang, S. Gu, B. Poole, "Categorical Reparameterization with Gumbel-Softmax," ICLR 2017. [arXiv:1611.01144](https://arxiv.org/abs/1611.01144)
- C. J. Maddison, A. Mnih, Y. W. Teh, "The Concrete Distribution," ICLR 2017. [arXiv:1611.00712](https://arxiv.org/abs/1611.00712)
- P. Yin et al., "Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets," ICLR 2019. [arXiv:1903.05662](https://arxiv.org/abs/1903.05662)
- PyTorch 소스: [tools/autograd/derivatives.yaml](https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml) (`round`, `sign`의 기울기), [torch/nn/functional.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/functional.py) (`gumbel_softmax`), [torch/ao/quantization/fake_quantize.py](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/fake_quantize.py), [torch/ao/quantization/_learnable_fake_quantize.py](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/_learnable_fake_quantize.py) (LSQ 방식의 내장 구현)
- PyTorch 문서: [torch.fake_quantize_per_tensor_affine](https://docs.pytorch.org/docs/stable/generated/torch.fake_quantize_per_tensor_affine.html), [torch.nn.functional.gumbel_softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gumbel_softmax.html), [Extending torch.autograd](https://docs.pytorch.org/docs/stable/notes/extending.html)
- MNIST: Y. LeCun, C. Cortes, C. J. C. Burges, torchvision `datasets.MNIST`로 받음. [torchvision 문서](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
