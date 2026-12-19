---
title: "[PyTorch] Loss가 NaN이 되는 원인 추적: detect_anomaly와 gradient norm 모니터링"
date: 2026-09-25 23:14:00 +0900
last_modified_at: 2026-10-24 17:40:00 +0900
categories: [PyTorch, Deployment]
tags: [pytorch, nan, debugging, autograd, detect-anomaly, gradient-clipping, amp, numerical-stability]
description: "학습 도중 loss가 NaN이 될 때 처음 생긴 위치를 찾는 방법을 정리한다. 원인을 데이터·수치·최적화·코드로 나눠 재현하고, detect_anomaly와 forward hook, gradient norm 로깅으로 추적하는 과정을 RTX 3060에서 측정한다."
math: true
---

> - **먼저 읽을 글**: [Forward·Backward hook]({% post_url 2025-04-28-pytorch-hooks-grad-cam %}), [AMP와 GradScaler]({% post_url 2026-01-13-pytorch-amp-gradscaler %})
> - **다루는 API**: `torch.autograd.set_detect_anomaly`, `register_forward_hook`, `torch.nn.utils.clip_grad_norm_`, `torch.amp.GradScaler`, `torch.nan_to_num`
{: .prompt-tip }

> 학습이 1,000 step 넘게 멀쩡히 돌다가 로그에 `loss=nan`이 찍힌다. 그 뒤로는 모든 step이 NaN이고 체크포인트의 가중치도 전부 NaN이다. 어느 배치, 어느 층, 어느 연산에서 처음 NaN이 생겼는지 알아야 고칠 수 있는데, NaN은 한 번 생기면 그래프 전체로 퍼져 흔적을 지운다.

NaN은 퍼지는 속도가 빨라서 추적하기 어렵다. IEEE 754에서 NaN이 들어간 산술은 결과가 거의 모두 NaN이고, `0 × inf`, `inf − inf`, `inf / inf`도 NaN이다. 한 원소가 NaN이 되면 다음 행렬곱에서 그 행 전체가, 다음 정규화에서 배치 전체가, `optimizer.step()` 뒤에는 파라미터 전체가 NaN이 된다. 이 글은 원인을 네 갈래로 나눠 하나씩 재현한 다음, NaN이 처음 생긴 위치를 좁혀 가는 도구 세 가지(anomaly mode, 층별 hook, gradient norm 로깅)를 차례로 실험한다.

## 1. 원인 분류

![NaN의 네 가지 원인](/assets/img/posts/pytorch-nan-loss-debugging/nan-causes.webp)
_그림 1. Loss NaN의 원인을 데이터·수치 연산·최적화·코드로 나눈 지도이다. 어느 갈래든 한 번 생긴 NaN은 이후 연산 전체로 퍼진다. (출처: 직접 작성)_

갈래마다 증상이 다르다.

| 갈래 | 대표 원인 | 처음 나타나는 곳 | 시점 |
|---|---|---|---|
| 데이터 | 입력·라벨의 NaN·inf, 분산 0인 정규화 | forward 첫 층 | 특정 배치에서 갑자기 |
| 수치 연산 | `log(0)`, `sqrt(0)` 미분, `exp` overflow, FP16 범위 초과 | forward 또는 backward 중간 연산 | 값이 경계에 닿을 때 |
| 최적화 | 학습률 과대, gradient 폭발 | 가중치 업데이트 뒤 | grad norm이 수십 step에 걸쳐 커진 뒤 |
| 코드 | eps 없는 분모, 전부 가린 마스크 | 직접 짠 연산 | 드문 입력 패턴에서 |

데이터와 코드 갈래는 forward에서 바로 드러나는 경우가 많다. 수치 연산 갈래 가운데 미분 쪽 원인은 forward 값이 멀쩡하고 backward에서만 NaN이 생겨 찾기 어렵다. 최적화 갈래는 NaN 직전 수십 step 동안 gradient norm이 커지는 전조가 있어 로그로 미리 볼 수 있다.

## 2. 원인별 최소 재현

아래 코드는 `e1_causes.py`에서 원인마다 몇 줄씩 떼어 온 것이다. 모두 CPU FP32에서 돌렸다(6번만 FP16).

### 2.1 데이터: 입력 NaN과 분산 0 정규화

```python
x = torch.randn(8, 4); x[3, 2] = float("nan")
lin = torch.nn.Linear(4, 1)
loss = F.mse_loss(lin(x), torch.zeros(8, 1))
loss.backward()
print("loss:", loss.item(), "| weight.grad 유한?", torch.isfinite(lin.weight.grad).all().item())

y = torch.full((8,), 3.0)                    # 한 배치의 라벨이 전부 같다
y_norm = (y - y.mean()) / y.std()
print("y.std():", y.std().item(), "| y_norm[:3]:", y_norm[:3].tolist())
```

```text
== 1) 데이터: 입력에 NaN 하나 ==
loss: nan | weight.grad 유한? False
== 2) 데이터: 라벨 정규화 분모 0 ==
y.std(): 0.0 | y_norm[:3]: [nan, nan, nan]
```

32개 원소 가운데 하나가 NaN이어도 평균 loss는 NaN이고 `weight.grad`에도 NaN이 들어간다. 배치 단위 표준화는 라벨이 모두 같은 배치에서 `0/0`이 된다. 회귀 데이터를 시간순으로 자르거나 클래스별로 정렬해 두었을 때 자주 생긴다.

### 2.2 수치: log(0), sqrt(0), exp overflow

```python
p = torch.sigmoid(torch.tensor([-200.0, 0.0, 200.0]))
print("sigmoid:", p.tolist())
print("log(sigmoid):", torch.log(p).tolist())
print("logsigmoid:  ", F.logsigmoid(torch.tensor([-200.0, 0.0, 200.0])).tolist())

v = torch.zeros(3, requires_grad=True)
torch.sqrt((v ** 2).sum()).backward()
print("forward 값: 0.0 | grad:", v.grad.tolist())
v.grad = None
torch.linalg.vector_norm(v).backward()
print("vector_norm grad:", v.grad.tolist())

z = torch.tensor([10.0, 100.0, 1000.0])
naive = torch.exp(z) / torch.exp(z).sum()
print("exp(z):", torch.exp(z).tolist())
print("naive softmax:", naive.tolist())
print("torch.softmax:", torch.softmax(z, 0).tolist())
```

```text
== 3) 수치: log(0) ==
sigmoid: [0.0, 0.5, 1.0]
log(sigmoid): [-inf, -0.6931471824645996, 0.0]
logsigmoid:   [-200.0, -0.6931471824645996, 0.0]
== 4) 수치: sqrt(0)의 미분 ==
forward 값: 0.0 | grad: [nan, nan, nan]
vector_norm grad: [0.0, 0.0, 0.0]
== 5) 수치: exp overflow ==
exp(z): [22026.46484375, inf, inf]
naive softmax: [0.0, nan, nan]
torch.softmax: [0.0, 0.0, 1.0]
```

FP32 `sigmoid(-200)`은 0으로 underflow되고 그 `log`는 `-inf`이다. `F.logsigmoid`는 같은 값을 `-200`으로 정확히 낸다. 이진 분류에서 `torch.log(torch.sigmoid(x))`나 `F.binary_cross_entropy(torch.sigmoid(x), y)` 대신 `F.binary_cross_entropy_with_logits`를 쓰는 이유가 이것이다.

`sqrt`는 forward 값이 0으로 멀쩡하지만 미분 $$\frac{1}{2\sqrt{u}}$$가 0에서 inf이다. 위쪽 gradient 0과 곱해지면 `0 × inf = NaN`이 된다. `torch.linalg.vector_norm`은 0에서 subgradient 0을 돌려주도록 backward가 따로 정의되어 있어 NaN이 생기지 않는다. 직접 짠 L2 거리, 코사인 유사도, 대조 학습 loss에서 자주 나오는 함정이다.

`exp(100)`은 FP32 최대값(약 $$3.4 \times 10^{38}$$, `exp(88.7)` 근처)을 넘어 inf가 되고 `inf/inf`는 NaN이다. `torch.softmax`는 최대값을 빼고 계산하므로 같은 입력에서도 안전하다.

### 2.3 수치: FP16 범위와 torch.where

```python
a = torch.full((1024,), 10.0, dtype=torch.float16)
print("FP16 max:", torch.finfo(torch.float16).max)
print("(a*a).sum() fp16:", (a * a).sum().item(), "| fp32:", (a.float() * a.float()).sum().item())
print("a*a*1000 fp16:", (a * a * 1000)[0].item())

t = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
out = torch.where(t > 0, torch.log(t), torch.zeros_like(t))
out.sum().backward()
print("forward:", out.tolist(), "| grad:", t.grad.tolist())
```

```text
== 6) 수치: FP16 overflow ==
FP16 max: 65504.0
(a*a).sum() fp16: inf | fp32: 102400.0
a*a*1000 fp16: inf
== 7) 수치: torch.where 함정 ==
forward: [0.0, 0.0, 0.6931471824645996] | grad: [-0.0, nan, 0.5]
```

FP16 최대값은 65504이다. 값 100짜리 1,024개를 더한 102,400은 FP32로는 평범한 수지만 FP16에서는 inf이다. 반정밀도의 범위 문제는 [FP16·BF16·FP8 비교]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})에서 자세히 다룬다.

`torch.where`는 forward에서는 NaN을 가려도 backward에서는 가리지 못한다. 버리는 쪽 분기 `log(t)`의 미분 $$1/t$$이 `t=0`에서 inf이고, `where`의 backward가 그 분기에 넘기는 gradient 0과 곱해져 NaN이 된다. 해결하려면 분기 안의 입력 자체를 안전한 값으로 바꾼다(`torch.log(torch.where(t > 0, t, 1.0))`).

### 2.4 코드: eps 없는 분모와 전부 가린 마스크

```python
h = torch.ones(2, 6, requires_grad=True)   # 상수 activation
def my_ln(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)
o = my_ln(h)
print("forward:", o[0].tolist())
print("F.layer_norm:", F.layer_norm(h, (6,))[0].tolist())
```

```text
== 8) 코드: 정규화 분모 0 (eps 없는 layernorm) ==
forward: [nan, nan, nan, nan, nan, nan]
F.layer_norm: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

`F.layer_norm`은 분모에 `eps=1e-5`를 더하므로(정확히는 $$\sqrt{\mathrm{Var}[x] + \epsilon}$$) 상수 입력에서도 0을 낸다. 직접 짠 정규화는 eps를 빼먹거나 `std() + eps`처럼 루트 밖에 더하는 경우가 많다. 루트 밖 eps도 NaN은 막지만 gradient 크기가 다르다(`e7_check.py`, 상수 입력에 가중치 `0..5`를 곱한 합을 backward).

```python
w = torch.arange(6.0)
h = torch.ones(6, requires_grad=True)
(w * (h - h.mean()) / (h.std() + 1e-5)).sum().backward(); print("std()+eps grad:", h.grad.tolist())
h.grad = None
(w * (h - h.mean()) / torch.sqrt(h.var() + 1e-5)).sum().backward(); print("sqrt(var+eps) grad:", h.grad.tolist())
```

```text
std()+eps grad: [-250000.0, -150000.0, -50000.0, 50000.0, 150000.0, 250000.0]
sqrt(var+eps) grad: [-790.5695190429688, -474.34173583984375, -158.11395263671875, 158.11383056640625, 474.34161376953125, 790.5693969726562]
```

분모가 $$\epsilon$$이면 gradient가 $$1/\epsilon$$ 규모($$10^{5}$$)로 커지고, $$\sqrt{\epsilon}$$이면 $$1/\sqrt{\epsilon}$$ 규모($$10^{2.5}$$)에 그친다. 루트 밖 eps는 4.2절의 gradient 폭발로 이어지기 쉽다.

어텐션 마스크가 한 행 전체를 가리는 경우도 같은 갈래이다(`e1b_mask.py`).

```python
s = torch.randn(2, 4)
mask = torch.tensor([[True, True, False, False], [False, False, False, False]])  # 두 번째 행은 전부 가림
print(torch.softmax(s.masked_fill(~mask, float("-inf")), -1))
print(torch.softmax(s.masked_fill(~mask, torch.finfo(s.dtype).min), -1))
```

```text
tensor([[0.8664, 0.1336, 0.0000, 0.0000],
        [   nan,    nan,    nan,    nan]])
tensor([[0.8664, 0.1336, 0.0000, 0.0000],
        [0.2500, 0.2500, 0.2500, 0.2500]])
```

모든 원소가 `-inf`인 행의 softmax는 최대값을 빼는 단계에서 `-inf − (-inf) = NaN`이 된다. 패딩만 있는 시퀀스가 배치에 섞일 때 나온다. `-inf` 대신 `torch.finfo(dtype).min`으로 채우면 균등 분포가 되어 NaN은 피하고, 그 행의 출력은 뒤에서 마스크로 버린다.

## 3. detect_anomaly로 backward NaN의 출처 찾기

forward NaN은 중간값을 찍어 보면 찾을 수 있다. 어려운 쪽은 forward는 멀쩡한데 backward에서만 NaN이 생기는 경우이다. autograd의 anomaly mode는 이럴 때 쓰는 도구이다.

### 3.1 동작

`torch/autograd/anomaly_mode.py`의 docstring은 anomaly mode가 두 가지를 한다고 적는다.

- forward를 anomaly mode에서 돌리면, backward가 실패했을 때 그 backward 함수를 만든 forward 연산의 traceback을 출력한다.
- `check_nan=True`(기본값)이면 NaN을 만든 backward 계산에서 오류를 낸다.

`detect_anomaly`와 `set_detect_anomaly`는 모두 `torch.set_anomaly_enabled(mode, check_nan)`을 부르는 얇은 래퍼이다. 첫째 기능에 쓰려고 autograd는 forward에서 노드를 만들 때마다 현재 Python 스택을 노드의 metadata에 저장한다. 둘째 기능은 C++ 엔진(`torch/csrc/autograd/engine.cpp`)이 맡는다. 엔진은 각 backward 함수를 부른 뒤 출력마다 `isnan(output).any()`를 검사하고, 참이면 `Function '...' returned nan values in its Nth output.` 오류를 낸다. GPU 텐서에서는 이 검사 때문에 `.item()`에 해당하는 동기화가 노드마다 일어난다.

### 3.2 실험: relu 뒤에 숨은 sqrt

`e2_anomaly.py`는 출력 전에 L2 정규화를 직접 짠 작은 모델이다. `fc1`의 bias를 -10으로 두어 ReLU 출력이 모두 0이 되게 했다.

```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 1)
    def forward(self, x):
        h = torch.relu(self.fc1(x))
        d = torch.sqrt((h ** 2).sum(-1, keepdim=True))  # 행이 전부 0이면 미분이 NaN
        return self.fc2(h / (d + 1e-6))

net = Net()
x = torch.randn(16, 4)
with torch.no_grad():
    net.fc1.bias.fill_(-10.0)   # relu 출력을 전부 0으로 만든다

print("== anomaly 없이 ==")
loss = net(x).pow(2).mean()
loss.backward()
print("loss:", loss.item(), "| fc1.weight.grad NaN?", net.fc1.weight.grad.isnan().any().item())
net.zero_grad()

print("== set_detect_anomaly(True) ==")
with torch.autograd.set_detect_anomaly(True):
    loss = net(x).pow(2).mean()
    try:
        loss.backward()
    except RuntimeError as e:
        print("RuntimeError:", e)
```

```text
== anomaly 없이 ==
loss: 0.02458597905933857 | fc1.weight.grad NaN? False
== set_detect_anomaly(True) ==
RuntimeError: Function 'SqrtBackward0' returned nan values in its 0th output.
```

표준 오류에는 다음 경고가 먼저 찍힌다(경로 일부 그대로).

```text
D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\autograd\graph.py:869: UserWarning: Error detected in SqrtBackward0. Traceback of forward call that caused the error:
  File "D:\pytorch-blog-lab\47-pytorch-nan-loss-debugging\e2_anomaly.py", line 28, in <module>
    loss = net(x).pow(2).mean()
  File "D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\nn\modules\module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\nn\modules\module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
  File "D:\pytorch-blog-lab\47-pytorch-nan-loss-debugging\e2_anomaly.py", line 11, in forward
    d = torch.sqrt((h ** 2).sum(-1, keepdim=True))  # 행이 전부 0이면 미분이 NaN
 (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\autograd\python_anomaly_mode.cpp:127.)
```

출력은 세 단계로 읽는다.

1. 오류 메시지의 `SqrtBackward0`가 NaN을 만든 backward 노드이다. 이름은 forward 연산 이름에 `Backward0`이 붙은 형태이다.
2. 경고의 traceback 마지막 줄(`e2_anomaly.py, line 11`)이 그 노드를 만든 forward 코드 위치이다. 이것이 anomaly mode의 첫째 기능이다.
3. `module.py`의 `_call_impl` 줄은 `nn.Module.__call__`을 거친 흔적이므로 건너뛴다.

이 실험에는 함정이 하나 더 있다. anomaly mode 없이 돌렸을 때 `fc1.weight.grad`에는 NaN이 없다. `SqrtBackward0`가 만든 NaN이 `ReluBackward0`에 이르면, ReLU의 backward는 입력이 음수인 위치의 gradient를 마스크로 0으로 바꾼다. 그 결과 NaN이 파라미터까지 오지 않았다. 반대로 anomaly mode는 중간 노드의 NaN에도 오류를 내므로, 실제 학습에 해가 없던 NaN을 잡을 수도 있다. 이 상태에서 bias가 조금만 움직여 ReLU가 일부 열리면 NaN은 그대로 파라미터로 간다. 숨어 있는 NaN도 고칠 대상으로 보는 편이 안전하다.

### 3.3 inf는 잡지 않는다

`check_nan`은 이름 그대로 NaN만 검사한다(`e4_hooks.py`).

```python
a = torch.tensor([0.0, 1.0], requires_grad=True)
with torch.autograd.set_detect_anomaly(True):
    (1 / a).sum().backward()        # backward 값 -1/a^2 -> -inf
print("inf grad, 오류 없음:", a.grad.tolist())
```

```text
== anomaly 모드는 inf를 잡나 ==
inf grad, 오류 없음: [-inf, -1.0]
```

inf gradient는 오류 없이 파라미터에 도착한다. inf는 다음 step의 `optimizer.step()`이나 정규화에서 NaN으로 바뀌므로, anomaly mode가 가리키는 위치가 inf가 처음 생긴 위치보다 뒤일 수 있다. inf까지 잡으려면 4장의 hook이나 `clip_grad_norm_` 반환값을 같이 본다.

### 3.4 비용

`e5_cost.py`는 RTX 3060에서 forward+backward 1회에 걸리는 시간을 anomaly mode 끔, 켬(`check_nan=False`), 켬(`check_nan=True`) 세 조건으로 쟀다. `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=2.0)`로 재고, 각 조건 앞에 워밍업 10회를 돌렸다. 모델은 FP32이다.

```python
def step(model, x, mode):
    if mode == "off":
        model(x).float().pow(2).mean().backward()
    else:
        with torch.autograd.set_detect_anomaly(True, check_nan=(mode == "on")):
            model(x).float().pow(2).mean().backward()
```

```text
MLP 8층, 배치 256       off   median 3.956 ms (runs=51, iqr 0.450 ms)
MLP 8층, 배치 256       trace median 34.930 ms (runs=54, iqr 8.962 ms)
MLP 8층, 배치 256       on    median 34.352 ms (runs=58, iqr 3.064 ms)
CNN 7층, 32x3x64x64   off   median 38.025 ms (runs=53, iqr 1.360 ms)
CNN 7층, 32x3x64x64   trace median 64.825 ms (runs=31, iqr 3.253 ms)
CNN 7층, 32x3x64x64   on    median 74.987 ms (runs=27, iqr 3.480 ms)
```

![anomaly mode 비용](/assets/img/posts/pytorch-nan-loss-debugging/anomaly-cost.webp)
_그림 2. anomaly mode를 켰을 때 forward+backward 1회 시간이다. GPU 계산이 짧은 MLP는 8.8배, 계산이 긴 CNN은 2.0배 느려진다. (출처: 직접 작성)_

| 모델 | 끔 | 켬, check_nan=False | 켬, check_nan=True |
|---|---|---|---|
| MLP 8층(1024), 배치 256 | **3.96 ms** | 34.93 ms (×8.8) | 34.35 ms (×8.7) |
| CNN 7층(64ch), 32×3×64×64 | **38.03 ms** | 64.83 ms (×1.7) | 74.99 ms (×2.0) |

늘어난 시간은 대부분 NaN 검사가 아니라 traceback 저장에서 나온다. `check_nan=False`만으로 MLP가 8.8배 느려졌다. 노드마다 Python 스택을 떠 두는 비용은 GPU 계산량과 무관한 고정 비용이라, 커널이 짧은 모델일수록 배율이 커진다. CNN에서는 `check_nan=True`가 10 ms를 더 쓴다. 노드마다 GPU 동기화가 끼어 CPU가 커널을 미리 쌓아 두지 못하기 때문으로 보인다. 어느 쪽이든 학습 전체에 켜 둘 도구는 아니다. NaN이 난 배치를 저장해 두었다가 그 배치 하나만 anomaly mode로 다시 돌리는 방식이 맞다.

## 4. 학습 중 감시: forward hook과 gradient norm

anomaly mode는 원인 배치를 알 때 쓰는 현미경이다. 몇천 step에 한 번 터지는 NaN을 잡으려면 학습 루프에 싼 감시 장치를 두고, 터진 순간의 상태를 남겨야 한다.

### 4.1 층별 isfinite hook

[Forward·Backward hook 글]({% post_url 2025-04-28-pytorch-hooks-grad-cam %})의 `register_forward_hook`을 모든 하위 모듈에 걸면, forward에서 처음 비유한(non-finite) 값을 낸 층을 찾을 수 있다. forward hook은 모듈 실행 순서대로 불리므로, 처음 걸린 hook이 붙은 층이 NaN·inf가 처음 나타난 층이다. 아래 모델의 `Scale`은 일부러 넣은 버그 층이다.

```python
class Scale(nn.Module):           # 버그 있는 층: 값을 크게 키운 뒤 exp
    def forward(self, x):
        return torch.exp(x * 30)

net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), Scale(),
                    nn.Linear(32, 32), nn.LayerNorm(32), nn.Linear(32, 1))

def install_nan_hooks(model):
    handles = []
    for name, m in model.named_modules():
        if name == "":
            continue
        def hook(mod, inp, out, name=name):
            if isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
                bad = (~torch.isfinite(out)).sum().item()
                inp_ok = all(torch.isfinite(i).all().item() for i in inp if isinstance(i, torch.Tensor))
                raise RuntimeError(f"[{name}] {type(mod).__name__} 출력 비유한 {bad}/{out.numel()}개, "
                                   f"입력은 유한={inp_ok}")
        handles.append(m.register_forward_hook(hook))
    return handles

x = torch.randn(8, 16) * 3
print("hook 없이 loss:", net(x).pow(2).mean().item())
hs = install_nan_hooks(net)
try:
    net(x)
except RuntimeError as e:
    print(e)
for h in hs: h.remove()
```

```text
hook 없이 loss: nan
[5] LayerNorm 출력 비유한 96/256개, 입력은 유한=True
```

hook은 `LayerNorm`을 지목한다. 그런데 버그는 `LayerNorm`이 아니라 두 층 앞의 `Scale`에 있다. `exp(x * 30)`은 inf까지는 가지 않았지만 $$10^{26}$$ 크기의 값을 냈고, `LayerNorm` 안에서 분산을 구하며 제곱한 값이 FP32 범위를 넘었다. "처음 비유한 값을 낸 층"과 "원인 층"은 다를 수 있다. 그래서 hook에서 유한 여부와 함께 최대 절댓값을 기록하면 원인이 더 잘 보인다(`e4b_amax.py`, 모델 정의와 표 출력 부분은 생략).

```python
stats = []
def hook(mod, inp, out, name=None):
    stats.append((name, type(mod).__name__, out.abs().nan_to_num(nan=float("nan")).max().item(),
                  torch.isfinite(out).all().item()))
for n, m in net.named_modules():
    if n: m.register_forward_hook(lambda mod, i, o, n=n: hook(mod, i, o, n))
```

```text
층    종류             max|out| 유한
0    Linear            5.116 True
1    ReLU              4.612 True
2    Linear            2.053 True
3    Scale         5.624e+26 True
4    Linear        9.866e+25 True
5    LayerNorm           nan False
6    Linear              nan False
```

`Scale`에서 최대 절댓값이 2에서 $$5.6 \times 10^{26}$$으로 뛴다. 이 표가 있으면 NaN이 나기 전 단계에서 값이 비정상으로 커진 층을 찾을 수 있다. hook마다 `.item()`을 부르므로 GPU에서는 층마다 동기화가 생긴다. 평소에는 N step마다 한 번만 켜거나, 통계를 GPU 텐서로 모아 두었다가 한 번에 꺼내는 방식으로 비용을 줄인다.

### 4.2 gradient norm 로깅과 폭발 전조

최적화 갈래의 NaN은 갑자기 생기지 않는다. `e3_explode.py`는 Tanh MLP(32→256→256→1)를 SGD(momentum 0.9)로 학습하면서 학습률을 1e-3에서 1까지 1,500 step에 걸쳐 지수적으로 키운다. step마다 층별 weight gradient norm과 전체 norm을 기록한다. 전체 norm은 `clip_grad_norm_`의 반환값을 그대로 쓴다.

```python
for step in range(steps):
    lr = 1e-3 * (10 ** (3 * step / steps))      # 1e-3 -> 1 로 지수 증가
    for g in opt.param_groups: g["lr"] = lr
    idx = torch.randint(0, 4096, (128,), device=dev)
    loss = (net(X[idx]) - Y[idx]).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    layer = {n: p.grad.norm().item() for n, p in net.named_parameters() if n.endswith("weight")}
    total = nn.utils.clip_grad_norm_(net.parameters(), clip if clip else float("inf"))
    log.append(dict(step=step, lr=lr, loss=loss.item(), total=total.item(), **layer))
    if not math.isfinite(loss.item()):
        break
    opt.step()
```

`clip=None`일 때는 `max_norm=inf`로 불러 잘라 내지 않고 norm만 얻는다. NaN 직전 6 step의 로그는 다음과 같다.

```text
clip=None: 마지막 step=1201, 첫 비유한 loss step=1201
  step 1196 lr=0.247 loss=2.902e+13 total=7.392e+10 0=1.31e+05 2=7.38e+10 4=9.19e+07
  step 1197 lr=0.248 loss=2.99e+16 total=1.385e+13 0=2.31e+12 2=1.36e+13 4=2.91e+09
  step 1198 lr=0.249 loss=2.386e+19 total=4.402e+16 0=9.66e+12 2=4.39e+16 4=7.98e+10
  step 1199 lr=0.250 loss=1.85e+22 total=9.976e+18 0=4.81e+13 2=9.96e+18 4=2.1e+12
  step 1200 lr=0.251 loss=1.4e+25 total=inf 0=0 2=inf 4=5.99e+13
  step 1201 lr=0.252 loss=nan total=nan 0=nan 2=nan 4=nan
clip=1.0: 마지막 step=1499, 첫 비유한 loss step=None
  step 1494 lr=0.973 loss=19.46 total=54.42 0=7.21 2=14.2 4=52
  step 1495 lr=0.977 loss=9.962 total=30.59 0=5.06 2=9.26 4=28.7
  step 1496 lr=0.982 loss=21.63 total=60.83 0=6.93 2=15.3 4=58.4
  step 1497 lr=0.986 loss=13.71 total=38.34 0=5.72 2=11.2 4=36.2
  step 1498 lr=0.991 loss=32.72 total=81.89 0=9.36 2=22.7 4=77.4
  step 1499 lr=0.995 loss=22.45 total=60.55 0=7.84 2=17.4 4=57.1
```

같은 로그에서 구간별 값을 뽑으면 전조가 보인다. 처음 300 step의 전체 grad norm 중앙값은 0.754이다.

```text
median first300 0.7538239359855652
10 1188 0.238 6.297027587890625 15.118698120117188
100 1192 0.242 1994.2066650390625 1536.947998046875
10000.0 1193 0.243 1503424.75 201509.953125
900 0.063 0.478 0.658
1000 0.1 0.551 0.723
1100 0.158 0.567 0.999
1150 0.2 0.715 1.65
1180 0.229 1.2 3.54
1190 0.24 18.5 40.6
```

윗부분 세 줄은 "중앙값의 10배·100배·1만 배를 처음 넘은 step, 학습률, loss, grad norm"이고, 아랫부분은 특정 step의 학습률, loss, grad norm이다.

![gradient norm 폭발](/assets/img/posts/pytorch-nan-loss-debugging/grad-norm-explosion.webp)
_그림 3. 학습률을 지수적으로 키울 때의 loss(위)와 gradient norm(아래)이다. grad norm은 step 1100 무렵부터 오르기 시작해 step 1201에 NaN이 되고, clip을 건 쪽은 끝까지 유한하다. (출처: 직접 작성)_

로그에서는 네 가지를 읽을 수 있다.

- grad norm은 step 1100(0.999)부터 기준값을 넘기 시작해 1150에 1.65, 1180에 3.54로 오른다. NaN이 나기 약 100 step 전부터 전조가 있다.
- 기준의 10배를 넘은 step 1188부터 NaN까지는 13 step밖에 없다. 그 뒤로는 step마다 norm이 1,000배 안팎씩 커진다. 경보 임계값은 기준의 수 배 정도로 낮게 잡아야 대응할 시간이 생긴다.
- 층별 norm을 보면 `2.weight`(가운데 256×256 층)가 전체 norm을 거의 다 차지한다. 어느 층부터 폭발하는지 알 수 있으므로 층별 학습률이나 초기화를 어디서 손볼지 정할 수 있다.
- 첫 비유한 값은 loss가 아니라 step 1200의 grad norm(`total=inf`)이다. loss가 $$1.4 \times 10^{25}$$로 아직 유한할 때 gradient가 먼저 inf가 되고, 그 gradient로 업데이트한 다음 step에 NaN이 된다. loss만 감시하면 한 step 늦는다.

같은 조건에서 `max_norm=1.0` clipping을 건 쪽은 학습률이 1에 가까워져도 1,500 step 끝까지 유한하다. loss는 20 안팎으로 나빠졌으므로 clipping은 발산을 늦추고 NaN을 막을 뿐, 너무 큰 학습률을 고쳐 주지는 않는다.

### 4.3 clip_grad_norm_의 반환값과 error_if_nonfinite

`torch/nn/utils/clip_grad.py`에서 `clip_grad_norm_`은 `_get_total_norm`으로 전체 norm을 구한다. 이어서 `_clip_grads_with_norm_`으로 gradient에 `clamp(max_norm / (total_norm + 1e-6), max=1.0)`을 곱한 뒤 전체 norm을 돌려준다. 계수를 1로 clamp해서 늘 곱하는 이유는 `if clip_coef < 1:` 분기를 쓰면 GPU→CPU 동기화가 생기기 때문이라고 소스 주석에 적혀 있다. 반환값은 clipping 전 norm이므로 로깅에 그대로 쓸 수 있다.

전체 norm이 inf일 때의 기본 동작에는 문제가 하나 있다(`e4_hooks.py`).

```python
lin = nn.Linear(4, 1)
lin(torch.tensor([[float("inf"), 0, 0, 0]])).sum().backward()
print("반환값(기본):", nn.utils.clip_grad_norm_(lin.parameters(), 1.0).item())
try:
    nn.utils.clip_grad_norm_(lin.parameters(), 1.0, error_if_nonfinite=True)
except RuntimeError as e:
    print("RuntimeError:", e)
print("clip 후 weight.grad:", lin.weight.grad.tolist())
```

```text
== clip_grad_norm_(error_if_nonfinite=True) ==
반환값(기본): inf
RuntimeError: The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped. To disable this error and scale the gradients by the non-finite norm anyway, set `error_if_nonfinite=False`
clip 후 weight.grad: [[nan, 0.0, 0.0, 0.0]]
```

기본값 `error_if_nonfinite=False`에서는 계수가 `1 / inf = 0`이 되고, inf gradient에 0을 곱해 NaN을 만든다. 마지막 줄의 NaN은 첫 번째(기본값) 호출이 남긴 것이다. clipping은 inf gradient를 고쳐 주지 않고 NaN으로 바꿔 파라미터에 넘긴다. `error_if_nonfinite=True`는 이 경우 오류를 내서 학습을 그 자리에 멈춘다. 오류 검사는 norm을 CPU로 가져와야 하므로 step마다 동기화가 하나 생긴다.

실전에서는 반환값을 보고 직접 처리하는 쪽이 유연하다.

```python
total = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
if not torch.isfinite(total):
    torch.save({"batch": batch, "step": step, "model": model.state_dict()}, f"nan_step{step}.pt")
    optimizer.zero_grad(set_to_none=True)   # 이번 step은 건너뛴다
    continue
optimizer.step()
```

이 코드는 위 실험을 일반화한 개념 코드이다. 비유한 step을 건너뛰고, 원인 배치와 모델을 저장해 두었다가 3장의 anomaly mode로 그 배치 하나만 다시 돌린다. 건너뛰기가 자주 일어나면 원인을 고쳐야 한다는 신호이다.

## 5. AMP에서의 NaN: 건너뛴 step과 진짜 NaN

[AMP와 GradScaler 글]({% post_url 2026-01-13-pytorch-amp-gradscaler %})에서 다루듯, FP16 AMP에서는 `GradScaler`가 일부러 gradient에 inf가 생기게 만든다. loss에 큰 scale을 곱해 backward하고, `unscale_`에서 `torch._amp_foreach_non_finite_check_and_unscale_`로 inf·NaN을 찾아 `found_inf`에 표시한다. `found_inf`가 0이 아니면 `scaler.step()`은 `optimizer.step()`을 건너뛰고(`torch/amp/grad_scaler.py`의 `_maybe_opt_step`), `update()`가 scale을 `backoff_factor`(기본 0.5)배로 줄인다. 그래서 AMP 학습에서 grad norm이 inf로 찍히는 step은 정상일 수 있다.

`e6_amp.py`는 일부러 초기 scale을 $$2^{24}$$로 크게 잡은 정상 학습과, step 6부터 입력에 NaN이 하나씩 섞이는 학습을 비교한다.

```python
scaler = torch.amp.GradScaler("cuda", init_scale=2.0**24)   # 일부러 크게 잡아 overflow 유도
for step in range(steps):
    x = torch.randn(64, 64, device=dev); y = torch.randn(64, 1, device=dev)
    if bad_from is not None and step >= bad_from:
        x[0, 0] = float("nan")                                     # 데이터 NaN
    with torch.autocast("cuda", dtype=torch.float16):
        loss = (net(x).float() - y).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gnorm = nn.utils.clip_grad_norm_(net.parameters(), 1e9)
    before = scaler.get_scale()
    scaler.step(opt); scaler.update()
    skipped = scaler.get_scale() < before
```

`skipped`는 `update()` 뒤 scale이 줄었는지로 판정했다. 출력은 다음과 같다.

```text
== 정상: 초기 scale이 커서 앞 몇 step만 건너뜀 ==
step  0 loss=  0.9642 scale=  16777216 grad_norm=      nan SKIP
step  1 loss=  0.8742 scale=   8388608 grad_norm=      nan SKIP
step  2 loss=  1.0523 scale=   4194304 grad_norm=      nan SKIP
step  3 loss=  1.2008 scale=   2097152 grad_norm=      nan SKIP
step  4 loss=  1.2024 scale=   1048576 grad_norm=      nan SKIP
step  5 loss=  1.1928 scale=    524288 grad_norm=      inf SKIP
step  6 loss=  1.0322 scale=    262144 grad_norm=      inf SKIP
step  7 loss=  1.1018 scale=    131072 grad_norm=    2.537 ok
step  8 loss=  0.9735 scale=    131072 grad_norm=    1.984 ok
step  9 loss=  1.1192 scale=    131072 grad_norm=      inf SKIP
step 10 loss=  0.9089 scale=     65536 grad_norm=    1.703 ok
step 11 loss=  1.2725 scale=     65536 grad_norm=    2.774 ok
== 데이터 NaN이 step 6부터 들어옴 ==
step  0 loss=  0.9642 scale=  16777216 grad_norm=      nan SKIP
step  1 loss=  0.8742 scale=   8388608 grad_norm=      nan SKIP
step  2 loss=  1.0523 scale=   4194304 grad_norm=      nan SKIP
step  3 loss=  1.2008 scale=   2097152 grad_norm=      nan SKIP
step  4 loss=  1.2024 scale=   1048576 grad_norm=      nan SKIP
step  5 loss=  1.1928 scale=    524288 grad_norm=      inf SKIP
step  6 loss=     nan scale=    262144 grad_norm=      nan SKIP
step  7 loss=     nan scale=    131072 grad_norm=      nan SKIP
step  8 loss=     nan scale=     65536 grad_norm=      nan SKIP
step  9 loss=     nan scale=     32768 grad_norm=      nan SKIP
step 10 loss=     nan scale=     16384 grad_norm=      nan SKIP
step 11 loss=     nan scale=      8192 grad_norm=      nan SKIP
```

두 학습은 시드가 같아 step 0~5가 똑같다. 정상 학습에서는 scale이 $$2^{24}$$에서 $$2^{17}$$(131072)까지 7번 반으로 줄어든 뒤 step 7부터 업데이트가 일어난다. step 9에서 한 번 더 건너뛰고 65536에 자리 잡는다. 건너뛴 step의 grad norm은 inf뿐 아니라 NaN으로도 찍힌다. scale을 곱한 FP16 gradient가 overflow하면 그 뒤 연산에서 `inf - inf` 같은 NaN이 생기기 때문이다. 따라서 grad norm만으로는 두 경우를 구분할 수 없다.

구분하는 단서는 두 가지이다.

- **forward loss가 유한한가**: 정상 overflow는 scale을 곱한 backward에서만 생기므로 loss 자체는 유한하다. 데이터 NaN은 step 6부터 loss가 NaN이다.
- **건너뛰기가 연속되는가**: 정상 학습은 scale이 적당해지면 건너뛰기가 드물어진다. 진짜 NaN이 들어오면 매 step 건너뛰고 scale이 계속 반으로 준다(262144에서 8192까지).

GradScaler가 NaN step을 건너뛰므로 파라미터는 오염되지 않는다. 그 대신 학습은 멈춘 채로 오류 없이 계속 돈다. `scaler.get_scale()`과 건너뛴 step 수를 로깅하고, 연속 건너뛰기가 일정 횟수(예: 20회)를 넘으면 멈추는 감시를 두는 편이 안전하다. BF16 autocast는 FP32와 지수 범위가 같아 loss scaling을 쓰지 않는다. BF16에서 NaN이 나면 이 장이 아니라 2~4장의 원인을 찾는다.

## 6. 대응 체크리스트와 안전한 연산

### 6.1 NaN이 났을 때 순서

1. **배치 확인**: NaN이 난 step의 입력·라벨에 `torch.isfinite(x).all()`을 돌린다. 데이터 갈래는 여기서 끝난다.
2. **loss와 grad norm 로그 확인**: grad norm이 수십 step에 걸쳐 커졌으면 최적화 갈래이다(4.2절). 한 step에 갑자기 NaN이면 데이터·수치·코드 갈래이다.
3. **forward 확인**: 층별 hook으로 처음 비유한 값을 낸 층과, 그 앞에서 최대 절댓값이 튄 층을 찾는다(4.1절).
4. **backward 확인**: forward가 모두 유한하면 그 배치 하나만 `set_detect_anomaly(True)`로 다시 돌려 backward 노드와 forward 코드 위치를 얻는다(3장). inf는 이 단계에서 잡히지 않는다.
5. **AMP 확인**: FP16 AMP라면 scale 값과 건너뛴 step 수를 본다. 스케일이 계속 줄면 진짜 NaN이다(5장).

### 6.2 안전한 연산으로 바꾸기

| 위험한 코드 | 안전한 코드 | 이유 |
|---|---|---|
| `torch.log(torch.softmax(x, -1))` | `F.log_softmax(x, -1)` | 확률 underflow 뒤 `log(0)` |
| `torch.log(torch.sigmoid(x))` | `F.logsigmoid(x)` | 2.2절 재현 |
| `F.binary_cross_entropy(torch.sigmoid(x), y)` | `F.binary_cross_entropy_with_logits(x, y)` | 같은 이유 |
| `torch.log(torch.exp(a).sum())` | `torch.logsumexp(a, dim)` | `exp` overflow |
| `torch.sqrt((v ** 2).sum())` | `torch.linalg.vector_norm(v)` | 0에서 미분 NaN |
| `x / x.std()` | `x / torch.sqrt(x.var() + eps)` | 분산 0. eps는 루트 안에(2.4절) |
| `torch.where(c, torch.log(t), 0)` | `torch.where(c, torch.log(torch.where(c, t, 1.0)), 0.0)` | 버린 분기의 미분. `t=0`의 grad가 NaN에서 0으로 바뀐다 |
| `masked_fill(~m, float("-inf"))` 뒤 softmax | `masked_fill(~m, torch.finfo(dtype).min)` | 전부 가린 행 |

`torch.nan_to_num`은 NaN을 0, inf를 dtype 최대값 같은 유한값으로 바꾼다. 출력 직전에 쓰면 증상을 가릴 뿐 원인을 고치지 않는다. 분석용으로 NaN 위치를 표시하거나, 의도적으로 무한대가 나오는 값을 자를 때처럼 의미가 분명한 곳에만 쓴다. 4.1절의 hook에서는 `max()`가 NaN에서 실패하지 않게 할 목적으로만 썼다.

### 6.3 함정

- **loss만 보면 늦다.** 4.2절에서 grad norm은 loss보다 한 step 먼저 inf가 되었다. `clip_grad_norm_`의 반환값을 늘 로깅한다.
- **clipping은 inf를 NaN으로 바꾼다.** 기본값으로는 오류 없이 NaN gradient를 넘긴다(4.3절).
- **anomaly mode는 NaN만, 중간 노드까지 잡는다.** inf는 놓치고, 파라미터까지 오지 않는 NaN에도 멈춘다(3.2절, 3.3절).
- **처음 NaN이 난 층이 원인 층은 아니다.** 크기가 튄 층을 함께 본다(4.1절).
- **AMP의 inf gradient는 정상일 수 있다.** 건너뛴 step과 진짜 NaN을 scale 추이로 구분한다(5장).
- **`.item()`은 동기화이다.** hook·로깅에서 매 step `.item()`을 부르면 학습이 느려진다. 통계를 GPU 텐서로 모아 두었다가 N step마다 꺼낸다.

## 7. 정리

- Loss NaN의 원인은 데이터, 수치 연산, 최적화, 코드 네 갈래이다. 데이터·코드는 forward에서, 미분 쪽 수치 문제는 backward에서, 최적화 문제는 수십 step의 grad norm 상승 뒤에 드러난다.
- `set_detect_anomaly(True)`는 NaN을 만든 backward 노드와 그 노드를 만든 forward 줄을 알려 준다. 이 실험에서 MLP는 8.8배, CNN은 2.0배 느려졌고, 대부분은 traceback 저장 비용이었다. 원인 배치 하나만 다시 돌릴 때 쓴다.
- 학습 중에는 층별 forward hook으로 유한 여부와 최대 절댓값을 보고, `clip_grad_norm_`의 반환값으로 전체·층별 grad norm을 기록한다. 학습률 폭발 실험에서는 NaN 약 100 step 전부터 grad norm이 올랐다.
- FP16 AMP에서는 GradScaler가 건너뛴 step과 진짜 NaN을 scale 추이로 구분한다.

다음 글 [실험 재현성의 한계]({% post_url 2026-10-24-pytorch-reproducibility-determinism %})는 NaN을 재현하려고 같은 배치를 다시 돌렸는데 결과가 달라지는 경우, 즉 cuDNN 비결정 연산과 `torch.use_deterministic_algorithms`를 다룬다.

## 참고 자료

- PyTorch 문서, [Anomaly detection (torch.autograd)](https://docs.pytorch.org/docs/stable/autograd.html#anomaly-detection)
- PyTorch 소스, [torch/autograd/anomaly_mode.py](https://github.com/pytorch/pytorch/blob/main/torch/autograd/anomaly_mode.py)
- PyTorch 소스, [torch/csrc/autograd/engine.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/engine.cpp) (backward 출력 NaN 검사)
- PyTorch 소스, [torch/nn/utils/clip_grad.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/clip_grad.py)
- PyTorch 문서, [torch.nn.utils.clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
- PyTorch 소스, [torch/amp/grad_scaler.py](https://github.com/pytorch/pytorch/blob/main/torch/amp/grad_scaler.py)
- PyTorch 문서, [Automatic Mixed Precision examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
- PyTorch 문서, [torch.where](https://docs.pytorch.org/docs/stable/generated/torch.where.html)
- PyTorch 문서, [torch.nan_to_num](https://docs.pytorch.org/docs/stable/generated/torch.nan_to_num.html)
- PyTorch 문서, [Module.register_forward_hook](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)
