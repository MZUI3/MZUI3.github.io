---
title: "[PyTorch] 고차 미분과 create_graph=True: MAML과 gradient penalty 구현"
date: 2025-05-04 17:46:00 +0900
last_modified_at: 2026-04-12 16:42:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, autograd, higher-order-gradients, create-graph, hessian-vector-product, wgan-gp, maml, functional-call]
description: "create_graph=True가 backward 계산 자체를 그래프로 기록하는 원리를 확인하고, Hessian-vector product, WGAN-GP gradient penalty, MAML의 inner loop를 직접 구현한다. 2차 MAML과 first-order MAML의 시간·메모리 비용, double backward를 지원하지 않는 연산이 조용히 틀린 gradient를 내는 경우도 측정한다."
math: true
---

> - **먼저 읽을 글**: [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}), [torch.autograd.Function으로 커스텀 forward/backward]({% post_url 2025-04-24-pytorch-custom-autograd-function %})
> - **다루는 API**: `torch.autograd.grad(create_graph=, retain_graph=)`, `torch.func.functional_call`, `torch.func.jvp`, `torch.func.hessian`, `torch.autograd.gradgradcheck`, `once_differentiable`
{: .prompt-tip }

> WGAN-GP 논문대로 gradient penalty 항을 loss에 더했는데 학습 곡선이 penalty가 없을 때와 똑같았다. 오류도 경고도 없었다. 원인은 `torch.autograd.grad` 호출에 `create_graph=True`를 빠뜨린 한 줄이었다. penalty 값은 제대로 계산되고 로그에도 찍히지만, 그 값이 critic 파라미터로 이어지는 그래프가 없어서 gradient가 0으로 더해진다. 기울기의 기울기가 필요한 코드는 이렇게 조용히 틀리기 쉽다.

이 글은 gradient를 다시 미분하는 고차 미분(higher-order gradient)을 다룬다. 먼저 `create_graph=True`가 autograd 엔진 안에서 무엇을 바꾸는지 확인한다. 그다음 Hessian-vector product, WGAN-GP의 gradient penalty, MAML의 inner loop를 차례로 구현하고 해석해와 대조한다. 마지막으로 2차 미분의 시간·메모리 비용을 재고 double backward를 지원하지 않는 연산이 어떤 식으로 실패하는지 본다.

## 1. backward()와 autograd.grad(), create_graph, retain_graph

### 1.1 두 API의 차이

`loss.backward()`와 `torch.autograd.grad(loss, inputs)`는 같은 autograd 엔진을 부른다. 차이는 결과를 두는 곳이다. `backward()`는 leaf 텐서의 `.grad`에 누적하고, `autograd.grad()`는 결과를 튜플로 돌려주며 `.grad`를 건드리지 않는다.

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x ** 3
(g,) = torch.autograd.grad(y, x)
print("autograd.grad:", g, "| x.grad =", x.grad)
y = x ** 3
y.backward()
print("backward    :", x.grad)
```

```text
autograd.grad: tensor(12.) | x.grad = None
backward    : tensor(12.)
```

고차 미분에서는 `autograd.grad()`가 기본 도구이다. 1차 gradient를 `.grad`에 쌓지 않고 변수로 받아 다음 계산에 쓰기 때문이다. `backward(create_graph=True)`도 동작하지만, PyTorch 문서는 이 조합이 파라미터와 그 `.grad` 사이에 참조 순환을 만들어 메모리 누수가 생길 수 있다고 경고하고 `autograd.grad`를 권한다(`torch/autograd/__init__.py`의 `backward` docstring).

### 1.2 create_graph=False인 gradient는 상수이다

기본값 `create_graph=False`로 얻은 gradient는 `requires_grad=False`이고 `grad_fn`이 없다. 이 값을 다시 미분하려 하면 오류가 난다.

```python
x.grad = None
y = x ** 3
(g,) = torch.autograd.grad(y, x)
print("create_graph=False -> requires_grad:", g.requires_grad, "grad_fn:", g.grad_fn)
try:
    torch.autograd.grad(g, x)
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
```

```text
create_graph=False -> requires_grad: False grad_fn: None
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

`create_graph=True`를 주면 1차 도함수가 `grad_fn`을 가진 텐서로 나온다. 이 텐서를 다시 `grad()`에 넣으면 2차, 3차 도함수가 나온다. $$y = x^3$$, $$x = 2$$에서 해석해는 $$y'' = 6x = 12$$, $$y''' = 6$$이다.

```python
y = x ** 3
(g,) = torch.autograd.grad(y, x, create_graph=True)
print("create_graph=True  -> g =", g.item(), "grad_fn:", type(g.grad_fn).__name__)
(g2,) = torch.autograd.grad(g, x, create_graph=True)
(g3,) = torch.autograd.grad(g2, x)
print("d2y/dx2 =", g2.item(), "(해석해 6x =", 6 * 2.0, ")")
print("d3y/dx3 =", g3.item(), "(해석해 6)")
```

```text
create_graph=True  -> g = 12.0 grad_fn: MulBackward0
d2y/dx2 = 12.0 (해석해 6x = 12.0 )
d3y/dx3 = 6.0 (해석해 6)
```

### 1.3 retain_graph의 기본값

`retain_graph`의 기본값은 `create_graph`의 값을 따른다(`torch/autograd/__init__.py`의 `grad`에서 `retain_graph is None`이면 `create_graph`로 채운다). 그래서 `create_graph=False`로 한 번 미분하면 그래프의 저장 텐서가 해제되고 같은 그래프를 다시 미분하면 오류가 난다.

```python
y = x ** 3
torch.autograd.grad(y, x)
try:
    torch.autograd.grad(y, x)
except RuntimeError as e:
    print("두 번째 grad:", str(e).splitlines()[0][:90], "...")
```

```text
두 번째 grad: Trying to backward through the graph a second time (or directly access saved tensors after ...
```

`create_graph=True`이면 `retain_graph`도 `True`가 된다. 2차 미분은 1차 backward가 쓴 forward 그래프의 저장 텐서를 다시 읽어야 하므로 이 기본값은 자연스럽다. 반대로 `retain_graph=True`만 주고 `create_graph=False`로 두면 그래프는 남지만 gradient는 여전히 상수이다. 두 인자는 역할이 다르다. `retain_graph`는 "기존 그래프를 지우지 않는다"는 뜻이고, `create_graph`는 "backward 계산을 새 그래프로 기록한다"는 뜻이다.

### 1.4 backward 계산이 새 그래프가 되는 과정

`create_graph=True`를 주면 엔진은 grad 모드를 켜 둔 채 backward 노드를 실행한다. `torch/csrc/autograd/engine.cpp`의 `GraphTask` 생성자는 `grad_mode` 인자를 받아 `thread_locals_.set_grad_mode(grad_mode)`로 스레드 로컬 상태에 넣고, `Engine::execute`가 이 인자에 `create_graph`를 넘긴다. grad 모드가 켜진 상태에서 `SinBackward0` 같은 노드가 `cos(x) * grad_output`을 계산하면, 그 곱셈과 cos가 일반 순전파처럼 그래프에 기록된다.

[계산 그래프 글]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})에서 쓴 방법으로 `grad_fn`을 따라가면 확인할 수 있다. 아래 `walk`는 `next_functions`를 재귀로 따라가며 이미 출력한 노드는 다시 적지 않는다.

```python
def walk(fn, depth=0, seen=None):
    seen = set() if seen is None else seen
    if fn is None or fn in seen:
        return
    seen.add(fn)
    print("  " * depth + type(fn).__name__)
    for nxt, _ in fn.next_functions:
        walk(nxt, depth + 1, seen)

x = torch.tensor(2.0, requires_grad=True)
y = torch.sin(x) * x
print("[forward 그래프: y = sin(x) * x]")
walk(y.grad_fn)
(g,) = torch.autograd.grad(y, x, create_graph=True)
print("[create_graph=True로 만든 dy/dx의 그래프]")
walk(g.grad_fn)
print("dy/dx =", g.item(), " 해석해 cos(x)*x + sin(x) =", (torch.cos(x) * x + torch.sin(x)).item())
(h,) = torch.autograd.grad(g, x)
print("d2y/dx2 =", h.item(), " 해석해 -sin(x)*x + 2cos(x) =", (-torch.sin(x) * x + 2 * torch.cos(x)).item())
```

```text
[forward 그래프: y = sin(x) * x]
MulBackward0
  SinBackward0
    AccumulateGrad
[create_graph=True로 만든 dy/dx의 그래프]
AddBackward0
  MulBackward0
    SinBackward0
      AccumulateGrad
  MulBackward0
    MulBackward0
    CosBackward0
dy/dx = 0.07700371742248535  해석해 cos(x)*x + sin(x) = 0.07700371742248535
d2y/dx2 = -2.650888442993164  해석해 -sin(x)*x + 2cos(x) = -2.650888442993164
```

forward 그래프에는 `MulBackward0`과 `SinBackward0`뿐이다. `dy/dx`의 그래프에는 `CosBackward0`과 덧셈이 새로 생겼다. 곱의 미분 $$(\sin x \cdot x)' = \sin x + x \cos x$$의 두 항이 `AddBackward0`의 두 입력으로 들어간 모양이다. 이 그래프는 원래 leaf `x`의 `AccumulateGrad`에 다시 연결되므로, `dy/dx`를 미분하면 $$x$$에 대한 2차 도함수가 나온다.

![create_graph 유무에 따른 그래프](/assets/img/posts/pytorch-higher-order-gradients/create-graph.webp)
_그림 1. create_graph=False이면 backward가 grad 모드를 끈 채 돌아 결과가 상수가 된다. create_graph=True이면 backward의 연산이 새 그래프(녹색)로 기록되고 원래 leaf에 연결된다. (출처: 직접 작성)_

이 구조를 보면 비용이 어디서 나오는지도 알 수 있다. 2차 미분을 하려면 forward 그래프와 그 저장 텐서, backward가 새로 만든 그래프와 그 저장 텐서를 모두 붙잡고 있어야 한다. 메모리는 대략 forward 한 번 분량이 더 늘고, 2차 backward는 이 두 그래프를 모두 거슬러 올라간다.

## 2. Hessian-vector product

### 2.1 Hessian을 만들지 않고 곱만 구하기

파라미터가 $$n$$개이면 Hessian $$H = \nabla^2 f$$는 $$n \times n$$ 행렬이다. 파라미터 100만 개짜리 모델이면 float32로 4 TB이다. 그래서 Newton 방법, 곡률 분석, influence function 같은 응용은 Hessian 전체 대신 벡터를 곱한 $$Hv$$만 쓴다. 이 곱은 Pearlmutter(1994)의 관찰대로 gradient와 $$v$$의 내적을 한 번 더 미분하면 나온다.

$$
Hv = \nabla_x \left( \nabla_x f(x)^\top v \right)
$$

$$v$$는 상수이므로 괄호 안은 스칼라이고, 이 스칼라의 gradient는 backward 한 번이면 된다. 1차 gradient를 `create_graph=True`로 구해 두어야 괄호 안을 다시 미분할 수 있다.

해석해를 아는 함수로 확인한다. $$f(x) = \tfrac{1}{2} x^\top A x + \tfrac{1}{4}\sum_i x_i^4$$의 Hessian은 $$H = A + \mathrm{diag}(3x^2)$$이다. 세 방법을 비교한다. (1) 위 식대로 double backward를 하는 방법, (2) `torch.func`의 forward-over-reverse(`jvp(grad(f))`)를 쓰는 방법, (3) `torch.func.hessian`으로 전체 행렬을 만든 뒤 곱하는 방법이다.

```python
from torch.func import grad, jvp, hessian

torch.manual_seed(0)
n = 500
B = torch.randn(n, n, dtype=torch.float64)
A = B @ B.T / n                     # 대칭 행렬
def f(x):
    return 0.5 * x @ A @ x + (x ** 4).sum() / 4

x = torch.randn(n, dtype=torch.float64, requires_grad=True)
v = torch.randn(n, dtype=torch.float64)

# 해석해: H = A + diag(3 x^2)
H_true = A + torch.diag(3 * x.detach() ** 2)
hv_true = H_true @ v

# (1) double backward: grad(<∇f, v>)
(g,) = torch.autograd.grad(f(x), x, create_graph=True)
(hv_db,) = torch.autograd.grad(g @ v, x)

# (2) torch.func: forward-over-reverse
_, hv_fr = jvp(grad(f), (x.detach(),), (v,))

# (3) 전체 Hessian을 만든 뒤 곱하기
H = hessian(f)(x.detach())
hv_full = H @ v

for name, hv in [("double backward", hv_db), ("jvp(grad(f))", hv_fr), ("hessian(f) @ v", hv_full)]:
    print(f"{name:16s} max|err| = {(hv - hv_true).abs().max().item():.2e}")
print("Hessian 크기:", tuple(H.shape), f"{H.numel() * 8 / 2**20:.1f} MiB (float64)")
```

```text
double backward  max|err| = 2.49e-14
jvp(grad(f))     max|err| = 2.49e-14
hessian(f) @ v   max|err| = 2.49e-14
Hessian 크기: (500, 500) 1.9 MiB (float64)
```

세 방법 모두 float64 반올림 수준에서 해석해와 같다. $$n = 500$$에서는 Hessian이 1.9 MiB라 전체를 만들어도 되지만, 메모리는 $$n^2$$으로 늘어난다. `torch.func.hessian`은 내부에서 `jacfwd(jacrev(f))`를 쓰므로 JVP $$n$$번에 해당하는 계산을 한다. 이 변환들은 [torch.func 글]({% post_url 2025-05-09-pytorch-torch-func-vmap %})에서 자세히 다룬다.

### 2.2 HVP의 비용: gradient 한 번의 몇 배인가

MLP(512→1024→1024→1024→10, Tanh, 파라미터 263만 개)에서 배치 256으로 cross-entropy loss의 gradient만 구하는 시간과 파라미터 전체에 대한 HVP 시간을 쟀다. double backward 버전은 1차 gradient와 무작위 벡터 $$v$$의 내적을 다시 미분하고, `jvp(grad)` 버전은 `functional_call`로 모듈을 함수로 바꿔 `torch.func.jvp`에 넣는다. 측정하는 함수만 옮기면 다음과 같다(모델·데이터 준비는 생략).

```python
def only_grad():
    loss = lossf(model(X), Y)
    return torch.autograd.grad(loss, plist)

def hvp_double_backward():
    loss = lossf(model(X), Y)
    g = torch.autograd.grad(loss, plist, create_graph=True)
    dot = sum((gi * vi).sum() for gi, vi in zip(g, vlist))
    return torch.autograd.grad(dot, plist)

def loss_fn(p):
    return lossf(functional_call(model, p, (X,)), Y)
def hvp_fwd_over_rev():
    return jvp(grad(loss_fn), (params,), (vec,))[1]
```

각 함수를 5번 워밍업한 뒤 쟀다. peak 메모리는 `torch.cuda.max_memory_allocated()`에서 호출 직전 할당량을 뺀 값이고, 시간은 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=2.0)`의 중앙값이다. float32이고 다른 GPU 작업 없이 돌렸다.

```text
파라미터 수: 2634762
두 HVP 최대 차이: 1.79e-07
grad만                     1.36 ms  (x1.00)  추가 peak    11.1 MiB
HVP: double backward      4.81 ms  (x3.55)  추가 peak    31.1 MiB
HVP: jvp(grad)            6.01 ms  (x4.43)  추가 peak    42.1 MiB
```

| 방법 | 시간 (ms) | gradient 대비 | 추가 peak 메모리 (MiB) |
|---|---|---|---|
| gradient만 | **1.36** | 1.00배 | **11.1** |
| HVP: double backward | 4.81 | 3.55배 | 31.1 |
| HVP: `jvp(grad)` | 6.01 | 4.43배 | 42.1 |

HVP에는 gradient의 약 3.5배 시간과 약 3배 메모리가 들었다. 비용이 파라미터 수의 제곱이 아니라 gradient의 상수배이기 때문에 HVP를 쓴다. 이 모델과 크기에서는 double backward가 `jvp(grad)`보다 빠르고 메모리도 적게 썼다. `torch.func.hessian`의 docstring은 forward-over-reverse(`jacfwd(jacrev(f))`)를 "성능이 좋은 기본값"으로 소개하지만(`torch/_functorch/eager_transforms.py`), HVP 하나를 구하는 이 측정에서는 reverse-over-reverse인 double backward가 앞섰다. 모델 구조와 크기에 따라 순위가 바뀔 수 있으므로 쓰려는 모델에서 직접 재는 편이 안전하다.

## 3. WGAN-GP의 gradient penalty

### 3.1 입력에 대한 gradient norm을 loss에 넣기

WGAN-GP(Gulrajani et al., 2017)는 critic $$D$$가 1-Lipschitz에 가깝도록 다음 penalty를 더한다. $$\hat{x}$$는 진짜 샘플과 가짜 샘플 사이의 무작위 보간점이다.

$$
L = \mathbb{E}[D(\tilde{x})] - \mathbb{E}[D(x)] + \lambda\, \mathbb{E}_{\hat{x}}\left[ \left( \lVert \nabla_{\hat{x}} D(\hat{x}) \rVert_2 - 1 \right)^2 \right]
$$

penalty 항에는 입력 $$\hat{x}$$에 대한 gradient가 들어 있고, 학습은 이 항을 critic 파라미터 $$\theta$$로 미분한다. 즉 $$\nabla_\theta \lVert \nabla_{\hat{x}} D \rVert$$를 구해야 하는데, 이는 입력과 파라미터에 대한 혼합 2차 미분이다. 구현은 다음과 같다.

```python
def gradient_penalty(critic, real, fake, create_graph):
    eps = torch.rand(real.size(0), 1)
    xhat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = critic(xhat)
    (g,) = torch.autograd.grad(out.sum(), xhat, create_graph=create_graph)
    return ((g.norm(2, dim=1) - 1) ** 2).mean()
```

`out.sum()`을 미분하는 이유는 샘플마다 critic 출력이 독립이기 때문이다. 샘플 $$i$$의 출력은 $$\hat{x}_i$$에만 의존하므로, 합의 gradient의 $$i$$번째 행이 곧 $$\nabla_{\hat{x}_i} D(\hat{x}_i)$$이다. 이 성질은 BatchNorm처럼 배치 안 샘플을 섞는 층이 있으면 깨진다. 논문이 critic에서 BatchNorm 대신 layer normalization을 권한 이유이다.

### 3.2 create_graph를 빠뜨리면

도입에서 말한 버그를 재현한다. 2→64→64→1 Tanh MLP critic에서 같은 `eps`로 세 경우의 파라미터 gradient를 비교한다. 비교하는 부분만 옮기면 다음과 같다(데이터 준비는 생략).

```python
def critic_grads(lam, create_graph):
    torch.manual_seed(1)                     # 같은 eps
    critic.zero_grad(set_to_none=True)
    loss = critic(fake).mean() - critic(real).mean()
    if lam:
        gp = gradient_penalty(critic, real, fake, create_graph)
        print(f"  gp={gp.item():.4f} requires_grad={gp.requires_grad} grad_fn={type(gp.grad_fn).__name__ if gp.grad_fn else None}")
        loss = loss + lam * gp
    loss.backward()
    return torch.cat([p.grad.flatten() for p in critic.parameters()])

print("[GP 없음]");                       g0 = critic_grads(0, False)
print("[GP, create_graph=False]");       g1 = critic_grads(10, False)
print("[GP, create_graph=True]");        g2 = critic_grads(10, True)
print("GP 없음 vs create_graph=False 차이:", (g0 - g1).abs().max().item())
print("GP 없음 vs create_graph=True  차이:", (g0 - g2).abs().max().item())
```

```text
[GP 없음]
[GP, create_graph=False]
  gp=0.7737 requires_grad=False grad_fn=None
[GP, create_graph=True]
  gp=0.7737 requires_grad=True grad_fn=MeanBackward0
GP 없음 vs create_graph=False 차이: 0.0
GP 없음 vs create_graph=True  차이: 4.914583206176758
```

`create_graph=False`일 때 penalty 값은 0.7737로 정상 계산된다. 하지만 `requires_grad=False`인 상수라서 loss에 더해도 파라미터 gradient가 penalty가 없을 때와 정확히 같다(차이 0.0). `loss.backward()`는 loss 쪽에 그래프가 있으므로 오류를 내지 않는다. 학습 루프에서 penalty 값을 로그로 찍어 봐도 숫자가 나오기 때문에 버그를 알아채기 어렵다. 이런 버그는 `assert gp.requires_grad`를 한 줄 넣어 두면 잡힌다.

### 3.3 penalty가 gradient norm을 1로 묶는 모습

critic만 학습해 효과를 확인한다. 진짜 분포는 반지름 2인 원 위의 가우시안 8개, 가짜 분포는 고정된 $$\mathcal{N}(0, 0.5^2 I)$$이다. critic은 2→128→128→1 ReLU MLP이고, Adam(lr $$10^{-4}$$, betas (0.5, 0.9))과 배치 256으로 2000번 갱신했다. 갱신할 때마다 보간점의 gradient norm을 기록했다.

```python
for it in range(steps + 1):
    real, fake = sample_real(256), sample_fake(256)
    eps = torch.rand(256, 1)
    xhat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    (g,) = torch.autograd.grad(D(xhat).sum(), xhat, create_graph=True)
    gn = g.norm(2, dim=1)
    w_est = D(real).mean() - D(fake).mean()
    loss = -w_est + lam * ((gn - 1) ** 2).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
```

```text
lambda= 0.0 it=    0 |grad|=0.047±0.027  W_est=-0.014
lambda= 0.0 it=  500 |grad|=5.961±1.718  W_est=8.461
lambda= 0.0 it= 1000 |grad|=22.077±5.665  W_est=32.095
lambda= 0.0 it= 1500 |grad|=53.021±11.563  W_est=75.053
lambda= 0.0 it= 2000 |grad|=99.553±18.860  W_est=141.570
lambda=10.0 it=    0 |grad|=0.047±0.027  W_est=-0.014
lambda=10.0 it=  500 |grad|=1.036±0.141  W_est=1.361
lambda=10.0 it= 1000 |grad|=1.071±0.058  W_est=1.496
lambda=10.0 it= 1500 |grad|=1.074±0.039  W_est=1.471
lambda=10.0 it= 2000 |grad|=1.071±0.030  W_est=1.487
```

![gradient penalty 유무에 따른 critic의 gradient norm](/assets/img/posts/pytorch-higher-order-gradients/gp-grad-norm.webp)
_그림 2. penalty가 없으면 critic 출력 차이와 gradient norm이 계속 커진다. λ=10이면 보간점의 gradient norm이 1.07 근처에 묶이고 Wasserstein 추정값도 약 1.5에서 멈춘다. (출처: 직접 작성)_

penalty가 없으면 critic은 출력의 크기를 키우는 것만으로 loss를 줄일 수 있다. 그래서 2000번 뒤 gradient norm이 약 100, 출력 차이가 141까지 커졌다. $$\lambda = 10$$이면 500번 안에 gradient norm이 1 근처로 모이고 표준편차도 0.03까지 줄었다. 이런 곡선이 나온 것 자체가 혼합 2차 미분이 파라미터까지 흘렀다는 증거이다. 3.2절의 버그가 있었다면 두 곡선은 같았을 것이다.

## 4. MAML: functional_call로 inner loop 쓰기

### 4.1 meta-gradient에 들어 있는 Hessian

MAML(Finn et al., 2017)은 "몇 걸음 미세조정하면 새 과제를 잘 푸는 초기값" $$\theta$$를 학습한다. 과제 $$\mathcal{T}_i$$의 support set으로 inner loop를 한 걸음 돌리면 다음과 같다.

$$
\theta_i' = \theta - \alpha \nabla_\theta L^{\text{sup}}_i(\theta)
$$

outer loop는 적응된 파라미터의 query loss $$L^{\text{qry}}_i(\theta_i')$$를 $$\theta$$로 미분한다. 연쇄 법칙을 쓰면 meta-gradient에 support loss의 Hessian이 나타난다.

$$
\nabla_\theta L^{\text{qry}}_i(\theta_i') = \left( I - \alpha \nabla^2_\theta L^{\text{sup}}_i(\theta) \right) \nabla_{\theta'} L^{\text{qry}}_i(\theta_i')
$$

이 Hessian 항을 계산하려면 inner loop의 gradient를 `create_graph=True`로 구해야 한다. Hessian 항을 버리고 $$\nabla_{\theta'} L^{\text{qry}}_i$$만 쓰는 근사가 first-order MAML(FOMAML)이다. 논문은 MiniImagenet에서 FOMAML이 2차 MAML에 가까운 성능을 낸다고 보고했고, ReLU 신경망은 국소적으로 거의 선형이라 2차 항이 작을 수 있다고 해석했다.

### 4.2 inner loop를 함수형으로 쓰기

inner loop에서 까다로운 점은 모듈의 파라미터를 직접 바꾸면 안 된다는 것이다. `p.data -= alpha * g`나 `optimizer.step()`은 in-place 갱신이라 $$\theta'$$와 $$\theta$$ 사이의 그래프를 끊는다. 그래서 파라미터를 dict로 들고 다니며 `torch.func.functional_call(module, params, args)`로 "그 파라미터로 실행한 forward"를 얻는다. `functional_call`은 모듈의 파라미터를 잠시 주어진 텐서로 바꿔 끼운 채 forward를 실행하고 원래대로 돌려놓는다(`torch/nn/utils/stateless.py`).

```python
import math, torch, torch.nn as nn
from torch.func import functional_call

def adapt(net, params, x, y, steps, alpha, first_order):
    """inner loop: 파라미터 dict를 받아 갱신된 dict를 돌려준다(모듈은 건드리지 않음)."""
    for _ in range(steps):
        loss = nn.functional.mse_loss(functional_call(net, params, (x,)), y)
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=not first_order)
        params = {k: p - alpha * g for (k, p), g in zip(params.items(), grads)}
    return params

def meta_loss(net, params, batch, steps, alpha, first_order):
    xs, ys, xq, yq = batch
    total = 0.0
    for i in range(xs.size(0)):
        fast = adapt(net, params, xs[i], ys[i], steps, alpha, first_order)
        total = total + nn.functional.mse_loss(functional_call(net, fast, (xq[i],)), yq[i])
    return total / xs.size(0)
```

`params = {k: p - alpha * g ...}`는 새 텐서를 만드는 out-of-place 연산이라 $$\theta' = \theta - \alpha g$$의 그래프가 남는다. FOMAML은 `create_graph=False` 한 군데만 다르다. 이때 `g`는 상수이므로 $$\partial \theta' / \partial \theta = I$$가 되고, meta-gradient는 정확히 $$\nabla_{\theta'} L^{\text{qry}}$$가 된다. outer loop는 `meta_loss(net, dict(net.named_parameters()), ...)`의 결과에 평소처럼 `backward()`와 `optimizer.step()`을 부르면 된다.

과제는 논문의 사인 회귀 설정을 따랐다. 진폭은 $$[0.1, 5]$$, 위상은 $$[0, \pi]$$, 입력은 $$[-5, 5]$$에서 고르게 뽑고, 과제마다 support·query 점을 $$K = 10$$개씩 둔다. 모델은 1→40→40→1 ReLU MLP이고 inner 학습률은 $$\alpha = 0.01$$이다.

### 4.3 meta-gradient를 해석식과 대조

autograd가 만든 2차 meta-gradient가 4.1절 식과 같은지 확인한다. 해석식 쪽에서는 $$u = \nabla_{\theta'} L^{\text{qry}}$$를 구한 뒤, 2장의 HVP로 $$\nabla^2 L^{\text{sup}} u$$를 계산해 $$u - \alpha H u$$를 만든다.

```python
def meta_grad(first_order):
    fast = adapt(net, params, xs, ys, 1, alpha, first_order)
    return torch.autograd.grad(mse(functional_call(net, fast, (xq,)), yq), list(params.values()))

g2 = meta_grad(False); g1 = meta_grad(True)

# 해석식: (I - alpha * H_support) @ u,  u = ∇L_query(θ')
fast = {k: v.detach().requires_grad_() for k, v in adapt(net, params, xs, ys, 1, alpha, True).items()}
u = torch.autograd.grad(mse(functional_call(net, fast, (xq,)), yq), list(fast.values()))
ls = mse(functional_call(net, params, (xs,)), ys)
gs = torch.autograd.grad(ls, list(params.values()), create_graph=True)
Hu = torch.autograd.grad(sum((a * b).sum() for a, b in zip(gs, u)), list(params.values()))
g_formula = [ui - alpha * h for ui, h in zip(u, Hu)]
```

```text
2차 MAML vs 해석식 (I-αH)u   max|차이| = 5.96e-08
FOMAML    vs u              max|차이| = 0.00e+00
FOMAML과 2차 meta-gradient: cos=0.9967, 상대오차=0.1554
```

2차 MAML의 meta-gradient는 해석식과 float32 반올림 수준(약 $$6 \times 10^{-8}$$)에서 같고, FOMAML은 $$u$$와 정확히 같다. 초기화 직후 한 과제에서 두 meta-gradient의 방향은 코사인 유사도 0.9967로 거의 같지만, 크기까지 포함한 상대 오차는 15.5%였다. 방향이 거의 같다는 점이 FOMAML이 동작하는 이유를 일부 설명한다.

### 4.4 학습 결과: 2차 MAML vs FOMAML

세 방식을 같은 조건으로 학습했다. 2차 MAML, FOMAML, 그리고 메타 학습 없이 모든 과제의 점을 한 모델로 회귀하는 기준선(pretrain)이다. meta batch는 과제 10개이고 outer 최적화는 Adam(lr $$10^{-3}$$)으로 4000번 돌렸다. inner step은 학습 때 1번이다. 평가할 때는 처음 보는 과제 300개(모든 방식에 같은 과제)에서 support 10점으로 0·1·10 step 미세조정한 뒤 query MSE를 쟀다. 이 미세조정에는 학습률 $$\alpha = 0.01$$인 SGD를 썼다. 학습 루프만 옮기면 다음과 같다(평가 함수와 과제 샘플러는 생략).

```python
def train(mode, seed=0):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for it in range(1, ITERS + 1):
        batch = sample_tasks(meta_bs, K, gen)
        if mode == "pretrain":   # 메타 학습 없이 모든 과제를 한 모델로 회귀
            xs, ys, xq, yq = batch
            loss = nn.functional.mse_loss(net(torch.cat([xs, xq]).view(-1, 1)), torch.cat([ys, yq]).view(-1, 1))
        else:
            loss = meta_loss(net, dict(net.named_parameters()), batch, 1, alpha, mode == "fomaml")
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
```

시드 0의 출력이다. 시드 1, 2도 같은 스크립트로 돌렸다.

```text
maml     학습 4000회   53.5s (13.36 ms/iter) | query MSE: 0step 2.985, 1step 0.776, 10step 0.329
fomaml   학습 4000회   40.0s (10.00 ms/iter) | query MSE: 0step 2.964, 1step 0.895, 10step 0.403
pretrain 학습 4000회    3.7s (0.92 ms/iter) | query MSE: 0step 2.958, 1step 2.516, 10step 1.880
```

| 방식 | 0 step | 1 step | 10 step |
|---|---|---|---|
| 2차 MAML | 2.955 ± 0.035 | **0.745 ± 0.032** | **0.340 ± 0.027** |
| FOMAML | 3.078 ± 0.119 | 0.939 ± 0.042 | 0.425 ± 0.019 |
| pretrain(기준선) | **2.935 ± 0.020** | 2.456 ± 0.139 | 1.857 ± 0.135 |

_query MSE, 시드 3개의 평균 ± 표준편차. 낮을수록 좋다._

미세조정 전(0 step)에는 세 방식이 모두 MSE 약 3이다. 진폭과 위상이 과제마다 달라서 한 함수로는 평균 근처밖에 맞출 수 없기 때문이다. pretrain은 support 10점으로 10 step을 미세조정해도 1.857에 머문다. MAML과 FOMAML은 1 step 만에 1 아래로 내려간다. 이 차이는 메타 학습이 "미세조정이 잘 되는 초기값"을 찾았다는 뜻이다. 2차 MAML은 FOMAML보다 1 step에서 약 21%(0.745 대 0.939), 10 step에서 약 20% 낮았고, 세 시드 모두 같은 순서였다.

논문이 FOMAML과 2차 MAML이 비슷하다고 보고한 것은 MiniImagenet 분류였다. 이 사인 회귀 실험에서는 차이가 시드 간 표준편차보다 컸다. 다만 학습이 4000번으로 짧고 meta batch도 10개(논문의 사인 회귀 설정은 25개)이므로, 학습을 더 오래 하면 차이가 달라질 수 있다. 이 환경에서 그 규모의 학습은 돌리지 않았다. CPU 학습 시간은 2차 MAML이 FOMAML보다 길었지만 다른 작업과 CPU를 나눠 쓴 탓에 시드마다 흔들렸다(2차 MAML 51.1~78.1초). 그래서 비용 비교는 다음 절의 GPU 측정으로 한다.

### 4.5 inner step 수에 따른 시간·메모리

CPU에서 잰 학습 시간은 다른 작업과 섞여 흔들리므로, 비용은 GPU에서 따로 쟀다. 모델 폭을 512로 넓혀(1→512→512→1, 파라미터 26만 개) 과제 4개, 과제당 support·query 1024점으로 meta-step 한 번(`meta_loss` + `backward()`)을 실행했다. 3번 워밍업한 뒤 쟀다. peak 메모리는 `max_memory_allocated()`의 증가분이고, 시간은 `Timer.blocked_autorange(min_run_time=1.0)`의 중앙값이다. 측정 조건은 float32, 다른 GPU 작업이 없는 상태이다.

```python
def step(steps, fo):
    loss = meta_loss(net, dict(net.named_parameters()), batch, steps, 0.01, fo)
    loss.backward()
    net.zero_grad(set_to_none=True)
```

```text
파라미터 수: 264193
inner  1  MAML      21.07 ms  peak +   51.1 MiB
inner  1  FOMAML    11.76 ms  peak +   27.0 MiB
inner  2  MAML      41.74 ms  peak +   79.1 MiB
inner  2  FOMAML    18.73 ms  peak +   28.1 MiB
inner  5  MAML      88.44 ms  peak +  163.2 MiB
inner  5  FOMAML    41.61 ms  peak +   28.1 MiB
inner 10  MAML     178.05 ms  peak +  303.4 MiB
inner 10  FOMAML    75.59 ms  peak +   28.1 MiB
```

| inner step | MAML 시간 (ms) | FOMAML 시간 (ms) | MAML 메모리 (MiB) | FOMAML 메모리 (MiB) |
|---|---|---|---|---|
| 1 | 21.07 | **11.76** | 51.1 | **27.0** |
| 2 | 41.74 | **18.73** | 79.1 | **28.1** |
| 5 | 88.44 | **41.61** | 163.2 | **28.1** |
| 10 | 178.05 | **75.59** | 303.4 | **28.1** |

![inner step 수에 따른 MAML과 FOMAML의 메모리·시간](/assets/img/posts/pytorch-higher-order-gradients/maml-cost.webp)
_그림 3. 2차 MAML의 peak 메모리는 inner step마다 약 28 MiB씩 선형으로 늘고, FOMAML은 step 수와 관계없이 약 28 MiB이다. 시간은 두 방식 모두 step 수에 비례하고 MAML이 약 1.8~2.4배이다. (출처: 직접 작성)_

메모리 차이가 두 방식의 구조 차이를 그대로 보여 준다. 2차 MAML은 inner step마다 forward 그래프와 `create_graph=True`로 만든 backward 그래프를 모두 남겨야 outer backward가 그 길을 되돌아갈 수 있다. 그래서 step이 1에서 10으로 늘 때 메모리가 51 MiB에서 303 MiB로 약 6배 늘었다. FOMAML은 inner gradient가 상수라 이전 step의 그래프를 붙잡을 이유가 없고, 마지막 query forward의 그래프만 남는다. 시간은 FOMAML도 inner step 수에 비례하지만, 2차 MAML은 outer backward가 inner backward 그래프까지 거슬러 올라가므로 FOMAML의 1.8~2.4배가 걸렸다.

이 비용 때문에 inner step이 많거나 모델이 큰 경우에는 FOMAML, Reptile, inner loop에 implicit differentiation을 쓰는 iMAML(Rajeswaran et al., 2019) 같은 대안이 쓰인다.

## 5. double backward를 지원하지 않는 연산

### 5.1 내장 연산

PyTorch의 내장 연산은 대부분 backward가 다시 미분할 수 있는 연산으로 작성되어 있어 double backward가 된다. 각 연산의 미분식은 `tools/autograd/derivatives.yaml`에 있고, backward 함수의 미분이 구현되지 않은 항목은 호출할 때 "not implemented" 오류를 낸다. 몇 가지 연산에서 1차 gradient의 제곱합을 다시 미분해 보았다(float64, CPU).

```python
def try_double(name, f, *shapes):
    xs = [torch.randn(*s, dtype=torch.float64, requires_grad=True) for s in shapes]
    try:
        y = f(*xs)
        g = torch.autograd.grad(y.sum(), xs, create_graph=True)
        torch.autograd.grad(sum(gi.pow(2).sum() for gi in g), xs, allow_unused=True)
        print(f"{name:28s} OK")
    except RuntimeError as e:
        print(f"{name:28s} RuntimeError: {str(e).splitlines()[0][:95]}")

try_double("F.gelu", F.gelu, (4, 8))
try_double("F.layer_norm", lambda x: F.layer_norm(x, (8,)), (4, 8))
try_double("F.grid_sample", lambda x, g: F.grid_sample(x, g.tanh(), align_corners=False), (1, 1, 5, 5), (1, 3, 3, 2))
try_double("torch.cdist", lambda a, b: torch.cdist(a, b), (5, 3), (6, 3))
try_double("F.ctc_loss", lambda lp: F.ctc_loss(lp.log_softmax(2), torch.tensor([[1, 2]]),
                                              torch.tensor([6]), torch.tensor([2])), (6, 1, 4))
try_double("torch.linalg.eigh", lambda a: torch.linalg.eigh(a + a.mT)[0], (4, 4))
```

```text
F.gelu                       OK
F.layer_norm                 OK
F.grid_sample                RuntimeError: derivative for aten::grid_sampler_2d_backward is not implemented
torch.cdist                  RuntimeError: the derivative for '_cdist_backward' is not implemented.
F.ctc_loss                   RuntimeError: derivative for aten::_ctc_loss_backward is not implemented
torch.linalg.eigh            OK
```

PyTorch 2.11 기준으로 `grid_sample`, `cdist`, `ctc_loss`는 double backward를 지원하지 않았다. `grid_sample`은 spatial transformer, `cdist`는 거리 기반 loss에 흔히 쓰이므로 gradient penalty나 MAML과 섞을 때 문제가 된다. `cdist`는 $$\lVert a - b \rVert$$를 브로드캐스트로 직접 계산하면 피할 수 있다. 내장 연산의 실패는 오류로 드러나므로 오히려 다루기 쉽다.

### 5.2 커스텀 Function은 조용히 틀린다

[커스텀 autograd.Function 글]({% post_url 2025-04-24-pytorch-custom-autograd-function %})에서 다룬 `torch.autograd.Function`은 사정이 다르다. `backward`가 torch 연산만 쓰면 create_graph 모드에서 그 연산이 기록되어 double backward가 된다. 반면 `backward`가 그래프를 끊는 경로(`@once_differentiable`, numpy 변환, `.detach()`)를 거치면 2차 미분 경로가 사라진다. $$x^2$$를 세 가지로 구현해 비교한다.

```python
class SquareNoGraph(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return x * x
    @staticmethod
    @once_differentiable
    def backward(ctx, go):
        (x,) = ctx.saved_tensors; return 2 * x * go

class SquareNumpy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return x * x
    @staticmethod
    def backward(ctx, go):          # 미분 불가능한 경로(numpy)를 거친다
        (x,) = ctx.saved_tensors
        return torch.from_numpy(2 * x.detach().numpy()) * go

class SquareDiff(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return x * x
    @staticmethod
    def backward(ctx, go):          # torch 연산만 쓰면 backward 자체가 그래프를 만든다
        (x,) = ctx.saved_tensors; return 2 * x * go
```

5.1절의 `try_double`로 돌리면(아래는 같은 스크립트 출력의 뒷부분이다) 앞의 둘은 "element 0 of tensors does not require grad" 오류를 낸다. 1차 gradient에 그래프가 없기 때문이다.

```text
SquareNoGraph                RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
SquareNumpy                  RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
SquareDiff                   OK
gradgradcheck(SquareDiff): True
gradgradcheck(SquareNumpy): GradcheckError Jacobian mismatch for output 0 with respect to input 0,
```

문제는 2차 항이 다른 항과 더해질 때이다. gradient penalty처럼 `loss = y.sum() + (g ** 2).sum()`을 만들면 loss 전체에는 그래프가 있으므로 오류가 나지 않는다. $$y = x^2$$, $$g = 2x$$이므로 정답은 $$\partial L / \partial x = 2x + 8x = 10x$$이다.

```python
for cls in (SquareNoGraph, SquareNumpy, SquareDiff):
    y = cls.apply(x)
    (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    loss = y.sum() + (g ** 2).sum()                # 정답 d/dx = 2x + 8x = 10x
    (h,) = torch.autograd.grad(loss, x)
    print(f"  {cls.__name__:14s} grad/x = {(h / x)[:3].tolist()}")
```

```text
[2] gradient penalty처럼 다른 항과 더해지는 경우
  SquareNoGraph  grad/x = [2.0, 2.0, 2.0]
  SquareNumpy    grad/x = [2.0, 2.0, 2.0]
  SquareDiff     grad/x = [10.0, 10.0, 10.0]
```

`SquareNoGraph`와 `SquareNumpy`는 2차 항을 통째로 잃고 $$2x$$를 돌려준다. 3.2절의 `create_graph` 누락과 같은 종류의 조용한 버그이다.

`@once_differentiable`은 이런 경우 오류를 내도록 설계되어 있다. `torch/autograd/function.py`의 구현은 backward를 `torch.no_grad()` 안에서 실행한 뒤, 입력 중 `requires_grad=True`인 것이 있으면 결과를 `DelayedError` 노드에 연결해 "trying to differentiate twice a function that was marked with @once_differentiable" 오류를 나중에 내게 한다. 하지만 이 검사는 backward의 인자인 `grad_output`만 본다. 소스 주석도 이 검사가 `requires_grad`의 근사일 뿐이며 `ctx.saved_tensors`를 거친 의존은 알 수 없다고 적고 있다. 위 예에서 `grad_output`은 `y.sum()`에서 온 상수 1이라 검사를 통과하고, 저장된 `x`를 거치는 2차 경로는 아무 경고 없이 사라졌다.

`grad_output`이 그래프를 갖도록 출력 뒤에 `sin`을 붙이면 다른 오류가 난다.

```python
for cls in (SquareNoGraph, SquareNumpy, SquareDiff):
    z = torch.sin(cls.apply(x)).sum()
    (g,) = torch.autograd.grad(z, x, create_graph=True)
    try:
        (h,) = torch.autograd.grad(g.sum(), x)
        print(f"  {cls.__name__:14s} d/dx sum(g) = {h[:3].tolist()}")
    except RuntimeError as e:
        print(f"  {cls.__name__:14s} RuntimeError: {str(e).splitlines()[0][:80]}")
```

```text
[1] 출력 뒤에 sin을 붙여 grad_output이 그래프를 갖게 한 경우
  SquareNoGraph  RuntimeError: One of the differentiated Tensors appears to not have been used in the graph. Se
  SquareNumpy    d/dx sum(g) = [-6.591353580722586, -0.029616575628314788, 18.977039370645112]
  SquareDiff     d/dx sum(g) = [-8.031451233043034, 1.9629747029761353, 19.046493785082642]
```

`SquareNoGraph`는 `DelayedError`가 입력을 `detach()`한 별칭에 연결되는 탓에 `x`까지 가는 경로가 없어 "not have been used in the graph" 오류가 났다. 기대한 `once_differentiable` 메시지는 아니지만 적어도 멈춘다. `SquareNumpy`는 값을 내지만 `SquareDiff`의 정답과 다르다. `sin`을 거치는 경로만 남고 저장된 `x`를 거치는 경로가 빠졌기 때문이다.

커스텀 Function을 고차 미분과 함께 쓸 때는 `torch.autograd.gradgradcheck`로 검증해야 한다. 위 출력에서 `SquareNumpy`는 `gradgradcheck`가 "Jacobian mismatch"로 잡아냈다. double backward를 의도적으로 지원하지 않으려면 `@once_differentiable`을 붙이되, 위처럼 경로가 조용히 끊기는 경우가 있다고 문서에 남긴다. `backward`를 미분 가능하게 쓰는 방법은 PyTorch 튜토리얼 "Double Backward with Custom Functions"에 정리되어 있다.

## 6. 함정과 체크리스트

- **`create_graph=True` 누락**: penalty·meta-loss 값은 계산되지만 파라미터로 흐르지 않는다. 2차 항을 만든 직후 `assert term.requires_grad`를 넣는다.
- **`backward(create_graph=True)`**: 파라미터와 `.grad` 사이 참조 순환으로 메모리가 샐 수 있다. `autograd.grad`를 쓰거나, 쓴 뒤 `.grad`를 `None`으로 돌린다.
- **inner loop의 in-place 갱신**: `optimizer.step()`이나 `p.data -= ...`는 meta-gradient 경로를 끊는다. 파라미터 dict와 `functional_call`을 쓴다.
- **샘플을 섞는 층**: 입력 gradient를 `out.sum()`으로 구하는 트릭을 쓸 때 BatchNorm이 있으면 샘플 간 항이 섞인다. WGAN-GP critic에는 LayerNorm을 쓰거나 정규화를 넣지 않는다.
- **ReLU의 2차 도함수**: ReLU는 거의 모든 점에서 2차 도함수가 0이다. 입력에 대한 Hessian이 필요한 문제(물리 기반 신경망 등)에는 Tanh·SiLU처럼 매끄러운 활성화가 필요하다. 파라미터에 대한 2차 항(MAML)은 층 사이 곱 때문에 0이 아니다.
- **double backward 미지원 연산**: `grid_sample`, `cdist`, `ctc_loss`(PyTorch 2.11 기준)는 오류를 낸다. 미리 작은 입력으로 `try_double` 같은 검사를 돌린다.
- **커스텀 Function**: `gradgradcheck`(float64)로 검증한다. `once_differentiable`이 모든 경우에 오류를 내지는 않는다.
- **메모리**: 2차 미분은 forward 그래프와 backward 그래프를 함께 붙잡는다. 메모리가 모자라면 FOMAML을 쓰거나, inner step을 줄이거나, 2차 항 계산을 일부 배치로 제한한다(StyleGAN2가 penalty를 16번에 한 번만 계산한 lazy regularization 등).

## 7. 정리

`create_graph=True`는 backward 노드를 grad 모드에서 실행해 미분 계산 자체를 새 그래프로 기록한다. 이 그래프가 원래 leaf에 연결되어 있어서 gradient를 다시 미분할 수 있다. `retain_graph`의 기본값이 `create_graph`를 따르는 것도 2차 미분이 forward 그래프의 저장 텐서를 다시 읽기 때문이다.

이 성질로 Hessian 전체 없이 HVP를 구했고, 측정한 MLP에서는 gradient의 약 3.5배 시간이 들었다. WGAN-GP의 gradient penalty는 입력 gradient를 파라미터로 미분하는 혼합 2차 미분이고, `create_graph`를 빠뜨리면 오류 없이 효과만 사라진다. MAML은 inner loop를 `functional_call`과 out-of-place 갱신으로 쓰면 autograd가 Hessian 항까지 정확히 계산한다. 내장 연산 일부와 그래프를 끊는 커스텀 Function은 double backward를 지원하지 않으며, 후자는 조용히 틀린 값을 낼 수 있다.

다음 글 [torch.func의 vmap, grad, jacrev]({% post_url 2025-05-09-pytorch-torch-func-vmap %})에서는 이 글에서 잠깐 쓴 `torch.func`의 함수형 변환을 per-sample gradient에 적용한다. 4장의 과제 루프도 `vmap`으로 묶을 수 있다.

## 참고 자료

- PyTorch 문서, `torch.autograd.grad`: [https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html)
- PyTorch 문서, `torch.autograd.backward`: [https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html](https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html)
- PyTorch 문서, `torch.func.functional_call`: [https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html)
- PyTorch 문서, `torch.func.hessian`: [https://docs.pytorch.org/docs/stable/generated/torch.func.hessian.html](https://docs.pytorch.org/docs/stable/generated/torch.func.hessian.html)
- PyTorch 문서, `torch.autograd.gradgradcheck`: [https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradgradcheck.html](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradgradcheck.html)
- PyTorch 튜토리얼, Double Backward with Custom Functions: [https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)
- PyTorch 소스, `torch/autograd/__init__.py`(`grad`, `backward`), `torch/autograd/function.py`(`once_differentiable`), `torch/nn/utils/stateless.py`(`functional_call`): [https://github.com/pytorch/pytorch/tree/main/torch/autograd](https://github.com/pytorch/pytorch/tree/main/torch/autograd)
- PyTorch 소스, `torch/csrc/autograd/engine.cpp`, `graph_task.h`: [https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/engine.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/engine.cpp)
- PyTorch 소스, `tools/autograd/derivatives.yaml`: [https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml](https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml)
- B. A. Pearlmutter, "Fast Exact Multiplication by the Hessian", Neural Computation, 1994: [https://doi.org/10.1162/neco.1994.6.1.147](https://doi.org/10.1162/neco.1994.6.1.147)
- I. Gulrajani et al., "Improved Training of Wasserstein GANs", NeurIPS 2017: [https://arxiv.org/abs/1704.00028](https://arxiv.org/abs/1704.00028)
- T. Karras et al., "Analyzing and Improving the Image Quality of StyleGAN", CVPR 2020: [https://arxiv.org/abs/1912.04958](https://arxiv.org/abs/1912.04958)
- A. Nichol, J. Achiam, J. Schulman, "On First-Order Meta-Learning Algorithms"(Reptile), 2018: [https://arxiv.org/abs/1803.02999](https://arxiv.org/abs/1803.02999)
- A. Rajeswaran et al., "Meta-Learning with Implicit Gradients", NeurIPS 2019: [https://arxiv.org/abs/1909.04630](https://arxiv.org/abs/1909.04630)
- C. Finn, P. Abbeel, S. Levine, "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks", ICML 2017: [https://arxiv.org/abs/1703.03400](https://arxiv.org/abs/1703.03400)
