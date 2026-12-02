---
title: "[PyTorch] torch.func의 vmap, grad, jacrev: per-sample gradient 구하기"
date: 2025-05-09 21:24:00 +0900
last_modified_at: 2026-04-12 16:42:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, torch-func, vmap, per-sample-gradient, jacobian, functional-call, dp-sgd, functorch]
description: "torch.func의 grad와 vmap을 합성해 배치 안 샘플마다 gradient를 루프 없이 구하고, 루프 결과와 일치하는지 확인한다. jacrev·jacfwd 선택 기준, 배치 크기별 속도·메모리, vmap이 거부하는 코드 패턴, DP-SGD와 모델 앙상블 적용까지 실험으로 정리한다."
math: true
---

> - **먼저 읽을 글**: [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}), [고차 미분과 create_graph=True]({% post_url 2025-05-04-pytorch-higher-order-gradients %})
> - **다루는 API**: `torch.func.grad`, `torch.func.vmap`, `torch.func.functional_call`, `torch.func.jacrev`, `torch.func.jacfwd`, `torch.func.hessian`, `torch.func.stack_module_state`
{: .prompt-tip }

> DP-SGD를 직접 구현하려고 샘플마다 gradient 노름을 잘라야 했다. `loss.backward()`를 부르면 `fc1.weight.grad`는 `[128, 9216]` 하나뿐이고, 배치 32개 샘플의 기울기는 이미 평균으로 섞여 있다. 샘플을 하나씩 잘라 `backward()`를 32번 부르니 결과는 나오지만 한 step이 57 ms 걸렸다. 같은 계산을 배치 연산 한 번으로 하고 싶다.

이 글은 `torch.func`(옛 functorch)의 함수 변환으로 이 문제를 푼다. 먼저 변환이 무엇을 받아 무엇을 돌려주는지 보고, `vmap`과 `grad`가 텐서를 어떤 래퍼로 감싸 중첩을 구분하는지 소스와 출력으로 확인한다. 이어서 per-sample gradient를 구현해 루프 결과와 대조하고, 배치 크기별 시간·메모리를 잰다. 마지막으로 `vmap`이 거부하는 코드 패턴과 DP-SGD·모델 앙상블 적용을 다룬다.

## 1. 문제: backward는 배치 합만 남긴다

per-sample gradient는 배치 안 샘플 $$i$$마다 따로 구한 기울기 $$g_i = \nabla_\theta \ell(\theta; x_i, y_i)$$이다. 보통의 학습은 평균 손실 $$L = \frac{1}{B}\sum_i \ell_i$$의 기울기 하나만 필요하다. 그래서 `backward()`는 샘플 방향 합을 계산 도중에 끝내 버리고 `param.grad`에 파라미터 모양의 텐서 하나만 남긴다.

샘플별 기울기가 따로 필요한 작업이 있다.

- DP-SGD: 샘플마다 기울기 노름을 $$C$$로 자른 뒤 합하고 잡음을 더한다(Abadi et al., 2016).
- 데이터 영향도(influence function, TracIn): 학습 샘플 하나의 기울기와 평가 샘플 기울기의 내적을 본다.
- 기울기 분산 추정, 샘플별 기울기 노름으로 어려운 샘플 고르기.

실험 모델은 PyTorch 공식 per-sample gradient 튜토리얼과 같은 구조의 작은 CNN이다(`common.py`의 `SmallCNN`: conv 2층, fc 2층, 파라미터 1,199,882개). 입력은 `[B, 1, 28, 28]` 난수 텐서이다.

```python
# 02_per_sample.py (import, 모델 정의 생략)
model = SmallCNN().to("cuda")
B = 32
data = torch.randn(B, 1, 28, 28, device=device)
target = torch.randint(0, 10, (B,), device=device)

loss = F.cross_entropy(model(data), target)
loss.backward()
print("p.grad shape (fc1.weight):", tuple(model.fc1.weight.grad.shape))
```

```text
p.grad shape (fc1.weight): (128, 9216)
```

가장 단순한 해법은 샘플 하나씩 순전파·역전파를 반복하는 루프이다.

```python
def loop_per_sample(model, data, target):
    grads = {k: [] for k, _ in model.named_parameters()}
    for i in range(data.shape[0]):
        model.zero_grad()
        out = model(data[i:i + 1])
        F.cross_entropy(out, target[i:i + 1]).backward()
        for k, p in model.named_parameters():
            grads[k].append(p.grad.clone())
    return {k: torch.stack(v) for k, v in grads.items()}
```

결과는 맞지만 커널을 샘플 수만큼 띄운다. 배치 크기 1짜리 conv·matmul은 GPU를 거의 채우지 못한다. 6장에서 재 보면 이 루프는 배치 256에서 471 ms가 걸린다.

## 2. 함수 변환으로 보는 관점

`torch.func`는 JAX의 `grad`·`vmap`을 본뜬 API이다. 공식 문서는 이 API를 "composable function transforms"라고 부른다. 변환(transform)은 함수를 받아 새 함수를 돌려주는 고차 함수이다.

| 변환 | 입력 함수 | 돌려주는 함수 |
|---|---|---|
| `grad(f)` | 스칼라를 돌려주는 `f(x)` | $$\nabla_x f(x)$$를 돌려주는 함수 |
| `vmap(f, in_dims)` | 샘플 하나용 `f(x)` | 배치 `xs`를 받아 `stack([f(x) for x in xs])`와 같은 값을 돌려주는 함수 |
| `jacrev(f)`, `jacfwd(f)` | `f: R^N → R^M` | Jacobian `[M, N]`을 돌려주는 함수 |
| `hessian(f)` | 스칼라 함수 | Hessian을 돌려주는 함수 |

변환의 결과도 함수이므로 다시 변환할 수 있다. `grad(grad(f))`는 2계 도함수이고, `vmap(grad(f))`는 "샘플마다 기울기"이다.

```python
# 01_basics.py
from torch.func import functional_call, grad, vmap, jacrev, jacfwd, hessian

def f(x):
    return (x.sin() ** 2).sum()

x = torch.randn(3)
print("grad(f)(x)       :", grad(f)(x))
print("해석해 sin(2x)   :", torch.sin(2 * x))
print("grad(grad(sin))(0.5):", grad(grad(torch.sin))(torch.tensor(0.5)), " -sin(0.5) =", -torch.sin(torch.tensor(0.5)))
```

```text
grad(f)(x)       : tensor([ 0.0596, -0.5537,  0.9377])
해석해 sin(2x)   : tensor([ 0.0596, -0.5537,  0.9377])
grad(grad(sin))(0.5): tensor(-0.4794)  -sin(0.5) = tensor(-0.4794)
```

$$\frac{d}{dx}\sin^2 x = \sin 2x$$이므로 값이 맞다. `torch.autograd.grad`와 달리 `requires_grad_()`도, `create_graph=True`도 쓰지 않았다. 고차 미분을 autograd API로 직접 짜는 방법은 [고차 미분과 create_graph=True]({% post_url 2025-05-04-pytorch-higher-order-gradients %})에서 다뤘다. `grad`는 그 과정을 함수 안에 숨긴다.

### in_dims: 어느 인자의 어느 축이 배치인가

`vmap`의 `in_dims`는 인자마다 배치 축 번호를 받는다. `None`은 "이 인자는 모든 샘플이 공유한다"는 뜻이다.

```python
def dot(a, b):
    return (a * b).sum()
A = torch.randn(4, 3)   # 배치 4
w = torch.randn(3)      # 공유
print("vmap(dot, in_dims=(0, None)):", vmap(dot, in_dims=(0, None))(A, w))
print("A @ w                       :", A @ w)
B = torch.randn(3, 4)   # 배치 축이 1번
print("in_dims=(0, 1) 일치:", torch.allclose(vmap(dot, in_dims=(0, 1))(A, B), (A * B.T).sum(1)))
```

```text
vmap(dot, in_dims=(0, None)): tensor([ 0.1621, -0.6935,  0.3563, -1.1281])
A @ w                       : tensor([ 0.1621, -0.6935,  0.3563, -1.1281])
in_dims=(0, 1) 일치: True
```

`dot`은 벡터 두 개만 생각하고 작성했다. 배치 처리는 `vmap`이 맡는다.

### functional_call: 모듈을 순수 함수로

`grad`는 함수의 인자에 대해 미분한다. 그런데 `nn.Module`의 파라미터는 인자가 아니라 모듈의 속성이다. `functional_call(module, params_dict, args)`는 모듈의 파라미터·버퍼를 주어진 딕셔너리 값으로 잠시 바꿔 순전파를 한 번 실행한다. 모듈은 `(params, x) -> y` 함수가 된다.

```python
model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
params = {k: v.detach() for k, v in model.named_parameters()}
print("params 키:", list(params.keys()))
y1 = model(A)
y2 = functional_call(model, params, (A,))
print("functional_call 결과 일치:", torch.allclose(y1, y2))
# 다른 파라미터를 넣으면 모듈의 원래 가중치는 그대로다
zero = {k: torch.zeros_like(v) for k, v in params.items()}
print("0 파라미터 출력:", functional_call(model, zero, (A[:1],)))
print("원래 가중치 보존:", torch.equal(model[0].weight, params["0.weight"]))
```

```text
params 키: ['0.weight', '0.bias', '2.weight', '2.bias']
functional_call 결과 일치: True
0 파라미터 출력: tensor([[0., 0.]])
원래 가중치 보존: True
```

`torch/_functorch/functional_call.py`의 `functional_call`은 `nn.utils.stateless._functional_call`을 부른다. 이 함수는 `_reparametrize_module` 컨텍스트 안에서 모듈 속성을 바꿔 끼우고, 컨텍스트를 나오면 원래 값으로 되돌린다(`torch/nn/utils/stateless.py`). 그래서 마지막 줄이 `True`이다. 파라미터 등록이 `__setattr__`로 어떻게 일어나는지는 [디스크립터와 nn.Module의 파라미터 등록]({% post_url 2025-03-13-python-descriptors-nn-module %})에서 다뤘다.

## 3. 내부: 변환은 텐서를 레벨별 래퍼로 감싼다

`vmap`과 `grad`가 실제로 하는 일은 함수에 들어가는 텐서를 래퍼 텐서로 바꾸는 것이다. 함수 안에서 텐서를 출력하면 래퍼가 보인다.

```python
def peek(v):
    print("vmap 안 shape:", tuple(v.shape))
    print("vmap 안 repr :", repr(v).replace("\n", " ")[:120])
    return v * 2

xs = torch.arange(6.).reshape(2, 3)
out = vmap(peek)(xs)
print("vmap 밖 결과 shape:", tuple(out.shape))

def peek_grad(v):
    print("grad 안 repr :", repr(v).replace("\n", " ")[:120])
    return v.sum()
grad(peek_grad)(torch.ones(2))
```

```text
vmap 안 shape: (3,)
vmap 안 repr : BatchedTensor(lvl=1, bdim=0, value=     tensor([[0., 1., 2.],             [3., 4., 5.]]) )
vmap 밖 결과 shape: (2, 3)
grad 안 repr : GradTrackingTensor(lvl=1, value=     tensor([1., 1.]) )
```

`vmap` 안의 `v`는 `shape`가 `(3,)`으로 보이지만 실제 값은 `[2, 3]` 전체이다. `BatchedTensor`는 배치 축 위치(`bdim=0`)를 기억하고 그 축을 바깥에 숨긴다. `v * 2` 같은 연산이 들어오면 dispatcher의 `FuncTorchBatched` 키가 가로채 해당 연산의 batching rule을 실행한다. batching rule은 숨긴 축을 고려해 원래 연산을 한 번 부른다. 곱셈은 `[2, 3]` 텐서에 곱셈 한 번으로, conv는 배치 차원이 붙은 conv 한 번으로 끝난다. 연산별 규칙은 C++ `aten/src/ATen/functorch/BatchRules*.cpp`에 있다. 규칙이 없는 연산은 샘플마다 연산을 반복하는 fallback(`BatchedFallback.cpp`)으로 처리되고 성능 경고를 낸다.

`vmap`의 파이썬 쪽 흐름은 `torch/_functorch/vmap.py`의 `_flat_vmap`에서 보인다.

```python
# torch/_functorch/vmap.py (PyTorch 2.11, 발췌)
def _flat_vmap(func, batch_size, flat_in_dims, flat_args, args_spec, out_dims, randomness, **kwargs):
    with vmap_increment_nesting(batch_size, randomness) as vmap_level:
        batched_inputs = _create_batched_inputs(
            flat_in_dims, flat_args, vmap_level, args_spec
        )
        batched_outputs = func(*batched_inputs, **kwargs)
        return _unwrap_batched(batched_outputs, out_dims, vmap_level, batch_size, func)
```

레벨을 하나 올리고(`vmap_increment_nesting`), 입력에 `_add_batch_dim`으로 그 레벨의 `BatchedTensor`를 씌운다. 함수는 한 번만 호출하고 출력에서 같은 레벨의 배치 축을 꺼내 `out_dims` 위치에 붙인다. 파이썬 함수는 샘플 수와 상관없이 한 번 실행된다.

`grad`는 `torch/_functorch/eager_transforms.py`의 `grad_and_value_impl`이 구현한다.

```python
# torch/_functorch/eager_transforms.py (PyTorch 2.11, 발췌)
with grad_increment_nesting() as level:
    with torch.enable_grad():
        args = _wrap_all_tensors(args, level)
        diff_args = _slice_argnums(args, argnums, as_tuple=False)
        tree_map_(partial(_create_differentiable, level=level), diff_args)
        output = func(*args, **kwargs)
        ...
        # NB: need create_graph so that backward pass isn't run in no_grad mode
        flat_grad_input = _autograd_grad(flat_outputs, flat_diff_args, create_graph=True)
```

입력을 `GradTrackingTensor`로 감싸 레벨별 autograd를 켜고 일반 autograd 엔진으로 기울기를 구한다. `create_graph=True`이므로 바깥 변환이 이 기울기를 다시 미분하거나 배치 처리할 수 있다. 출력이 스칼라가 아니면 "Expected f(*args) to return a scalar Tensor" 오류를 낸다.

두 변환을 겹치면 래퍼도 겹친다. per-sample gradient 함수 안에서 입력과 파라미터를 출력하면 다음과 같다(5장의 `vmap(grad(compute_loss))` 안에서 출력했다).

```text
vmap(grad) 안 sample  : GradTrackingTensor(lvl=2) > BatchedTensor(lvl=1)
vmap(grad) 안 파라미터: GradTrackingTensor(lvl=2)
```

바깥 `vmap`이 레벨 1, 안쪽 `grad`가 레벨 2이다. 샘플에는 배치 축을 숨긴 `BatchedTensor` 위에 미분 추적 래퍼가 씌워져 있다. 파라미터는 `in_dims=None`이라 배치 래퍼가 없고 미분 래퍼만 있다. 연산이 들어오면 바깥 레벨 순서대로 래퍼를 하나씩 벗기며 처리한다. 레벨 번호가 있어서 `grad(grad(f))`처럼 같은 변환을 겹쳐도 어느 미분이 어느 텐서에 대한 것인지 섞이지 않는다.

![vmap(grad(f)) 중첩 구조](/assets/img/posts/pytorch-torch-func-vmap/vmap-grad-nesting.webp)
_그림 1. vmap(grad(compute_loss))는 샘플 하나용 손실 함수를 레벨 두 개의 래퍼로 감싼다. 연산은 batching rule을 거쳐 배치 연산 한 번으로 실행되고, 출력은 파라미터마다 [B, *param.shape]이다. (출처: 직접 작성)_

## 4. jacrev, jacfwd, hessian

`grad`는 스칼라 함수용이다. 출력이 벡터인 $$f: \mathbb{R}^N \to \mathbb{R}^M$$의 Jacobian $$J \in \mathbb{R}^{M \times N}$$은 `jacrev`나 `jacfwd`로 구한다.

```python
def g(x):          # R^3 -> R^2
    return torch.stack([x[0] * x[1], x[2].exp()])
x = torch.tensor([1., 2., 3.])
print("jacrev(g)(x):\n", jacrev(g)(x))
print("jacfwd(g)(x) 일치:", torch.allclose(jacrev(g)(x), jacfwd(g)(x)))
def h(x):
    return (x ** 3).sum() + x[0] * x[1]
H = hessian(h)(x)
H_true = torch.diag(6 * x); H_true[0, 1] += 1; H_true[1, 0] += 1
print("hessian(h)(x):\n", H)
print("해석해와 일치:", torch.allclose(H, H_true))
```

```text
jacrev(g)(x):
 tensor([[ 2.0000,  1.0000,  0.0000],
        [ 0.0000,  0.0000, 20.0855]])
jacfwd(g)(x) 일치: True
hessian(h)(x):
 tensor([[ 6.,  1.,  0.],
        [ 1., 12.,  0.],
        [ 0.,  0., 18.]])
해석해와 일치: True
```

$$\partial(x_0 x_1)/\partial x = (x_1, x_0, 0) = (2, 1, 0)$$이고 $$e^3 = 20.0855$$이다. Hessian 대각은 $$6x_i$$이고 $$(0,1)$$ 성분은 1이다.

두 함수의 값은 같지만 계산 방향이 다르다. `jacrev`는 역방향 모드(reverse-mode)이다. vector-Jacobian product $$v^\top J$$ 한 번이 Jacobian 한 행을 준다. 소스(`eager_transforms.py`의 `jacrev`)는 출력 크기만큼의 단위 벡터 묶음 `basis`를 만들고 `vmap(vjp_fn)(basis)`로 행 $$M$$개를 한 번에 구한다. `jacfwd`는 순방향 모드(forward-mode)이다. Jacobian-vector product $$Jv$$ 한 번이 한 열을 준다. 열 $$N$$개는 `vmap(push_jvp, randomness=randomness)(basis)`로 구한다. `vmap` 덕분에 두 방식 모두 파이썬 루프가 없다. 대신 단위 벡터 개수만큼의 배치를 한 번에 계산한다.

![jacrev와 jacfwd의 계산 방향](/assets/img/posts/pytorch-torch-func-vmap/jacrev-vs-jacfwd.webp)
_그림 2. jacrev는 vjp로 Jacobian의 행을, jacfwd는 jvp로 열을 구한다. 각각 출력 크기 M, 입력 크기 N만큼의 단위 벡터를 vmap으로 한 번에 넣는다. (출처: 직접 작성)_

그래서 선택 기준은 Jacobian의 모양이다. 출력이 입력보다 훨씬 작으면(가로로 넓은 Jacobian) `jacrev`가, 입력이 출력보다 훨씬 작으면(세로로 긴 Jacobian) `jacfwd`가 유리하다. 은닉 512의 2층 MLP $$f(x) = W_2 \tanh(W_1 x)$$로 확인했다(`03b_jac_bench.py`, GPU FP32, `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=1.0)`의 중앙값).

| 입력 N | 출력 M | Jacobian 모양 | jacrev (ms) | jacfwd (ms) |
|---:|---:|---|---:|---:|
| 4096 | 16 | 가로로 넓음 | **0.909** | 3.003 |
| 1024 | 1024 | 정사각 | **0.783** | 1.115 |
| 16 | 4096 | 세로로 긺 | 2.647 | **0.868** |

M=16, N=4096에서는 `jacrev`가 3.3배 빠르고, M=4096, N=16에서는 `jacfwd`가 3.0배 빠르다. 단위 벡터 개수(배치 크기)가 각각 16개와 4096개로 뒤바뀌기 때문이다. 정사각에서는 `jacrev`가 조금 빨랐다. 이 순위는 연산 구성과 GPU에 따라 달라질 수 있으므로 정사각에 가까우면 둘 다 재 보는 것이 안전하다.

`hessian(f)`는 소스에서 `return jacfwd(jacrev(func, argnums), argnums)` 한 줄이다. 기울기(출력 $$N$$개)는 역방향으로 한 번에 구하고, 그 기울기의 Jacobian($$N \times N$$, 정사각)은 순방향으로 구한다. forward-over-reverse 조합이다. docstring은 forward-mode 공식이 없는 연산을 만나면 `jacrev(jacrev(func))`를 쓰라고 안내한다.

## 5. per-sample gradient 구현과 검증

per-sample gradient는 세 단계로 만든다.

1. 샘플 하나의 손실을 파라미터의 함수로 쓴다. 모델은 배치 차원을 기대하므로 `unsqueeze(0)`으로 크기 1짜리 배치를 만든다.
2. `grad`로 파라미터에 대한 기울기 함수를 만든다. `grad`는 기본으로 첫 인자(`argnums=0`)에 대해 미분하고, 인자가 딕셔너리면 같은 키의 딕셔너리를 돌려준다.
3. `vmap`으로 샘플 축을 붙인다. 파라미터·버퍼는 공유(`None`), 데이터·레이블은 0번 축이 배치이다.

```python
# 02_per_sample.py
params = {k: v.detach() for k, v in model.named_parameters()}
buffers = {k: v.detach() for k, v in model.named_buffers()}

def compute_loss(params, buffers, sample, label):
    batch = sample.unsqueeze(0)        # 모델은 배치 차원을 기대한다
    labels = label.unsqueeze(0)
    out = functional_call(model, (params, buffers), (batch,))
    return F.cross_entropy(out, labels)

ps_grad_fn = vmap(grad(compute_loss), in_dims=(None, None, 0, 0))
vmap_grads = ps_grad_fn(params, buffers, data, target)
```

`params`는 `detach()`한다. `grad`가 자기 레벨에서 미분 추적을 새로 켜므로 바깥 autograd 그래프와 연결할 필요가 없다. vmap으로 구한 값을 루프 결과와 비교했다. 차이는 원소별 최대 절댓값과 상대 오차 $$\lVert a-b \rVert / \lVert b \rVert$$로 본다.

```python
def compare(a, b):
    for k in params:
        diff = (a[k] - b[k]).abs().max().item()
        rel = ((a[k] - b[k]).norm() / b[k].norm()).item()
        print(f"{k:12s} shape={str(tuple(a[k].shape)):20s} max|diff|={diff:.2e}  rel={rel:.2e}")

print("== TF32 켜짐(cudnn 기본값) ==")
print("cudnn.allow_tf32 =", torch.backends.cudnn.allow_tf32)
compare(vmap_grads, loop_grads)

print("== TF32 끔 ==")
torch.backends.cudnn.allow_tf32 = False
loop_grads32 = loop_per_sample(model, data, target)
vmap_grads32 = ps_grad_fn(params, buffers, data, target)
compare(vmap_grads32, loop_grads32)
```

```text
== TF32 켜짐(cudnn 기본값) ==
cudnn.allow_tf32 = True
conv1.weight shape=(32, 32, 1, 3, 3)    max|diff|=5.65e-03  rel=2.59e-02
conv1.bias   shape=(32, 32)             max|diff|=1.97e-03  rel=2.30e-02
conv2.weight shape=(32, 64, 32, 3, 3)   max|diff|=9.20e-03  rel=1.99e-02
conv2.bias   shape=(32, 64)             max|diff|=5.50e-03  rel=1.06e-02
fc1.weight   shape=(32, 128, 9216)      max|diff|=1.07e-02  rel=4.81e-03
fc1.bias     shape=(32, 128)            max|diff|=1.12e-02  rel=5.04e-03
fc2.weight   shape=(32, 10, 128)        max|diff|=1.68e-04  rel=3.43e-04
fc2.bias     shape=(32, 10)             max|diff|=6.52e-06  rel=6.58e-06
== TF32 끔 ==
conv1.weight shape=(32, 32, 1, 3, 3)    max|diff|=2.33e-08  rel=3.13e-07
conv1.bias   shape=(32, 32)             max|diff|=1.68e-08  rel=3.41e-07
conv2.weight shape=(32, 64, 32, 3, 3)   max|diff|=4.47e-08  rel=2.42e-07
conv2.bias   shape=(32, 64)             max|diff|=2.24e-08  rel=2.13e-07
fc1.weight   shape=(32, 128, 9216)      max|diff|=7.45e-08  rel=2.55e-07
fc1.bias     shape=(32, 128)            max|diff|=1.49e-08  rel=8.37e-08
fc2.weight   shape=(32, 10, 128)        max|diff|=2.16e-07  rel=4.42e-07
fc2.bias     shape=(32, 10)             max|diff|=5.96e-08  rel=4.59e-08
```

출력 모양은 모두 `[32, *param.shape]`이다. 처음 비교에서는 conv 층의 상대 오차가 2% 가까이 나왔다. 원인은 vmap이 아니라 TF32였다. PyTorch는 cuDNN convolution에 TF32를 기본으로 허용한다(`torch.backends.cudnn.allow_tf32 = True`). Ampere GPU의 TF32는 곱셈 입력의 가수를 10비트로 줄인다. 루프는 배치 1짜리 conv를, vmap은 배치 32짜리 conv를 부르므로 cuDNN이 고르는 알고리즘과 누적 순서가 다르고 반올림 오차도 다르게 쌓인다. TF32를 끄면 두 결과의 상대 오차가 $$10^{-7}$$ 수준, 즉 FP32 반올림 수준으로 내려간다. fc 층의 행렬곱은 PyTorch 기본값에서 TF32를 쓰지 않으므로(`torch.backends.cuda.matmul.allow_tf32 = False`) 처음부터 오차가 작았다. 이 결과로 두 구현이 같은 값을 계산한다는 것을 확인했다. 다만 GPU에서 비교 테스트를 짤 때는 TF32 설정을 먼저 확인해야 한다.

per-sample gradient의 평균은 배치 평균 손실의 기울기와 같아야 한다.

```python
for k in ["conv1.weight", "fc2.bias"]:
    d = (vmap_grads[k].mean(0) - batch_grad[k]).abs().max().item()
    print(f"mean(per-sample) vs batch grad [{k}]: {d:.2e}")
```

```text
mean(per-sample) vs batch grad [conv1.weight]: 2.26e-06
mean(per-sample) vs batch grad [fc2.bias]: 7.45e-09
```

배치 32짜리 conv끼리 비교한 것이어서 TF32가 켜져 있어도 차이가 작다.

## 6. 성능: 배치 크기별 루프 vs vmap

세 구현을 배치 크기 8~256에서 쟀다(`03_bench.py`).

- `loop`: 1장의 루프
- `vmap`: `vmap(grad(compute_loss), in_dims=(None, None, 0, 0))`
- `vmap_chunk32`: 같은 함수에 `chunk_size=32`. 배치를 32개씩 나눠 vmap을 여러 번 실행한다.

시간은 워밍업 2회 후 7회(loop는 5회) 반복의 중앙값이다. 각 반복 앞뒤에 `torch.cuda.synchronize()`를 넣었다(이유는 [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})). 메모리는 `reset_peak_memory_stats()` 후 한 번 실행했을 때 `max_memory_allocated()`가 실행 전 할당량보다 늘어난 양이다. 파라미터는 이미 GPU에 있으므로 빠진다. FP32이고 cuDNN TF32는 기본값(켜짐)이다. 다른 GPU 작업이 없는 상태에서 쟀다.

| B | loop (ms) | vmap (ms) | vmap chunk32 (ms) | 속도비 loop/vmap | loop peak (MiB) | vmap peak (MiB) | chunk32 peak (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 21.87 | **4.65** | - | 4.7× | 73.2 | **42.5** | - |
| 32 | 57.20 | **6.29** | - | 9.1× | 293.6 | **168.3** | - |
| 64 | 114.04 | **10.72** | 14.03 | 10.6× | 586.0 | **334.0** | 580.9 |
| 128 | 210.89 | **16.96** | 22.73 | 12.4× | 1171.9 | **667.1** | 1161.9 |
| 256 | 471.17 | **32.10** | 44.85 | 14.7× | 2344.6 | **1335.0** | 2323.8 |

![배치 크기별 per-sample gradient 시간과 메모리](/assets/img/posts/pytorch-torch-func-vmap/bench-per-sample.webp)
_그림 3. 배치 크기별 per-sample gradient 계산 시간(왼쪽, 로그 축)과 추가 peak memory(오른쪽). 점선은 결과 텐서 크기이고, vmap의 메모리는 이 점선을 따라간다. (출처: 직접 작성)_

루프 시간은 B=32부터 배치에 거의 정비례한다. 샘플당 약 1.8 ms이고 대부분 작은 커널 실행과 파이썬 오버헤드이다. B=8에서 256까지 32배일 때는 21.5배 늘었다. vmap은 같은 구간에서 6.9배만 늘었다. B=8에서는 커널이 GPU를 채우지 못해 시간이 고정비에 가깝고, B=256에 와서야 배치에 비례하는 구간에 들어선다. 그 결과 속도비가 4.7배에서 14.7배로 커진다.

메모리는 대부분 결과 텐서가 차지한다. per-sample gradient 하나가 파라미터 수만큼인 4.6 MiB이므로 B=256의 결과는 $$256 \times 4.6 \approx 1172$$ MiB이다. vmap의 peak 1335 MiB는 결과에 중간값 약 160 MiB를 더한 값이다. 루프는 결과의 약 2배(2344.6 MiB)를 썼다. 샘플별 `p.grad.clone()` 리스트를 마지막에 `torch.stack`으로 새 텐서에 복사하는 순간 두 벌이 동시에 살아 있기 때문이다. `chunk_size=32`도 같은 이유로 2배에 가깝다. `_chunked_vmap`은 청크별 결과를 모은 뒤 `_concat_chunked_outputs`로 이어 붙인다(`torch/_functorch/vmap.py`). 이 모델처럼 결과가 중간값보다 큰 경우 `chunk_size`는 메모리를 줄이지 못하고 시간만 늘린다.

`chunk_size`는 반대로 중간값이 크고 결과가 작을 때 효과를 본다. vmap 안에서 기울기를 바로 노름으로 줄여 샘플당 스칼라 하나만 돌려주도록 바꿨다(`03c_chunk.py`, B=512).

```python
def grad_norm(params, sample, label):
    # vmap 안에서 노름까지 계산: 출력은 샘플당 스칼라 하나
    g = grad(compute_loss)(params, sample, label)
    return torch.sqrt(sum((v ** 2).sum() for v in g.values()))

for cs in [None, 128, 32, 8]:
    f = vmap(grad_norm, in_dims=(None, 0, 0), chunk_size=cs)
    ...
```

```text
B=512, 출력 = 샘플별 gradient 노름 [B]
chunk_size=None     83.26 ms  peak +  4647.5 MiB  결과 차이 0.0e+00
chunk_size=128      86.15 ms  peak +  1161.9 MiB  결과 차이 9.5e-07
chunk_size=32       95.21 ms  peak +   290.5 MiB  결과 차이 9.5e-07
chunk_size=8       220.51 ms  peak +    72.7 MiB  결과 차이 1.9e-06
```

측정 방법은 앞 표와 같다(워밍업 2회, 5회 중앙값). 출력은 512개 스칼라뿐이지만 vmap 안에서는 샘플 512개의 기울기가 한꺼번에 만들어진다. 그래서 `chunk_size=None`의 peak가 4647.5 MiB이다. 기울기 한 벌($$512 \times 4.6 \approx 2343$$ MiB)과 제곱 같은 중간값이 같이 살아 있는 크기이다. 청크 크기를 줄이면 peak가 청크 크기에 비례해 줄어든다. `chunk_size=32`에서는 메모리가 16분의 1로 줄고 시간은 14% 늘었다. `chunk_size=8`은 청크 64개를 차례로 돌리므로 GPU를 채우지 못해 시간이 2.6배가 됐다. 결과 차이는 청크마다 배치 크기가 달라 생긴 FP32 반올림 수준이다. 메모리 문제가 있으면 `chunk_size`를 쓰라는 docstring의 안내는 이렇게 중간값이 결과보다 큰 경우에 맞는다.

## 7. 제약: vmap이 거부하는 코드

`vmap`은 함수를 한 번만 실행하고 연산 단위로 배치를 처리한다. 그래서 "샘플마다 다른 일이 일어나는" 코드나 배치 축 없는 텐서를 바꾸는 코드는 처리하지 못한다. 대표 패턴을 하나씩 재현했다(`04_pitfalls.py`, CPU). 오류 메시지는 첫 줄만 160자까지 출력했다.

### in-place 연산

```python
def inplace_bad(x):
    buf = torch.zeros(3)
    buf.add_(x)          # buf에는 배치 차원이 없다
    return buf
def inplace_ok(x):
    buf = torch.zeros(3)
    return buf + x       # out-of-place
def inplace_batched(x):
    y = x.clone()
    y.mul_(2)            # 배치된 텐서끼리의 in-place는 된다
    return y
```

```text
[in-place (unbatched.add_(batched))] RuntimeError: output with shape [3] doesn't match the broadcast shape [4, 3]
[out-of-place로 수정] OK -> (4, 3)
[in-place (batched.mul_)] OK -> (4, 3)
```

함수 안에서 만든 `torch.zeros(3)`은 배치 축이 없는 보통 텐서이다. 여기에 배치된 값(실제 모양 `[4, 3]`)을 in-place로 더하면 결과를 `[3]` 저장공간에 담을 수 없다. 배치된 텐서 자신을 in-place로 바꾸는 것은 된다. 함수 안에서 새 버퍼를 만들어 누적하는 코드는 out-of-place로 바꾸거나, `torch.zeros_like(x)`처럼 배치된 텐서에서 파생시켜 만든다.

### .item()과 데이터 의존 제어 흐름

```python
def use_item(x):
    return x * x.sum().item()
def branch(x):
    if x.sum() > 0:
        return x
    return -x
def branch_where(x):
    return torch.where(x.sum() > 0, x, -x)
```

```text
[.item()] RuntimeError: vmap: It looks like you're calling .item() on a Tensor. We don't support vmap over calling .item() on a Tensor, please try to rewrite what you're doing with oth
[if x.sum() > 0] RuntimeError: vmap: It looks like you're attempting to use a Tensor in some data-dependent control flow. We don't support that yet, please shout over at https://github.com/py
[torch.where로 수정] OK -> (4, 3)
  where 결과 = 루프 결과: True
```

`.item()`은 샘플 4개의 값 가운데 하나를 파이썬 숫자로 고를 수 없다. `if x.sum() > 0`도 같은 이유로 실패한다. 파이썬 `if`는 `bool(tensor)`를 부르는데, 샘플마다 참·거짓이 다를 수 있다. 함수는 한 번만 실행되므로 두 갈래를 동시에 탈 수 없다. 두 갈래를 모두 계산하고 `torch.where`로 고르면 연산이 되므로 배치 처리가 가능하다. 결과도 루프와 같다. `.item()`이 GPU 동기화를 일으키는 문제는 [파이썬 코드 프로파일링]({% post_url 2025-03-27-python-profiling-tools %})에서 다뤘다. vmap 안에서는 그 이전에 오류가 난다. 모양에만 기대는 분기(`if x.dim() == 2`)는 샘플마다 같으므로 문제가 없다.

### BatchNorm

BatchNorm은 두 가지 이유로 막힌다. 첫째, per-sample gradient에서는 샘플 하나를 배치 크기 1로 넣으므로 학습 모드 BatchNorm이 통계를 낼 수 없다.

```python
net = nn.Sequential(nn.Linear(3, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 2))
def loss_fn(params, buffers, x, t):
    out = functional_call(net, (params, buffers), (x.unsqueeze(0),))
    return F.cross_entropy(out, t.unsqueeze(0))
```

```text
[BatchNorm train 모드] ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 8])
[BatchNorm eval 모드] OK -> (4, 8, 3)
  replace 후 running_mean: None / track_running_stats: False
[replace_all_batch_norm_modules_ 후 train 모드] ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 8])
```

vmap의 한계가 아니라 정의의 문제이다. 학습 모드 BatchNorm의 출력은 배치 안 다른 샘플에 의존하므로 "샘플 하나의 손실"이 정의되지 않는다. eval 모드(running 통계 사용)로 계산하거나, 샘플끼리 섞지 않는 GroupNorm·LayerNorm으로 바꾼다. Opacus 같은 DP 라이브러리도 BatchNorm을 GroupNorm으로 바꾸도록 요구한다.

둘째, 샘플이 아닌 단위로 vmap을 걸 때도 막힌다. 미니배치 여러 개나 앙상블 모델 여러 개를 한 번에 돌리면 BatchNorm은 배치된 입력으로 `running_mean`을 in-place 갱신하려 한다. `running_mean`은 배치 축이 없는 버퍼이므로 앞의 in-place 문제와 같다(`04b_batchnorm.py`, 16샘플 미니배치 5개).

```python
chunks = torch.randn(5, 16, 3)
def run(net):
    params = {k: v.detach() for k, v in net.named_parameters()}
    buffers = {k: v.detach() for k, v in net.named_buffers()}
    f = lambda xb: functional_call(net, (params, buffers), (xb,))
    return vmap(f)(chunks)

net = make()                         # Linear -> BatchNorm1d -> ReLU
run(net)                             # 오류
net = make()
replace_all_batch_norm_modules_(net)
out = run(net)
```

```text
RuntimeError: Batch norm got a batched tensor as input while the running_mean or running_var, which will be updated in place, were not batched.
replace 후 출력 shape: (5, 16, 8)
루프와 일치: True
buffers: {}
```

`replace_all_batch_norm_modules_`(`torch/_functorch/batch_norm_replacement.py`)는 모든 `_BatchNorm` 모듈의 `running_mean`·`running_var`·`num_batches_tracked`를 `None`으로, `track_running_stats`를 `False`로 바꾼다. running 통계를 아예 쓰지 않으므로 in-place 갱신이 사라진다. 대신 eval 모드에서도 현재 배치 통계를 쓰게 되므로 추론 동작이 달라진다. 공식 문서 "Patching Batch Norm"은 이 방법 외에 eval 모드로 돌리는 방법, running 통계까지 배치 축을 붙여 넘기는 방법도 소개한다.

### 랜덤성

```python
def drop(x):
    return F.dropout(x, p=0.5, training=True)
ones = torch.ones(4, 6)
vmap(drop)(ones)                         # 오류
vmap(drop, randomness="different")(ones)
vmap(drop, randomness="same")(ones)
```

```text
[randomness='error'(기본)] RuntimeError: vmap: called random operation while in randomness error mode. Please either use the 'same' or 'different' randomness flags on vmap or perform the randomness ope
randomness='different':
 tensor([[2., 2., 2., 2., 0., 2.],
        [2., 0., 0., 2., 0., 2.],
        [0., 2., 2., 2., 0., 2.],
        [0., 0., 0., 0., 0., 0.]])
randomness='same':
 tensor([[2., 2., 2., 2., 0., 2.],
        [2., 2., 2., 2., 0., 2.],
        [2., 2., 2., 2., 0., 2.],
        [2., 2., 2., 2., 0., 2.]])
```

`vmap`의 기본값 `randomness="error"`는 함수 안의 난수 연산을 거부한다. 루프처럼 샘플마다 다른 dropout 마스크를 원하면 `"different"`, 모든 샘플에 같은 마스크를 원하면 `"same"`을 준다. `apis.py`의 주석에 따르면 이 동작은 JAX와 다르다. JAX는 PRNG 키를 명시적으로 넘기는데, PyTorch는 전역 난수 상태를 쓰므로 이 플래그로 의도를 지정받는다. docstring은 이 플래그가 파이썬 `random`이나 NumPy 난수에는 적용되지 않는다고 적는다.

### autograd.Function

직접 만든 `torch.autograd.Function`을 vmap·grad 안에서 쓰려면 `forward`와 `setup_context`를 분리한 형태로 쓰고, vmap용 규칙(`vmap` 정적 메서드나 `generate_vmap_rule = True`)을 준다. 옛 형태(`forward(ctx, ...)`)는 torch.func 변환 안에서 오류를 낸다. 자세한 구현은 [torch.autograd.Function으로 커스텀 forward/backward]({% post_url 2025-04-24-pytorch-custom-autograd-function %})에서 다뤘다.

## 8. 활용: DP-SGD와 모델 앙상블

### DP-SGD의 per-sample clipping

DP-SGD(Abadi et al., 2016)의 한 step은 다음과 같다. 샘플별 기울기 $$g_i$$를 노름 $$C$$로 자르고, 합에 표준편차 $$\sigma C$$인 가우시안 잡음을 더해 평균을 낸다.

$$
\tilde g = \frac{1}{B}\left(\sum_{i=1}^{B} g_i \cdot \min\left(1, \frac{C}{\lVert g_i \rVert_2}\right) + \mathcal{N}(0, \sigma^2 C^2 I)\right)
$$

$$\lVert g_i \rVert_2$$는 모든 파라미터를 이어 붙인 벡터의 노름이다. per-sample gradient가 있으면 이 식을 그대로 코드로 옮길 수 있다(`05_dpsgd_ensemble.py`).

```python
def loss_one(params, model, x, y):
    out = functional_call(model, params, (x.unsqueeze(0),))
    return F.cross_entropy(out, y.unsqueeze(0))

def dp_sgd_step(model, params, xb, yb, lr, C, sigma):
    ps = vmap(grad(loss_one), in_dims=(None, None, 0, 0))(params, model, xb, yb)
    B = xb.shape[0]
    # 샘플별 전체 파라미터 L2 노름
    norms = torch.stack([g.reshape(B, -1).norm(dim=1) for g in ps.values()], 1).norm(dim=1)
    scale = (C / (norms + 1e-6)).clamp(max=1.0)        # min(1, C/||g||)
    new = {}
    for k, g in ps.items():
        clipped = (g * scale.view(B, *[1] * (g.dim() - 1))).sum(0)
        noisy = clipped + sigma * C * torch.randn_like(clipped)
        new[k] = params[k] - lr * noisy / B
    return new, norms
```

`in_dims`에서 `model`도 `None`이다. `vmap`은 텐서가 아닌 인자를 그대로 넘긴다. 데이터는 20차원 가우시안 입력 4,096개와 선형 경계로 만든 2클래스 레이블이고, 모델은 `Linear(20, 64) → ReLU → Linear(64, 2)`이다. B=256, $$C=1$$, 학습률 0.5로 200 step 학습하고 학습 정확도를 봤다. 같은 난수 시드에서 보통 SGD와도 비교했다.

```text
[sigma=0.0] step0 per-sample norm: median=2.644 max=5.973  clip 비율=1.00
[sigma=0.0] 200 step 후 train acc = 0.982
[sigma=1.0] step0 per-sample norm: median=2.644 max=5.973  clip 비율=1.00
[sigma=1.0] 200 step 후 train acc = 0.982
[sigma=8.0] step0 per-sample norm: median=2.644 max=5.973  clip 비율=1.00
[sigma=8.0] 200 step 후 train acc = 0.953
sigma=1.0 와 sigma=0 최종 파라미터 최대 차이: 1.204e-01
sigma=8.0 와 sigma=0 최종 파라미터 최대 차이: 8.594e-01
[보통 SGD] 200 step 후 train acc = 0.994
```

첫 step의 샘플별 기울기 노름은 중앙값 2.644, 최대 5.973이라 $$C=1$$에서 모든 샘플이 잘렸다(clip 비율 1.00). clipping만 한 $$\sigma=0$$은 정확도 0.982로 보통 SGD(0.994)보다 조금 낮다. $$\sigma=1$$도 정확도가 0.982로 같았지만 최종 파라미터는 $$\sigma=0$$과 최대 0.12 차이가 났다. 잡음은 실제로 더해졌지만 이 쉬운 문제에서는 정확도를 바꾸지 않았다. 잡음 표준편차를 8배로 키우면 정확도가 0.953으로 떨어진다. 잡음의 표준편차는 $$\sigma C / B$$로 배치 크기에 반비례하므로 DP-SGD는 큰 배치를 선호한다. 6장의 측정처럼 큰 배치에서 vmap이 루프보다 크게 유리하다.

이 구현은 원리 확인용이다. 실제 DP 학습에는 프라이버시 예산 $$(\varepsilon, \delta)$$ 계산(accountant)과 Poisson 샘플링이 필요하다. Opacus는 이 부분을 라이브러리로 제공한다.

### 모델 앙상블: stack_module_state

같은 구조 모델 $$M$$개를 한 번에 돌릴 때는 파라미터 쪽에 배치 축을 둔다. `stack_module_state`는 모델 리스트의 같은 이름 파라미터를 `torch.stack`으로 묶은 딕셔너리를 돌려준다.

```python
M = 16
models = [nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 2)).to(device) for _ in range(M)]
sp, sb = stack_module_state(models)
print("stacked '0.weight' shape:", tuple(sp["0.weight"].shape))
base = copy.deepcopy(models[0]).to("meta")
def fmodel(p, b, x):
    return functional_call(base, (p, b), (x,))
xb = X[:512]
ens = vmap(fmodel, in_dims=(0, 0, None))
out_v = ens(sp, sb, xb)
out_l = torch.stack([m(xb) for m in models])
print("앙상블 출력 shape:", tuple(out_v.shape), " 루프와 최대 차이:", f"{(out_v - out_l).abs().max().item():.2e}")
```

```text
stacked '0.weight' shape: (16, 256, 20)
앙상블 출력 shape: (16, 512, 2)  루프와 최대 차이: 3.87e-07
앙상블 16개 forward(입력 512x20): 루프 6.236 ms / vmap 0.590 ms
```

이번에는 `in_dims=(0, 0, None)`으로 파라미터에 배치 축을 두고 입력은 공유한다. 구조만 빌려 쓰는 `base`는 `meta` 장치로 옮겨 실제 메모리를 쓰지 않게 한다. 공식 앙상블 튜토리얼도 같은 방법을 쓴다. forward 50회 중앙값으로 루프 6.236 ms, vmap 0.590 ms였다(워밍업 5회, `torch.no_grad()`). 같은 스크립트를 먼저 한 번 돌렸을 때는 루프 1.999 ms, vmap 0.413 ms였다. 두 번 모두 다른 GPU 작업 없이 쟀지만 ms 이하 측정은 실행마다 흔들렸다. 두 실행 모두 vmap이 4.8~10.6배 빨랐다. 작은 모델 16개의 커널 수십 개가 batched matmul 몇 개로 합쳐진 결과이다. docstring에 따르면 `stack_module_state`가 돌려주는 파라미터는 원래 파라미터와 autograd 기록이 이어지지 않는 새 leaf 텐서이다. 이 텐서를 optimizer에 넘겨 학습해도 원래 `models`의 파라미터는 바뀌지 않는다. 앙상블에 BatchNorm이 있으면 7장의 두 번째 경우에 해당한다.

## 9. 함정과 체크리스트

- 샘플 하나 기준으로 함수를 쓴다. 모델이 배치 차원을 기대하면 함수 안에서 `unsqueeze(0)`을 붙인다.
- `in_dims`를 인자마다 지정한다. 공유 인자(파라미터, 모델 객체)는 `None`이다.
- `grad`에 넘길 손실은 스칼라여야 한다. 벡터 출력이면 `jacrev`·`vjp`를 쓴다.
- Jacobian은 출력이 작으면 `jacrev`, 입력이 작으면 `jacfwd`를 쓴다. 정사각에 가까우면 둘 다 재 본다.
- 함수 안에서 배치 축 없는 텐서를 in-place로 바꾸지 않는다. `.item()`·`if tensor:` 대신 텐서 연산과 `torch.where`를 쓴다.
- 학습 모드 BatchNorm은 per-sample gradient와 함께 쓸 수 없다. eval 모드나 GroupNorm으로 바꾼다. 미니배치·앙상블 단위 vmap이면 `replace_all_batch_norm_modules_`를 쓴다.
- dropout 같은 난수 연산이 있으면 `randomness="different"`를 명시한다.
- per-sample gradient 메모리는 대부분 결과 텐서($$B \times$$ 파라미터 수 $$\times$$ 4바이트)가 차지한다. 기울기를 그 자리에서 노름·내적으로 줄일 수 있으면 vmap 안에서 줄이고, 그때 `chunk_size`로 중간값 메모리를 조절한다.
- GPU에서 루프 결과와 비교할 때는 TF32 설정(`torch.backends.cudnn.allow_tf32`)을 확인한다. 켜져 있으면 conv 기울기의 상대 오차가 $$10^{-2}$$까지 벌어진다.

## 10. 정리

- `torch.func`의 변환은 함수를 받아 함수를 돌려준다. `functional_call`로 모듈을 `(params, x) -> y` 함수로 만들면 `vmap(grad(loss), in_dims=(None, None, 0, 0))` 한 줄이 per-sample gradient 함수가 된다.
- `vmap`은 입력을 `BatchedTensor`로, `grad`는 `GradTrackingTensor`로 감싼다. 레벨 번호로 중첩을 구분하고, batching rule이 연산을 배치 연산 한 번으로 바꾼다. 파이썬 함수는 한 번만 실행된다.
- TF32를 끄면 루프 결과와 상대 오차 $$10^{-7}$$ 수준으로 일치했다. 배치 256에서 루프보다 14.7배 빨랐고 peak memory는 57%였다.
- `jacrev`는 `vmap(vjp)`, `jacfwd`는 `vmap(jvp)`이고 `hessian`은 `jacfwd(jacrev(f))`이다. Jacobian 모양에 따라 고른다.
- in-place, `.item()`, 데이터 의존 분기, BatchNorm, 난수는 vmap이 거부하거나 별도 지정이 필요하다.

다음 글은 미분 불가능한 연산에 가짜 기울기를 흘리는 [Straight-Through Estimator]({% post_url 2025-05-12-pytorch-straight-through-estimator %})이다.

## 참고 자료

- PyTorch 문서, [torch.func](https://docs.pytorch.org/docs/stable/func.html) (API 목록, "torch.func Whirlwind Tour", "UX Limitations", "Patching Batch Norm")
- PyTorch 문서, [torch.func.vmap](https://docs.pytorch.org/docs/stable/generated/torch.func.vmap.html) (`in_dims`, `randomness`, `chunk_size`)
- PyTorch 문서, [torch.func.jacrev](https://docs.pytorch.org/docs/stable/generated/torch.func.jacrev.html), [torch.func.jacfwd](https://docs.pytorch.org/docs/stable/generated/torch.func.jacfwd.html), [torch.func.hessian](https://docs.pytorch.org/docs/stable/generated/torch.func.hessian.html)
- PyTorch 튜토리얼, [Per-sample-gradients](https://docs.pytorch.org/tutorials/intermediate/per_sample_grads.html)
- PyTorch 튜토리얼, [Model ensembling](https://docs.pytorch.org/tutorials/intermediate/ensembling.html)
- PyTorch 튜토리얼, [Jacobians, Hessians, hvp, vhp, and more](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html)
- PyTorch 문서, [TensorFloat-32 (TF32) on Ampere devices](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)
- PyTorch 소스, [torch/_functorch/apis.py](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/apis.py) (`vmap`, `grad` 공개 API와 docstring)
- PyTorch 소스, [torch/_functorch/vmap.py](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/vmap.py) (`_flat_vmap`, `_create_batched_inputs`, `_chunked_vmap`)
- PyTorch 소스, [torch/_functorch/eager_transforms.py](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/eager_transforms.py) (`grad_and_value_impl`, `jacrev`, `jacfwd`, `hessian`)
- PyTorch 소스, [torch/_functorch/functional_call.py](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/functional_call.py) (`functional_call`, `stack_module_state`)
- PyTorch 소스, [torch/_functorch/batch_norm_replacement.py](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/batch_norm_replacement.py)
- PyTorch 소스, [torch/nn/utils/stateless.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/stateless.py) (`_reparametrize_module`)
- PyTorch 소스, [aten/src/ATen/functorch](https://github.com/pytorch/pytorch/tree/main/aten/src/ATen/functorch) (`BatchedTensorImpl`, `BatchRules*.cpp`, `BatchedFallback.cpp`)
- M. Abadi et al., [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133), CCS 2016
- JAX 문서, [Automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html) (grad·vmap 합성의 원형)
- Opacus, [Opacus 공식 사이트](https://opacus.ai/)
