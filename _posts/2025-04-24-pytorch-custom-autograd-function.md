---
title: "[PyTorch] torch.autograd.Function: 커스텀 forward/backward 구현과 gradcheck 검증"
date: 2025-04-24 20:42:00 +0900
last_modified_at: 2026-07-31 22:54:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, autograd, autograd-function, custom-backward, gradcheck, setup-context, once-differentiable, logsumexp]
description: "torch.autograd.Function으로 직접 미분식을 넣는 방법을 기본 형태와 setup_context 형태로 정리하고, 수치 안정 log-sum-exp와 입력만 저장하는 SiLU를 구현해 gradcheck로 검증한다. ctx 속성 저장·mark_dirty·once_differentiable 같은 함정과 기본 autograd 대비 메모리·속도도 측정한다."
math: true
---

> - **먼저 읽을 글**: [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})
> - **다루는 API**: `torch.autograd.Function`, `ctx.save_for_backward`, `ctx.mark_non_differentiable`, `ctx.mark_dirty`, `setup_context`, `torch.autograd.gradcheck`, `once_differentiable`
{: .prompt-tip }

> 로그 확률을 다루는 코드에서 `x.exp().sum(-1).log()`를 썼더니 값이 큰 행에서 출력이 `inf`가 되고, backward를 돌리자 그 행의 기울기가 모두 `nan`이 되었다. `torch.logsumexp`로 바꾸면 해결되지만 비슷한 연산을 직접 만들어야 하는 경우가 남는다. 수치적으로 안정한 미분식을 알고 있거나, backward에 필요한 텐서를 줄이고 싶거나, 미분이 정의되지 않는 연산에 대리 기울기를 주고 싶을 때가 그렇다. 이런 경우 autograd가 자동으로 만드는 그래프 대신 미분식을 직접 넣어야 한다.

이 글은 `torch.autograd.Function`으로 forward와 backward를 직접 정의하는 방법을 다룬다. 먼저 기본 형태와 `ctx`의 메서드를 확인하고 PyTorch 2.x가 권장하는 `setup_context` 분리 형태를 본다. 이어서 수치 안정 log-sum-exp와 입력만 저장하는 SiLU를 구현하고 `gradcheck`·`gradgradcheck`로 검증한다. 마지막으로 자주 틀리는 지점과 기본 autograd 대비 메모리·속도를 측정한다.

## 1. 기본 형태: forward, backward, ctx

`torch.autograd.Function`을 상속한 클래스는 정적 메서드 `forward`와 `backward`를 정의한다. 호출은 인스턴스를 만들지 않고 `MyFn.apply(...)`로 한다. `forward(ctx, *args)`는 출력을 계산하고 backward에 필요한 값을 `ctx`에 남긴다. `backward(ctx, *grad_outputs)`는 출력 개수만큼 기울기를 받아 입력 개수만큼 기울기를 돌려준다.

```python
import torch


class MulAdd(torch.autograd.Function):
    """y = a * b + c  (c는 스칼라 파이썬 값)"""

    @staticmethod
    def forward(ctx, a, b, c):
        ctx.save_for_backward(a, b)   # backward에 쓸 텐서
        ctx.c = c                     # 텐서가 아닌 값은 속성으로
        return a * b + c

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        print("needs_input_grad:", ctx.needs_input_grad)
        grad_a = grad_out * b if ctx.needs_input_grad[0] else None
        grad_b = grad_out * a if ctx.needs_input_grad[1] else None
        return grad_a, grad_b, None   # 입력 3개 → 반환 3개


a = torch.randn(3, requires_grad=True)
b = torch.randn(3)                    # b는 기울기가 필요 없다
y = MulAdd.apply(a, b, 2.0)
print("grad_fn:", y.grad_fn)
print("type   :", type(y.grad_fn).__mro__[:3])
y.sum().backward()
print("a.grad == b:", torch.equal(a.grad, b))
```

```text
grad_fn: <torch.autograd.function.MulAddBackward object at 0x000001D676901750>
type   : (<class 'torch.autograd.function.MulAddBackward'>, <class 'torch.autograd.function.BackwardCFunction'>, <class 'torch._C._FunctionBase'>)
needs_input_grad: (True, False, False)
a.grad == b: True
```

출력에서 세 가지를 읽을 수 있다.

- `apply`는 클래스 이름 뒤에 `Backward`를 붙인 노드 클래스(`MulAddBackward`)를 만들어 출력의 `grad_fn`에 단다. 이 노드는 `BackwardCFunction`을 상속한다(`torch/autograd/function.py`). 그래프 안에서 이 노드는 `MulBackward0` 같은 내장 노드와 똑같이 취급된다.
- `ctx.needs_input_grad`는 입력마다 기울기가 필요한지를 담은 튜플이다. `b`와 파이썬 실수 `2.0`은 `False`이다. 필요 없는 기울기는 계산하지 않고 `None`을 돌려주면 된다.
- `backward`는 `forward`의 입력 수(`ctx` 제외)와 같은 개수를 돌려줘야 한다. 텐서가 아닌 입력 자리에는 `None`을 둔다.

`ctx.save_for_backward`는 텐서 전용이다. 텐서가 아닌 값(정수, 실수, shape)은 `ctx.c`처럼 속성으로 두면 된다. 텐서를 속성으로 두면 생기는 문제는 6장에서 본다.

### 출력 중 일부가 미분 대상이 아닐 때

`topk`나 `sort`처럼 값과 인덱스를 함께 돌려주는 연산은 인덱스에 기울기가 흐르지 않는다. 이때 `ctx.mark_non_differentiable`로 그 출력을 표시한다.

```python
class TopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        vals, idx = x.topk(k)
        ctx.mark_non_differentiable(idx)   # 인덱스는 미분 대상이 아니다
        ctx.save_for_backward(idx)
        ctx.shape = x.shape
        return vals, idx

    @staticmethod
    def backward(ctx, g_vals, g_idx):
        idx, = ctx.saved_tensors
        print("g_idx:", g_idx)
        g = torch.zeros(ctx.shape, dtype=g_vals.dtype, device=g_vals.device)
        return g.scatter(-1, idx, g_vals), None


x = torch.tensor([0.5, 3.0, -1.0, 2.0], requires_grad=True)
vals, idx = TopK.apply(x, 2)
print("vals.requires_grad:", vals.requires_grad, "idx.requires_grad:", idx.requires_grad)
vals.sum().backward()
print("x.grad:", x.grad)
```

```text
vals.requires_grad: True idx.requires_grad: False
g_idx: tensor([0, 0])
x.grad: tensor([0., 1., 0., 1.])
```

`idx`는 `requires_grad=False`가 되었다. 그래도 `backward`는 출력 수만큼 인자를 받아야 하므로 `g_idx` 자리가 있다. 이 값은 0으로 채운 텐서이다. `mark_non_differentiable` 문서는 "always going to be a zero tensor"라고 적는다. 0 텐서가 들어오는 것은 `ctx.set_materialize_grads(True)`가 기본값이기 때문이다. forward에서 `ctx.set_materialize_grads(False)`를 부르면 쓰이지 않은 출력의 기울기가 `None`으로 들어온다. 위 `TopK`의 forward 첫 줄에 이 호출만 넣어 다시 돌렸다.

```text
g_idx: None
x.grad: tensor([0., 1., 0., 1.])
```

출력이 많고 일부만 쓰이는 연산에서는 이렇게 0 텐서 할당을 줄일 수 있다. 대신 backward가 `None`을 직접 처리해야 한다.

![Function.apply의 흐름](/assets/img/posts/pytorch-custom-autograd-function/function-flow.webp)
_그림 1. apply는 grad 모드를 끈 채 forward를 실행하고, ctx 역할을 하는 Backward 노드를 출력의 grad_fn으로 단다. backward 때 엔진이 이 노드를 불러 저장한 텐서를 꺼낸다. (출처: 직접 작성)_

그림 1에서 `forward`는 grad 모드가 꺼진 상태로 실행된다. 공식 문서 [Extending PyTorch](https://docs.pytorch.org/docs/stable/notes/extending.html)도 forward 안의 연산은 그래프에 기록되지 않는다고 적는다. 그래서 forward 안에서 연산을 몇 번 하든 그래프에는 노드 하나만 생긴다. 4장에서 메모리를 줄일 수 있는 것도 이 성질 덕분이다.

## 2. PyTorch 2.x 형태: forward와 setup_context 분리

PyTorch 2.0부터 `forward`에서 `ctx`를 빼고, 저장 작업을 별도 정적 메서드 `setup_context(ctx, inputs, output)`로 옮기는 형태가 생겼다. `forward`는 순수한 계산만 하고 `setup_context`가 입력과 출력을 받아 `ctx`를 채운다.

```python
import torch
from torch.func import grad, vmap


class CubeOld(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):                 # 예전 방식: forward가 ctx를 받는다
        ctx.save_for_backward(x)
        return x ** 3

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g * 3 * x ** 2


class Cube(torch.autograd.Function):
    generate_vmap_rule = True           # vmap 규칙을 자동 생성

    @staticmethod
    def forward(x):                      # ctx 없음: 순수 계산만
        return x ** 3

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, = inputs
        ctx.save_for_backward(x)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g * 3 * x ** 2


x = torch.tensor(2.0)
print("grad(Cube)   :", grad(lambda t: Cube.apply(t))(x))
xs = torch.tensor([1.0, 2.0, 3.0])
print("vmap(grad)   :", vmap(grad(lambda t: Cube.apply(t)))(xs))

try:
    grad(lambda t: CubeOld.apply(t))(x)
except RuntimeError as e:
    print("grad(CubeOld):", str(e).split(". ")[0])

# 일반 autograd에서는 두 방식이 같다
a = torch.tensor(2.0, requires_grad=True)
Cube.apply(a).backward()
print("backward     :", a.grad)
```

```text
grad(Cube)   : tensor(12.)
vmap(grad)   : tensor([ 3., 12., 27.])
grad(CubeOld): In order to use an autograd.Function with functorch transforms (vmap, grad, jvp, jacrev, ...), it must override the setup_context staticmethod
backward     : tensor(12.)
```

일반 `.backward()`에서는 두 형태가 같은 결과를 낸다. 차이는 `torch.func` 변환(`grad`, `vmap`, `jacrev`, `jvp`) 안에서 드러난다. 예전 형태는 변환 안에서 쓰면 오류가 난다. 이 분기는 `Function.apply`에 그대로 있다(`torch/autograd/function.py`, PyTorch 2.11 기준).

```python
# torch/autograd/function.py, Function.apply (발췌)
is_setup_ctx_defined = _is_setup_context_defined(cls.setup_context)
...
if not torch._C._are_functorch_transforms_active():
    return super().apply(*args, **kwargs)   # 일반 autograd 경로
if not is_setup_ctx_defined:
    raise RuntimeError("In order to use an autograd.Function with functorch transforms ...")
return custom_function_call(cls, *args, **kwargs)
```

functorch 변환이 활성화되어 있지 않으면 두 형태 모두 같은 C++ 경로(`_C._FunctionBase.apply`)를 탄다. 변환 안에서는 `custom_function_call`로 간다. 공식 문서 [Extending torch.func with autograd.Function](https://docs.pytorch.org/docs/stable/notes/extending.func.html)은 이 경로에서 쓰려면 `forward`가 `ctx`를 받지 않아야 한다고 적는다. 변환 단계(vmap 차원, grad 레벨)마다 계산과 저장을 따로 다뤄야 하므로, 둘이 한 메서드에 섞여 있으면 안 되는 것으로 읽힌다. `vmap`까지 지원하려면 `generate_vmap_rule = True`를 두거나 `vmap` 정적 메서드를 직접 쓴다. docstring에 따르면 자동 생성은 forward와 backward가 PyTorch 연산만으로 이루어졌을 때 동작한다. `torch.func` 쪽 자세한 내용은 [torch.func와 vmap 글]({% post_url 2025-05-09-pytorch-torch-func-vmap %})에서 다룬다.

새 코드는 `setup_context` 형태로 쓰는 편이 낫다. 이 글의 나머지 예제도 이 형태를 쓴다.

## 3. 예제 1: 수치 안정 log-sum-exp

log-sum-exp는 $$\mathrm{lse}(x) = \log \sum_i e^{x_i}$$이다. $$x_i$$가 크면 $$e^{x_i}$$가 float32 범위(약 $$3.4 \times 10^{38}$$, $$x \approx 88.7$$)를 넘어 `inf`가 된다. 최댓값 $$m = \max_i x_i$$를 빼면 넘침을 막을 수 있다.

$$
\mathrm{lse}(x) = m + \log \sum_i e^{x_i - m}
$$

미분은 softmax이다.

$$
\frac{\partial\, \mathrm{lse}}{\partial x_i} = \frac{e^{x_i}}{\sum_j e^{x_j}} = e^{x_i - \mathrm{lse}(x)}
$$

오른쪽 식에서 보듯 forward 출력 $$\mathrm{lse}(x)$$만 있으면 softmax를 다시 만들 수 있다. 그래서 backward용으로 입력 `x`와 출력 하나만 저장하면 된다.

```python
import torch


def lse_naive(x):
    return x.exp().sum(-1).log()


class LogSumExp(torch.autograd.Function):
    @staticmethod
    def forward(x):
        m = x.amax(-1, keepdim=True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))  # 전부 -inf인 행 보호
        return (x - m).exp().sum(-1).log() + m.squeeze(-1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, = inputs
        ctx.save_for_backward(x, output)   # softmax는 저장하지 않고 다시 계산

    @staticmethod
    def backward(ctx, g):
        x, out = ctx.saved_tensors
        # d lse / dx = softmax(x) = exp(x - lse)
        return g.unsqueeze(-1) * (x - out.unsqueeze(-1)).exp()


x = torch.tensor([[1.0, 2.0, 3.0],
                  [100.0, 101.0, 102.0],
                  [-200.0, -201.0, -202.0]], requires_grad=True)

for name, fn in [("naive", lse_naive), ("custom", LogSumExp.apply), ("torch", torch.logsumexp)]:
    x.grad = None
    y = fn(x, -1) if fn is torch.logsumexp else fn(x)
    y.sum().backward()
    print(f"{name:6s} y   =", y.detach())
    print(f"{name:6s} grad=", x.grad[1:])
```

```text
naive  y   = tensor([3.4076,    inf,   -inf])
naive  grad= tensor([[nan, nan, nan],
        [nan, nan, nan]])
custom y   = tensor([   3.4076,  102.4076, -199.5924])
custom grad= tensor([[0.0900, 0.2447, 0.6652],
        [0.6652, 0.2447, 0.0900]])
torch  y   = tensor([   3.4076,  102.4076, -199.5924])
torch  grad= tensor([[0.0900, 0.2447, 0.6652],
        [0.6652, 0.2447, 0.0900]])
```

나이브 구현은 둘째 행에서 `exp(100)`이 넘쳐 `inf`가 되고, 셋째 행에서 `exp(-200)`이 0으로 사라져 `log(0) = -inf`가 된다. `log`의 backward는 $$1/\sum$$을, `exp`의 backward는 $$e^{x_i}$$를 곱한다. 둘째 행은 $$0 \times \infty$$, 셋째 행은 $$\infty \times 0$$이 되어 기울기가 `nan`이다. 커스텀 구현은 `torch.logsumexp`와 소수 넷째 자리까지 같은 값과 기울기를 낸다. 세 행의 기울기는 모두 `softmax([0, 1, 2])`의 순열이다. 입력에 상수를 더하면 log-sum-exp의 값은 그만큼 움직이지만 기울기인 softmax는 변하지 않으므로 당연한 결과이다.

이 예제는 기본 autograd로도 안정하게 만들 수 있다. `x - m`을 쓴 식을 그대로 autograd에 맡기면 `amax`를 지나는 기울기가 생기지만 합하면 상쇄된다. 커스텀 Function의 이점은 두 가지이다. 우선 그래프가 노드 하나로 줄어 중간 텐서(`exp`가 저장하는 `exp(x - m)`, `log`가 저장하는 합)를 저장하지 않는다. 미분식을 안정한 형태 $$e^{x - \mathrm{lse}}$$로 직접 고를 수도 있다. 연산이 복잡해질수록 두 번째 이점이 커진다.

## 4. 예제 2: 입력만 저장하는 SiLU

SiLU(Swish)는 $$\mathrm{silu}(x) = x \cdot \sigma(x)$$이고 미분은 다음과 같다.

$$
\frac{d}{dx}\, x\sigma(x) = \sigma(x)\bigl(1 + x(1 - \sigma(x))\bigr)
$$

이 식을 PyTorch 연산으로 조합하면 autograd가 노드 두 개를 만든다. `sigmoid`는 출력 $$s = \sigma(x)$$를 저장하고, `mul`은 두 피연산자 $$x$$와 $$s$$를 저장한다. 커스텀 Function은 $$x$$만 저장하고 backward에서 $$\sigma(x)$$를 다시 계산한다.

```python
import torch
import torch.nn.functional as F


def silu_composed(x):
    return x * torch.sigmoid(x)


class SiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return x * torch.sigmoid(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, = inputs
        ctx.save_for_backward(x)          # 입력만 저장

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        s = torch.sigmoid(x)              # backward에서 다시 계산
        return g * s * (1 + x * (1 - s))
```

그래프 노드가 실제로 무엇을 저장했는지 [앞 글]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})의 `_saved_*` 속성으로 확인한다(`SiLUFn` 정의는 위와 같아 생략).

```python
x = torch.randn(4, requires_grad=True)

# 기본 autograd: 노드마다 무엇을 저장했나
y = x * torch.sigmoid(x)
mul = y.grad_fn
sig = mul.next_functions[1][0]
print("composed:", mul.name(), "->", [n[0].name() if n[0] else None for n in mul.next_functions])
print("  MulBackward0._saved_self  is x :", mul._saved_self.equal(x))
print("  MulBackward0._saved_other == s :", mul._saved_other.equal(torch.sigmoid(x)))
print("  SigmoidBackward0._saved_result == s :", sig._saved_result.equal(torch.sigmoid(x)))

# 커스텀 Function: grad_fn이 곧 ctx이다
captured = {}
class Probe(SiLUFn):
    @staticmethod
    def setup_context(ctx, inputs, output):
        captured["ctx"] = ctx
        SiLUFn.setup_context(ctx, inputs, output)

y2 = Probe.apply(x)
print("custom  :", type(y2.grad_fn).__name__, "| grad_fn is ctx:", y2.grad_fn is captured["ctx"])
print("  next_functions:", y2.grad_fn.next_functions)
print("  saved_tensors :", len(y2.grad_fn.saved_tensors), "개, x와 같음:", y2.grad_fn.saved_tensors[0].equal(x))
print("  needs_input_grad:", y2.grad_fn.needs_input_grad)
```

```text
composed: MulBackward0 -> ['struct torch::autograd::AccumulateGrad', 'SigmoidBackward0']
  MulBackward0._saved_self  is x : True
  MulBackward0._saved_other == s : True
  SigmoidBackward0._saved_result == s : True
custom  : ProbeBackward | grad_fn is ctx: True
  next_functions: ((<AccumulateGrad object at 0x0000029E26030100>, 0),)
  saved_tensors : 1 개, x와 같음: True
  needs_input_grad: (True,)
```

`grad_fn is ctx`가 `True`이다. `setup_context`가 받는 `ctx`는 그래프 노드 객체 자체이므로 `ctx`에 붙인 속성은 노드가 살아 있는 동안 함께 살아 있다. 6장의 순환 참조 문제도 여기서 나온다.

![SiLU 저장 텐서 비교](/assets/img/posts/pytorch-custom-autograd-function/silu-saved-tensors.webp)
_그림 2. 조합한 SiLU는 x와 s 두 텐서를 backward까지 붙잡는다. 커스텀 Function은 x만 저장하고 backward에서 sigmoid를 한 번 더 계산한다. (출처: 직접 작성)_

`saved_tensors_hooks`로 활성화 한 번이 붙잡는 텐서의 수와 크기를 센다. 같은 storage를 여러 노드가 저장하면 한 번만 센다. `F.silu`는 PyTorch 내장 커널이고 비교 기준으로 넣었다.

```python
ACTS = {"composed": silu_composed, "custom": SiLUFn.apply, "F.silu": F.silu}


def saved_report(act, x):
    """saved_tensors_hooks로 그래프가 붙잡는 텐서를 센다"""
    seen = {}
    def pack(t):
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        act(x)
    return len(seen), sum(seen.values())


dev = "cuda"
x = torch.randn(1024, 1024, device=dev, requires_grad=True)
print("== 활성화 1번이 저장하는 텐서 (입력 1024x1024 fp32 = 4 MiB) ==")
for k, f in ACTS.items():
    n, b = saved_report(f, x)
    print(f"{k:9s} 저장 텐서 {n}개, {b / 2**20:.0f} MiB")
```

```text
== 활성화 1번이 저장하는 텐서 (입력 1024x1024 fp32 = 4 MiB) ==
composed  저장 텐서 2개, 8 MiB
custom    저장 텐서 1개, 4 MiB
F.silu    저장 텐서 1개, 4 MiB
```

커스텀 Function은 내장 `F.silu`와 같은 양만 저장한다. 내장 `F.silu`의 노드 `SiluBackward0`도 `_saved_self` 하나만 가진다(같은 방법으로 확인했다). backward 커널 `silu_backward`가 입력에서 sigmoid를 다시 계산한다(`tools/autograd/derivatives.yaml`의 `silu` 항목). 4장의 커스텀 SiLU는 내장 커널이 이미 하는 일을 파이썬으로 다시 만든 것이다. 실전에서는 `F.silu`를 쓰면 된다. 이 예제는 내장 커널이 없는 활성화(예: 새로 제안된 gated activation)에 같은 방법을 적용할 때 쓸모가 있다. 성능 비교는 7장에서 한다.

## 5. gradcheck와 gradgradcheck

직접 쓴 backward가 맞는지는 `torch.autograd.gradcheck`로 확인한다. `gradcheck`는 입력을 하나씩 $$\pm\epsilon$$만큼 흔들어 중앙차분으로 수치 야코비안을 만들고, backward로 계산한 해석적 야코비안과 비교한다.

$$
\frac{\partial f}{\partial x_i} \approx \frac{f(x + \epsilon e_i) - f(x - \epsilon e_i)}{2\epsilon}
$$

`gradgradcheck`는 backward의 backward(2차 미분)를 같은 방식으로 비교한다. 아래는 올바른 SiLU, 부호를 하나 틀린 SiLU, `once_differentiable`을 붙인 SiLU를 검사한다. 세 클래스의 forward·setup_context는 4장과 같다.

```python
import torch
from torch.autograd import gradcheck, gradgradcheck
from torch.autograd.function import once_differentiable

# SiLUFn 정의는 4장과 같아 생략


class SiLUBug(SiLUFn):
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        s = torch.sigmoid(x)
        return g * s * (1 + x * s)        # 부호 실수: (1 - s) 자리에 s


class SiLUOnce(SiLUFn):
    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, = ctx.saved_tensors
        s = torch.sigmoid(x)
        return g * s * (1 + x * (1 - s))


torch.manual_seed(0)
x64 = torch.randn(8, dtype=torch.float64, requires_grad=True)
x32 = x64.detach().float().requires_grad_()

print("1) 올바른 backward, float64:", gradcheck(SiLUFn.apply, (x64,)))
try:
    gradcheck(SiLUFn.apply, (x32,))
except Exception as e:
    print("2) 올바른 backward, float32:", type(e).__name__, str(e).splitlines()[0])
r = gradcheck(SiLUFn.apply, (x32,), eps=1e-3, atol=1e-2, rtol=1e-2, raise_exception=False)
print("   float32에 eps·atol을 키우면:", r)
r = gradcheck(SiLUBug.apply, (x64,), raise_exception=False)
print("3) 틀린 backward, float64:", r)
try:
    gradcheck(SiLUBug.apply, (x64,))
except Exception as e:
    lines = str(e).splitlines()
    print("   메시지:", lines[0])

print("4) gradgradcheck(SiLUFn):", gradgradcheck(SiLUFn.apply, (x64,)))
try:
    gradgradcheck(SiLUOnce.apply, (x64,))
except RuntimeError as e:
    print("5) gradgradcheck(SiLUOnce):", str(e).splitlines()[0])
```

```text
UserWarning: Input #0 requires gradient and is not a double precision floating point or complex. This check will likely fail if all the inputs are not of double precision floating point or complex.
1) 올바른 backward, float64: True
2) 올바른 backward, float32: GradcheckError Jacobian mismatch for output 0 with respect to input 0,
   float32에 eps·atol을 키우면: True
3) 틀린 backward, float64: False
   메시지: Jacobian mismatch for output 0 with respect to input 0,
4) gradgradcheck(SiLUFn): True
5) gradgradcheck(SiLUOnce): Jacobian mismatch for output 0 with respect to input 0,
```

(경고 줄은 파일 경로 부분을 줄였다.) 올바른 backward도 float32 입력에서는 실패한다. `gradcheck`는 float32 입력을 받으면 경고부터 낸다. 이유는 기본 $$\epsilon = 10^{-6}$$에 있다. float32의 기계 엡실론은 약 $$1.2 \times 10^{-7}$$이므로 $$f(x \pm 10^{-6})$$의 차이에는 유효 숫자가 한두 자리밖에 남지 않는다. 같은 스크립트에서 $$x = 1$$일 때 중앙차분 오차를 직접 쟀다.

```python
# float32 중앙차분 오차의 크기
x = torch.tensor(1.0, dtype=torch.float64)
f = lambda t: t * torch.sigmoid(t)
true = (torch.sigmoid(x) * (1 + x * (1 - torch.sigmoid(x)))).item()  # float64 기준값
for dt in (torch.float32, torch.float64):
    xx = x.to(dt)
    for eps in (1e-6, 1e-3):
        num = ((f(xx + eps) - f(xx - eps)) / (2 * eps)).item()
        print(f"   {str(dt):14s} eps={eps:g}: 수치미분 {num:.10f}, 오차 {abs(num - true):.1e}")
```

```text
   torch.float32  eps=1e-06: 수치미분 0.8940696716, 오차 3.4e-02
   torch.float32  eps=0.001: 수치미분 0.9276866317, 오차 1.6e-05
   torch.float64  eps=1e-06: 수치미분 0.9276705118, 오차 7.5e-11
   torch.float64  eps=0.001: 수치미분 0.9276704606, 오차 5.1e-08
```

float32와 $$\epsilon = 10^{-6}$$ 조합의 오차는 $$3.4 \times 10^{-2}$$로, 기본 허용 오차 `atol=1e-5`를 크게 넘는다. float64에서는 같은 $$\epsilon$$으로 오차가 $$10^{-10}$$ 수준이다. `eps`와 `atol`을 키우면 float32로도 통과하지만 그만큼 작은 실수를 놓친다. 공식 문서 [Gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)는 `gradcheck` 입력을 float64로 만들라고 권장한다. 커스텀 Function 안에서 dtype을 float32로 고정하는 코드가 있으면 이 검사가 의미를 잃으므로, 검사할 수 있게 입력 dtype을 따르도록 쓴다.

3번에서 틀린 backward는 `Jacobian mismatch`로 잡혔다. 메시지 뒤쪽에는 수치 야코비안과 해석적 야코비안이 함께 출력되어 어느 원소가 틀렸는지 볼 수 있다. 4번에서 `SiLUFn`은 2차 미분도 통과했다. backward가 PyTorch 연산(`sigmoid`, `*`, `+`)만으로 이루어져 있어서 그래프 모드로 backward를 돌리면 autograd가 backward 자체의 그래프를 만들기 때문이다. 5번은 6장에서 다룬다.

## 6. 함정

### ctx 속성에 텐서를 두면 버전 검사가 빠진다

`ctx.x = x`처럼 텐서를 속성으로 저장해도 backward는 돌아간다. 문제는 그 사이에 텐서가 in-place로 바뀌었을 때이다.

```python
class SquareAttr(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.x = x                        # 잘못된 방식
        return x * x

    @staticmethod
    def backward(ctx, g):
        return 2 * ctx.x * g


class SquareSaved(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return 2 * x * g


print("(a) forward 뒤 입력을 in-place로 바꾸면")
for cls in (SquareAttr, SquareSaved):
    w = torch.tensor([3.0], requires_grad=True)
    h = w * 1                            # 중간 텐서
    y = cls.apply(h)
    h.add_(1)                            # 저장된 입력을 덮어쓴다 (3 → 4)
    try:
        y.backward()
        print(f"  {cls.__name__:11s} w.grad={w.grad.item()}  (정답 6.0)")
    except RuntimeError as e:
        print(f"  {cls.__name__:11s} RuntimeError: {str(e)[:95]}...")
```

```text
(a) forward 뒤 입력을 in-place로 바꾸면
  SquareAttr  w.grad=8.0  (정답 6.0)
  SquareSaved RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation:...
```

속성으로 저장한 쪽은 바뀐 값 4로 기울기 8을 조용히 계산했다. `save_for_backward`로 저장한 쪽은 버전 카운터 검사에 걸려 오류를 냈다. `save_for_backward`는 텐서를 `SavedVariable`로 감싸면서 그 시점의 `_version`을 기록하고 `saved_tensors`로 꺼낼 때 비교한다. 이 메커니즘은 [앞 글의 4장]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})에서 다뤘다.

### 출력을 ctx 속성에 두면 순환 참조가 생긴다

출력 텐서는 `grad_fn`으로 노드를 가리킨다. 4장에서 본 것처럼 노드가 곧 `ctx`이므로, `ctx.out = out`은 출력 → 노드 → 출력의 순환을 만든다.

```python
class ExpAttr(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = x.exp()
        ctx.out = out                    # 출력 → grad_fn → ctx → 출력
        return out

    @staticmethod
    def backward(ctx, g):
        return g * ctx.out


# ExpSaved는 ctx.save_for_backward(out)을 쓰는 것만 다르다 (생략)

print("(b) 출력을 지운 뒤 메모리가 풀리는가")
gc.disable()
for cls in (ExpAttr, ExpSaved):
    x = torch.randn(1000, requires_grad=True)
    y = cls.apply(x)
    r = weakref.ref(y)
    del y
    alive = r() is not None
    gc.collect()
    print(f"  {cls.__name__:8s} del 직후 살아 있음={alive}, gc.collect() 뒤={r() is not None}")
gc.enable()
```

```text
(b) 출력을 지운 뒤 메모리가 풀리는가
  ExpAttr  del 직후 살아 있음=True, gc.collect() 뒤=False
  ExpSaved del 직후 살아 있음=False, gc.collect() 뒤=False
```

`ExpAttr`의 출력은 `del` 뒤에도 살아 있다가 순환 GC가 돌아야 풀린다. GPU 텐서라면 그동안 VRAM을 붙잡는다. 학습 루프에서 매 스텝 이런 순환이 생기면 GC 주기에 따라 메모리 사용량이 출렁인다. `save_for_backward`는 텐서를 `SavedVariable`로 감싼다. 저장하는 텐서가 그 노드의 출력이면 `SavedVariable`은 `grad_fn`을 `std::weak_ptr`(`weak_grad_fn_`)로만 기억한다(`torch/csrc/autograd/saved_variable.h`의 `is_output_`). 그래서 순환이 생기지 않는다. `save_for_backward` docstring은 텐서를 `ctx`에 직접 두지 말라는 이유로 "incorrect gradients and memory leaks"를 든다. 위 두 실험이 각각 여기에 해당한다. 순환 참조와 GC의 관계는 [파이썬 메모리 관리 글]({% post_url 2025-03-09-python-memory-management-gc %})에 있다.

### 반환 기울기 개수

```python
class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x * alpha

    @staticmethod
    def backward(ctx, g):
        return g * ctx.alpha             # alpha 몫의 None을 빠뜨렸다


print("(c) 반환 개수가 입력 개수와 다르면")
try:
    Scale.apply(torch.ones(2, requires_grad=True), 3.0).sum().backward()
except RuntimeError as e:
    print("  RuntimeError:", e)
```

```text
(c) 반환 개수가 입력 개수와 다르면
  RuntimeError: function ScaleBackward returned an incorrect number of gradients (expected 2, got 1)
```

입력이 `(x, alpha)` 두 개이므로 `return g * ctx.alpha, None`이어야 한다. 이 오류는 바로 드러나므로 고치기 쉽다. 더 위험한 쪽은 개수는 맞는데 shape가 틀린 경우이다. 아래 backward는 (1, 4) 입력에 (3, 4) 기울기를 돌려준다.

```python
class BadShape(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rows):
        ctx.rows = rows
        return x * 2

    @staticmethod
    def backward(ctx, g):
        return g.expand(ctx.rows, -1) * 2, None   # 입력보다 큰 shape를 돌려준다


for rows in (3, 1):
    x = torch.ones(1, 4, requires_grad=True)
    try:
        BadShape.apply(x, rows).sum().backward()
        print(f"rows={rows}: x.grad={x.grad}")
    except RuntimeError as e:
        print(f"rows={rows}: RuntimeError: {e}")
```

```text
rows=3: x.grad=tensor([[6., 6., 6., 6.]])
rows=1: x.grad=tensor([[2., 2., 2., 2.]])
```

오류 없이 기울기가 3배(6)가 되었다. 엔진은 반환 기울기의 shape가 입력과 다르더라도 입력 shape로 브로드캐스트를 거꾸로 합산할 수 있으면(`sum_to`) 조용히 맞춘다(`torch/csrc/autograd/engine.cpp`의 `validate_outputs`). 그래서 shape 실수는 `gradcheck`로 잡는다.

### forward 안의 in-place 수정과 mark_dirty

forward 안에서 입력을 in-place로 바꾸면 `ctx.mark_dirty`로 알려야 한다. 아래는 입력에 `clamp_`를 거는 ReLU이다. `mark_dirty` 여부만 바꾸고 forward 뒤에 바뀐 `h`를 이어서 쓴다.

```python
class ReluInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dirty):
        x.clamp_(min=0)
        if dirty:
            ctx.mark_dirty(x)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, g):
        y, = ctx.saved_tensors
        return g * (y > 0), None


print("(d) forward 안의 in-place 수정")
for dirty in (False, True):
    a = torch.tensor([-1.0, 2.0], requires_grad=True)
    h = a * 1
    try:
        out = ReluInplace.apply(h, dirty)
        h.sum().backward()               # 바뀐 h를 이어서 쓴다
        print(f"  mark_dirty={dirty}: out is h={out is h}, h.grad_fn={type(h.grad_fn).__name__}, a.grad={a.grad}")
    except RuntimeError as e:
        print(f"  mark_dirty={dirty}: RuntimeError: {str(e)[:110]}...")
```

```text
(d) forward 안의 in-place 수정
  mark_dirty=False: out is h=False, h.grad_fn=MulBackward0, a.grad=tensor([1., 1.])
  mark_dirty=True: out is h=True, h.grad_fn=ReluInplaceBackward, a.grad=tensor([0., 1.])
```

`mark_dirty`가 없으면 `h`의 값은 이미 `[0, 2]`로 잘렸는데 `h.grad_fn`은 여전히 `MulBackward0`이다. autograd는 `h`가 ReLU를 지났다는 사실을 모른다. 그래서 `h.sum()`의 기울기가 ReLU 마스크 없이 흘러 `a.grad`가 `[1, 1]`이 되었다. 정답은 `[0, 1]`이다. 반환값 `out`도 `h`와 storage를 공유하는 별개의 텐서 객체가 되었다. `mark_dirty`를 부르면 autograd가 `h`의 `grad_fn`을 `ReluInplaceBackward`로 바꿔 달고(rebase), 반환값도 `h` 객체 그대로가 된다. 오류 없이 틀린 기울기가 나오는 경우라서 찾기 어렵다. 그래서 `mark_dirty` docstring은 forward에서 in-place로 바꾼 텐서를 모두 넘기라고 적는다.

### once_differentiable은 조건부로만 막는다

backward가 PyTorch 연산이 아닌 것(NumPy, 직접 만든 CUDA 커널, `.item()`)을 쓰면 2차 미분을 지원할 수 없다. 이때 `@once_differentiable`을 backward에 붙인다. 5장의 5번에서 `gradgradcheck(SiLUOnce)`는 오류 대신 `Jacobian mismatch`로 실패했다. 이유를 확인한다.

```python
x = torch.tensor([0.5, 1.0], dtype=torch.float64, requires_grad=True)
for cls in (SiLUFn, SiLUOnce):
    y = cls.apply(x)
    g, = torch.autograd.grad(y.sum(), x, create_graph=True)
    print(cls.__name__, "1차:", g.detach(), "grad_fn:", type(g.grad_fn).__name__)
    try:
        h, = torch.autograd.grad(g.sum(), x)
        print(cls.__name__, "2차:", h)
    except RuntimeError as e:
        print(cls.__name__, "2차: RuntimeError:", e)

ref = torch.nn.functional.silu
y = ref(x)
g, = torch.autograd.grad(y.sum(), x, create_graph=True)
print("F.silu   2차:", torch.autograd.grad(g.sum(), x)[0])

# grad_output이 requires_grad이면 once_differentiable이 오류 노드를 붙인다
v = torch.ones(2, dtype=torch.float64, requires_grad=True)
y = SiLUOnce.apply(x)
g, = torch.autograd.grad(y, x, grad_outputs=v, create_graph=True)
print("v가 requires_grad일 때 grad_fn:", type(g.grad_fn).__name__)
try:
    torch.autograd.grad(g.sum(), x)
except RuntimeError as e:
    print("RuntimeError:", e)
try:
    g.sum().backward()
except RuntimeError as e:
    print("backward() RuntimeError:", e)
```

```text
SiLUFn 1차: tensor([0.7400, 0.9277], dtype=torch.float64) grad_fn: MulBackward0
SiLUFn 2차: tensor([0.4412, 0.3024], dtype=torch.float64)
SiLUOnce 1차: tensor([0.7400, 0.9277], dtype=torch.float64) grad_fn: NoneType
SiLUOnce 2차: RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
F.silu   2차: tensor([0.4412, 0.3024], dtype=torch.float64)
v가 requires_grad일 때 grad_fn: Error
RuntimeError: One of the differentiated Tensors appears to not have been used in the graph. Set allow_unused=True if this is the desired behavior.
backward() RuntimeError: trying to differentiate twice a function that was marked with @once_differentiable
```

`SiLUFn`의 2차 미분은 내장 `F.silu`와 같다. `SiLUOnce`는 기대한 "differentiate twice" 오류 대신 엉뚱한 메시지를 냈다. 원인은 `once_differentiable` 구현에 있다(`torch/autograd/function.py`).

```python
# torch/autograd/function.py, once_differentiable (발췌)
with torch.no_grad():
    outputs = fn(ctx, *args, **kwargs)
...
requires_grad = any(
    isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args
)
if not requires_grad:
    return outputs
...
err_fn = _functions.DelayedError(
    b"trying to differentiate twice a function that was marked "
    b"with @once_differentiable", len(outputs_))
```

backward를 `no_grad`로 실행한 뒤, backward의 인자(`grad_output`들) 중 `requires_grad`인 것이 있을 때만 오류 노드(`Error`)를 붙인다. `x` 같은 저장 텐서는 인자가 아니므로 고려되지 않는다. 소스 주석도 이것이 근사라고 적는다. `y.sum()`의 `grad_output`은 `requires_grad=False`인 1 텐서이므로 오류 노드가 붙지 않는다. 1차 기울기는 그래프 없는 상수가 되고 2차 미분을 요청하면 "does not require grad"가 난다. `grad_outputs`에 `requires_grad=True`인 `v`를 주면 비로소 `Error` 노드가 붙는다. 그 노드는 `x`와 연결되지 않으므로 `autograd.grad(g.sum(), x)`는 "not have been used in the graph"를 낸다. 원래 메시지는 `.backward()`로 `Error` 노드를 실제로 실행해야 나온다.

`gradgradcheck`가 `Jacobian mismatch`를 낸 것도 같은 이유이다. 메시지 전체를 찍으면 해석적 2차 야코비안이 0 행렬로 나온다.

```python
x = torch.randn(3, dtype=torch.float64, requires_grad=True)
try:
    gradgradcheck(SiLUOnce.apply, (x,))
except RuntimeError as e:
    print(str(e))
```

```text
Jacobian mismatch for output 0 with respect to input 0,
numerical:tensor([[ 0.1106,  0.0000,  0.0000],
        [ 0.0000,  0.1287,  0.0000],
        [ 0.0000,  0.0000, -0.1055]], dtype=torch.float64)
analytical:tensor([[0., 0., 0.],
        [0., 0., 0.],
        [0., 0., 0.]], dtype=torch.float64)
```

`Error` 노드가 `x`와 이어지지 않으므로 `x`에 대한 2차 기울기가 0으로 취급되었다. `once_differentiable`은 2차 미분을 막는 안전장치이지만 어떤 경로로 2차 미분을 하느냐에 따라 오류 메시지가 달라진다. 2차 미분이 필요한 코드(gradient penalty, MAML)에 커스텀 Function을 넣는다면 `gradgradcheck`가 통과하는지 먼저 본다. 고차 미분이 쓰이는 상황은 [고차 미분 글]({% post_url 2025-05-04-pytorch-higher-order-gradients %})에서 다룬다.

## 7. 측정: 기본 autograd 대비 메모리와 속도

4장의 세 SiLU를 8층 MLP에 넣어 비교한다. 각 층은 `Linear(2048, 2048)` 뒤에 SiLU를 붙인 것이고 입력은 8192×2048 float32(64 MiB)이다. 메모리는 `torch.cuda.memory_allocated()`로 forward 직후 그래프가 붙잡은 양을, `max_memory_allocated()`로 backward까지의 peak를 쟀다. 둘 다 forward 직전 값을 뺐다.

```python
def make_mlp(act, depth, d):
    torch.manual_seed(0)
    lins = [torch.nn.Linear(d, d, device=dev) for _ in range(depth)]
    def f(h):
        for l in lins:
            h = act(l(h))
        return h
    return f, lins


B, D, DEPTH = 8192, 2048, 8
for k, act in ACTS.items():
    f, lins = make_mlp(act, DEPTH, D)
    inp = torch.randn(B, D, device=dev)
    ...                                   # 워밍업 1회 (생략)
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = f(inp)
    held = torch.cuda.memory_allocated() - base
    out.sum().backward()
    peak = torch.cuda.max_memory_allocated() - base
    ...                                   # 시간 측정·출력 (생략)
```

```text
== MLP 8층 Linear+SiLU, 입력 8192x2048 fp32 ==
composed  forward 후 보유    1536 MiB | peak    1664 MiB | fwd  83.64 ms | fwd+bwd 274.78 ms (n=8)
custom    forward 후 보유    1024 MiB | peak    1280 MiB | fwd 126.07 ms | fwd+bwd 288.68 ms (n=8)
F.silu    forward 후 보유    1024 MiB | peak    1125 MiB | fwd  79.21 ms | fwd+bwd 237.32 ms (n=9)
```

메모리 숫자는 저장 텐서 수로 그대로 설명된다. 층마다 64 MiB짜리 텐서가 조합 구현에서는 3개(Linear 출력 $$x_i$$, $$\sigma(x_i)$$, SiLU 출력 $$y_i$$), 나머지 두 구현에서는 2개($$x_i$$, $$y_i$$) 남는다. $$y_i$$는 다음 Linear가 저장하는 입력이다. 8층이면 $$8 \times 3 \times 64 = 1536$$ MiB와 $$8 \times 2 \times 64 = 1024$$ MiB이다. peak는 커스텀 쪽이 `F.silu`보다 155 MiB 크다. 파이썬 backward가 `s`, `1 - s`, `x * (1 - s)` 같은 임시 텐서를 원소별 연산마다 하나씩 만들기 때문이다. 내장 `silu_backward`는 커널 하나에서 계산한다.

시간은 이 측정만으로 판단하기 어려웠다. 첫 실행에서 커스텀의 forward가 126 ms로 조합 구현(84 ms)보다 느리게 나왔다. 두 구현의 forward는 같은 연산(`x * torch.sigmoid(x)`)이므로 이 차이는 이상하다. 측정 중 GPU 사용률을 확인하니 실험과 무관한 데스크톱 프로그램(게임 클라이언트 등)이 실험 전부터 GPU를 48% 쓰고 있었다. 그래서 매 반복마다 세 구현의 순서를 돌려 가며 번갈아 실행하는 방식으로 다시 쟀다. GPU 부하 변동이 세 구현에 고르게 들어가게 하려는 것이다(`ex04d_interleaved.py`, CUDA Event, 워밍업 5회 후 30회, 중앙값과 사분위 범위).

```python
for i in range(30):
    order = names[i % 3:] + names[:i % 3]
    for k in order:
        f = fns[k]
        res[k]["fwd"].append(ev_time(lambda: f(inp)))
        res[k]["step"].append(ev_time(lambda: f(inp).sum().backward()))
```

```text
시작 전 GPU: 48 %, 3395 MiB
composed  fwd  194.1 ms (IQR  186.5~ 203.3) | fwd+bwd  504.7 ms (IQR  477.0~ 536.0)
custom    fwd  194.6 ms (IQR  187.1~ 205.2) | fwd+bwd  525.4 ms (IQR  494.7~ 537.6)
F.silu    fwd  187.0 ms (IQR  172.7~ 195.0) | fwd+bwd  474.4 ms (IQR  445.2~ 489.7)
끝난 뒤 GPU: 100 %, 5427 MiB
```

외부 부하 때문에 절대 시간은 첫 실행의 약 2배이다. 그러나 번갈아 잰 forward는 조합 구현과 커스텀이 194 ms로 같았다. 첫 실행의 forward 차이는 잡음이었다. 아래 표는 두 측정을 함께 적는다. 시간은 `F.silu` 대비 비율로도 적었다.

| 구현 | forward 후 보유 | backward까지 peak | fwd+bwd, 첫 실행 | fwd+bwd, 번갈아 30회 |
|---|---:|---:|---:|---:|
| 조합 `x * sigmoid(x)` | 1536 MiB | 1664 MiB | 274.8 ms (1.16x) | 504.7 ms (1.06x) |
| 커스텀 `SiLUFn` | **1024 MiB** | 1280 MiB | 288.7 ms (1.22x) | 525.4 ms (1.11x) |
| 내장 `F.silu` | **1024 MiB** | **1125 MiB** | **237.3 ms** (1.00x) | **474.4 ms** (1.00x) |

_측정 조건: RTX 3060, PyTorch 2.11.0, float32, 8층 `Linear(2048, 2048)` + SiLU, 입력 8192×2048. 첫 실행은 `torch.utils.benchmark.Timer.blocked_autorange`(최소 2초, n=8~9) 중앙값. 메모리는 첫 실행 값이다._

![SiLU 구현별 메모리와 시간](/assets/img/posts/pytorch-custom-autograd-function/silu-memory-time.webp)
_그림 3. 커스텀 SiLU는 forward 뒤 보유 메모리를 내장 F.silu 수준으로 줄였지만 파이썬 backward의 임시 텐서 때문에 peak와 시간은 F.silu보다 크다. 시간은 번갈아 잰 30회의 중앙값과 사분위 범위이다. (출처: 직접 작성)_

두 측정 모두 순서가 같았다. `F.silu`가 가장 빠르고 커스텀이 조합 구현보다 4~5% 느렸다. 커스텀 backward는 `sigmoid`를 다시 계산하고 원소별 커널 6개(`sigmoid`, `1 - s`, `x * ·`, `1 + ·`, `g * s`, 마지막 곱)를 따로 부른다. 조합 구현의 backward는 저장된 `s`를 쓰므로 재계산이 없다. 메모리를 줄인 대가로 계산이 늘어난 것이다. 이 실험에서 시간 대부분은 행렬곱이 차지하므로 활성화 구현 차이는 전체의 몇 %로만 드러났다. 활성화 비중이 큰 모델(원소별 연산이 많은 블록)에서는 차이가 더 커질 수 있다. 이 환경에서는 그 경우를 따로 재지 않았다.

커스텀 Function은 메모리를 줄이는 데 효과가 있지만 파이썬으로 쓴 backward는 내장 커널만큼 빠르지 않다. 속도까지 내장 수준으로 맞추려면 backward를 Triton이나 C++ 커널 하나로 합쳐야 한다. 그때 `torch.compile`과 함께 쓰려면 [torch.library 커스텀 op]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})로 등록하는 편이 낫다.

## 8. 체크리스트

- 새 코드는 `forward(*args)` + `setup_context(ctx, inputs, output)` 형태로 쓴다. `torch.func` 변환 안에서 쓰려면 이 형태가 필수이고 `vmap`에는 `generate_vmap_rule = True`나 직접 쓴 `vmap` 정적 메서드도 필요하다.
- backward에 쓸 텐서는 입력이든 출력이든 `ctx.save_for_backward`로 저장한다. `ctx`의 속성에는 텐서가 아닌 값만 둔다.
- `backward`는 `forward` 입력 수만큼 돌려준다. 텐서가 아닌 입력과 `ctx.needs_input_grad`가 `False`인 입력 자리는 `None`이다.
- 미분 대상이 아닌 출력(인덱스, 마스크)은 `ctx.mark_non_differentiable`로 표시한다. 그 출력의 `grad_output`은 0 텐서로 들어온다(`set_materialize_grads(False)`면 `None`).
- forward 안에서 입력을 in-place로 바꾸면 `ctx.mark_dirty`로 알린다.
- `gradcheck`·`gradgradcheck` 입력은 float64로 만든다.
- backward가 PyTorch 연산만 쓰면 2차 미분이 자동으로 지원된다. 그렇지 않으면 `@once_differentiable`을 붙이되, 오류가 나는 조건이 제한적이라는 점을 알아 둔다.
- 메모리를 줄이려고 만든 Function은 내장 커널(`F.silu` 등)이 이미 같은 저장 전략을 쓰는지 먼저 확인한다. 파이썬 backward는 원소별 커널을 여러 번 부르므로 내장 커널보다 느리다.

## 9. 정리

- `torch.autograd.Function`은 여러 연산을 그래프 노드 하나로 묶고, 그 노드의 미분식과 저장 텐서를 직접 정한다. forward는 grad 모드가 꺼진 채 실행되고 `ctx`는 그 노드 객체 자체이다.
- 수치 안정 log-sum-exp는 입력과 출력만 저장하고 backward에서 $$e^{x - \mathrm{lse}}$$로 softmax를 다시 만든다. 나이브 구현이 `inf`·`nan`을 내는 입력에서도 `torch.logsumexp`와 같은 값을 냈다.
- 입력만 저장하는 SiLU를 쓰면 forward 뒤 보유 메모리가 조합 구현의 1536 MiB에서 1024 MiB로 줄었다. 내장 `F.silu`와 같은 양이다.
- `gradcheck`는 float32에서 기본 $$\epsilon$$으로는 올바른 backward도 실패시킨다. 텐서를 `ctx` 속성에 저장하면 틀린 기울기와 순환 참조가 생기고, `once_differentiable`은 경로에 따라 다른 오류 메시지를 낸다.

다음 글은 그래프에 hook을 걸어 activation과 기울기를 꺼내는 [Hook으로 Grad-CAM 구현하기]({% post_url 2025-04-28-pytorch-hooks-grad-cam %})이다. 이 글의 Function은 [Gradient Checkpointing]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})의 재계산 아이디어, [Straight-Through Estimator]({% post_url 2025-05-12-pytorch-straight-through-estimator %})의 대리 기울기, [torch.library 커스텀 op]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})의 `register_autograd`로 이어진다.

## 참고 자료

- PyTorch 문서, [Extending PyTorch: Extending torch.autograd](https://docs.pytorch.org/docs/stable/notes/extending.html)
- PyTorch 문서, [Extending torch.func with autograd.Function](https://docs.pytorch.org/docs/stable/notes/extending.func.html)
- PyTorch 문서, [torch.autograd.Function](https://docs.pytorch.org/docs/stable/autograd.html#function)
- PyTorch 문서, [Gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)
- PyTorch 튜토리얼, [Double Backward with Custom Functions](https://pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)
- PyTorch 소스, [torch/autograd/function.py](https://github.com/pytorch/pytorch/blob/main/torch/autograd/function.py) (`FunctionCtx`, `Function.apply`, `once_differentiable`)
- PyTorch 소스, [torch/csrc/autograd/python_function.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/python_function.cpp) (`THPFunction_apply`, 출력 래핑과 반환 기울기 개수 검사)
- PyTorch 소스, [tools/autograd/derivatives.yaml](https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml) (`silu`, `sigmoid`, `mul`의 저장 텐서)
