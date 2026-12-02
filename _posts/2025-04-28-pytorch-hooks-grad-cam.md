---
title: "[PyTorch] Forward·Backward hook으로 activation과 gradient 뽑기: Grad-CAM 직접 구현"
date: 2025-04-28 20:07:00 +0900
last_modified_at: 2026-09-25 23:26:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, hooks, grad-cam, autograd, explainability, resnet, feature-extraction, memory-leak]
description: "모델 코드를 고치지 않고 중간 층의 출력과 gradient를 꺼내는 PyTorch hook 여섯 종류의 실행 시점을 확인하고, 옛 backward hook·in-place·handle 누수 같은 함정을 재현한다. 이 hook으로 ResNet-50 Grad-CAM을 직접 구현하고 오버헤드를 잰다."
math: true
---

> - **먼저 읽을 글**: [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}), [파이썬 메모리 관리와 GC]({% post_url 2025-03-09-python-memory-management-gc %})
> - **다루는 API**: `Module.register_forward_pre_hook`, `Module.register_forward_hook`, `Module.register_full_backward_hook`, `Module.register_full_backward_pre_hook`, `Tensor.register_hook`, `Tensor.register_post_accumulate_grad_hook`, `RemovableHandle`
{: .prompt-tip }

> torchvision의 ResNet-50이 사진의 어디를 보고 "고양이"라고 답했는지 보고 싶다. Grad-CAM을 하려면 `layer4`의 출력과, 그 출력에 대한 클래스 점수의 gradient가 필요하다. 그런데 `ResNet.forward`는 `layer4`의 출력을 바깥으로 돌려주지 않는다. 라이브러리 코드를 복사해 `return x, feat`로 고치는 방법은 모델이 바뀔 때마다 다시 해야 한다. 게다가 hook으로 꺼내 보려고 `layer4[2].bn3`에 backward hook을 달았더니 `Output 0 of BackwardHookFunctionBackward is a view and is being modified inplace`가 났다.

이 글은 모델 코드를 그대로 두고 중간 층의 activation과 gradient를 꺼내는 hook을 다룬다. 먼저 hook 여섯 종류가 forward·backward의 어느 시점에 불리는지 출력으로 확인하고, `Module._call_impl` 소스에서 그 순서가 정해지는 곳을 찾는다. 이어서 옛 `register_backward_hook`의 문제, in-place 충돌, handle을 지우지 않거나 `detach`를 빠뜨려 생기는 메모리 누수를 재현한다. 마지막으로 이 hook만으로 Grad-CAM을 구현하고 hook이 학습 속도에 주는 영향을 잰다.

## 1. hook 여섯 종류와 실행 순서

PyTorch hook은 붙는 대상에 따라 둘로 나뉜다. 모듈 hook은 `nn.Module`에 붙어 그 모듈이 호출될 때마다 불린다. 텐서 hook은 특정 텐서에 붙어 그 텐서의 gradient가 계산될 때 불린다.

| hook | 붙는 곳 | 시그니처 | 불리는 시점 | 반환값을 돌려주면 |
|---|---|---|---|---|
| `register_forward_pre_hook` | 모듈 | `hook(module, args)` | `forward()` 직전 | 입력 `args`를 바꾼다 |
| `register_forward_hook` | 모듈 | `hook(module, args, output)` | `forward()` 직후 | 출력 `output`을 바꾼다 |
| `register_full_backward_pre_hook` | 모듈 | `hook(module, grad_output)` | 모듈 출력의 gradient가 나왔을 때 | `grad_output`을 바꾼다 |
| `register_full_backward_hook` | 모듈 | `hook(module, grad_input, grad_output)` | 모듈 입력의 gradient까지 나왔을 때 | `grad_input`을 바꾼다 |
| `Tensor.register_hook` | 텐서 | `hook(grad)` | 그 텐서의 gradient가 계산될 때 | gradient를 바꾼다 |
| `Tensor.register_post_accumulate_grad_hook` | leaf 텐서 | `hook(param)` | `param.grad` 누적이 끝난 뒤 | 반환값은 쓰이지 않는다 |

모든 등록 함수는 `torch.utils.hooks.RemovableHandle`을 돌려준다. `handle.remove()`를 부르면 hook이 등록 dict에서 빠진다. 모듈 hook에는 키워드 인자도 있다. `prepend=True`는 기존 hook보다 먼저 실행되게 하고, `with_kwargs=True`는 `forward`의 키워드 인자까지 hook에 넘긴다. `register_forward_hook`의 `always_call=True`는 `forward`에서 예외가 나도 hook을 부른다.

작은 모델의 첫 블록에 모듈 hook 네 개를 달고 블록 출력·입력 텐서·파라미터에는 텐서 hook을 달아 불리는 순서를 기록한다.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
    def forward(self, x):
        return torch.tanh(self.lin(x))

model = nn.Sequential(Block(), nn.Linear(4, 1))
blk = model[0]
log = []

# 모듈 hook 네 종류
h = []
h.append(blk.register_forward_pre_hook(lambda m, args: log.append("forward_pre_hook")))
h.append(blk.register_forward_hook(lambda m, args, out: log.append("forward_hook")))
h.append(blk.register_full_backward_pre_hook(lambda m, gout: log.append("full_backward_pre_hook")))
h.append(blk.register_full_backward_hook(lambda m, gin, gout: log.append("full_backward_hook")))

# 텐서 hook: forward 중에 중간 출력에 건다
def fwd_hook_tensor(m, args, out):
    out.register_hook(lambda g: log.append("Tensor.register_hook(blk 출력)"))
h.append(blk.register_forward_hook(fwd_hook_tensor))

# 파라미터: .grad 누적 직후
blk.lin.weight.register_post_accumulate_grad_hook(
    lambda p: log.append(f"post_accumulate_grad_hook(weight.grad 있음={p.grad is not None})"))

x = torch.randn(2, 4, requires_grad=True)
x.register_hook(lambda g: log.append("Tensor.register_hook(입력 x)"))

y = model(x).sum()
log.append("---- backward 시작 ----")
y.backward()
for i, s in enumerate(log):
    print(f"{i:2d}. {s}")
for hh in h:
    hh.remove()
print("남은 forward hook 수:", len(blk._forward_hooks))
```

```text
 0. forward_pre_hook
 1. forward_hook
 2. ---- backward 시작 ----
 3. full_backward_pre_hook
 4. Tensor.register_hook(blk 출력)
 5. post_accumulate_grad_hook(weight.grad 있음=True)
 6. full_backward_hook
 7. Tensor.register_hook(입력 x)
남은 forward hook 수: 0
```

forward에서는 pre-hook, `forward()`, forward hook 순서로 실행된다. backward는 출력 쪽에서 입력 쪽으로 진행한다. 모듈 출력의 gradient가 도착하면 `full_backward_pre_hook`이 먼저 불린다. 모듈 내부 연산의 backward가 돌면서 `weight.grad`가 채워지고, 모듈 입력의 gradient가 나오면 `full_backward_hook`이 불린다. 그 gradient가 입력 텐서 `x`에 도착하면 `x`의 텐서 hook이 마지막으로 불린다.

4번 줄이 3번 뒤에 온 이유는 2장에서 설명한다. 5번과 6번의 순서는 `AddmmBackward0` 노드가 입력 gradient와 weight gradient를 함께 낸 뒤 엔진이 어느 쪽을 먼저 처리했느냐에 달려 있다. 이 둘의 상대 순서를 보장한다는 설명은 공식 문서에서 찾지 못했다. 그러므로 서로 다른 갈래의 hook끼리는 불리는 순서에 의존하지 않게 짠다.

![hook 실행 시점](/assets/img/posts/pytorch-hooks-grad-cam/hook-timeline.webp)
_그림 1. 모듈 호출 한 번에서 hook이 불리는 시점이다. full backward hook이 있으면 입력과 출력이 BackwardHookFunction으로 감싸진다. (출처: 직접 작성)_

## 2. `Module._call_impl`이 hook을 부르는 방법

hook을 부르는 코드는 `torch/nn/modules/module.py`의 `Module._call_impl`에 있다. PyTorch 2.11 기준으로 흐름을 줄이면 다음과 같다.

```python
# torch/nn/modules/module.py, Module._call_impl (요약)
if not (self._backward_hooks or self._backward_pre_hooks or self._forward_hooks
        or self._forward_pre_hooks or _global_...hooks):
    return forward_call(*args, **kwargs)          # hook이 없으면 바로 forward

for hook in (*_global_forward_pre_hooks.values(), *self._forward_pre_hooks.values()):
    args_result = hook(self, args)                 # None이 아니면 args 교체

bw_hook = None
if full_backward_hooks or backward_pre_hooks:
    bw_hook = BackwardHook(self, full_backward_hooks, backward_pre_hooks)
    args = bw_hook.setup_input_hook(args)          # 입력을 BackwardHookFunction으로 감쌈

result = forward_call(*args, **kwargs)
for hook in (*_global_forward_hooks.values(), *self._forward_hooks.values()):
    hook_result = hook(self, args, result)         # None이 아니면 result 교체

if bw_hook:
    result = bw_hook.setup_output_hook(result)     # 출력도 감쌈
```

여기서 세 가지를 읽을 수 있다.

첫째, hook이 하나도 없는 모듈은 첫 `if`에서 바로 `forward`로 간다. hook을 지우지 않으면 이 빠른 경로를 잃는다. 다만 6장의 측정에서 이 차이는 작았다.

둘째, forward hook은 `setup_output_hook`보다 먼저 불린다. 그래서 1장의 `fwd_hook_tensor`가 텐서 hook을 건 `out`은 `tanh`의 원래 출력이다. 호출한 쪽이 받는 텐서는 그 뒤에 `BackwardHookFunction`으로 한 번 더 감싼 view이다. backward에서는 바깥쪽 노드인 `BackwardHookFunctionBackward`가 먼저 실행되므로 `full_backward_pre_hook`이 `out`의 텐서 hook보다 먼저 불렸다.

셋째, full backward hook은 autograd 그래프에 노드를 끼워 넣는 방식으로 구현된다. `torch/nn/modules/_functions.py`의 `BackwardHookFunction`은 입력을 그대로 돌려주는 항등 `autograd.Function`이다.

```python
# torch/nn/modules/_functions.py
class BackwardHookFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        ctx.mark_non_differentiable(*[arg for arg in args if not arg.requires_grad])
        return args

    @staticmethod
    def backward(ctx, *args):
        return args
```

`torch/utils/hooks.py`의 `BackwardHook`은 출력 쪽 노드에 hook을 달아 `grad_output`을 받아 두고, 입력 쪽 노드에 hook을 달아 `grad_input`이 나오면 사용자 hook을 부른다. 출력 쪽에서 받은 값이 `self.grad_outputs`에 있다가 입력 쪽 hook에서 함께 넘어간다. 그래서 full backward hook은 모듈 입력과 출력의 gradient를 한 번에 정확히 받는다. 입력 중 `requires_grad`인 텐서가 없으면 입력 쪽 노드가 생기지 않는다. 이때는 출력 gradient가 나온 시점에 경고와 함께 hook이 불린다. 문서는 이 규칙을 "입력이 gradient를 요구하지 않으면 출력 gradient 시점에 불린다"라고 적는다. 6장 측정에서 ResNet의 첫 `conv1`에 hook을 달았을 때 이 경고가 실제로 나왔다.

입력을 감싸는 대가도 있다. 감싼 결과는 custom Function이 입력을 그대로 돌려준 view이다. autograd는 이런 view를 in-place로 바꾸는 것을 막는다. 3.2절의 오류가 여기서 나온다.

## 3. 함정

### 3.1 옛 `register_backward_hook`은 모듈의 마지막 연산만 본다

`register_backward_hook`은 문서에 deprecated로 표시되어 있다. `_call_impl` 소스를 보면 이 hook은 출력 텐서의 `grad_fn`, 즉 모듈 안에서 마지막으로 실행된 연산 노드에 붙는다. 모듈 안에 연산이 여러 개이면 `grad_input`은 모듈 입력의 gradient가 아니라 마지막 연산 입력의 gradient가 된다. `Linear` 뒤에 `* 2 + 1`이 붙은 모듈로 확인한다.

```python
import warnings
import torch
import torch.nn as nn

warnings.simplefilter("always")
torch.manual_seed(0)

class Block(nn.Module):
    # 모듈 하나 안에 연산이 여러 개: linear -> *2 -> +1
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3)
    def forward(self, x):
        return self.lin(x) * 2 + 1

def show(tag):
    def hook(m, gin, gout):
        print(f"[{tag}] grad_input  shapes:", [None if g is None else tuple(g.shape) for g in gin])
        print(f"[{tag}] grad_output shapes:", [None if g is None else tuple(g.shape) for g in gout])
    return hook

x = torch.randn(2, 4, requires_grad=True)

old = Block()
old.register_backward_hook(show("old register_backward_hook"))
with warnings.catch_warnings(record=True) as w:
    old(x).sum().backward()
    for wi in w:
        print("경고:", wi.category.__name__, "-", str(wi.message)[:95], "...")

new = Block()
new.load_state_dict(old.state_dict())
new.register_full_backward_hook(show("register_full_backward_hook"))
new(x).sum().backward()

# 한 모듈에 두 종류를 섞으면
try:
    new.register_backward_hook(show("x"))
except RuntimeError as e:
    print("RuntimeError:", e)
```

```text
[old register_backward_hook] grad_input  shapes: [(2, 3), None]
[old register_backward_hook] grad_output shapes: [(2, 3)]
경고: FutureWarning - Using a non-full backward hook when the forward contains multiple autograd Nodes is deprecated  ...
[register_full_backward_hook] grad_input  shapes: [(2, 4)]
[register_full_backward_hook] grad_output shapes: [(2, 3)]
RuntimeError: Cannot use both regular backward hooks and full backward hooks on a single Module. Please use only one of them.
```

모듈 입력 `x`는 `(2, 4)`인데 옛 hook의 `grad_input`은 `[(2, 3), None]`이다. 마지막 연산 `+ 1`의 두 입력(`lin(x) * 2`의 결과와 상수 1)에 대한 gradient이기 때문이다. 이 값으로 입력 gradient를 계산하면 오류 없이 틀린 값이 나온다. PyTorch는 이 상황을 `_maybe_warn_non_full_backward_hook`에서 감지해 `FutureWarning`만 낸다. 한 모듈에 두 방식을 섞으면 `RuntimeError`가 난다. 새 코드는 `register_full_backward_hook`을 쓴다.

### 3.2 in-place 연산과 full backward hook

ResNet-50의 세 곳에 빈 full backward hook을 달고 backward를 돌린다.

```python
import torch
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval()
x = torch.randn(1, 3, 224, 224)

def try_backward(module, name):
    h = module.register_full_backward_hook(lambda m, gi, go: None)
    try:
        model(x)[0, 281].backward()
        print(f"{name}: OK")
    except RuntimeError as e:
        print(f"{name}: RuntimeError: {str(e)[:260]}")
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)

try_backward(model.layer4, "layer4")
try_backward(model.layer4[2].bn3, "layer4[2].bn3 (다음 줄이 out += identity)")
try_backward(model.relu, "stem relu (ReLU(inplace=True))")
print("Bottleneck.relu 객체 하나를 forward에서 몇 번 부르나:")
cnt = 0
def c(m, a, o):
    global cnt; cnt += 1
h = model.layer4[2].relu.register_forward_hook(c)
with torch.no_grad():
    model(x)
h.remove()
print("  layer4[2].relu forward_hook 호출 횟수 =", cnt)
```

```text
layer4: OK
layer4[2].bn3 (다음 줄이 out += identity): RuntimeError: Output 0 of BackwardHookFunctionBackward is a view and is being modified inplace. This view was created inside a custom Function (or because an input was returned as-is) and the autograd logic to handle view+inplace would override the custom backward associate
stem relu (ReLU(inplace=True)): RuntimeError: Output 0 of BackwardHookFunctionBackward is a view and is being modified inplace. This view was created inside a custom Function (or because an input was returned as-is) and the autograd logic to handle view+inplace would override the custom backward associate
Bottleneck.relu 객체 하나를 forward에서 몇 번 부르나:
  layer4[2].relu forward_hook 호출 횟수 = 3
```

오류 메시지는 코드에서 260자로 잘랐다. torchvision `Bottleneck.forward`는 `out = self.bn3(out)` 다음에 `out += identity`를 실행한다. `bn3`에 full backward hook을 달면 `bn3`의 출력이 `BackwardHookFunction`이 만든 view가 되고 바로 다음 `+=`가 그 view를 in-place로 바꾼다. stem의 `nn.ReLU(inplace=True)`는 hook이 감싼 입력 자체를 바꾸므로 같은 오류가 난다. `layer4` 전체에 단 hook은 문제가 없었다. `layer4`의 입력과 출력을 바꾸는 in-place 연산이 바깥에 없기 때문이다.

해결 방법은 두 가지이다. hook을 in-place 연산과 맞닿지 않은 모듈(블록 단위 `layer4`, `layer4[2]`)에 달거나, forward hook 안에서 `output.register_hook`으로 텐서 hook을 건다. 텐서 hook은 그래프에 view를 끼워 넣지 않는다. 4장의 Grad-CAM은 두 번째 방식을 쓴다.

마지막 출력에서도 함정이 하나 보인다. `Bottleneck`은 `self.relu` 모듈 하나를 forward에서 세 번 부른다. 이런 재사용 모듈에 hook을 달면 한 번의 forward에서 hook이 세 번 불린다. `self.activations = output` 식으로 저장하면 마지막 호출의 값만 남는다.

### 3.3 forward hook이 값을 반환하면 출력이 바뀐다

forward hook의 반환값이 `None`이 아니면 `_call_impl`은 그 값으로 `result`를 바꾼다. 통계를 기록하려고 람다를 이렇게 쓰면 문제가 생긴다.

```python
hs = [m.register_forward_hook(lambda m, a, o: o.float().std().item()) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
```

```text
...
  File "D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\nn\modules\batchnorm.py", line 466, in _check_input_dim
    if input.dim() != 4:
       ^^^^^^^^^
AttributeError: 'float' object has no attribute 'dim'
```

6장 측정 스크립트를 처음 돌렸을 때 실제로 난 오류이다(앞부분 traceback은 줄였다). 람다가 `std().item()`의 `float`를 반환했고 `conv1`의 출력이 그 `float`로 바뀌어 `bn1`에 들어갔다. 이 경우는 오류가 나서 바로 알았지만 반환값이 우연히 텐서이면 모델 출력이 조용히 바뀐다. 기록용 hook은 `def`로 쓰고 아무것도 반환하지 않는다.

### 3.4 handle을 지우지 않거나 detach를 빠뜨린 메모리 누수

hook에서 텐서를 저장할 때 두 가지를 놓치기 쉽다. 저장한 텐서를 `detach()`하지 않으면 그 텐서의 `grad_fn`이 순전파 그래프 전체를 붙잡는다. 그래프 노드가 저장한 activation도 함께 남는다([Autograd 계산 그래프 글]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})의 saved tensor). handle을 `remove()`하지 않으면 hook 함수가 모듈의 `_forward_hooks` dict에 남는다. hook이 bound method나 클로저이면 그 객체와 객체가 모은 텐서도 함께 남는다. [파이썬 메모리 관리 글]({% post_url 2025-03-09-python-memory-management-gc %})의 6.4절은 이 참조 사슬(`_forward_hooks` → hook → `__closure__` → 리스트)을 `gc.get_referrers`로 따라갔다. 여기서는 GPU 메모리로 크기를 잰다.

```python
torch.cuda.set_per_process_memory_fraction(0.6)   # 약 7.2GB 상한 (공유 메모리 fallback 방지)
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
x = torch.randn(8, 3, 224, 224, device=dev)

class Extractor:
    def __init__(self, layer, detach):
        self.feats, self.detach = [], detach
        self.handle = layer.register_forward_hook(self.hook)   # bound method -> self를 붙잡는다
    def hook(self, m, args, out):
        self.feats.append(out.detach() if self.detach else out)

# A. 특징을 보관할 때 detach 여부 (handle은 매번 remove)
for detach in (False, True):
    base, keep, rows = reset(), [], []
    for i in range(5):
        ex = Extractor(model.layer4, detach)
        model(x)                      # grad 모드 forward, backward는 하지 않음
        ex.handle.remove()
        keep.append(ex.feats)
        torch.cuda.synchronize()
        rows.append((torch.cuda.memory_allocated() - base) / MB)
    ...

# B. 객체는 버렸지만 handle.remove()를 잊은 경우 (detach는 함)
for remove in (False, True):
    base, rows, calls = reset(), [], []
    for i in range(10):
        ex = Extractor(model.layer4, True)
        with torch.no_grad():
            model(x)
        if remove:
            ex.handle.remove()
        del ex                        # 사용자 코드에서는 더 이상 참조하지 않는다
        gc.collect(); torch.cuda.synchronize()
        rows.append((torch.cuda.memory_allocated() - base) / MB)
        calls.append(len(model.layer4._forward_hooks))
    ...
```

```text
A detach=False:   664.7,  1318.8,  1973.2,  2627.3,  3281.4 MB
A detach=True :     3.1,     6.1,     9.2,    12.2,    15.3 MB
B remove=False: MB 3.1, 6.1, 9.7, 12.8, 15.8, 18.9, 22.0, 25.0, 28.1, 31.2 | 남은 hook 10
B remove=True : MB 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 남은 hook 0
```

`reset()`은 남은 hook을 지우고 `gc.collect()`와 `empty_cache()`를 부르는 함수인데, 결과 저장 코드와 함께 위 코드에서 생략했다. 측정은 다른 GPU 작업 없이 한 번 실행했다. `memory_allocated`는 텐서가 차지한 바이트만 세므로 실행마다 흔들림이 거의 없다.

A에서 `detach`를 뺀 쪽은 forward 한 번에 약 654 MB씩 늘었다. `layer4` 출력 자체는 $$8 \times 2048 \times 7 \times 7 \times 4$$ 바이트, 약 3.1 MB이다. 나머지 약 651 MB는 이 출력의 `grad_fn`에서 이어지는 그래프가 저장한 activation이다. `detach()`한 쪽은 출력 크기인 3.1 MB씩만 늘었다. 저장한 특징으로 backward를 할 일이 없다면 `detach()`는 꼭 붙인다. 처음에는 A를 batch 16, 10회로 돌렸는데 13 GB를 넘겼다. 이 GPU의 12 GB를 넘는 할당은 OOM 대신 공유 메모리로 넘어가 측정이 왜곡되므로([단편화 글]({% post_url 2025-04-09-pytorch-cuda-memory-fragmentation %})) 상한을 걸고 batch 8, 5회로 줄였다.

B는 `no_grad`와 `detach`로 그래프를 붙잡지 않는 조건이다. `handle.remove()`를 부르면 `del ex` 뒤에 `Extractor`를 참조하는 곳이 없어 메모리가 0으로 돌아갔다. `remove()`를 빠뜨리면 `del ex`를 해도 `layer4._forward_hooks`가 bound method를 거쳐 `Extractor`를 붙잡는다. 살아남은 hook들은 다음 forward의 출력도 계속 모으므로 forward마다 3.1 MB씩 늘었다. 같은 출력 텐서를 여러 리스트가 참조하므로 증가량은 hook 수와 무관하게 한 배치분이다. 대신 hook 호출 횟수는 hook 수만큼 늘어난다.

![hook 메모리 누수](/assets/img/posts/pytorch-hooks-grad-cam/hook-memory.webp)
_그림 2. 왼쪽은 hook에서 출력을 detach 없이 저장할 때 그래프 전체가 남는 경우, 오른쪽은 handle을 지우지 않아 hook이 객체와 특징을 붙잡는 경우이다. (출처: 직접 작성)_

### 3.5 `no_grad` 안에서는 텐서 hook을 걸 수 없다

Grad-CAM처럼 forward hook 안에서 `output.register_hook`을 부르는 코드는 `torch.no_grad()` 안에서 실패한다. `Tensor.register_hook`은 `requires_grad`가 없는 텐서에 `RuntimeError`를 낸다(`torch/_tensor.py`).

```python
model = get_model("cpu")
x = normalize(load_images()["pair"][None])
with GradCAM(model, model.layer4) as cam:
    try:
        with torch.no_grad():
            cam(x, 285)
    except RuntimeError as e:
        print("no_grad 안에서:", type(e).__name__, "-", e)
print("남은 hook:", len(model.layer4._forward_hooks))   # with 블록이 예외에도 remove 한다
```

```text
no_grad 안에서: RuntimeError - cannot register a hook on a tensor that doesn't require gradient
남은 hook: 0
```

평가 루프를 `torch.no_grad()`나 `torch.inference_mode()`로 감쌌다면 Grad-CAM 호출만 그 밖으로 뺀다. 예외가 나도 hook이 남지 않도록 `with` 문으로 `remove()`를 보장한다. `GradCAM` 클래스는 다음 장에 있다.

## 4. Grad-CAM 구현

### 4.1 수식

Grad-CAM(Selvaraju et al., 2017)은 마지막 합성곱 층의 feature map $$A^k$$(채널 $$k$$, 크기 $$h \times w$$)와 클래스 $$c$$의 점수 $$y^c$$(softmax 이전 logit)로 위치별 중요도를 계산한다. 먼저 채널별 가중치를 gradient의 공간 평균으로 구한다.

$$
\alpha_k^c = \frac{1}{Z} \sum_{i}\sum_{j} \frac{\partial y^c}{\partial A^k_{ij}}, \qquad Z = h \cdot w
$$

이 가중치를 곱해 feature map을 더하고 ReLU를 씌운다.

$$
L^c_{\text{Grad-CAM}} = \mathrm{ReLU}\left(\sum_k \alpha_k^c A^k\right)
$$

ReLU는 클래스 점수를 높이는 쪽으로 기여한 위치만 남긴다. 결과는 $$h \times w$$ 크기이므로 입력 크기로 보간해 겹쳐 그린다. 필요한 값은 $$A^k$$와 $$\partial y^c / \partial A^k$$ 두 개이고 둘 다 `layer4`에 단 hook으로 꺼낼 수 있다.

### 4.2 구현

```python
import torch
import torch.nn.functional as F

class GradCAM:
    """모델 코드를 고치지 않고 target_layer의 activation과 gradient를 hook으로 꺼낸다."""
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handles = [target_layer.register_forward_hook(self._save)]

    def _save(self, module, args, output):
        self.activations = output.detach()               # 그래프를 붙잡지 않게 detach
        def save_grad(grad):
            self.gradients = grad.detach()
        output.register_hook(save_grad)                 # 이 출력에 흘러오는 dL/dA

    def __call__(self, x, class_idx=None):
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        class_idx = torch.as_tensor(class_idx, device=x.device).view(-1)
        score = logits.gather(1, class_idx[:, None]).sum()   # 배치마다 y^c (softmax 전)
        self.model.zero_grad(set_to_none=True)
        score.backward()
        A, dA = self.activations, self.gradients            # (N, K, h, w)
        alpha = dA.mean(dim=(2, 3), keepdim=True)            # alpha_k^c: GAP of gradient
        cam = F.relu((alpha * A).sum(dim=1, keepdim=True))   # ReLU(sum_k alpha_k A^k)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        flat = cam.flatten(1)
        lo, hi = flat.min(1)[0].view(-1, 1, 1, 1), flat.max(1)[0].view(-1, 1, 1, 1)
        return ((cam - lo) / (hi - lo + 1e-8))[:, 0], logits.detach()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.remove()
```

forward hook 하나가 두 가지 일을 한다. activation은 `detach()`해서 저장하고, 같은 출력 텐서에 텐서 hook을 걸어 backward 때 gradient를 받는다. 배치의 각 샘플은 서로 독립이므로 점수를 `sum()`해 한 번만 backward해도 샘플별 gradient가 섞이지 않는다(BatchNorm이 eval 모드일 때). `score.backward()`는 모델 파라미터의 `.grad`도 채우므로 학습 루프 안에서 쓴다면 호출 전후에 `zero_grad`를 불러야 한다.

입력 이미지는 scikit-image에 들어 있는 사진이다. `chelsea`(고양이)와 `coffee`(커피잔)는 촬영자가 CC0으로 공개했고, `rocket`(DSCOVR 발사 사진)은 SpaceX가 퍼블릭 도메인으로 공개했다(`skimage/data/_fetchers.py`의 docstring). 고양이와 커피잔을 각각 가운데에서 정사각형으로 잘라 224×224로 줄이고 가로로 붙여 224×448 입력 한 장을 만든다. 가중치는 torchvision 공식 URL의 `ResNet50_Weights.IMAGENET1K_V2`이다.

### 4.3 hook으로 꺼낸 값이 맞는지 확인

```python
model = get_model("cpu")
imgs = load_images()
x = normalize(imgs["pair"][None])                      # (1, 3, 224, 448)

# 1) 예측 top-5
with torch.no_grad():
    p = model(x).softmax(1)[0]
top = p.topk(5)
print("pair(고양이|커피) top-5:")
for v, i in zip(top.values, top.indices):
    print(f"  {i.item():4d} {CATS[i]:<16s} {v.item():.3f}")
for name in ["cat", "coffee", "rocket"]:
    with torch.no_grad():
        q = model(normalize(imgs[name][None])).softmax(1)[0]
    t = q.topk(3)
    print(f"{name:7s} top-3:", ", ".join(f"{CATS[i]}({v:.3f})" for v, i in zip(t.values.tolist(), t.indices.tolist())))

# 2) hook으로 꺼낸 값 확인: 모양과 autograd.grad 비교
with GradCAM(model, model.layer4) as cam:
    heat, logits = cam(x, 281)
    print("activation:", tuple(cam.activations.shape), "gradient:", tuple(cam.gradients.shape),
          "heatmap:", tuple(heat.shape))
    A_hook, G_hook = cam.activations, cam.gradients
print("hook 남은 수(layer4 forward):", len(model.layer4._forward_hooks))

feats = {}
h = model.layer4.register_forward_hook(lambda m, a, o: feats.__setitem__("A", o))
logits = model(x)
h.remove()
(g,) = torch.autograd.grad(logits[0, 281], feats["A"])
print("Tensor hook grad == autograd.grad:", torch.allclose(G_hook, g), "max|diff|:", (G_hook - g).abs().max().item())

# full backward hook의 grad_output으로도 같은 값이 나오는지
store = {}
h = model.layer4.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0].detach()))
model.zero_grad(set_to_none=True)
model(x)[0, 281].backward()
h.remove()
print("full_backward_hook grad_output == Tensor hook grad:", torch.allclose(store["g"], G_hook))
```

```text
pair(고양이|커피) top-5:
   967 espresso         0.050
   285 Egyptian cat     0.043
   281 tabby            0.018
   282 tiger cat        0.018
   968 cup              0.010
cat     top-3: Egyptian cat(0.373), tabby(0.053), tiger cat(0.044)
coffee  top-3: espresso(0.538), cup(0.022), coffee mug(0.005)
rocket  top-3: missile(0.117), projectile(0.087), drilling platform(0.074)
activation: (1, 2048, 7, 14) gradient: (1, 2048, 7, 14) heatmap: (1, 224, 448)
hook 남은 수(layer4 forward): 0
Tensor hook grad == autograd.grad: True max|diff|: 0.0
full_backward_hook grad_output == Tensor hook grad: True
```

`load_images`, `normalize`, `get_model`은 위에서 설명한 전처리와 모델 생성 함수이다. 두 물체를 붙인 입력에서 top-5에 espresso와 고양이 클래스가 함께 올라왔다. `IMAGENET1K_V2` 가중치는 확률이 낮게 나오는 편이어서 단독 고양이 사진도 top-1 확률이 0.373이다. torchvision 문서에 따르면 이 가중치는 V1과 다른 새 학습 레시피로 학습했고 그 레시피에는 label smoothing이 들어 있다. 이 글에서는 확률이 아니라 logit의 gradient를 쓰므로 영향이 없다.

hook으로 꺼낸 gradient는 `torch.autograd.grad`로 직접 구한 값과 차이가 0.0이었다. `layer4`의 full backward hook이 받은 `grad_output[0]`도 같은 값이다. 1장의 그림대로 텐서 hook이 붙은 `output`과 full backward hook이 보는 출력은 같은 gradient를 받는다. 7×14 feature map은 입력 224×448을 stride 32로 줄인 크기이다.

### 4.4 클래스마다 다른 위치를 본다

같은 입력에서 클래스만 바꿔 CAM을 만들고 열지도 질량의 몇 %가 왼쪽 절반(고양이)에 있는지 센다.

```python
cls = {"Egyptian cat": 285, "tabby": 281, "espresso": 967, "cup": 968}
res = {}
with GradCAM(model, model.layer4) as cam:
    for n, c in cls.items():
        heat, _ = cam(x, c)
        heat = heat[0]
        left, right = heat[:, :224].sum().item(), heat[:, 224:].sum().item()
        res[n] = heat
        print(f"class {c:3d} {n:<12s} 왼쪽(고양이) 질량 비율 = {left / (left + right):.2f}, logit = {_[0, c].item():.2f}")
```

```text
class 285 Egyptian cat 왼쪽(고양이) 질량 비율 = 0.95, logit = 3.93
class 281 tabby        왼쪽(고양이) 질량 비율 = 0.94, logit = 3.03
class 967 espresso     왼쪽(고양이) 질량 비율 = 0.01, logit = 4.07
class 968 cup          왼쪽(고양이) 질량 비율 = 0.07, logit = 2.49
```

고양이 클래스 두 개는 질량의 94~95%가 왼쪽에 있고, espresso는 1%, cup은 7%만 왼쪽에 있다. Grad-CAM 논문은 이 성질을 class-discriminative라고 부른다. 같은 activation $$A^k$$에서 출발해도 클래스마다 $$\alpha_k^c$$가 달라 다른 채널 조합이 남는다.

![클래스별 Grad-CAM](/assets/img/posts/pytorch-hooks-grad-cam/gradcam-classes.webp)
_그림 3. ResNet-50 layer4의 Grad-CAM이다. 같은 입력에서 Egyptian cat은 고양이 얼굴을, espresso와 cup은 커피잔을 가리킨다. 입력 사진은 scikit-image의 CC0 샘플이다. (출처: 직접 작성)_

Egyptian cat의 열지도는 눈과 뺨 쪽이 강하다. espresso는 잔 안쪽의 커피 표면에, cup은 잔 몸통과 손잡이 쪽에 더 퍼져 있다. 7×14 격자를 bilinear로 키웠으므로 경계는 32픽셀 단위로 뭉개진다. 고양이 열지도가 두 사진의 경계선 근처까지 번진 것도 이 해상도 때문으로 보인다.

### 4.5 어느 층에 hook을 다는가

`GradCAM(model, getattr(model, ln))`의 층만 바꿔 layer2·layer3·layer4를 비교한다. 클래스는 Egyptian cat(285)이다.

```text
layer2: activation (1, 512, 28, 56)
layer3: activation (1, 1024, 14, 28)
layer4: activation (1, 2048, 7, 14)
rocket top-1: 657 missile
```

![층별 Grad-CAM](/assets/img/posts/pytorch-hooks-grad-cam/gradcam-layers.webp)
_그림 4. 같은 클래스(Egyptian cat)에서 hook을 단 층만 바꾼 결과와, rocket 사진의 top-1 클래스 Grad-CAM이다. 얕은 층일수록 해상도는 높지만 클래스를 구분하지 못한다. (출처: 직접 작성)_

layer2의 CAM은 고양이 클래스인데도 커피잔 가장자리와 받침의 밝은 점에 값이 크다. layer3도 고양이 쪽에 모이지 않는다. layer4만 고양이 얼굴에 집중했다. 논문도 마지막 합성곱 층을 고른 이유로 높은 수준의 의미와 공간 정보의 균형을 든다. 얕은 층의 gradient 평균 $$\alpha_k^c$$는 클래스 정보가 아직 섞이지 않은 저수준 특징(밝기 경계 등)에 가중치를 주는 것으로 보인다. 오른쪽 아래 rocket 사진에서는 top-1 missile 클래스의 열지도가 발사대 탑이 아니라 로켓 몸체에 모였다.

## 5. 다른 활용: activation 통계와 feature 추출

hook은 해석 도구 말고도 쓰임이 많다. 학습 중 각 층의 출력 분포를 기록하면 죽은 ReLU나 값 폭주를 일찍 찾을 수 있다([NaN loss 추적 글]({% post_url 2026-09-25-pytorch-nan-loss-debugging %})). 전역 hook(`torch.nn.modules.module.register_module_forward_hook`)은 모든 모듈에 한 번에 붙는다. 사전학습 모델의 중간 특징을 뽑을 때도 hook을 쓴다.

```python
model = get_model("cpu")
imgs = load_images()
x = normalize(torch.stack([imgs["cat"], imgs["coffee"], imgs["rocket"]]))

# 1) activation 통계: 각 stage 출력의 평균, 표준편차, 0 비율
stats, handles = {}, []
def make_hook(name):
    def hook(m, args, out):
        o = out.detach()
        stats[name] = (o.mean().item(), o.std().item(), (o == 0).float().mean().item())
    return hook
for name in ["relu", "layer1", "layer2", "layer3", "layer4"]:
    handles.append(model.get_submodule(name).register_forward_hook(make_hook(name)))
with torch.no_grad():
    model(x)
for h in handles: h.remove()
print(f"{'모듈':8s} {'mean':>7s} {'std':>7s} {'zero%':>6s}")
for k, (m, s, z) in stats.items():
    print(f"{k:8s} {m:7.3f} {s:7.3f} {z*100:6.1f}")

# 2) 전역 hook: 모든 모듈 호출 횟수 세기
from collections import Counter
calls = Counter()
g = nn.modules.module.register_module_forward_hook(lambda m, a, o: calls.update([type(m).__name__]))
with torch.no_grad():
    model(x)
g.remove()
print("전역 forward hook 호출:", dict(calls.most_common()))

# 3) feature 추출: hook 방식 vs create_feature_extractor(FX)
feat = {}
h = model.avgpool.register_forward_hook(lambda m, a, o: feat.__setitem__("pool", o.flatten(1).detach()))
with torch.no_grad():
    model(x)
h.remove()
fx = create_feature_extractor(model, return_nodes={"avgpool": "pool", "layer3": "l3"})
with torch.no_grad():
    o = fx(x)
print("hook pool:", tuple(feat["pool"].shape), "| FX pool:", tuple(o["pool"].flatten(1).shape),
      "| 같음:", torch.equal(feat["pool"], o["pool"].flatten(1)), "| FX l3:", tuple(o["l3"].shape))
print("FX 모델 타입:", type(fx).__name__)
f = torch.nn.functional.normalize(feat["pool"], dim=1)
print("코사인 유사도 (cat, coffee, rocket):")
print((f @ f.T).numpy().round(3))
```

```text
모듈          mean     std  zero%
relu       3.421   4.136   10.5
layer1     1.135   1.495   37.1
layer2     0.792   1.394   54.4
layer3     0.418   0.987   66.8
layer4     0.029   0.421   98.7
전역 forward hook 호출: {'Conv2d': 53, 'BatchNorm2d': 53, 'ReLU': 49, 'Bottleneck': 16, 'Sequential': 8, 'MaxPool2d': 1, 'AdaptiveAvgPool2d': 1, 'Linear': 1, 'ResNet': 1}
hook pool: (3, 2048) | FX pool: (3, 2048) | 같음: True | FX l3: (3, 1024, 14, 14)
FX 모델 타입: ResNet
코사인 유사도 (cat, coffee, rocket):
[[1.    0.04  0.016]
 [0.04  1.    0.029]
 [0.016 0.029 1.   ]]
```

통계 hook은 값을 `.item()`으로 꺼내 파이썬 숫자로 저장하고 아무것도 반환하지 않는다. stage가 깊어질수록 0의 비율이 늘어 layer4 출력은 98.7%가 0이었다. 이 비율이 학습 중 갑자기 100%에 가까워지면 그 층 이후로 gradient가 거의 흐르지 않는다는 신호이다. 다만 `.item()`은 GPU에서 매번 동기화를 일으키므로 6장처럼 비용이 든다. 매 step이 아니라 몇 step마다 hook을 달았다가 지우는 편이 낫다.

전역 hook은 ReLU를 49번 셌다. stem의 ReLU 1번과, Bottleneck 16개가 각자의 `relu` 모듈을 3번씩 부른 48번이다. 3.2절의 재사용 모듈 문제가 여기서도 보인다.

`torchvision.models.feature_extraction.create_feature_extractor`는 hook 대신 `torch.fx`로 모델을 추적해 원하는 노드의 출력을 반환하는 새 `GraphModule`을 만든다(출력의 클래스 이름은 원래 모델 이름을 따른다). 결과를 `torch.equal`로 비교하니 hook으로 꺼낸 값과 같았다. FX 방식은 모듈 경계가 아닌 연산(예: `Bottleneck` 안의 덧셈) 출력도 꺼낼 수 있고 hook 정리가 필요 없다. 대신 동적 제어 흐름이 있는 모델은 추적에 실패할 수 있다. hook은 어떤 모델에도 바로 붙지만 모듈 경계의 값만 꺼낼 수 있다.

## 6. 측정: hook이 학습 step에 주는 비용

hook 개수와 종류에 따라 forward+backward 한 번의 시간을 잰다. ResNet-50(FP32, NCHW, eval 모드)을 GPU에서 돌리고, `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=1.5)`의 중앙값을 쓴다. 워밍업 5회 뒤 다섯 설정을 차례로 도는 바퀴를 3번 반복해 바퀴별 중앙값의 중앙값을 적는다. 다른 GPU 작업 없이 쟀다.

```python
log = []
def stat_hook(m, a, o):
    log.append(o.float().std().item())   # 값마다 GPU->CPU 동기화

def setup(cfg):
    hs = []
    if cfg == "GradCAM(layer4)":
        cam = GradCAM(model, model.layer4); hs = cam.handles
    elif cfg == "빈 forward_hook x151":
        hs = [m.register_forward_hook(lambda m, a, o: None) for m in model.modules()]
    elif cfg == "full_backward_hook x53(Conv2d)":
        hs = [m.register_full_backward_hook(lambda m, gi, go: None) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    elif cfg == "std().item() x53(Conv2d)":
        hs = [m.register_forward_hook(stat_hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    return hs
```

```text
sys:1: UserWarning: Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients. See https://docs.pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.register_full_backward_hook for more details.
== batch 1, 64x64 (fwd+bwd, 3바퀴 중앙값의 중앙값, 괄호는 3바퀴 최소~최대)
  hook 없음                            17.96 ms (16.97~18.26)  x1.00
  GradCAM(layer4)                    18.04 ms (17.36~18.40)  x1.00
  빈 forward_hook x151                18.10 ms (18.06~18.74)  x1.01
  full_backward_hook x53(Conv2d)     23.54 ms (22.97~24.84)  x1.31
  std().item() x53(Conv2d)           22.74 ms (22.63~23.51)  x1.27
== batch 16, 224x224 (fwd+bwd, 3바퀴 중앙값의 중앙값, 괄호는 3바퀴 최소~최대)
  hook 없음                            89.32 ms (89.20~93.55)  x1.00
  GradCAM(layer4)                    88.93 ms (88.81~89.13)  x1.00
  빈 forward_hook x151                89.03 ms (88.85~89.20)  x1.00
  full_backward_hook x53(Conv2d)     89.40 ms (89.19~89.43)  x1.00
  std().item() x53(Conv2d)           97.62 ms (97.20~97.71)  x1.09
```

| 설정 | batch 1, 64×64 (ms) | 배율 | batch 16, 224×224 (ms) | 배율 |
|---|---:|---:|---:|---:|
| hook 없음 | **17.96** | 1.00 | 89.32 | 1.00 |
| GradCAM (layer4 forward hook + 텐서 hook) | 18.04 | 1.00 | **88.93** | 1.00 |
| 빈 forward hook, 모든 모듈 151개 | 18.10 | 1.01 | 89.03 | 1.00 |
| 빈 full backward hook, Conv2d 53개 | 23.54 | 1.31 | 89.40 | 1.00 |
| `std().item()` forward hook, Conv2d 53개 | 22.74 | 1.27 | 97.62 | 1.09 |

경고는 첫 `conv1`의 입력(이미지)이 gradient를 요구하지 않아서 나왔다. 2장에서 본 "출력 gradient 시점에 부르는" 규칙이다.

GradCAM처럼 hook을 한두 개만 달면 작은 입력에서는 차이가 바퀴별 최소~최대 범위 안이었고, 큰 입력에서는 오히려 조금 빨랐다. 빈 forward hook은 151개를 달아도 1% 안쪽이다. full backward hook 53개는 작은 입력에서 31% 느려졌다. 모듈마다 `BackwardHookFunction` 노드가 입력·출력에 하나씩 끼어들고 파이썬 콜백이 backward마다 두 번 불리기 때문이다. 큰 입력에서는 GPU 연산 시간이 길어 이 CPU 쪽 비용이 GPU 실행에 가려졌다. `std().item()` hook은 두 크기 모두 느려졌다. `.item()`이 GPU를 기다리게 만들어 커널 발사와 GPU 실행이 겹치지 못하기 때문이다([CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})). 큰 입력에서도 8.3 ms가 늘었다.

이 표는 GPU 1장·ResNet-50 한 모델의 결과이다. 모듈이 작고 많은 모델(예: 작은 Transformer 층을 수십 개 쌓은 모델)이나 CPU 학습에서는 hook 콜백의 파이썬 비용이 더 크게 보일 수 있다. 처음 한 바퀴만 잰 예비 측정에서는 같은 "hook 없음" 설정이 92.40 ms와 87.62 ms로 5% 차이가 났다. 그래서 바퀴를 반복해 범위를 함께 적었다.

## 7. 체크리스트

- 모듈 입력·출력의 gradient가 필요하면 `register_full_backward_hook`을 쓴다. `register_backward_hook`은 모듈의 마지막 연산만 본다.
- full backward hook을 단 모듈의 입력이나 출력을 바로 in-place로 바꾸는 코드(`ReLU(inplace=True)`, `out += identity`)가 있으면 오류가 난다. 블록 단위 모듈에 달거나, forward hook 안에서 `output.register_hook`을 쓴다.
- hook에서 텐서를 저장할 때는 `detach()`한다. 그래프를 붙잡으면 forward마다 activation 전체(ResNet-50 batch 8에서 약 650 MB)가 남는다.
- 모든 hook의 handle을 보관하고 `remove()`한다. `with` 문이나 `try/finally`로 예외가 나도 지워지게 한다. 모듈의 `_forward_hooks`·`_backward_hooks` 길이로 남은 hook을 확인할 수 있다.
- 기록용 forward hook은 `None`을 반환한다. 값을 반환하면 모듈 출력이 바뀐다.
- 같은 모듈 객체를 forward에서 여러 번 부르면(torchvision `Bottleneck.relu`) hook도 여러 번 불린다. 덮어쓰는 저장은 마지막 값만 남는다.
- `no_grad`·`inference_mode` 안에서는 텐서 hook을 걸 수 없고 backward hook도 불리지 않는다.
- hook 안의 `.item()`, `.cpu()`, `print(tensor)`는 GPU 동기화를 일으킨다. 통계는 GPU 텐서로 모았다가 가끔 꺼낸다.
- Grad-CAM의 점수는 softmax 이전 logit을 쓴다. 대상 층은 보통 마지막 합성곱 stage(ResNet의 `layer4`)이다.

## 8. 정리

- 모듈 hook(`forward_pre`, `forward`, `full_backward_pre`, `full_backward`)과 텐서 hook(`register_hook`, `register_post_accumulate_grad_hook`)은 모델 코드를 고치지 않고 중간 값과 gradient를 꺼낸다. 실행 순서는 `Module._call_impl`과 autograd 그래프의 노드 순서가 정한다.
- full backward hook은 `BackwardHookFunction` 항등 노드를 입력·출력에 끼워 구현된다. 그래서 정확한 `grad_input`을 주지만, 감싼 텐서의 in-place 수정을 막고 작은 입력에서는 backward 비용을 늘린다.
- ResNet-50 `layer4`에 forward hook 하나와 텐서 hook 하나를 달아 Grad-CAM을 구현했다. hook으로 꺼낸 gradient는 `autograd.grad`와 정확히 같았고, 클래스에 따라 열지도의 94~95%와 1~7%가 고양이 쪽에 놓였다.
- 누수는 두 경로로 생긴다. detach를 빠뜨리면 그래프 전체가 남고, handle을 지우지 않으면 hook이 객체를 붙잡는다.

다음 글은 [Gradient Checkpointing]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})이다. 3.4절에서 본 "forward가 backward를 위해 붙잡는 activation"을 저장하지 않고 다시 계산해 메모리를 줄인다. 이 글의 hook과 같은 층위에서 동작하는 `saved_tensors_hooks`가 그 구현의 바탕이다.

## 참고 자료

- Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391), ICCV 2017
- PyTorch 문서, [torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) (`register_forward_hook`, `register_full_backward_hook`, `register_full_backward_pre_hook`)
- PyTorch 문서, [Autograd mechanics: Backward Hooks execution](https://docs.pytorch.org/docs/stable/notes/autograd.html#backward-hooks-execution)
- PyTorch 문서, [torch.Tensor.register_hook](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.register_hook.html), [torch.Tensor.register_post_accumulate_grad_hook](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.register_post_accumulate_grad_hook.html)
- PyTorch 튜토리얼, [How to save memory by fusing the optimizer step into the backward pass](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html) (`register_post_accumulate_grad_hook` 활용)
- torchvision 문서, [Feature extraction for model inspection](https://docs.pytorch.org/vision/stable/feature_extraction.html), [ResNet50_Weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
- PyTorch 소스, [torch/nn/modules/module.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/module.py) (`Module._call_impl`, `_maybe_warn_non_full_backward_hook`, `register_module_forward_hook`)
- PyTorch 소스, [torch/utils/hooks.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/hooks.py) (`RemovableHandle`, `BackwardHook`)
- PyTorch 소스, [torch/nn/modules/_functions.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/_functions.py) (`BackwardHookFunction`)
- PyTorch 소스, [torch/_tensor.py](https://github.com/pytorch/pytorch/blob/main/torch/_tensor.py) (`Tensor.register_hook`, `register_post_accumulate_grad_hook`)
- torchvision 소스, [torchvision/models/resnet.py](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) (`Bottleneck.forward`의 `out += identity`와 재사용되는 `self.relu`)
- scikit-image 소스, [skimage/data/_fetchers.py](https://github.com/scikit-image/scikit-image/blob/main/skimage/data/_fetchers.py) (`chelsea`, `coffee`, `rocket` 이미지의 라이선스 표기)
