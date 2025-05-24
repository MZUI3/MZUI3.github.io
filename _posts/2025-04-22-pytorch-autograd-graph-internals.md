---
title: "[PyTorch] Autograd 계산 그래프 따라가기: grad_fn, next_functions, 버전 카운터"
date: 2025-04-22 23:06:00 +0900
last_modified_at: 2025-05-01 23:32:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, autograd, grad-fn, computational-graph, version-counter, inplace, saved-tensors, inference-mode]
description: "loss.backward()가 도는 그래프를 grad_fn과 next_functions로 직접 꺼내 보고, 노드가 저장한 텐서와 버전 카운터로 in-place 오류가 나는 이유를 확인한다. backward 엔진의 실행 순서와 no_grad·inference_mode의 차이도 실험으로 정리한다."
math: true
---

> - **먼저 읽을 글**: [텐서의 stride와 storage]({% post_url 2025-03-28-pytorch-tensor-stride-storage %}), [디스크립터와 nn.Module의 파라미터 등록]({% post_url 2025-03-13-python-descriptors-nn-module %})
> - **다루는 API**: `Tensor.grad_fn`, `Node.next_functions`, `Tensor._version`, `torch.autograd.graph.saved_tensors_hooks`, `torch.inference_mode`
{: .prompt-tip }

> 활성화 함수를 `nn.ReLU(inplace=True)`로 바꿔 메모리를 아끼려 했더니 `loss.backward()`에서 "one of the variables needed for gradient computation has been modified by an inplace operation"이 났다. 같은 `ReLU(inplace=True)`가 `Linear` 바로 뒤에서는 문제가 없었고 `Sigmoid` 뒤에서만 터졌다. 오류 메시지에는 `SigmoidBackward0`과 "version 1; expected version 0"이 적혀 있다. 이 메시지를 읽으려면 autograd가 순전파 동안 무엇을 만들고 무엇을 저장해 두는지 알아야 한다.

이 글에서는 `loss.backward()`가 도는 계산 그래프(computational graph)를 파이썬에서 직접 꺼내 본다. 노드가 무엇을 저장하는지, 그 저장값이 in-place 연산으로 바뀐 것을 autograd가 어떻게 알아채는지, backward 엔진이 노드를 어떤 순서로 실행하는지를 차례로 확인한다. 마지막으로 순전파가 backward용으로 붙잡는 메모리를 `saved_tensors_hooks`로 재고 `detach`·`no_grad`·`inference_mode`를 비교한다.

## 1. leaf와 non-leaf: grad_fn이 붙는 텐서

autograd는 순전파를 실행하면서 그래프를 만든다. 그래프의 노드는 텐서가 아니라 "이 텐서의 gradient를 어떻게 계산하는가"를 담은 backward 함수 객체이다. 텐서의 `grad_fn` 속성이 자신을 만든 노드를 가리킨다.

```python
import torch

torch.manual_seed(0)
x = torch.randn(3)                      # 데이터: requires_grad=False
w = torch.randn(3, requires_grad=True)  # 파라미터: leaf
b = torch.tensor(0.5, requires_grad=True)
z = (w * x).sum() + b                   # 중간 결과: non-leaf
loss = z.sigmoid()

for name, t in [("x", x), ("w", w), ("b", b), ("z", z), ("loss", loss)]:
    print(f"{name:4s} requires_grad={t.requires_grad!s:5s} is_leaf={t.is_leaf!s:5s} grad_fn={t.grad_fn}")

z.retain_grad()          # non-leaf의 grad를 남기도록 요청
loss.backward()
print("w.grad =", w.grad)
print("z.grad =", z.grad)
# loss.grad 접근 (경고를 잡아 출력하는 부분은 생략)
```

```text
x    requires_grad=False is_leaf=True  grad_fn=None
w    requires_grad=True  is_leaf=True  grad_fn=None
b    requires_grad=True  is_leaf=True  grad_fn=None
z    requires_grad=True  is_leaf=False grad_fn=<AddBackward0 object at 0x0000015B7A7B1390>
loss requires_grad=True  is_leaf=False grad_fn=<SigmoidBackward0 object at 0x0000015B7A7B1390>
w.grad = tensor([ 0.0132, -0.0025, -0.0187])
z.grad = tensor(0.0086)
loss.grad = None
경고: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be popu ...
```

출력에서 규칙 세 가지가 보인다.

- **leaf 텐서**는 사용자가 직접 만든 텐서이다. `requires_grad` 값과 관계없이 `grad_fn`이 `None`이고 `is_leaf`가 `True`이다. `requires_grad=False`인 `x`도 leaf이다.
- **non-leaf 텐서**는 `requires_grad=True`인 텐서가 섞인 연산의 결과이다. `grad_fn`에는 연산 이름 뒤에 `Backward0`이 붙은 노드가 들어간다. 숫자 0은 같은 연산의 backward 공식이 여러 개일 때 구분하는 번호이다(`derivatives.yaml`에서 생성되는 이름이다).
- `.grad`는 기본으로 `requires_grad=True`인 leaf에만 채워진다. non-leaf의 gradient는 backward 중에 계산되었다가 버려진다. 남기려면 `retain_grad()`를 미리 불러야 한다. 이를 부르지 않은 `loss.grad`는 `None`이고 경고도 함께 나온다.

`nn.Module`의 파라미터가 leaf인 이유도 여기서 나온다. `nn.Parameter`는 `requires_grad=True`로 직접 만든 텐서이므로 `grad_fn`이 없다. 파라미터를 `self.weight = ...`로 등록하는 과정은 [디스크립터와 nn.Module 글]({% post_url 2025-03-13-python-descriptors-nn-module %})에서 다뤘다.

## 2. next_functions로 그래프 꺼내기

`grad_fn` 노드에는 `next_functions` 튜플이 있다. 원소는 `(다음 노드, 입력 번호)` 쌍이고, 순전파에서 이 연산의 입력을 만든 노드를 가리킨다. backward는 이 화살표 방향으로 gradient를 흘려보낸다. 따라서 `loss.grad_fn`에서 `next_functions`를 재귀로 따라가면 backward 그래프 전체를 얻는다. torchviz 같은 외부 패키지 없이 이 함수 하나로 충분하다.

```python
import torch
import torch.nn as nn

def walk(fn, depth=0, seen=None):
    """grad_fn에서 next_functions를 따라 내려가며 노드를 출력한다."""
    seen = set() if seen is None else seen
    if fn is None:
        print("  " * depth + "None  (grad가 필요 없는 입력)")
        return
    tag = " (이미 방문)" if fn in seen else ""
    extra = ""
    if type(fn).__name__ == "AccumulateGrad":
        v = fn.variable
        extra = f" -> leaf {tuple(v.shape)}"
    print("  " * depth + f"{fn.name()} seq={fn._sequence_nr()}{extra}{tag}")
    if fn in seen:
        return
    seen.add(fn)
    for nxt, idx in fn.next_functions:
        walk(nxt, depth + 1, seen)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 1))
x = torch.randn(2, 4)
loss = model(x).pow(2).mean()
print("loss.grad_fn.next_functions =", loss.grad_fn.next_functions)
print()
walk(loss.grad_fn)
```

```text
loss.grad_fn.next_functions = ((<PowBackward0 object at 0x000001CAFF976410>, 0),)

MeanBackward0 seq=6
  PowBackward0 seq=5
    AddmmBackward0 seq=4
      struct torch::autograd::AccumulateGrad seq=18446744073709551615 -> leaf (1,)
      ReluBackward0 seq=2
        AddmmBackward0 seq=1
          struct torch::autograd::AccumulateGrad seq=18446744073709551615 -> leaf (3,)
          None  (grad가 필요 없는 입력)
          TBackward0 seq=0
            struct torch::autograd::AccumulateGrad seq=18446744073709551615 -> leaf (3, 4)
      TBackward0 seq=3
        struct torch::autograd::AccumulateGrad seq=18446744073709551615 -> leaf (1, 3)
```

`nn.Linear`는 `F.linear` 한 번으로 계산되지만 그래프에는 `AddmmBackward0`(bias + 입력 × 가중치ᵀ)과 `TBackward0`(가중치 전치)이 따로 생긴다. `AddmmBackward0`의 `next_functions`는 `addmm(bias, input, weight.t())`의 세 입력 순서와 같다. 첫 번째 `Linear`의 입력 `x`는 gradient가 필요 없으므로 그 자리에 `None`이 들어간다. 엔진은 `None` 간선을 건너뛴다.

`seq`는 `Node::sequence_nr()`이다. `torch/csrc/autograd/function.h`의 주석은 이 값을 "노드가 만들어진 순서대로 단조 증가하는 번호"로 설명하고, 스레드마다 따로 센다고 적는다. 출력에서 순전파 순서(`TBackward0`=0 → `AddmmBackward0`=1 → … → `MeanBackward0`=6)와 번호가 일치한다. 이 번호는 5장에서 backward 실행 순서를 정할 때 다시 나온다.

`AccumulateGrad`의 이름이 `struct torch::autograd::AccumulateGrad`로 나오는 것은 Windows(MSVC) 빌드에서 C++ 타입 이름을 그대로 돌려주기 때문이다. Linux 빌드에서는 `torch::autograd::AccumulateGrad`로 나온다. `type(fn).__name__`은 두 환경 모두 `AccumulateGrad`이다.

이 그래프를 같은 방식으로 모아 그림으로 그리면 다음과 같다. 노드 목록과 간선은 `next_functions`에서, 저장 텐서 이름은 3장에서 볼 `_saved_*` 속성에서 가져왔다.

![Linear-ReLU-Linear 모델의 backward 그래프](/assets/img/posts/pytorch-autograd-graph-internals/graph.webp)
_그림 1. `next_functions`를 따라 모은 backward 그래프이다. 파란 상자는 연산 노드, 초록 상자는 leaf 파라미터에 gradient를 쌓는 `AccumulateGrad`이다. (출처: 직접 작성)_

그림에서 그래프의 모양이 보인다. 순전파의 마지막 연산이 그래프의 뿌리(root)이고, leaf 파라미터마다 `AccumulateGrad` 노드 하나가 잎으로 달린다. 데이터 `x`처럼 gradient가 필요 없는 입력은 그래프에 나타나지 않는다.

## 3. AccumulateGrad와 saved tensors

### AccumulateGrad: leaf 텐서의 끝점

leaf 텐서에는 `grad_fn`이 없지만 그래프에는 leaf로 들어가는 노드가 있어야 한다. 그 역할을 `AccumulateGrad`가 맡는다. 이 노드는 받은 gradient를 leaf의 `.grad`에 더한다. 학습 루프에서 `optimizer.zero_grad()`를 부르지 않으면 gradient가 쌓이는 이유가 이 "Accumulate"이다. `variable` 속성은 이 노드가 맡은 leaf를 돌려준다.

```python
torch.manual_seed(0)
lin = nn.Linear(4, 3)
x = torch.randn(2, 4)
h = lin(x)
y = h.sigmoid()
z = (y * h).sum()

# AccumulateGrad는 leaf 파라미터를 가리킨다
acc = h.grad_fn.next_functions[0][0]
print(type(acc).__name__, "variable is lin.bias:", acc.variable is lin.bias)
```

```text
AccumulateGrad variable is lin.bias: True
```

`AccumulateGrad` 노드는 leaf 텐서마다 하나만 만들어지고 leaf가 살아 있는 동안 약한 참조로 재사용된다(`torch/csrc/autograd/variable.h`의 `grad_accumulator_`). 그래서 같은 파라미터를 여러 번 써도 그래프에는 `AccumulateGrad`가 하나만 있다.

### saved tensors: backward 공식이 필요로 하는 값

노드는 backward 공식을 계산하는 데 필요한 값을 순전파 때 저장해 둔다. $$y = \sigma(h)$$의 미분은 $$\sigma(h)(1-\sigma(h)) = y(1-y)$$이므로 `SigmoidBackward0`은 출력 $$y$$를 저장한다. $$z = y \cdot h$$의 미분은 $$\partial z/\partial y = h$$, $$\partial z/\partial h = y$$이므로 `MulBackward0`은 두 입력을 모두 저장한다. 저장된 값은 `_saved_<이름>` 속성으로 읽을 수 있다.

```python
# 노드마다 저장한 텐서 이름
for fn in [h.grad_fn, y.grad_fn, z.grad_fn.next_functions[0][0]]:
    names = [a for a in dir(fn) if a.startswith("_saved_")]
    print(f"{fn.name():16s}", names)

mul = z.grad_fn.next_functions[0][0]
print("MulBackward0._saved_self  data_ptr == y:", mul._saved_self.data_ptr() == y.data_ptr())
print("MulBackward0._saved_other data_ptr == h:", mul._saved_other.data_ptr() == h.data_ptr())
print("SigmoidBackward0._saved_result equal y:", torch.equal(y.grad_fn._saved_result, y))
print("AddmmBackward0._saved_mat1 is x:", h.grad_fn._saved_mat1 is x)
print("raw:", y.grad_fn._raw_saved_result)

z.backward()
try:
    mul._saved_self
except RuntimeError as e:
    print("backward 뒤 접근:", str(e).splitlines()[0][:150])
```

```text
AddmmBackward0   ['_saved_alpha', '_saved_beta', '_saved_mat1', '_saved_mat1_sym_sizes', '_saved_mat1_sym_strides', '_saved_mat2', '_saved_mat2_sym_sizes', '_saved_mat2_sym_strides']
SigmoidBackward0 ['_saved_result']
MulBackward0     ['_saved_other', '_saved_self']
MulBackward0._saved_self  data_ptr == y: True
MulBackward0._saved_other data_ptr == h: True
SigmoidBackward0._saved_result equal y: True
AddmmBackward0._saved_mat1 is x: True
raw: <torch._C._autograd.SavedTensor object at 0x000002274CC71870>
backward 뒤 접근: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of
```

여기서 세 가지를 확인할 수 있다.

1. 저장은 복사가 아니다. `data_ptr()`이 원래 텐서와 같다. 노드는 같은 메모리를 가리키는 참조를 들고 있을 뿐이다. 이 사실이 4장의 in-place 오류로 이어진다. 저장된 텐서와 원래 텐서가 메모리를 공유하므로, 원래 텐서를 in-place로 바꾸면 저장값도 바뀐다.
2. 무엇을 저장할지는 연산마다 `tools/autograd/derivatives.yaml`에 적힌 backward 공식이 정한다. `sigmoid`는 `result`를, `mul`은 `self`와 `other`를, `addmm`은 `mat1`·`mat2`와 크기·stride 정보를 저장한다. 이 공식에서 생성된 C++ 코드가 `torch/csrc/autograd/generated/Functions.h`에 있다.
3. 저장 텐서는 backward가 끝나면 해제된다. 해제 뒤에 접근하면 "Trying to backward through the graph a second time" 오류가 난다. 5장의 `retain_graph`가 이 해제를 막는 옵션이다.

`_raw_saved_result`가 돌려주는 `SavedTensor`는 C++ `SavedVariable`(`torch/csrc/autograd/saved_variable.h`)의 파이썬 래퍼이다. `SavedVariable`은 텐서와 함께 저장 시점의 버전 번호 `saved_version_`, 그 텐서가 노드 자신의 출력인지 나타내는 `is_output_` 등을 기록한다. 출력을 그대로 저장하면 "노드 → 출력 텐서 → `grad_fn` → 노드"의 순환 참조가 생긴다. 그래서 출력은 `grad_fn` 없이 저장했다가 꺼낼 때 다시 붙인다. 이 때문에 `_saved_result`는 `y`와 값이 같지만 같은 파이썬 객체는 아니다.

```python
# 출력 자신을 저장할 때는 같은 파이썬 객체가 아니다(순환 참조 회피)
y2 = lin(x).sigmoid()
print("_saved_result is y2:", y2.grad_fn._saved_result is y2,
      "| grad_fn:", y2.grad_fn._saved_result.grad_fn)
```

```text
_saved_result is y2: False | grad_fn: <SigmoidBackward0 object at 0x000002CC49DE7AF0>
```

반면 입력으로 저장된 `x`는 `_saved_mat1 is x`가 `True`였다. 입력은 순환을 만들지 않으므로 텐서를 그대로 저장한다.

## 4. 버전 카운터와 in-place 오류

### _version: in-place 연산마다 1씩 오른다

autograd는 저장값이 바뀌었는지 알기 위해 텐서마다 버전 카운터(version counter)를 둔다. in-place 연산(`add_`, `mul_`, 인덱싱 대입 등)이 텐서를 바꿀 때마다 카운터가 1 오른다. 파이썬에서는 `_version`으로 읽는다.

```python
torch.manual_seed(0)
a = torch.randn(3, requires_grad=True)
h = a * 2
print("h._version:", h._version)
h.add_(1);  print("add_ 뒤:", h._version)
h[0] = 0.0; print("인덱싱 대입 뒤:", h._version)
v = h.view(3);  v.mul_(3)
print("view에 mul_ 뒤 h._version:", h._version, "| v._version:", v._version)
d = h.detach(); d.zero_()
print("detach()에 zero_ 뒤 h._version:", h._version)
```

```text
h._version: 0
add_ 뒤: 1
인덱싱 대입 뒤: 2
view에 mul_ 뒤 h._version: 3 | v._version: 3
detach()에 zero_ 뒤 h._version: 4
```

카운터는 텐서 객체가 아니라 메모리를 공유하는 텐서 묶음에 하나씩 있다. view `v`를 바꿔도 `h`의 버전이 오르고, 두 텐서는 같은 값(3)을 읽는다. `detach()`로 떼어 낸 텐서도 카운터를 공유한다. 구현은 `c10/core/TensorImpl.h`의 `VariableVersion`이다. 내부의 `VersionCounter`를 `intrusive_ptr`로 들고 있어서 view나 `detach()`로 만든 텐서는 같은 카운터 객체를 가리킨다. view가 storage를 공유하는 방식은 [stride와 storage 글]({% post_url 2025-03-28-pytorch-tensor-stride-storage %})에서 다뤘다.

### 오류 재현

`SavedVariable`은 저장할 때의 버전을 `saved_version_`에 적어 둔다. backward에서 저장값을 꺼낼 때(`SavedVariable::unpack`) 현재 버전과 비교해 다르면 오류를 낸다. 오류 메시지는 `torch/csrc/autograd/saved_variable.cpp`에서 만든다.

```python
y = a.sigmoid()            # SigmoidBackward0이 출력 y를 저장(이때 version 0)
y.mul_(2)                  # y의 version 1
try:
    y.sum().backward()
except RuntimeError as e:
    print(e)
```

```text
one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [3]], which is output 0 of SigmoidBackward0, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

메시지를 순서대로 읽으면 원인이 나온다.

| 메시지 조각 | 뜻 |
|---|---|
| `[torch.FloatTensor [3]]` | 바뀐 저장 텐서의 dtype과 shape |
| `output 0 of SigmoidBackward0` | 이 텐서는 `sigmoid`의 출력이고, `SigmoidBackward0`이 저장해 두었다 |
| `is at version 1` | 지금 버전은 1이다(in-place가 한 번 일어났다) |
| `expected version 0` | 저장할 때 버전은 0이었다 |

저장되지 않은 텐서는 in-place로 바꿔도 오류가 나지 않는다. `b * 3`의 `MulBackward0`은 스칼라 3만 저장하고 결과 텐서는 저장하지 않는다.

```python
b = torch.randn(3, requires_grad=True)
s = b * 3                  # MulBackward0은 스칼라 3만 저장, b*3 결과는 저장 안 함
s.add_(1)
s.sum().backward()
print("ok, b.grad =", b.grad)
```

```text
ok, b.grad = tensor([3., 3., 3.])
```

도입에서 든 `ReLU(inplace=True)` 사례도 같은 규칙으로 설명된다. `AddmmBackward0`은 입력과 가중치를 저장하지만 자신의 출력은 저장하지 않는다. 그래서 `Linear` 출력을 in-place ReLU로 덮어써도 된다. `SigmoidBackward0`은 출력을 저장하므로 그 출력을 덮어쓰면 오류가 난다.

```python
x = torch.randn(4, 8)
for name, act in [("Linear->ReLU_", nn.Identity()), ("Linear->Sigmoid->ReLU_", nn.Sigmoid())]:
    lin = nn.Linear(8, 8)
    t = act(lin(x))
    t = nn.ReLU(inplace=True)(t)
    try:
        t.sum().backward()
        print(f"{name:24s} ok")
    except RuntimeError as e:
        print(f"{name:24s} ->", str(e).split(": ", 1)[1][:95])
```

```text
Linear->ReLU_            ok
Linear->Sigmoid->ReLU_   -> [torch.FloatTensor [4, 8]], which is output 0 of SigmoidBackward0, is at version 1; expected ve
```

`ReLU` 자신은 출력(`result`)을 저장한다(그림 1의 `ReluBackward0`). 그래서 in-place ReLU 뒤의 텐서를 다시 in-place로 바꿔도 같은 오류가 난다.

### 어느 줄이 원인인지 찾기: anomaly mode

오류 메시지는 어느 노드의 저장값이 바뀌었는지만 알려 준다. 그 노드를 만든 순전파 코드 위치는 anomaly mode를 켜야 나온다. anomaly mode는 노드를 만들 때마다 파이썬 스택을 기록해 둔다.

```python
a = torch.randn(3, requires_grad=True)
with torch.autograd.detect_anomaly():
    y = a.sigmoid()
    y.mul_(2)
    try:
        y.sum().backward()
    except RuntimeError as e:
        print("RuntimeError:", str(e)[:60], "...")
```

```text
D:\pytorch-blog-lab\16-pytorch-autograd-graph-internals\e4b_anomaly.py:6: UserWarning: Anomaly Detection has been enabled. This mode will increase the runtime and should only be enabled for debugging.
  with torch.autograd.detect_anomaly():
D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\autograd\graph.py:869: UserWarning: Error detected in SigmoidBackward0. Traceback of forward call that caused the error:
  File "D:\pytorch-blog-lab\16-pytorch-autograd-graph-internals\e4b_anomaly.py", line 7, in <module>
    y = a.sigmoid()
 (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\autograd\python_anomaly_mode.cpp:127.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
RuntimeError: one of the variables needed for gradient computation has bee ...
```

경고가 가리키는 7번째 줄 `y = a.sigmoid()`는 저장값을 만든 곳이다. 저장값을 바꾼 in-place 연산은 그 뒤 어딘가에 있다. anomaly mode는 노드마다 스택을 저장하고 backward에서 NaN 검사도 하므로 느리다. 경고 문구대로 디버깅할 때만 켠다.

## 5. backward 엔진: 실행 순서와 그래프 해제

### 의존성 카운트로 준비된 노드만 실행한다

`loss.backward()`는 `torch.autograd.backward` → `_engine_run_backward`(`torch/autograd/graph.py`) → C++ `Engine::execute`(`torch/csrc/autograd/engine.cpp`)로 이어진다. 엔진은 다음 순서로 그래프를 처리한다.

1. `compute_dependencies`가 뿌리에서 그래프를 한 번 훑으며 노드마다 "나에게 gradient를 보내는 간선 수"를 센다. 결과는 `GraphTask::dependencies_`(`graph_task.h`의 `unordered_map<Node*, int>`)에 담긴다.
2. 뿌리 노드를 준비 큐(`ReadyQueue`)에 넣는다.
3. 큐에서 노드를 꺼내 실행하고, 출력 gradient를 `next_functions`의 각 노드 입력 버퍼(`InputBuffer`)에 더한다. 받는 노드의 의존성 카운트를 1 줄이고, 0이 되면 큐에 넣는다.

`engine.h`의 `NodeTask` 주석은 `InputBuffer`를 "이 노드로 흘러오는 gradient를 더하는 암묵적인 덧셈 노드"로 설명한다. 한 텐서가 두 곳에서 쓰이면 두 갈래의 gradient가 이 버퍼에서 합쳐진 뒤에야 노드가 실행된다. 이를 확인하려고 모든 노드에 `register_prehook`을 달아 실행 순서를 기록한다.

```python
def all_nodes(root):
    out, stack = [], [root]
    while stack:
        fn = stack.pop()
        if fn is None or fn in out:
            continue
        out.append(fn)
        stack.extend(n for n, _ in fn.next_functions)
    return out

def trace(root, log):
    """그래프의 모든 노드에 prehook을 달아 실행 순서를 기록한다."""
    hs = []
    for fn in all_nodes(root):
        label = fn.name().replace("struct torch::autograd::", "")
        hs.append(fn.register_prehook(lambda g, label=label, fn=fn: log.append(f"{label}(seq={fn._sequence_nr()})")))
    return hs

# 다이아몬드: x가 두 갈래로 쓰인다
x = torch.tensor([1.0, 2.0], requires_grad=True)
a = x * 2          # MulBackward0
b = x.exp()        # ExpBackward0
c = a * b          # MulBackward0
loss = c.sum()     # SumBackward0
log = []
trace(loss.grad_fn, log)
loss.backward(retain_graph=True)
print("실행 순서:", " -> ".join(log))
print("x.grad =", x.grad)
```

```text
실행 순서: SumBackward0(seq=3) -> MulBackward0(seq=2) -> ExpBackward0(seq=1) -> MulBackward0(seq=0) -> AccumulateGrad(seq=18446744073709551615)
x.grad = tensor([10.8731, 44.3343])
```

`x`의 `AccumulateGrad`는 두 갈래(`x * 2`와 `x.exp()`)에서 gradient를 받는다. 의존성 카운트가 2이므로 두 갈래가 모두 끝난 뒤 한 번만 실행되었다. 값도 맞다. $$c = 2x e^x$$이므로 $$\partial c/\partial x = 2e^x(1+x)$$이고, $$x=1$$에서 $$4e \approx 10.873$$, $$x=2$$에서 $$6e^2 \approx 44.334$$이다.

### 준비된 노드가 여럿이면 sequence_nr이 큰 것부터

준비 큐는 우선순위 큐이다. `engine.h`의 `ReadyQueue::CompareNodeTaskTime`은 재진입 깊이가 같으면 `sequence_nr`이 큰 노드를 먼저 꺼내도록 정의되어 있다. 순전파에서 나중에 만든 노드를 먼저 처리한다. `AccumulateGrad`는 `sequence_nr`이 `UINT64_MAX`(18446744073709551615)이므로 준비되는 즉시 가장 먼저 처리된다. 길이가 다른 두 갈래를 만들고 생성 순서만 바꿔 본다.

```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
p = x.sin().cos().tanh()     # 긴 갈래(먼저 생성)
q = x.exp()                  # 짧은 갈래(나중에 생성)
loss = (p + q).sum()
log = []
trace(loss.grad_fn, log)
loss.backward()
print("실행 순서:", " -> ".join(log))

# 생성 순서를 뒤집으면 실행 순서도 뒤집힌다
x = torch.tensor([1.0, 2.0], requires_grad=True)
q = x.exp()                  # 짧은 갈래(먼저 생성)
p = x.sin().cos().tanh()     # 긴 갈래(나중에 생성)
loss = (p + q).sum()
log = []
trace(loss.grad_fn, log)
loss.backward()
print("뒤집은 뒤:", " -> ".join(log))
```

```text
실행 순서: SumBackward0(seq=9) -> AddBackward0(seq=8) -> ExpBackward0(seq=7) -> TanhBackward0(seq=6) -> CosBackward0(seq=5) -> SinBackward0(seq=4) -> AccumulateGrad(seq=18446744073709551615)
뒤집은 뒤: SumBackward0(seq=15) -> AddBackward0(seq=14) -> TanhBackward0(seq=13) -> CosBackward0(seq=12) -> SinBackward0(seq=11) -> ExpBackward0(seq=10) -> AccumulateGrad(seq=18446744073709551615)
```

`AddBackward0`이 끝나면 `ExpBackward0`과 `TanhBackward0`이 동시에 준비된다. 둘 중 `seq`가 큰 노드가 먼저 실행되었다. 순서가 바뀌어도 결과 gradient는 같다. 다만 gradient를 내보내는 시점이 달라지므로 hook으로 통신을 겹치는 코드(DDP의 bucket all-reduce 등)는 이 순서의 영향을 받는다. 엔진은 장치마다 작업 스레드를 따로 두고(`device_ready_queues_`), CPU 노드는 `backward()`를 부른 스레드가 직접 처리한다. 위 실험은 모두 CPU 텐서라서 한 스레드에서 돌았다.

### 필요한 노드만 실행한다: torch.autograd.grad

`torch.autograd.grad(loss, inputs)`는 `inputs`까지 가는 경로에 있는 노드만 실행한다. 엔진은 `GraphTask::exec_info_`에 노드별 실행 여부를 표시하고 나머지를 건너뛴다.

```python
w1 = torch.randn(3, requires_grad=True)
w2 = torch.randn(3, requires_grad=True)
h1 = (w1 * 2).sin()
h2 = (w2 * 3).cos()
loss = (h1 + h2).sum()
log = []
trace(loss.grad_fn, log)
g, = torch.autograd.grad(loss, w2)
print("grad(loss, w2) 실행:", " -> ".join(log))
print("w1.grad:", w1.grad, "| w2.grad:", w2.grad)
```

```text
grad(loss, w2) 실행: SumBackward0(seq=21) -> AddBackward0(seq=20) -> CosBackward0(seq=19) -> MulBackward0(seq=18)
w1.grad: None | w2.grad: None
```

`w1` 쪽 갈래(`SinBackward0`, `MulBackward0`)는 실행되지 않았다. `AccumulateGrad`도 실행되지 않아 `w2.grad`가 `None`으로 남는다. `torch.autograd.grad`는 gradient를 `.grad`에 쌓지 않고 반환값으로 돌려주기 때문이다.

### retain_graph: 저장 텐서를 언제 버리는가

기본 backward는 노드를 실행한 직후 그 노드의 저장 텐서를 해제한다(`Node::release_variables`). 순전파가 붙잡은 메모리를 backward 도중에 바로 돌려주기 위해서이다. 같은 그래프로 backward를 두 번 하려면 `retain_graph=True`를 준다. 다이아몬드 실험의 첫 backward가 `retain_graph=True`였으므로 이어서 한 번 더 할 수 있다. 아래 코드는 실제 스크립트에서 다이아몬드 실험 바로 뒤에 실행한 부분이다.

```python
loss.backward()   # 앞의 다이아몬드 그래프, 두 번째 backward
print("두 번째 backward 뒤 x.grad =", x.grad)
try:
    loss.backward()
except RuntimeError as e:
    print("세 번째:", str(e).splitlines()[0][:100], "...")
```

```text
두 번째 backward 뒤 x.grad = tensor([21.7463, 88.6687])
세 번째: Trying to backward through the graph a second time (or directly access saved tensors after they have ...
```

두 번째 backward는 `retain_graph` 없이 돌았으므로 그래프를 해제했다. `x.grad`는 `AccumulateGrad`가 두 번 더해 정확히 두 배가 되었다. 세 번째는 이미 해제된 저장 텐서를 꺼내려다 실패한다. `retain_graph=True`를 습관적으로 붙이면 그래프 참조가 사라질 때까지 저장 텐서가 남아 메모리를 차지한다. 여러 loss를 더해 한 번에 backward하는 쪽이 보통 더 낫다.

## 6. saved_tensors_hooks로 저장 텐서 엿보기

3장의 `_saved_*` 속성은 노드 하나씩 들여다보는 도구이다. 그래프 전체에서 저장되는 텐서를 모으려면 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`를 쓴다. 이 컨텍스트 안에서 노드가 텐서를 저장할 때마다 `pack_hook(tensor)`가 불리고 그 반환값이 텐서 대신 저장된다. backward에서 꺼낼 때 `unpack_hook`이 원래 텐서를 돌려준다. 여기서는 텐서를 그대로 돌려주면서 목록에만 모은다.

```python
def storage_key(t):
    return (t.untyped_storage().data_ptr(), t.device)

def run(name):
    model, shape = build(name)            # 모델 정의는 생략
    model = model.to("cuda").train()
    params = {storage_key(p) for p in model.parameters()}
    x = torch.randn(*shape, device="cuda")
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()

    packed = []
    def pack(t):
        packed.append(t)
        return t
    def unpack(t):
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = model(x)
    torch.cuda.synchronize()
    delta = torch.cuda.memory_allocated() - base - out.untyped_storage().nbytes()

    seen, act_bytes, par_bytes, raw = set(), 0, 0, 0
    for t in packed:
        raw += t.untyped_storage().nbytes()
        k = storage_key(t)
        if k in seen:
            continue
        seen.add(k)
        if k in params:
            par_bytes += t.untyped_storage().nbytes()
        elif k != storage_key(x) and k != storage_key(out):
            act_bytes += t.untyped_storage().nbytes()
    ...  # 결과를 dict로 모아 출력(생략)
```

한 텐서가 여러 노드에 저장될 수 있다(ReLU 출력은 `ReluBackward0`과 다음 `AddmmBackward0`이 같이 저장한다). 그래서 storage 주소로 중복을 지우고, 이미 메모리에 있던 파라미터와 입력 `x`, 바깥에서 들고 있는 출력 `out`을 뺐다. 이렇게 구한 "활성값 바이트"는 순전파가 backward용으로 새로 붙잡은 메모리와 같아야 한다. `memory_allocated` 증가량과 비교한다.

측정 조건은 다음과 같다. 다른 작업 없이 RTX 3060에서 FP32, 학습 모드로 돌렸다. 모델마다 한 번 워밍업한 뒤 두 번째 실행 값을 적었다.

- MLP: `Linear(2048, 2048)`+활성화 4층, 입력 `(256, 2048)`. 활성화만 `ReLU`, `ReLU(inplace=True)`, `GELU`로 바꿨다.
- `nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.1, batch_first=True)`, 입력 `(16, 256, 512)`.

```text
{"model": "MLP-ReLU", "n_pack": 11, "raw_MB": 64.0, "uniq_act_MB": 6.0, "param_MB": 48.0, "delta_MB": 6.0, "after_backward_MB": 72.03125}
{"model": "MLP-ReLU(inplace)", "n_pack": 11, "raw_MB": 64.0, "uniq_act_MB": 6.0, "param_MB": 48.0, "delta_MB": 6.0, "after_backward_MB": 72.03125}
{"model": "MLP-GELU", "n_pack": 11, "raw_MB": 64.0, "uniq_act_MB": 14.0, "param_MB": 48.0, "delta_MB": 14.0, "after_backward_MB": 80.03125}
{"model": "TransformerEncoderLayer", "n_pack": 28, "raw_MB": 205.19532775878906, "uniq_act_MB": 148.18751525878906, "param_MB": 9.0078125, "delta_MB": 148.1875, "after_backward_MB": 168.212890625}
```

| 모델 | pack 호출 수 | pack 텐서 합(중복 포함) | 저장 파라미터 | 저장 활성값(중복 제거) | `memory_allocated` 증가량 |
|---|---:|---:|---:|---:|---:|
| MLP-ReLU | 11 | 64.0 MB | 48.0 MB | 6.0 MB | 6.0 MB |
| MLP-ReLU(inplace) | 11 | 64.0 MB | 48.0 MB | 6.0 MB | 6.0 MB |
| MLP-GELU | 11 | 64.0 MB | 48.0 MB | 14.0 MB | 14.0 MB |
| TransformerEncoderLayer | 28 | 205.2 MB | 9.0 MB | 148.2 MB | 148.2 MB |

![저장 텐서 크기와 memory_allocated 증가량 비교](/assets/img/posts/pytorch-autograd-graph-internals/saved-bytes.webp)
_그림 2. 중복과 파라미터를 뺀 저장 활성값 합계가 순전파 뒤 `memory_allocated` 증가량과 네 모델 모두 MB 단위까지 같다. (출처: 직접 작성)_

`after_backward_MB`는 backward 뒤 증가량으로, 파라미터 gradient 등이 섞여 있어 표에서는 뺐다.

결과에서 읽을 수 있는 것은 다음과 같다.

- 저장 활성값 합계와 `memory_allocated` 증가량이 네 모델 모두 일치했다. 학습 모드 순전파가 늘리는 메모리는 대부분 노드가 붙잡은 저장 텐서이다. 순전파 중간 결과 가운데 저장되지 않은 것은 다음 연산이 끝나면 바로 해제된다.
- MLP-ReLU의 11번은 다음과 같이 맞아떨어진다. 첫 `AddmmBackward0`은 입력 `x` 하나만 저장한다. 입력에는 gradient가 필요 없으므로 `x`의 gradient 공식에 쓰이는 가중치는 저장하지 않는다. 나머지 세 `AddmmBackward0`은 입력과 가중치를 저장하고(6번), `ReluBackward0` 네 개가 출력을 저장한다(4번). 파라미터 48 MB는 가중치 16 MB × 3이다. 활성값 6 MB는 마지막 출력을 뺀 ReLU 출력 3개(2 MB × 3)이다.
- `GELU`는 입력을 저장하므로 `Linear` 출력(2 MB × 4)과 다음 `Linear`의 입력이 되는 GELU 출력(2 MB × 3)이 따로 남는다. ReLU보다 8 MB가 많다. 같은 구조라도 활성화 함수의 backward 공식에 따라 메모리가 달라진다.
- `ReLU(inplace=True)`는 이 측정에서 순전파가 붙잡는 메모리를 줄이지 못했다. 일반 `ReLU`에서도 `Linear` 출력은 저장되지 않아 ReLU 직후 해제되기 때문이다. in-place의 이득은 ReLU를 계산하는 순간 두 텐서가 동시에 존재하는 피크를 없애는 데 있다. 이 피크는 이 실험에서 재지 않았다.

저장 텐서를 CPU로 옮기는 `torch.autograd.graph.save_on_cpu`도 같은 `saved_tensors_hooks`의 서브클래스이다(`torch/autograd/graph.py`). pack에서 저장을 생략하고 unpack에서 다시 계산하면 gradient checkpointing이 된다. 이 방법은 [Gradient Checkpointing 글]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})에서 다룬다.

## 7. detach, no_grad, inference_mode

세 방법 모두 "그래프를 만들지 않는다"는 점은 같지만 적용 범위와 결과 텐서의 성질이 다르다.

- `t.detach()`는 텐서 하나를 그래프에서 떼어 낸다. 같은 storage와 같은 버전 카운터를 공유하는 새 텐서를 돌려준다.
- `torch.no_grad()`는 블록 안의 모든 연산에서 그래프 기록을 끈다. 결과는 일반 텐서이고 버전 카운터도 그대로 있다.
- `torch.inference_mode()`는 `no_grad`에 더해 결과 텐서를 inference 텐서로 표시한다. inference 텐서는 버전 카운터를 두지 않고 view도 추적하지 않는다. `c10/core/InferenceMode.h`의 노트는 이를 `ADInplaceOrView` dispatch key를 끄는 것으로 설명한다. 그 대가로 autograd에 다시 들어갈 수 없다.

```python
w = torch.randn(3, requires_grad=True)

d = (w * 2).detach()
with torch.no_grad():
    n = w * 2
with torch.inference_mode():
    i = w * 2
for name, t in [("detach", d), ("no_grad", n), ("inference_mode", i)]:
    print(f"{name:15s} requires_grad={t.requires_grad!s:5s} is_inference={t.is_inference()!s:5s}", end=" ")
    try:
        print(f"_version={t._version}")
    except RuntimeError as e:
        print("_version ->", str(e)[:70])

# detach는 버전 카운터를 공유한다
y = w.sigmoid()
y.detach().mul_(2)
try:
    y.sum().backward()
except RuntimeError as e:
    print("detach 뒤 in-place ->", str(e).split(": ", 1)[1][:80], "...")

# inference 텐서를 autograd에 넣으면
try:
    (w * i).sum().backward()
except RuntimeError as e:
    print("inference 텐서를 저장하려 하면 ->", str(e)[:100], "...")
print("clone() 뒤:", (w * i.clone()).sum().backward() is None, "ok")
```

```text
detach          requires_grad=False is_inference=False _version=0
no_grad         requires_grad=False is_inference=False _version=0
inference_mode  requires_grad=False is_inference=True  _version -> Inference tensors do not track version counter.
detach 뒤 in-place -> [torch.FloatTensor [3]], which is output 0 of SigmoidBackward0, is at version 1; ...
inference 텐서를 저장하려 하면 -> Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode  ...
clone() 뒤: True ok
```

`detach()`로 떼어 낸 텐서를 in-place로 바꿔도 원래 텐서의 저장값 검사에 걸린다. `detach()`는 그래프만 끊고 메모리와 버전 카운터는 공유하기 때문이다. 값을 바꿀 생각이면 `detach().clone()`을 쓴다. inference 텐서는 `_version`을 읽을 수조차 없다. `w * i`처럼 `MulBackward0`이 inference 텐서를 저장해야 하는 연산은 오류가 난다. `clone()`은 일반 텐서를 새로 만들므로 통과한다.

순전파 시간과 결과가 붙잡는 메모리도 비교했다. 조건은 `nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.0, batch_first=True)`, `eval()` 모드, 입력 `(16, 256, 512)` FP32, RTX 3060이다. 다른 작업 없이 함수마다 10번 워밍업한 뒤 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=2.0)`로 쟀다. 메모리는 출력 하나를 만든 뒤의 `memory_allocated` 증가량이다.

```text
fwd_grad    median=5.376 ms  IQR=0.079 ms  runs=38  출력이 붙잡은 메모리=112.2 MB
fwd_nograd  median=5.120 ms  IQR=0.066 ms  runs=40  출력이 붙잡은 메모리=8.0 MB
fwd_inf     median=5.149 ms  IQR=0.057 ms  runs=39  출력이 붙잡은 메모리=8.0 MB
```

| 모드 | 중앙값 | IQR | 출력이 붙잡은 메모리 |
|---|---:|---:|---:|
| grad 기록(기본) | 5.376 ms | 0.079 ms | 112.2 MB |
| `no_grad` | **5.120 ms** | 0.066 ms | **8.0 MB** |
| `inference_mode` | 5.149 ms | 0.057 ms | **8.0 MB** |

grad를 기록하면 출력 텐서가 그래프 전체를 붙잡아 112.2 MB가 남는다. 출력 자체(16×256×512×4 B = 8 MB)를 빼면 104 MB가 저장 텐서이다. `no_grad`와 `inference_mode`에서는 출력 8 MB만 남는다. 평가 루프에서 출력을 리스트에 모으면 grad 기록 모드에서는 반복마다 저장 텐서가 함께 쌓인다.

시간 차이(5.38 ms 대 5.12 ms)는 해석에 주의해야 한다. `TransformerEncoderLayer`는 학습 모드가 아니고 gradient가 필요 없을 때 fast path(`torch._transformer_encoder_layer_fwd`)로 간다(`torch/nn/modules/transformer.py`의 `why_not_sparsity_fast_path` 조건). 따라서 이 차이에는 그래프 기록 비용과 커널 경로 차이가 섞여 있다. `no_grad`와 `inference_mode`의 차이(0.03 ms)는 IQR 안이다. 공식 문서는 `inference_mode`가 버전 카운터와 view 추적을 생략해 더 빠를 수 있다고 설명한다. 그 이득은 작은 연산을 많이 부르는 CPU 오버헤드 위주 코드에서 드러나는 것으로 보인다. 큰 행렬곱이 시간을 차지하는 이 실험에서는 차이가 보이지 않았다.

## 8. 함정과 체크리스트

- in-place 오류 메시지의 `output N of XxxBackward0`은 바뀐 텐서를 저장한 노드이다. 그 노드를 만든 연산의 결과(또는 입력)를 나중에 in-place로 바꾼 코드를 찾는다. 위치가 안 보이면 `torch.autograd.detect_anomaly()`를 잠깐 켠다.
- `x += 1`, `x[mask] = 0`, `x.clamp_()`, `nn.ReLU(inplace=True)`, `F.dropout(..., inplace=True)` 모두 in-place이다. view나 `detach()`로 만든 텐서를 바꿔도 원래 텐서의 버전이 오른다.
- in-place는 저장되지 않는 텐서에만 안전하다. 어떤 값이 저장되는지는 `grad_fn`의 `_saved_*` 속성이나 `tools/autograd/derivatives.yaml`로 확인한다.
- non-leaf의 `.grad`는 `None`이다. 중간 gradient가 필요하면 `retain_grad()`나 텐서 hook을 쓴다([Hook 글]({% post_url 2025-04-28-pytorch-hooks-grad-cam %})).
- "Trying to backward through the graph a second time"은 저장 텐서가 이미 해제되었다는 뜻이다. 루프 밖에서 만든 텐서가 이전 반복의 그래프에 이어져 있지 않은지 먼저 본다(예: RNN hidden state를 `detach()`하지 않은 경우).
- `retain_graph=True`는 그래프의 저장 텐서를 계속 붙잡는다. 꼭 필요할 때만 쓴다.
- 평가·추론 코드는 `torch.inference_mode()`로 감싼다. 그 결과 텐서를 학습 그래프에 다시 넣어야 하면 `no_grad`를 쓰거나 `clone()`한다.

## 9. 정리

- 순전파는 `grad_fn` 노드를 잇는 backward 그래프를 만든다. `next_functions`를 따라가면 그래프 전체를 파이썬에서 꺼낼 수 있고, leaf 파라미터는 `AccumulateGrad` 노드로 끝난다.
- 노드는 backward 공식에 필요한 텐서를 복사 없이 참조로 저장한다. 저장 시점의 버전을 기록했다가 backward에서 비교해 다르면 in-place 오류를 낸다.
- backward 엔진은 의존성 카운트가 0이 된 노드를 우선순위 큐에서 `sequence_nr`이 큰 순서로 꺼내 실행한다. 실행한 노드의 저장 텐서는 바로 해제한다.
- 학습 모드 순전파가 늘리는 메모리는 저장 텐서 합계와 같았다. 그 크기는 `saved_tensors_hooks`로 직접 잴 수 있다.

다음 글은 이 그래프에 노드를 직접 추가하는 [torch.autograd.Function으로 커스텀 forward/backward]({% post_url 2025-04-24-pytorch-custom-autograd-function %})이다. `ctx.save_for_backward`가 이 글의 `SavedVariable`을 만들고, `ctx.mark_dirty`가 버전 카운터 검사를 다룬다.

## 참고 자료

- PyTorch 문서, [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) (saved tensors, in-place 연산, grad mode와 inference mode)
- PyTorch 튜토리얼, [Hooks for autograd saved tensors](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html)
- PyTorch 문서, [torch.autograd.graph](https://docs.pytorch.org/docs/stable/autograd.html#autograd-graph) (`Node`, `saved_tensors_hooks`, `save_on_cpu`)
- PyTorch 문서, [inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)
- PyTorch 소스, [torch/csrc/autograd/engine.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/engine.cpp) (`Engine::execute`, `compute_dependencies`, `evaluate_function`)
- PyTorch 소스, [torch/csrc/autograd/engine.h](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/engine.h) (`NodeTask`, `ReadyQueue::CompareNodeTaskTime`)
- PyTorch 소스, [torch/csrc/autograd/function.h](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/function.h) (`Node`, `sequence_nr`, `next_edges`)
- PyTorch 소스, [torch/csrc/autograd/graph_task.h](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/graph_task.h) (`dependencies_`, `exec_info_`)
- PyTorch 소스, [torch/csrc/autograd/saved_variable.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/saved_variable.cpp) (`SavedVariable::unpack`, in-place 오류 메시지)
- PyTorch 소스, [c10/core/TensorImpl.h](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h) (`VariableVersion`)
- PyTorch 소스, [tools/autograd/derivatives.yaml](https://github.com/pytorch/pytorch/blob/main/tools/autograd/derivatives.yaml) (연산별 backward 공식과 저장 값)
- PyTorch 소스, [torch/autograd/graph.py](https://github.com/pytorch/pytorch/blob/main/torch/autograd/graph.py) (`saved_tensors_hooks`, `_engine_run_backward`)
