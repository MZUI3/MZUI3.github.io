---
title: "[PyTorch] PyTorch Dispatcher 구조: dispatch key로 연산이 분기되는 방식"
date: 2026-06-17 22:00:00 +0900
last_modified_at: 2026-07-31 22:54:00 +0900
categories: [PyTorch, Custom Ops]
tags: [pytorch, dispatcher, dispatch-key, autograd, autocast, torch-dispatch, tensor-subclass, flop-counter]
description: "torch.add 한 줄이 Autograd·Autocast·vmap·CPU/CUDA 커널을 어떤 순서로 거치는지 dispatch key set 계산식과 실제 출력으로 따라간다. TorchDispatchMode로 aten 호출을 가로채 연산 카운터와 FLOP 카운터를 만들고, 디스패치 오버헤드를 잰다."
math: true
---

> - **먼저 읽을 글**: [계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}), [AMP 내부 동작: autocast와 GradScaler]({% post_url 2026-01-13-pytorch-amp-gradscaler %})
> - **다루는 API**: `torch.ops.aten`, `torch._C._dispatch_keys`, `torch._C._dispatch_dump_table`, `TorchDispatchMode`, `TorchFunctionMode`, `torch.library.Library`, `FlopCounterMode`
{: .prompt-tip }

> `torch.add(a, b)`는 텐서가 CPU에 있으면 CPU 커널을, GPU에 있으면 CUDA 커널을 부른다. `requires_grad=True`이면 그래프가 생기고, `autocast` 안에서는 행렬곱 입력이 FP16으로 바뀌며, `vmap` 안에서는 배치 규칙이 끼어든다. 파이썬 쪽 `torch.add`에는 `if device == "cuda"` 같은 분기가 하나도 없다. 이 분기를 모두 맡는 것이 C++ 쪽 Dispatcher이다.

이 글은 PyTorch 2.11 기준으로 Dispatcher가 연산을 고르는 규칙을 소스와 실제 출력으로 확인한다. 순서는 연산 등록(스키마), 텐서가 가진 dispatch key, 키 집합 계산식, Autograd에서 백엔드로 내려가는 재디스패치 흐름, 파이썬에서 가로채는 두 수준(`__torch_function__`, `__torch_dispatch__`), 그리고 그 응용이다.

## 1. 연산자는 스키마로 등록된다

ATen의 모든 연산은 `aten/src/ATen/native/native_functions.yaml` 한 파일에 선언된다. 설치된 패키지에도 같은 파일이 `torchgen/packaged/ATen/native/native_functions.yaml`로 들어 있다. `add.Tensor` 항목은 다음과 같다(설치본 554행).

```yaml
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: add.out
  variants: function, method
  dispatch:
    SparseCPU, SparseCUDA, SparseMPS, SparseMeta: add_sparse
    SparseCsrCPU, SparseCsrCUDA, SparseCsrMeta: add_sparse_csr
    MkldnnCPU: mkldnn_add
    ZeroTensor: add_zerotensor
    NestedTensorCPU, NestedTensorHPU, NestedTensorCUDA: NestedTensor_add_Tensor
  tags: [core, pointwise]
```

`func:` 줄이 **연산자 스키마(operator schema)**이다. 이름(`add`), overload 이름(`Tensor`), 인자 타입, 반환 타입을 담는다. `dispatch:` 아래는 "이 키에서는 이 C++ 함수를 쓴다"는 표이다. CPU·CUDA가 없는 이유는 `structured_delegate: add.out` 때문이다. dense CPU/CUDA 구현은 `add.out`의 structured kernel 하나에서 생성된다. 빌드 때 torchgen이 이 yaml을 읽어 `RegisterCPU_0.cpp`, `RegisterCUDA_0.cpp` 같은 등록 코드를 만든다.

파이썬에서는 `torch.ops.aten`이 이 스키마를 그대로 보여 준다.

```python
import torch
op = torch.ops.aten.add.Tensor
print(op._schema)
print(torch.ops.aten.add.overloads())
print(torch.ops.aten.add_.Tensor._schema)
```

```text
aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
['Tensor', 'Scalar', 'out', 'Scalar_out', 't', 'str', 'int', 'complex', 'float', 'int_complex', 'complex_int', 'float_complex', 'complex_float', 'int_float', 'float_int', 'default']
aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)
```

`aten::add` 하나에 overload가 16개 있다. Dispatcher가 다루는 단위는 overload까지 정해진 `aten::add.Tensor`이다. in-place 버전 `add_`의 스키마에는 `Tensor(a!)`가 붙는다. `a!`는 "별칭 집합 a에 속하고 쓰기가 일어난다"는 뜻이다. 이 주석은 functionalization과 torch.compile이 mutation을 추적하는 근거가 된다.

### 등록된 커널 표

Dispatcher는 연산자마다 `OperatorEntry`(`ATen/core/dispatch/OperatorEntry.h`)를 하나 두고, dispatch key마다 커널 하나를 가리키는 표를 들고 있다. `torch._C._dispatch_dump_table`은 이 계산된 표를 문자열로 돌려준다. 빌드 경로 접두어를 지우고 주요 키만 남겼다.

```python
t = torch._C._dispatch_dump_table("aten::add.Tensor")
keep = ("CPU:", "CUDA:", "AutogradCPU:", "AutogradCUDA:", "ADInplaceOrView:", "AutocastCPU:", "AutocastCUDA:",
        "BackendSelect:", "Python:", "Functionalize:", "FuncTorchBatched:", "Conjugate:", "Meta:", "Undefined:")
for line in t.splitlines():
    if line.startswith(keep):
        print(line.replace("C:\\actions-runner\\_work\\pytorch\\pytorch\\pytorch\\", "")
                  .replace("D:\\pytorch-blog-lab\\.venv\\Lib\\site-packages\\", ""))
print("--- aten::mm.default ---")
for line in torch._C._dispatch_dump_table("aten::mm").splitlines():
    if line.startswith(("AutocastCUDA:", "AutocastCPU:")):
        print(line.replace("C:\\actions-runner\\_work\\pytorch\\pytorch\\pytorch\\", ""))
```

```text
Undefined: registered at build\aten\src\ATen\RegisterCompositeExplicitAutogradNonFunctional_0.cpp:1373 [default backend kernel]
CPU: registered at build\aten\src\ATen\RegisterCPU_0.cpp:1310 [kernel]
CUDA: registered at build\aten\src\ATen\RegisterCUDA_0.cpp:2439 [kernel]
Meta: registered at torch\_meta_registrations.py:53 [kernel]
BackendSelect: fallthrough registered at aten\src\ATen\core\BackendSelectFallbackKernel.cpp:3 [backend fallback]
Python: registered at aten\src\ATen\core\PythonFallbackKernel.cpp:198 [backend fallback]
Functionalize: registered at aten\src\ATen\FunctionalizeFallbackKernel.cpp:384 [backend fallback]
Conjugate: registered at aten\src\ATen\ConjugateFallback.cpp:17 [backend fallback]
ADInplaceOrView: fallthrough registered at aten\src\ATen\core\VariableFallbackKernel.cpp:103 [backend fallback]
AutogradCPU: registered at torch\csrc\autograd\generated\VariableType_2.cpp:20416 [autograd kernel]
AutogradCUDA: registered at torch\csrc\autograd\generated\VariableType_2.cpp:20416 [autograd kernel]
AutocastCPU: fallthrough registered at aten\src\ATen\autocast_mode.cpp:336 [backend fallback]
AutocastCUDA: fallthrough registered at aten\src\ATen\autocast_mode.cpp:177 [backend fallback]
FuncTorchBatched: registered at aten\src\ATen\functorch\BatchRulesBinaryOps.cpp:353 [kernel]
--- aten::mm.default ---
AutocastCPU: registered at aten\src\ATen\autocast_mode.cpp:341 [kernel]
AutocastCUDA: registered at aten\src\ATen\autocast_mode.cpp:181 [kernel]
```

표의 대괄호가 커널의 출처를 나타낸다.

| 표시 | 뜻 | 예 |
|---|---|---|
| `[kernel]` | 이 연산자·이 키에 직접 등록된 커널 | `CPU`, `CUDA`, `FuncTorchBatched` |
| `[autograd kernel]` | `Autograd` alias 키 하나에 등록해 모든 `Autograd<백엔드>`로 펼친 커널 | `AutogradCPU`, `AutogradCUDA` |
| `[backend fallback]` | 연산자와 무관하게 키 전체에 등록한 공통 커널 | `Python`, `Functionalize`, `Conjugate` |
| `fallthrough` | "이 키에서는 할 일이 없다. 다음 키로 넘긴다"는 표시 | `ADInplaceOrView`, `Autocast*`(add의 경우) |
| `[default backend kernel]` | `CompositeExplicitAutograd*` 등록을 백엔드 키 자리에 채운 것 | `Undefined` |

`add`는 autocast 목록에 없는 연산이라 `AutocastCUDA`가 fallthrough이다. `mm`은 `autocast_mode.cpp`에 실제 커널이 있다. 이 커널이 입력을 FP16으로 바꾼 뒤 아래 키로 넘긴다. 커널 목록 전체(`_dispatch_dump`)에는 `SparseCPU`, `MkldnnCPU`, `ZeroTensor`, `NestedTensorCUDA` 등 위 yaml의 `dispatch:` 항목이 모두 등록돼 있다. `Meta` 줄이 `torch\_meta_registrations.py`를 가리키는 것도 보인다. 파이썬으로 등록한 meta 커널이 C++ 생성 커널을 덮어쓴 것이다(`Meta (inactive)` 줄이 C++ 쪽).

## 2. 텐서는 dispatch key 집합을 들고 다닌다

어떤 키의 커널을 부를지는 입력 텐서가 정한다. 모든 `TensorImpl`은 `key_set_`이라는 **dispatch key set**을 가진다. 64비트 비트셋이고, 정의는 `c10/core/DispatchKeySet.h`에 있다. `torch._C._dispatch_keys`로 꺼내 볼 수 있다.

```python
C = torch._C
a = torch.randn(3)
g = torch.randn(3, device="cuda")
print("cpu       :", C._dispatch_keys(a))
print("cuda      :", C._dispatch_keys(g))
print("meta      :", C._dispatch_keys(torch.empty(3, device="meta")))
print("sparse    :", C._dispatch_keys(torch.eye(3).to_sparse()))
print("complex.conj():", C._dispatch_keys(torch.randn(3, dtype=torch.cfloat).conj()))
with torch.inference_mode():
    it = torch.randn(3)
print("inference :", C._dispatch_keys(it))
```

```text
cpu       : DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
cuda      : DispatchKeySet(CUDA, ADInplaceOrView, AutogradCUDA, AutocastCUDA)
meta      : DispatchKeySet(Meta, ADInplaceOrView, AutogradMeta)
sparse    : DispatchKeySet(SparseCPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
complex.conj(): DispatchKeySet(CPU, Conjugate, ADInplaceOrView, AutogradCPU, AutocastCPU)
inference : DispatchKeySet(CPU, AutocastCPU)
```

출력에서 네 가지가 보인다.

- 일반 텐서는 `requires_grad`와 관계없이 `AutogradCPU`를 갖는다. `requires_grad=True`로 바꿔도 출력이 같았다(`explore.py`). 기울기가 필요한지는 키가 아니라 autograd 커널 안에서 확인한다.
- `conj()`는 값을 복사하지 않고 `Conjugate` 키만 붙인다. 이 키의 fallback(`ConjugateFallback.cpp`)이 나중에 실제 켤레를 계산한다.
- sparse 텐서는 백엔드 키가 `SparseCPU`로 바뀐다. autograd·autocast 키는 같다.
- `inference_mode`에서 만든 텐서는 `ADInplaceOrView`와 `Autograd` 키가 아예 없다. 버전 카운터와 view 추적을 하지 않는 inference tensor이다.

### 키의 우선순위

키 이름은 `c10/core/DispatchKey.h`의 `enum class DispatchKey`에 정의된다. 이 enum에서 뒤에 있는 키일수록 우선순위가 높다. Dispatcher는 계산된 집합에서 가장 높은 비트의 키를 고른다(`DispatchKeySet::highestPriorityTypeId`). PyTorch 2.x는 키를 두 축으로 나눈다. `CPU`, `CUDA` 같은 backend component 비트와 `Dense`, `Sparse`, `AutogradFunctionality` 같은 functionality 비트이다. `AutogradCUDA`는 `AutogradFunctionality` 비트와 `CUDA` 백엔드 비트를 함께 켠 runtime key이다. 이 구조 덕분에 백엔드 수 × 기능 수만큼 비트를 쓰지 않는다.

![dispatch key 우선순위](/assets/img/posts/pytorch-dispatcher/dispatch-key-ladder.webp)
_그림 1. 주요 functionality 키의 우선순위와 계산식. 주황색은 requires_grad CUDA 텐서에 torch.add를 부를 때 실제로 커널이 실행되는 키이다. (출처: c10/core/DispatchKey.h를 바탕으로 직접 작성)_

### 키 집합 계산식

입력 텐서가 여러 개면 키를 어떻게 합칠까. `ATen/core/dispatch/DispatchKeyExtractor.h`의 `computeDispatchKeySet`(47행)이 답이다.

```cpp
return (((ks | local.included_) - local.excluded_) & key_mask);
```

- `ks`: 스키마에서 Tensor 인자들의 `key_set()` 합집합이다. CPU 텐서와 CUDA 텐서를 섞으면 두 백엔드 비트가 모두 켜진다.
- `local.included_`, `local.excluded_`: 스레드 로컬(thread-local, TLS) include·exclude 집합이다. 컨텍스트 매니저는 텐서를 건드리지 않고 이 두 집합만 바꾼다.
- `key_mask`: 이 연산자에서 fallthrough가 아닌 키만 남기는 마스크이다(`nonFallthroughKeys_`).

TLS 집합을 컨텍스트마다 찍어 보면 각 기능이 어느 집합을 건드리는지 드러난다.

```python
def tls():
    inc = C._dispatch_tls_local_include_set()
    exc = C._dispatch_tls_local_exclude_set()
    return f"include={inc}\n    exclude={exc}"

print("기본         :", tls())
with torch.no_grad():
    print("no_grad      :", tls(), "| grad_enabled =", torch.is_grad_enabled())
with torch.inference_mode():
    print("inference    :", tls())
with torch.autocast("cuda", dtype=torch.float16):
    print("autocast     :", tls())

def f(x):
    print("vmap 안 x 키 :", C._dispatch_keys(x))
    print("vmap 안 TLS  :", tls())
    return x * 2
vmap(f)(torch.randn(4, 3))
```

```text
기본         : include=DispatchKeySet(BackendSelect, ADInplaceOrView)
    exclude=DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastCUDA, AutocastPrivateUse1)
no_grad      : include=DispatchKeySet(BackendSelect, ADInplaceOrView)
    exclude=DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastCUDA, AutocastPrivateUse1) | grad_enabled = False
inference    : include=DispatchKeySet(BackendSelect)
    exclude=DispatchKeySet(AutogradOther, AutogradNestedTensor, AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastCUDA, AutocastPrivateUse1)
autocast     : include=DispatchKeySet(BackendSelect, ADInplaceOrView)
    exclude=DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastPrivateUse1)
vmap 안 x 키 : DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU, FuncTorchBatched)
vmap 안 TLS  : include=DispatchKeySet(BackendSelect, FuncTorchDynamicLayerBackMode, ADInplaceOrView, FuncTorchDynamicLayerFrontMode)
    exclude=DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastCUDA, AutocastPrivateUse1)
```

기능마다 쓰는 방법이 다르다.

| 기능 | TLS 변화 | 텐서 변화 | 근거 |
|---|---|---|---|
| 기본 상태 | exclude에 모든 `Autocast*` | 텐서마다 `Autocast<백엔드>` 키가 있다 | 위 출력 |
| `torch.autocast("cuda")` | exclude에서 `AutocastCUDA`만 뺀다 | 없음 | 위 출력 |
| `torch.no_grad()` | **변화 없음** | 없음 | `GradMode` 플래그만 끈다 |
| `torch.inference_mode()` | include에서 `ADInplaceOrView` 제거, exclude에 autograd 키 추가 | 새로 만든 텐서에 autograd 키 없음 | `c10/core/InferenceMode.h` 65~70행 |
| `vmap` | include에 `FuncTorchDynamicLayer{Front,Back}Mode` | 래핑된 텐서에 `FuncTorchBatched` | 위 출력 |

autocast는 "모든 텐서가 키를 갖고, 평소에는 TLS가 막아 둔다"는 방식이다. 컨텍스트에 들어가면 막아 둔 것을 푼다. `inference_mode`의 exclude 출력에는 `AutogradOther, AutogradNestedTensor`만 찍혔다. exclude 집합에는 백엔드 비트가 없어서 `AutogradCPU` 같은 runtime key로 출력되지 않기 때문이다. `C._dispatch_tls_is_dispatch_key_excluded(DispatchKey.AutogradFunctionality)`로 물으면 `True`가 나온다(`table.py`). 반대로 `AutogradCPU`로 물으면 `False`이다. functionality 비트를 빼면 그 functionality의 모든 백엔드 키가 함께 빠진다.

`no_grad`가 TLS를 바꾸지 않는다는 점은 비용과 직결된다. `no_grad` 안에서도 Dispatcher는 `AutogradCPU` 커널을 부른다. 그 커널이 `GradMode::is_enabled()`를 보고 그래프 기록을 건너뛸 뿐이다. `inference_mode`는 Autograd 키 자체를 키 집합에서 지운다. 6장에서 두 경로의 비용을 잰다.

## 3. Autograd 커널에서 백엔드 커널로: 재디스패치

requires_grad CUDA 텐서 두 개에 `torch.add`를 부르면 계산식은 다음과 같다.

- `ks` = {CUDA, ADInplaceOrView, AutogradCUDA, AutocastCUDA}
- TLS 기본값을 적용하면 `AutocastCUDA`가 빠진다.
- 가장 높은 키는 `AutogradCUDA`이다.

`AutogradCUDA` 자리에는 `torch/csrc/autograd/generated/VariableType_2.cpp`의 생성 커널이 있다(위 표). 이 커널은 `AddBackward0` 노드를 만든 다음 두 가지를 하고 실제 연산을 다시 부른다. 하나는 `at::AutoDispatchBelowADInplaceOrView` 가드(`ATen/core/LegacyTypeDispatch.h` 105행)로 TLS exclude에 autograd 키와 `ADInplaceOrView`를 넣는 것이다. 다른 하나는 `at::redispatch::add(ks & c10::after_autograd_keyset, ...)`로 키 집합에서 Autograd 이상을 잘라 내는 것이다. `after_autograd_keyset`은 `DispatchKeySet.h` 732행에 정의된 "AutogradOther보다 아래 키 전부"이다. `Dispatcher::redispatch`는 받은 키 집합을 그대로 쓴다(`Dispatcher.h` 191~197행 주석). 남은 키 가운데 `ADInplaceOrView`는 fallthrough이므로 `CUDA` 커널이 실행된다. 결과가 돌아오면 autograd 커널이 결과 텐서에 `AddBackward0`을 연결한다.

![Autograd에서 CUDA로의 재디스패치](/assets/img/posts/pytorch-dispatcher/autograd-redispatch.webp)
_그림 2. AutogradCUDA 커널이 TLS 가드와 키 마스크로 자기 아래 키만 남겨 다시 디스패치한다. (출처: PyTorch 소스 VariableType 생성 코드 구조를 바탕으로 직접 작성)_

TLS 가드가 따로 필요한 이유는 백엔드 커널이 다른 ATen 연산을 내부에서 부를 수 있기 때문이다. 그 내부 호출은 `redispatch`가 아니라 일반 `call`로 키를 처음부터 계산한다. 이때 TLS exclude가 없으면 내부 연산마다 autograd가 다시 그래프를 기록한다.

이 흐름을 파이썬으로 재현해 본다. `torch.library.Library`로 연산자 `demo::add2`를 정의하고, `AutogradCPU` 키와 `CPU` 키에 파이썬 커널을 따로 등록한다. autograd 커널은 생성 코드처럼 가드를 걸고 같은 연산을 다시 부른다.

```python
C = torch._C
K = C.DispatchKey
def excluded(*names):
    return [n for n in names if C._dispatch_tls_is_dispatch_key_excluded(getattr(K, n))]

lib = torch.library.Library("demo", "DEF")
lib.define("add2(Tensor a, Tensor b) -> Tensor")

def autograd_kernel(a, b):
    print("1) AutogradCPU 커널  | 제외된 키:", excluded("AutogradFunctionality", "ADInplaceOrView"))
    with C._AutoDispatchBelowADInplaceOrView():      # 생성된 VariableType 코드가 하는 일
        out = torch.ops.demo.add2(a, b)               # 같은 연산을 다시 디스패치
    print("3) AutogradCPU 복귀  | 생성된 커널이면 여기서 grad_fn을 붙인다")
    return out

def cpu_kernel(a, b):
    print("2) CPU 커널          | 제외된 키:", excluded("AutogradFunctionality", "ADInplaceOrView"))
    return a + b

lib.impl("add2", autograd_kernel, "AutogradCPU")
lib.impl("add2", cpu_kernel, "CPU")

a = torch.randn(3, requires_grad=True)
b = torch.randn(3)
print("입력 키:", C._dispatch_keys(a) | C._dispatch_keys(b))
y = torch.ops.demo.add2(a, b)
print("y.grad_fn:", y.grad_fn)
```

```text
입력 키: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
1) AutogradCPU 커널  | 제외된 키: []
2) CPU 커널          | 제외된 키: ['AutogradFunctionality', 'ADInplaceOrView']
3) AutogradCPU 복귀  | 생성된 커널이면 여기서 grad_fn을 붙인다
y.grad_fn: None
```

1)에서 2)로 내려갈 때 TLS exclude에 autograd 키가 들어갔다. 그래서 같은 `demo::add2`를 다시 불러도 `AutogradCPU`를 건너뛰고 `CPU` 커널에 도착한다. 이 예제의 autograd 커널은 그래프를 만들지 않으므로 `y.grad_fn`은 `None`이다. 실제 사용자 연산에서 이 부분을 대신해 주는 것이 `torch.library.register_autograd`이다. 커스텀 연산 등록은 [torch.library 커스텀 op]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})에서 다룬다.

## 4. 파이썬에서 가로채는 두 수준

PyTorch는 파이썬 코드가 연산을 가로챌 지점을 두 곳 연다.

- `__torch_function__`: Dispatcher에 들어가기 **전**, 파이썬 API 수준에서 부른다. `torch.nn.functional.linear`, `Tensor.sum` 같은 공개 함수가 그대로 보인다. `torch/overrides.py`가 구현하고, 모드 버전은 `TorchFunctionMode`이다.
- `__torch_dispatch__`: Dispatcher **안**, `Python` 키 자리에서 부른다. 그림 1에서 `Python`은 Autograd·Autocast보다 아래에 있다. 따라서 autograd가 처리를 마친 뒤의 aten 연산만 보인다. 모드 버전은 `torch.utils._python_dispatch.TorchDispatchMode`이다.

같은 MLP의 forward·backward를 두 모드로 찍어 비교한다.

```python
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

class FuncLog(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__qualname__", None) or getattr(func, "__name__", str(func))
        print("  F:", name)
        return func(*args, **(kwargs or {}))

class DispLog(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print("  D:", func)
        return func(*args, **(kwargs or {}))

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
x = torch.randn(2, 4)
with FuncLog():
    loss = model(x).sum()
with DispLog():
    loss = model(x).sum()
with DispLog():
    loss.backward()
```

```text
[__torch_function__ 수준: forward]
  F: linear
  F: relu
  F: linear
  F: TensorBase.sum
[__torch_dispatch__ 수준: forward]
  D: aten.t.default
  D: aten.addmm.default
  D: aten.relu.default
  D: aten.detach.default
  D: aten.t.default
  D: aten.addmm.default
  D: aten.sum.default
[__torch_dispatch__ 수준: backward]
  D: aten.ones_like.default
  D: aten.expand.default
  D: aten.t.default
  D: aten.mm.default
  D: aten.t.default
  D: aten.mm.default
  D: aten.t.default
  D: aten.sum.dim_IntList
  D: aten.view.default
  D: aten.detach.default
  D: aten.t.default
  D: aten.detach.default
  D: aten.detach.default
  D: aten.threshold_backward.default
  D: aten.t.default
  D: aten.mm.default
  D: aten.t.default
  D: aten.sum.dim_IntList
  D: aten.view.default
  D: aten.detach.default
  D: aten.t.default
  D: aten.detach.default
```

두 로그의 차이는 다음과 같다.

- `linear`는 `CompositeImplicitAutograd` 연산이라 Dispatcher 안에서 `t`와 `addmm`으로 분해된다. `__torch_function__`은 분해 전 이름을, `__torch_dispatch__`는 분해 후 aten 연산을 본다.
- forward의 `relu` 다음 `aten.detach`는 autograd가 `threshold_backward`에 쓰려고 relu 출력을 저장하면서 생긴 호출이다. 저장 방식은 [계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})에서 다뤘다.
- backward는 파이썬 함수 호출이 아니라 C++ autograd 엔진이 돌린다. 그래서 `__torch_function__`으로는 잡히지 않고, `__torch_dispatch__`로는 기울기 계산 연산(`mm`, `threshold_backward`)과 `AccumulateGrad`의 `detach`까지 모두 잡힌다.

`TorchDispatchMode` 안에서 TLS를 보면 Autograd 아래라는 사실이 숫자로도 확인된다(`trace.py` 뒷부분).

```python
class Peek(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print(f"{str(func):22s} 제외된 키: {excluded('AutogradFunctionality', 'ADInplaceOrView')}")
        return func(*args, **(kwargs or {}))
with Peek():
    torch.add(a, b)
```

```text
aten.add.Tensor        제외된 키: ['AutogradFunctionality', 'ADInplaceOrView']
```

### autocast는 Python 키보다 위에 있다

autocast 키도 Python 키보다 높다. 그러므로 `TorchDispatchMode`는 autocast가 dtype을 바꾼 뒤의 호출을 본다. CUDA `nn.Linear`를 FP16 autocast 안에서 부르고 입력 dtype을 찍었다(`apps.py`).

```python
class DispLog(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        dts = [a.dtype for a in args if isinstance(a, torch.Tensor)]
        print(f"  {str(func):28s} 입력 dtype={dts}")
        return func(*args, **(kwargs or {}))
lin = nn.Linear(16, 16).cuda()
x = torch.randn(4, 16, device="cuda")
with torch.autocast("cuda", dtype=torch.float16), DispLog():
    y = lin(x)
print("  출력 dtype:", y.dtype)
```

```text
[autocast(fp16) 안의 nn.Linear]
  aten._to_copy.default        입력 dtype=[torch.float32]
  aten._to_copy.default        입력 dtype=[torch.float32]
  aten._to_copy.default        입력 dtype=[torch.float32]
  aten.t.default               입력 dtype=[torch.float16]
  aten.addmm.default           입력 dtype=[torch.float16, torch.float16, torch.float16]
  출력 dtype: torch.float16
```

`_to_copy` 세 번은 입력·weight·bias를 FP16으로 바꾸는 호출이다. `linear`가 `CompositeImplicitAutograd`인데도 변환이 `t`보다 먼저 나온다. `_dispatch_dump_table("aten::linear")`을 보면 `CPU`·`AutogradCPU` 자리는 `RegisterCompositeImplicitAutograd_0.cpp`의 `[math kernel]`이지만 `AutocastCUDA`에는 `autocast_mode.cpp`의 `[kernel]`이 있다(`linear_ac.py`). autocast가 분해 전에 변환하는 것이다. autocast 목록과 캐스팅 정책은 [AMP 내부 동작]({% post_url 2026-01-13-pytorch-amp-gradscaler %})에서 다룬다.

| 비교 | `__torch_function__` | `__torch_dispatch__` |
|---|---|---|
| 호출 위치 | Dispatcher 진입 전(파이썬 API) | Dispatcher 안 `Python` 키 |
| 보이는 연산 | 공개 함수(`linear`, `Tensor.sum`) | 분해·autocast 이후 aten overload |
| autograd | 아직 처리 전 | 이미 처리됨(키 제외) |
| backward 연산 | 보이지 않음 | 모두 보임 |
| 주요 사용처 | API 재정의, 추적 도구 | FakeTensor, FunctionalTensor, FLOP 카운터, 텐서 서브클래스 |

## 5. 응용: 연산 카운터, FLOP 카운터, 텐서 서브클래스

### aten 연산 카운터

`__torch_dispatch__`의 `func`는 `OpOverload` 객체이다. `func.overloadpacket`으로 overload를 묶어 세면 연산 통계가 된다.

```python
class OpCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.c = Counter()
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.c[str(func.overloadpacket)] += 1
        return func(*args, **(kwargs or {}))
model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))
inp = torch.randn(8, 3, 32, 32)
with OpCounter() as oc:
    model(inp).sum().backward()
print("\n[forward+backward aten 연산 수]", sum(oc.c.values()), "회")
for k, v in oc.c.most_common(8):
    print(f"  {k:40s} {v}")
```

```text
[forward+backward aten 연산 수] 34 회
  aten.detach                              8
  aten.t                                   5
  aten.view                                3
  aten.sum                                 2
  aten.expand                              2
  aten.mm                                  2
  aten.convolution                         1
  aten.add_                                1
```

모델 레이어는 6개인데 aten 호출은 34회이다. 가장 많은 것은 `detach` 8회이다. 저장 텐서와 `AccumulateGrad`에서 나온다. `add_` 1회는 BatchNorm의 `num_batches_tracked.add_(1)`이다(`torch/nn/modules/batchnorm.py`).

### FlopCounterMode

`torch.utils.flop_counter.FlopCounterMode`는 같은 방식으로 만든 공식 도구이다. 연산별 FLOP 공식을 `flop_registry`에 등록해 두고 `__torch_dispatch__`에서 shape만 보고 더한다.

```python
model.zero_grad()
with FlopCounterMode(display=False) as fc:
    model(inp).sum().backward()
print("\n[FlopCounterMode] 총 FLOP:", fc.get_total_flops())
for mod, d in fc.get_flop_counts().items():
    if mod == "Global":
        for op, n in d.items():
            print(f"  {str(op):40s} {n}")
N, Ci, Co, H, W, k = 8, 3, 16, 32, 32, 3
print("  손 계산 conv forward:", 2*N*Co*H*W*Ci*k*k)
```

```text
[FlopCounterMode] 총 FLOP: 14163456
  aten.convolution                         7077888
  aten.addmm                               2560
  aten.mm                                  5120
  aten.convolution_backward                7077888
  손 계산 conv forward: 7077888
```

conv forward는 손 계산 $$2NC_{out}HWC_{in}k^2 = 7{,}077{,}888$$과 같다. `convolution_backward`가 forward와 같은 값인 이유는 입력 `inp`가 `requires_grad=False`라 weight 기울기만 계산하기 때문이다. 입력 기울기까지 구하면 두 배가 된다. `mm` 5120은 마지막 Linear의 weight 기울기(2560)와 입력 기울기(2560)의 합이다. 카운터가 aten 수준에서 세므로 BatchNorm·ReLU처럼 공식이 없는 연산은 0으로 빠진다.

### 텐서 서브클래스 맛보기

`__torch_dispatch__`를 클래스 메서드로 두면 텐서 서브클래스가 된다. `_make_wrapper_subclass`는 저장소 없이 메타데이터만 가진 바깥 텐서를 만들고, 실제 데이터는 속성으로 들고 있게 한다. int8 값과 scale을 들고 있다가 연산할 때만 풀어 쓰는 텐서를 만들었다.

```python
class ScaledTensor(torch.Tensor):
    """값을 int8 + scale로 들고 있다가 연산할 때만 풀어 쓰는 래퍼 서브클래스"""
    @staticmethod
    def __new__(cls, q, scale):
        return torch.Tensor._make_wrapper_subclass(cls, q.shape, dtype=torch.float32, device=q.device)
    def __init__(self, q, scale):
        self.q, self.scale = q, scale
    def __repr__(self):
        return f"ScaledTensor(q={self.q.tolist()}, scale={self.scale})"
    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        print("  __torch_dispatch__:", func)
        unwrap = lambda t: t.q.float() * t.scale if isinstance(t, ScaledTensor) else t
        return func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs or {}))

x = torch.tensor([0.5, -1.0, 2.0])
s = 2.0 / 127
st = ScaledTensor(torch.round(x / s).to(torch.int8), s)
print("서브클래스 키:", torch._C._dispatch_keys(st))
print("st:", st)
w = torch.randn(3, 2, requires_grad=True)
out = torch.matmul(st, w)          # 연산은 일반 텐서로 돌아온다
print("out type:", type(out).__name__, "| grad_fn:", out.grad_fn)
out.sum().backward()
print("w.grad 행 합:", w.grad.sum(1))
```

```text
서브클래스 키: DispatchKeySet(CPU, Python, ADInplaceOrView, AutogradCPU, AutocastCPU, PythonTLSSnapshot)
st: ScaledTensor(q=[32, -64, 127], scale=0.015748031496062992)
  __torch_dispatch__: aten.unsqueeze.default
out type: Tensor | grad_fn: <SqueezeBackward4 object at 0x0000017695AEFCD0>
w.grad 행 합: tensor([ 1.0079, -2.0157,  4.0000])
```

서브클래스 텐서에는 `Python`과 `PythonTLSSnapshot` 키가 붙는다. `PythonTLSSnapshot`은 Dispatcher 진입 때의 TLS를 저장해 두는 키이다. `DispatchKey.h` 주석에 따르면 Python 키 처리 코드가 이 키로 진입 시점의 TLS를 알아낸다.

`matmul` 한 번에 `__torch_dispatch__`는 `unsqueeze` 한 번만 불렸다. `matmul`은 yaml에서 `CompositeImplicitAutograd: matmul`로만 등록된 연산이다. 그래서 1차원 입력을 `unsqueeze` → `mm` → `squeeze`로 분해하는데, 첫 `unsqueeze`가 일반 텐서를 돌려주므로 이후 `mm`·`squeeze`는 서브클래스를 거치지 않는다. 결과를 다시 `ScaledTensor`로 감싸야 연산이 끝까지 서브클래스에 머문다. 기울기는 정상으로 흐른다. `w.grad`의 각 행 합은 복원한 값의 두 배(열 2개)인 $$2 \times 32s = 1.0079$$, $$2 \times (-64s) = -2.0157$$, $$2 \times 127s = 4.0000$$과 같다. autograd가 Python 키보다 위에 있어 서브클래스 텐서도 보통 텐서처럼 그래프에 들어가기 때문이다.

FakeTensor(`torch._subclasses.fake_tensor`), torch.compile의 FunctionalTensor, `torchao`의 양자화 텐서, FSDP2의 `DTensor`가 모두 이 구조 위에 있다. torch.compile이 이들을 어떻게 쓰는지는 [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 다룬다.

## 6. 측정: 디스패치 단계의 비용

크기 1인 텐서의 덧셈은 커널 계산이 거의 없으므로 시간 대부분이 파이썬 바인딩과 Dispatcher 경로에서 나온다. CPU 텐서 크기 1과 100만에서 경우별로 잰다.

조건: CPU 스레드 1개(`torch.set_num_threads(1)`), float32, 경우마다 워밍업 후 `time.perf_counter`로 연속 호출 평균을 구한다(크기 1은 20,000회, 100만은 200회). 이것을 15번 반복하면서 매 반복 모든 경우를 번갈아 재고, 15개 값의 중앙값을 적는다. 실험실 잠금을 잡고 실행했다.

| 경우 | 크기 1 (μs) | 크기 1,000,000 (μs) |
|---|---|---|
| `torch.add`, 일반 텐서 | 2.87 ± 0.25 | 147.4 ± 16.4 |
| `torch.add`, requires_grad 입력 | 4.69 ± 0.46 | 156.5 ± 14.4 |
| `no_grad` + requires_grad 입력 | 2.88 ± 0.29 | 141.9 ± 25.1 |
| `inference_mode` + requires_grad 입력 | **2.71 ± 0.30** | 150.4 ± 29.3 |
| `torch.ops.aten.add.Tensor` 직접 호출 | 4.65 ± 0.44 | 150.6 ± 29.2 |
| `TorchDispatchMode`(아무것도 안 하고 통과) | 11.12 ± 0.52 | 167.9 ± 21.8 |

값은 중앙값 ± 표준편차(반복 15회)이다. 측정 스크립트는 `overhead.py`이다.

![디스패치 경로별 호출 시간](/assets/img/posts/pytorch-dispatcher/dispatch-overhead.webp)
_그림 3. 크기 1 CPU 텐서에서 경로별 torch.add 호출 시간(15회 반복의 중앙값). (출처: 직접 작성)_

크기 1에서 읽을 수 있는 것은 다음과 같다.

- requires_grad 입력이면 4.69 μs로 일반 텐서보다 약 1.8 μs 길다. `AddBackward0` 노드를 만들고 결과에 연결하는 비용이다.
- `no_grad`는 2.88 μs로 일반 텐서와 같은 수준이다. autograd 커널은 여전히 실행되지만 기록을 건너뛰므로 추가 비용이 거의 없다. `inference_mode`(2.71 μs)와의 차이 0.17 μs는 표준편차(약 0.3 μs)보다 작다. 이 측정으로는 Autograd 키를 아예 빼는 이득을 구분하지 못했다.
- `torch.ops.aten.add.Tensor`를 파이썬에서 직접 부르면 4.65 μs로 `torch.add`보다 약 1.8 μs 길다. `torch.add`는 생성된 파이썬 바인딩에서 곧장 C++ 함수를 부르고, `OpOverload`는 스키마를 보고 인자를 해석하는 일반 경로를 탄다. 이 차이의 원인은 소스 구조에서 읽은 해석이고, 단계별로 쪼개 재지는 않았다.
- 통과만 하는 `TorchDispatchMode`는 11.12 μs로 약 4배이다. aten 호출마다 C++에서 파이썬 함수를 부르고 인자를 파이썬 객체로 바꾸는 비용이 붙는다.

크기 100만에서는 모든 경우가 142~168 μs 범위이고 표준편차가 15~29 μs이다. 덧셈 계산 자체가 시간을 차지해 디스패치 경로 차이는 측정 잡음에 묻힌다. 디스패치 비용은 작은 연산을 많이 부르는 코드(작은 배치 추론, 파이썬 루프 안의 스칼라 연산)에서만 의미가 있다. 그런 코드에서 Dispatcher와 파이썬 오버헤드를 한꺼번에 없애는 방법이 torch.compile과 CUDA Graph이다. `TorchDispatchMode` 기반 도구(FLOP 카운터, 로깅)는 측정할 때만 켜고 학습 루프에는 남겨 두지 않는다.

## 7. 함정과 체크리스트

- **`no_grad`는 autograd 커널을 건너뛰지 않는다.** TLS가 그대로이므로 `Autograd<백엔드>` 커널은 매번 실행되고 그 안에서 기록만 생략한다. 추론 전용 코드에는 `inference_mode`가 더 짧은 경로를 탄다. 단, `inference_mode`에서 만든 텐서는 나중에 autograd에 쓸 수 없다.
- **`__torch_dispatch__` 안에서 `func(*args)`를 부르면 재귀하지 않는다.** 모드는 호출 동안 스택에서 잠시 빠진다. 서브클래스는 언래핑한 일반 텐서로 부르므로 `Python` 키가 없다. 서브클래스를 그대로 넘기면 무한 재귀가 된다.
- **`__torch_dispatch__`로 본 연산 목록은 분해 후이다.** `linear`, `matmul`, `dropout` 같은 `CompositeImplicitAutograd` 연산은 이름이 사라진다. 원래 이름이 필요하면 `__torch_function__`을 함께 쓴다.
- **autocast 결과를 Python 모드에서 볼 때는 dtype이 이미 바뀌었다.** 4장 출력처럼 FP32 입력이 `_to_copy`로 바뀐 뒤 들어온다.
- **TLS는 스레드마다 따로이다.** `include/exclude` 집합, `GradMode`, autocast 상태는 새 스레드에 전해지지 않는다. 직접 띄운 스레드에서 `autocast`나 `no_grad`를 기대하면 그 스레드 안에서 다시 켠다.
- **`_dispatch_*` 함수는 비공개 API이다.** `torch._C._dispatch_dump_table`, `_dispatch_tls_local_exclude_set`은 디버깅용이고 버전마다 출력 형식이 바뀔 수 있다. 이 글의 출력은 PyTorch 2.11.0 기준이다.
- **exclude 집합을 runtime key로 물으면 틀린 답이 나온다.** `inference_mode`에서 `_dispatch_tls_is_dispatch_key_excluded(AutogradCPU)`는 `False`, `AutogradFunctionality`는 `True`이다. TLS 집합은 functionality 비트만 가진다.

디버깅 순서를 정리하면 다음과 같다.

1. 연산자 이름 확인: `torch.ops.aten.<op>.<overload>._schema`
2. 입력 텐서 키: `torch._C._dispatch_keys(t)`
3. 현재 TLS: `_dispatch_tls_local_include_set()`, `_dispatch_tls_local_exclude_set()`
4. 어느 키에 무슨 커널이 있는지: `_dispatch_dump_table("aten::<op>.<overload>")`
5. 실제로 불린 aten 연산: `TorchDispatchMode`로 로그

## 8. 정리

- ATen 연산은 `native_functions.yaml`의 스키마로 선언되고, 빌드 때 생성 코드가 dispatch key별 커널을 `OperatorEntry`에 등록한다.
- 텐서는 `CPU`·`CUDA` 같은 백엔드 키와 `ADInplaceOrView`·`Autograd`·`Autocast` 같은 기능 키를 비트셋으로 들고 다닌다.
- Dispatcher는 `((입력 키 합집합 | TLS include) - TLS exclude) & 비-fallthrough 키`에서 가장 높은 키의 커널을 부른다.
- 기능 키 커널(Autograd, Autocast, vmap)은 자기 일을 한 뒤 자기 키를 빼고 재디스패치한다. 이 사슬의 끝이 백엔드 커널이다.
- `__torch_function__`은 Dispatcher 앞, `__torch_dispatch__`는 Autograd·Autocast 아래의 `Python` 키에서 연산을 가로챈다. FLOP 카운터, FakeTensor, 텐서 서브클래스가 후자를 쓴다.

다음 글 [torch.library로 커스텀 op 등록]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})은 이 구조에 직접 만든 연산을 등록한다. `register_fake`가 `Meta`/Fake 키, `register_autograd`가 `Autograd` 키, `register_kernel`이 백엔드 키에 해당한다. C++ 쪽 `TORCH_LIBRARY` 등록은 [C++/CUDA 커스텀 연산]({% post_url 2026-03-27-pytorch-cpp-cuda-extension %})에서 다룬다.

## 참고 자료

- [PyTorch 문서: Extending PyTorch (`__torch_function__`, `__torch_dispatch__`)](https://docs.pytorch.org/docs/stable/notes/extending.html)
- [PyTorch 문서: torch.library](https://docs.pytorch.org/docs/stable/library.html)
- [PyTorch 튜토리얼: Registering a Dispatched Operator in C++](https://docs.pytorch.org/tutorials/advanced/dispatcher.html)
- [Edward Z. Yang, Let's talk about the PyTorch dispatcher](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)
- [PyTorch 소스: c10/core/DispatchKey.h](https://github.com/pytorch/pytorch/blob/main/c10/core/DispatchKey.h)
- [PyTorch 소스: c10/core/DispatchKeySet.h](https://github.com/pytorch/pytorch/blob/main/c10/core/DispatchKeySet.h)
- [PyTorch 소스: aten/src/ATen/core/dispatch/DispatchKeyExtractor.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h)
- [PyTorch 소스: aten/src/ATen/core/dispatch/Dispatcher.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/core/dispatch/Dispatcher.h)
- [PyTorch 소스: aten/src/ATen/native/native_functions.yaml](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml)
- [PyTorch 소스: aten/src/ATen/native/README.md (dispatch 필드와 Composite 키 설명)](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md)
- [PyTorch 소스: tools/autograd/gen_variable_type.py (VariableType 생성기)](https://github.com/pytorch/pytorch/blob/main/tools/autograd/gen_variable_type.py)
- [PyTorch 소스: c10/core/InferenceMode.h](https://github.com/pytorch/pytorch/blob/main/c10/core/InferenceMode.h)
- [PyTorch 소스: torch/utils/flop_counter.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py)
- [PyTorch 소스: torch/utils/_python_dispatch.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/_python_dispatch.py)
