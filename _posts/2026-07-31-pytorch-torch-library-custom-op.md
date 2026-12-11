---
title: "[PyTorch] torch.library 커스텀 op: 직접 만든 연산을 torch.compile과 호환시키기"
date: 2026-07-31 22:33:00 +0900
last_modified_at: 2026-12-11 23:20:00 +0900
categories: [PyTorch, Custom Ops]
tags: [pytorch, torch-library, custom-op, torch-compile, graph-break, fake-tensor, triton, opcheck]
description: "scipy 함수나 pybind11 확장을 torch.compile 안에서 부르면 graph break가 난다. torch.library.custom_op로 스키마·fake 커널·autograd를 붙여 그래프 하나로 만들고, opcheck로 등록 오류를 잡고, Triton 커널은 triton_op로 감싸 Inductor가 직접 부르게 한다."
math: true
---

> - **먼저 읽을 글**: [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %}), [C++/CUDA 커스텀 연산 만들기]({% post_url 2026-03-27-pytorch-cpp-cuda-extension %}), [Triton으로 fused softmax 커널 작성]({% post_url 2026-04-09-triton-fused-softmax %})
> - **다루는 API**: `torch.library.custom_op`, `register_fake`, `register_autograd`, `register_kernel`, `torch.library.opcheck`, `torch.library.triton_op`, `wrap_triton`, `TORCH_LIBRARY`
{: .prompt-tip }

> 모델에 `torch.compile`을 걸었는데 기대만큼 빨라지지 않는다. `torch._dynamo.explain`을 찍어 보니 그래프가 네 조각이다. 원인은 활성화 함수 하나이다. 이 함수는 `scipy.special.erf`를 부른다. 함수 자체는 맞게 동작한다. 문제는 Dynamo가 그 안을 읽지 못한다는 것이다. 그래서 호출 앞뒤에서 그래프를 끊고 파이썬으로 돌아간다. 이 글은 이런 함수를 PyTorch 연산자로 등록해 그래프 안에 노드 하나로 남기는 방법을 다룬다. 사용자 정의 연산(custom operator)을 쓴다.

## 1. 문제 재현: 어떤 호출이 graph break를 내나

graph break가 왜 비싼지는 [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %}) 3장에서 다뤘다. 경계마다 컴파일된 코드에서 파이썬으로 나왔다가 다시 들어간다. 경계를 넘는 텐서는 메모리에 써야 하므로 그 사이의 fusion도 사라진다. 여기서는 "직접 만든 연산"이 어느 경우에 break를 내는지부터 확인한다. 같은 모양의 함수 `x @ w → 활성화 → (h * 2).sum(dim=1)`에서 활성화만 네 가지로 바꿨다.

- numpy로 쓴 tanh 근사 GELU
- [#44 글]({% post_url 2026-04-09-triton-fused-softmax %})의 Triton softmax 커널을 직접 launch
- scipy로 쓴 erf GELU
- [#43 글]({% post_url 2026-03-27-pytorch-cpp-cuda-extension %})에서 pybind11로 만든 C++ 확장 `fused_gelu_cpu.forward`

```python
# e1_break.py (import와 C++ 확장 load 줄임)
def numpy_gelu(x):      # numpy로 쓴 tanh 근사 GELU
    a = x.cpu().numpy()
    y = 0.5 * a * (1.0 + np.tanh(0.7978845608 * (a + 0.044715 * a ** 3)))
    return torch.from_numpy(y).to(x.device)

def scipy_gelu(x):      # scipy로 쓴 erf GELU
    a = x.cpu().numpy()
    return torch.from_numpy(0.5 * a * (1.0 + scipy.special.erf(a / np.sqrt(2.0)))).to(x.device)

def cpp_gelu(x):        # C++ 확장 함수
    return ext.forward(x, torch.zeros(x.shape[1]))

def make(act):
    def f(x, w):
        h = x @ w
        h = act(h)
        return (h * 2).sum(dim=1)
    return f

for name, act, dev in [("numpy", numpy_gelu, "cuda"), ("triton", triton_softmax, "cuda"),
                       ("scipy", scipy_gelu, "cuda"), ("C++ ext", cpp_gelu, "cpu")]:
    x = torch.randn(256, 512, device=dev)
    w = torch.randn(512, 512, device=dev)
    dynamo.reset()
    ex = dynamo.explain(make(act))(x, w)
    print(f"[{name}] graph_count={ex.graph_count} graph_break_count={ex.graph_break_count} op_count={ex.op_count}")
    for b in ex.break_reasons:
        print("  reason:", " ".join(str(b.reason).split())[:170])
```

```text
[numpy] graph_count=1 graph_break_count=0 op_count=11
[triton] graph_count=1 graph_break_count=0 op_count=4
[scipy] graph_count=4 graph_break_count=3 op_count=8
  reason: Unsupported method call Explanation: Dynamo does not know how to trace method `__call__` of class `ufunc` Hint: Avoid calling `ufunc.__call__` in your code. Hint: Please 
  reason: Unsupported method call Explanation: Dynamo does not know how to trace method `__call__` of class `ufunc` Hint: Avoid calling `ufunc.__call__` in your code. Hint: Please 
[C++ ext] graph_count=3 graph_break_count=2 op_count=3
  reason: Attempted to call function marked as skipped Explanation: Dynamo does not know how to trace the builtin `fused_gelu_cpu.pybind11_detail_function_record_v1_msvc_md_mscver1
  reason: Attempted to call function marked as skipped Explanation: Dynamo does not know how to trace the builtin `fused_gelu_cpu.pybind11_detail_function_record_v1_msvc_md_mscver1
```

처음 예상은 numpy와 Triton 둘 다 break를 낸다는 것이었다. 결과는 달랐다. 두 경우 모두 그래프가 하나이다.

- numpy: Dynamo는 numpy 배열 연산을 `torch._numpy` 위의 텐서 연산으로 바꿔 추적한다. `.cpu().numpy()`와 `np.tanh`, 산술이 모두 그래프에 들어갔다(op 11개).
- Triton: Dynamo는 `@triton.jit` 커널 호출을 그래프 노드로 기록한다. 이 기능은 `torch/_higher_order_ops/triton_kernel_wrap.py`에 있다. [#44 글]({% post_url 2026-04-09-triton-fused-softmax %})의 커널을 손대지 않고 불러도 break가 없었다.

break가 난 쪽은 Dynamo가 모르는 코드이다. `scipy.special.erf`는 numpy ufunc이지만 `torch._numpy`에 대응 연산이 없다. pybind11 함수는 파이썬 바이트코드가 없는 builtin이라서 읽을 수가 없다. 에러 문구의 힌트도 같은 방향을 가리킨다. 출력에서 줄인 힌트 끝부분은 "third-party C/C++ Python extension이면 PyTorch가 이해하는 custom operator로 감싸라"는 내용이다.

scipy 경우에 break 이유는 두 개 찍혔는데 break 수는 3이다. 그래프마다 FX 코드를 출력하면 이유를 알 수 있다.

```python
# e1b_graphs.py
ex = dynamo.explain(make(scipy_gelu))(x, w)
for i, g in enumerate(ex.graphs):
    body = [l.strip() for l in g.code.splitlines() if "=" in l and "def " not in l and " = L_" not in l]
    print(f"graph {i}:", " | ".join(body))
```

```text
graph 0: h = l_x_ @ l_w_;  l_x_ = l_w_ = None
graph 1: cpu = l_x_.cpu();  l_x_ = None | a = cpu.view_as(cpu);  cpu = None | wrapped_mul = torch__dynamo_utils_wrapped_mul(0.5, a) | wrapped_sqrt = torch__dynamo_utils_wrapped_sqrt(2.0) | wrapped_truediv = torch__dynamo_utils_wrapped_truediv(a, wrapped_sqrt);  a = wrapped_sqrt = None
graph 2: wrapped_add = torch__dynamo_utils_wrapped_add(1.0, l_stack3_);  l_stack3_ = None | wrapped_mul = torch__dynamo_utils_wrapped_mul(l_stack1_, wrapped_add);  l_stack1_ = wrapped_add = None | as_tensor = torch.as_tensor(wrapped_mul);  wrapped_mul = None | to = as_tensor.to(device(type='cuda', index=0));  as_tensor = None
graph 3: mul = l_stack0_ * 2;  l_stack0_ = None | sum_1 = mul.sum(dim = 1);  mul = None
```

Dynamo는 `f`를 추적하다가 `scipy_gelu` 안으로 inline 하려고 시도한다. 그 안에서 지원하지 않는 호출을 만나면 inline을 포기하고 `f` 쪽 호출 지점에서 그래프를 끊는다(graph 0). `scipy_gelu`는 자기 프레임에서 따로 컴파일된다. 이 프레임은 `erf` 앞(graph 1)과 뒤(graph 2)로 다시 갈린다. 마지막으로 `f`로 돌아와 나머지(graph 3)를 컴파일한다. 바깥 프레임의 break 1번과 안쪽 프레임의 break 2번을 합쳐 3번이다.

![graph break와 custom op 비교](/assets/img/posts/pytorch-torch-library-custom-op/graph-break-vs-custom-op.webp)
_그림 1. scipy 함수를 그대로 부르면 그래프가 넷으로 갈린다. custom op로 등록하면 그래프 하나 안에 불투명한 노드 하나로 들어간다. (출처: 직접 작성)_

고치는 방법은 두 가지이다. 하나는 함수를 PyTorch 연산으로 다시 쓰는 것이다(`torch.erf`가 있다). 다른 하나는 함수를 그대로 두고 PyTorch에 연산자로 등록하는 것이다. 외부 라이브러리나 직접 쓴 커널을 다시 쓸 수 없을 때는 두 번째 방법밖에 없다. 이 글은 두 번째 방법을 다룬다.

## 2. `custom_op` 데코레이터: 스키마와 `mutates_args`

`torch.library.custom_op`은 파이썬 함수를 `torch.ops.<namespace>.<name>` 연산자로 만든다. PyTorch 2.4에서 들어온 고수준 API이다. 구현은 `torch/_library/custom_ops.py`에 있다. 이 글에서 쓰는 연산자를 모두 `ops.py` 한 파일에 모았다.

```python
# ops.py (일부)
import math
import numpy as np
import scipy.special
import torch
from torch import Tensor

@torch.library.custom_op("blog::scipy_gelu", mutates_args=())
def scipy_gelu(x: Tensor) -> Tensor:
    a = x.detach().cpu().numpy()
    y = 0.5 * a * (1.0 + scipy.special.erf(a / math.sqrt(2.0)))
    return torch.from_numpy(y).to(x.device)

@scipy_gelu.register_fake
def _(x):
    # FakeTensor 커널: 값은 계산하지 않고 shape·dtype·device만 정한다
    return torch.empty_like(x)
```

이 코드에서 정해야 하는 것은 세 가지이다.

- **이름**: `"blog::scipy_gelu"`처럼 `namespace::name` 형식이다. 이 이름이 FX 그래프와 `torch.export` 결과에 남는다. 문서는 다른 라이브러리와 겹치지 않게 프로젝트 이름을 namespace로 쓰라고 권한다.
- **타입 힌트**: 스키마를 타입 힌트에서 추론한다. `torch.library.infer_schema`가 이 일을 한다(`torch/_library/infer_schema.py`). 힌트가 없으면 등록이 실패한다. 직접 스키마 문자열을 줄 수도 있지만 문서는 추론을 권한다.
- **`mutates_args`**: 함수가 제자리에서 바꾸는 인자의 이름이다. 아무것도 바꾸지 않으면 `()`이다. 이 값은 반드시 정확해야 한다. 틀리면 동작이 정의되지 않는다. `"unknown"`을 주면 모든 입력이 바뀐다고 비관적으로 가정한다.

만들어진 연산자의 스키마를 출력했다. 아래쪽 `blog::softmax`는 5장에서 등록하는 Triton 연산자이다.

```python
# e2_custom_op.py
import ops
print("schema:", torch.ops.blog.scipy_gelu.default._schema)
print("schema:", torch.ops.blog.softmax.default._schema)
```

```text
schema: blog::scipy_gelu(Tensor x) -> Tensor
schema: blog::softmax(Tensor x) -> Tensor
```

스키마 문법은 ATen 내장 연산과 같다(`aten/src/ATen/native/README.md`). 입력을 바꾸는 연산이면 `Tensor(a!) x`처럼 alias 표시가 붙는다. 이 표시가 있어야 functionalization이 그 연산을 "새 텐서를 돌려주는 연산 + 복사"로 바꿀 수 있다. `mutates_args`를 비워 두면 compile은 입력이 그대로라고 믿는다. 그러면 바뀐 값을 다시 읽는 코드가 옛 값을 볼 수 있다.

이제 1장의 함수에서 활성화만 이 연산자로 바꿔 다시 추적한다.

```python
# e2_custom_op.py (이어서)
def f(x, w):
    h = x @ w
    h = ops.scipy_gelu(h)
    return (h * 2).sum(dim=1)

x = torch.randn(256, 512, device="cuda")
w = torch.randn(512, 512, device="cuda")
dynamo.reset()
ex = dynamo.explain(f)(x, w)
print(f"[custom_op] graph_count={ex.graph_count} graph_break_count={ex.graph_break_count}")
print(ex.graphs[0].code.strip())

# fullgraph=True로 컴파일하고 eager와 비교, backward까지
cf = torch.compile(f, fullgraph=True)
xr = x.clone().requires_grad_()
xc = x.clone().requires_grad_()
f(xr, w).sum().backward()
cf(xc, w).sum().backward()
ref = f(x, w)
print("out abs max:", ref.abs().max().item(), " fwd max|diff|:", (ref - cf(x, w)).abs().max().item())
print("grad max|diff|:", (xr.grad - xc.grad).abs().max().item())
```

```text
[custom_op] graph_count=1 graph_break_count=0
def forward(self, L_x_ : torch.Tensor, L_w_ : torch.Tensor):
    l_x_ = L_x_
    l_w_ = L_w_
    h = l_x_ @ l_w_;  l_x_ = l_w_ = None
    h_1 = torch.ops.blog.scipy_gelu.default(h);  h = None
    mul = h_1 * 2;  h_1 = None
    sum_1 = mul.sum(dim = 1);  mul = None
    return (sum_1,)
out abs max: 11795.607421875  fwd max|diff|: 0.001953125
grad max|diff|: 1.52587890625e-05
```

그래프가 하나가 됐다. `torch.ops.blog.scipy_gelu.default`가 노드 하나로 들어갔다. `fullgraph=True`로도 컴파일되므로 break가 없다는 뜻이다. 순전파 차이 0.00195는 출력 크기가 약 1.2만인 값의 float32 반올림 오차이다(상대 오차 약 $$1.7 \times 10^{-7}$$). compile된 쪽은 `* 2`와 `sum`을 합친 커널을 쓰므로 덧셈 순서가 다르다.

`custom_op`로 만든 연산자는 compile에게 불투명(opaque)하다. Dynamo와 AOTAutograd는 함수 본문을 들여다보지 않는다. 그래서 numpy·scipy·C 확장 무엇을 불러도 된다. 대신 컴파일러는 출력의 shape·dtype·stride를 본문 없이 알아야 한다. 그 정보를 주는 것이 `register_fake`이다.

## 3. `register_fake`, `register_autograd`, `register_kernel`

### 3.1 fake 커널이 없으면

fake 커널을 빼고 compile하면 어떻게 되는지부터 본다.

```python
# e3_nofake.py
@torch.library.custom_op("blog::no_fake", mutates_args=())
def no_fake(x: Tensor) -> Tensor:
    return torch.from_numpy(x.cpu().numpy() * 2).to(x.device)

@torch.compile(fullgraph=True)
def f(x):
    return no_fake(x) + 1

try:
    f(torch.randn(4, device="cuda"))
except Exception as e:
    print(type(e).__name__)
    print("\n".join(str(e).splitlines()[:6]))
```

```text
TorchRuntimeError
RuntimeError when making fake tensor call
  Explanation: Dynamo failed to run FX node with fake tensors: call_function blog.no_fake.default(*(FakeTensor(..., device='cuda:0', size=(4,)),), **{}): got RuntimeError('There was no fake impl registered for <CustomOpDef(blog::no_fake)>. This is necessary for torch.compile/export/fx tracing to work. Please use `no_fake.register_fake` to add an fake impl.')
  Hint: Your code may result in an error when running in eager. Please double check that your code doesn't contain a similar error when actually running eager/uncompiled. You can do this by removing the `torch.compile` call, or by using `torch.compiler.set_stance("force_eager")`. 

  Developer debug context:
```

Dynamo는 그래프를 만들 때 실제 데이터 없이 FakeTensor로 각 노드를 한 번 실행한다. FakeTensor는 shape·dtype·device·stride만 있고 저장 공간이 없는 텐서이다. 내장 연산은 모두 meta 구현이 있어서 이 실행이 된다. 사용자 연산은 본문이 `.numpy()`를 부르므로 FakeTensor로 실행할 수 없다. 그래서 출력 메타데이터를 계산하는 함수를 따로 받는다. 이것이 fake 커널(예전 이름 abstract impl, meta kernel)이다.

fake 커널의 규칙은 `torch/library.py`의 `register_fake` docstring에 있다.

- 입력 FakeTensor를 받아 출력과 같은 메타데이터의 텐서를 돌려준다. `torch.empty_like`, `x.new_empty(shape)`처럼 값을 만들지 않는 연산을 쓴다.
- 데이터 포인터에 접근하면 안 된다. `.item()`, `.numpy()`, 커널 launch가 모두 금지이다.
- 출력 shape이 입력 값에 따라 달라지면(예: `nonzero`) `torch.library.get_ctx().new_dynamic_size()`로 심볼 크기를 만든다.
- 출력이 입력의 view이면 안 된다. `custom_op`은 별칭이 없는 새 텐서를 돌려줘야 한다(4장에서 확인한다).

출력 텐서를 돌려주지 않고 입력만 바꾸는 연산(반환형 `None`, `mutates_args` 있음)은 fake 커널을 생략해도 된다. `custom_ops.py`의 `_register_to_dispatcher`는 이 경우 빈 fake 구현을 자동으로 만든다. 판단은 `torch/_library/utils.py`의 `can_generate_trivial_fake_impl`이 한다. 이 함수는 스키마가 mutable이고 반환값이 없을 때만 참을 돌려준다.

### 3.2 `register_autograd`

`custom_op`로 만든 연산자는 기본으로 미분이 안 된다. 본문이 numpy를 부르므로 autograd가 그래프를 기록할 수 없기 때문이다. backward 공식은 `register_autograd`로 붙인다. 형태는 [torch.autograd.Function]({% post_url 2025-04-24-pytorch-custom-autograd-function %})과 비슷하다. 차이는 `forward`를 따로 쓰지 않는다는 점이다. 순전파는 연산자 자신이 하고, `setup_context`가 저장할 값만 고른다.

```python
# ops.py (이어서)
def _gelu_setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)

def _gelu_backward(ctx, grad):
    (x,) = ctx.saved_tensors
    # d/dx [x*Phi(x)] = Phi(x) + x*phi(x)  (PyTorch 연산으로 쓴다)
    cdf = 0.5 * (1 + torch.erf(x / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return grad * (cdf + x * pdf)

scipy_gelu.register_autograd(_gelu_backward, setup_context=_gelu_setup)
```

GELU $$x\Phi(x)$$의 도함수는 $$\Phi(x) + x\phi(x)$$이다. 여기서 $$\Phi$$는 표준정규 CDF, $$\phi$$는 PDF이다. backward를 PyTorch 연산으로 쓰면 compile이 backward 그래프 안까지 추적해서 fusion한다. backward도 외부 라이브러리로 계산해야 한다면 그 계산을 또 다른 `custom_op`으로 등록하고 `_gelu_backward`에서 부른다. 그래야 backward도 opaque 노드 하나로 그래프에 들어간다. 2장 출력의 `grad max|diff|: 1.53e-05`가 eager와 compile의 기울기 차이이다.

`autograd.Function`으로 감싸도 eager에서는 미분이 된다. 그래도 따로 API가 있는 이유는 등록 위치에 있다. `register_autograd`는 dispatcher의 Autograd 키에 커널을 등록한다(`torch/_library/autograd.py`의 `make_autograd_impl`). 이렇게 해야 연산자가 내장 연산처럼 동작한다. 예를 들어 `torch.export` 결과에 연산자 노드가 남고, 4장의 `opcheck`가 등록을 검사할 수 있다.

### 3.3 `register_kernel`: 장치별 구현

`device_types`를 주면 그 장치에서만 쓰는 구현이 된다. 다른 장치용 구현은 `register_kernel`로 더한다.

```python
# e7_register_kernel.py
@torch.library.custom_op("blog::my_scale", mutates_args=(), device_types="cpu")
def my_scale(x: Tensor, s: float) -> Tensor:
    print("  -> cpu(numpy) 커널")
    return torch.from_numpy(x.numpy() * s)

@my_scale.register_kernel("cuda")
def _(x, s):
    print("  -> cuda(torch) 커널")
    return x * s

@my_scale.register_fake
def _(x, s):
    return torch.empty_like(x)

print(torch._C._dispatch_dump("blog::my_scale"))
print("cpu 입력:"); my_scale(torch.ones(2), 3.0)
print("cuda 입력:"); my_scale(torch.ones(2, device="cuda"), 3.0)
```

```text
name: blog::my_scale
schema: blog::my_scale(Tensor x, float s) -> Tensor
debug: registered at <custom_ops.py>
alias analysis kind: FROM_SCHEMA
CPU: registered at <custom_ops.py> :: (none) [ boxed ]
CUDA: registered at <custom_ops.py> :: (none) [ boxed ]
Meta: registered at <custom_ops.py> :: (none) [ boxed ]
Autograd[alias]: registered at <custom_ops.py> :: (none) [ boxed ]

cpu 입력:
  -> cpu(numpy) 커널
cuda 입력:
  -> cuda(torch) 커널
```

출력의 설치 경로(`D:\...\torch\_library\custom_ops.py:942`)는 `<custom_ops.py>`로 줄였다. `torch._C._dispatch_dump`는 연산자가 dispatcher의 어느 키에 커널을 가졌는지 보여 준다. `CPU`와 `CUDA` 키에 각각 커널이 있다. 입력 텐서의 장치에 따라 다른 함수가 불렸다. 장치를 정하지 않은 `blog::scipy_gelu`는 어떤가. `CPU`·`CUDA` 대신 `CompositeExplicitAutograd` 키 하나에 등록된다. 이 키는 모든 백엔드에 공통으로 쓰는 커널 자리이다.

```text
===== blog::scipy_gelu
name: blog::scipy_gelu
schema: blog::scipy_gelu(Tensor x) -> Tensor
debug: registered at <custom_ops.py>
alias analysis kind: FROM_SCHEMA
Meta: registered at <custom_ops.py> :: (none) [ boxed ]
Autograd[alias]: registered at <custom_ops.py> :: (none) [ boxed ]
CompositeExplicitAutograd[alias]: registered at <custom_ops.py> :: (none) [ boxed ]
```

(`e6_dump.py`의 출력, 경로를 줄였다.)

`custom_op` 하나가 dispatcher에 커널 서너 개를 등록하는 셈이다. 그림 2에 정리했다. `register_fake`는 `Meta` 키와 파이썬 쪽 fake 레지스트리에 들어간다. `register_autograd`의 공식은 `Autograd` 키 커널이 호출한다. 함수 본문은 `CompositeExplicitAutograd`나 장치 키로 간다. 입력을 바꾸는 연산이면 `ADInplaceOrView` 키에 버전 카운터를 올리는 커널이 하나 더 붙는다. dispatch key가 어떤 순서로 선택되는지는 [PyTorch Dispatcher 구조]({% post_url 2026-06-17-pytorch-dispatcher %})에서 다룬다.

![custom_op 등록 구조](/assets/img/posts/pytorch-torch-library-custom-op/custom-op-registration.webp)
_그림 2. custom_op 하나가 dispatcher의 Autograd, (ADInplaceOrView), 백엔드, Meta 키에 커널을 등록한다. compile은 Meta 커널만 부른다. (출처: torch/_library/custom_ops.py를 바탕으로 직접 작성)_

장치 키의 커널은 `backend_impl`로 한 번 감싸져 등록된다(`custom_ops.py`의 `register_kernel`). 이 래퍼는 본문 결과를 받은 뒤 `utils._c_check_aliasing_constraint`로 출력이 입력과 메모리를 공유하지 않는지 검사한다. 4장 `bad_alias`의 오류 문구가 여기서 나온다.

## 4. `torch.library.opcheck`로 등록 검증하기

`mutates_args`, fake 커널, autograd 등록은 모두 사람이 적는 메타데이터이다. 틀려도 eager에서는 대부분 티가 나지 않는다. compile했을 때만 틀린 값이나 이상한 오류로 나타난다. `torch.library.opcheck`는 이 메타데이터를 실제 실행 결과와 비교해서 검사한다(`torch/library.py`, 실제 검사는 `torch/testing/_internal/optests/`). 기본으로 검사 네 가지를 돌린다.

| 검사 | 확인하는 것 |
|---|---|
| `test_schema` | 스키마의 변경·별칭 표시가 구현과 맞는가(입력을 바꾸는데 `mutates_args`에 없지 않은가, 새 텐서 대신 입력을 돌려주지 않는가) |
| `test_autograd_registration` | 학습용 연산이면 autograd를 `register_autograd`나 Autograd 키로 등록했는가 |
| `test_faketensor` | fake 커널이 있고, 실제 출력과 shape·stride·dtype·device가 같은가 |
| `test_aot_dispatch_dynamic` | eager와 `torch.compile`(AOTAutograd, dynamic shape)의 출력·기울기가 같은가 |

올바른 연산자 둘과 일부러 틀린 연산자 셋을 검사했다.

```python
# e4_opcheck.py
def report(name, op, args):
    res = torch.library.opcheck(op, args, raise_exception=False)
    print(f"[{name}]")
    for k, v in res.items():
        print(f"  {k:28s} {v if v == 'SUCCESS' else ' '.join(str(v).split())[:230]}")

x = torch.randn(64, 128, device="cuda", requires_grad=True)
report("scipy_gelu (올바름)", ops.scipy_gelu, (x,))
report("softmax triton_op (올바름)", ops.softmax, (x,))

# 잘못된 fake: 출력 shape을 틀리게 적음
@torch.library.custom_op("blog::bad_fake", mutates_args=())
def bad_fake(x: Tensor) -> Tensor:
    return x.sum(dim=1)
@bad_fake.register_fake
def _(x):
    return x.new_empty(x.shape)   # 실제는 (N,)인데 (N, M)으로 적음
report("bad_fake", bad_fake, (x.detach(),))

# mutates_args 누락: 입력을 바꾸면서 ()로 선언
@torch.library.custom_op("blog::bad_mutate", mutates_args=())
def bad_mutate(x: Tensor) -> Tensor:
    x.mul_(2)
    return x.clone()
...  # fake 커널 생략
report("bad_mutate", bad_mutate, (x.detach().clone(),))

# 입력을 그대로 돌려줌(별칭 반환)
@torch.library.custom_op("blog::bad_alias", mutates_args=())
def bad_alias(x: Tensor) -> Tensor:
    return x
...  # fake 커널 생략
report("bad_alias", bad_alias, (x.detach(),))
```

```text
[scipy_gelu (올바름)]
  test_schema                  SUCCESS
  test_autograd_registration   SUCCESS
  test_faketensor              SUCCESS
  test_aot_dispatch_dynamic    SUCCESS
[softmax triton_op (올바름)]
  test_schema                  SUCCESS
  test_autograd_registration   SUCCESS
  test_faketensor              SUCCESS
  test_aot_dispatch_dynamic    SUCCESS
[bad_fake]
  test_schema                  SUCCESS
  test_autograd_registration   SUCCESS
  test_faketensor              When comparing the output of blog.bad_fake.default on FakeTensor and concrete Tensors, found mismatched tensor metadata: Shapes torch.Size([64]) and torch.Size([64, 128]) are not equal!
  test_aot_dispatch_dynamic    SUCCESS
[bad_mutate]
  test_schema                  Argument x is not defined as mutable but was mutated
  test_autograd_registration   SUCCESS
  test_faketensor              SUCCESS
  test_aot_dispatch_dynamic    SUCCESS
[bad_alias]
  test_schema                  bad_alias (with implementation in <module 'torch._library.custom_ops' from 'D:\\pytorch-blog-lab\\.venv\\Lib\\site-packages\\torch\\_library\\custom_ops.py'>): The output of this custom operator (1) must not also be an input to th
  test_autograd_registration   SUCCESS
  test_faketensor              bad_alias (with implementation in <module 'torch._library.custom_ops' from 'D:\\pytorch-blog-lab\\.venv\\Lib\\site-packages\\torch\\_library\\custom_ops.py'>): The output of this custom operator (1) must not also be an input to th
  test_aot_dispatch_dynamic    bad_alias (with implementation in <module 'torch._library.custom_ops' from 'D:\\pytorch-blog-lab\\.venv\\Lib\\site-packages\\torch\\_library\\custom_ops.py'>): The output of this custom operator (1) must not also be an input to th
```

(오류 문구는 230자에서 잘랐다.)

틀린 세 경우가 각각 다른 검사에 걸렸다. 결과에서 읽을 점은 두 가지이다.

- `bad_fake`는 `test_aot_dispatch_dynamic`을 통과했다. 이 검사는 출력 값만 비교하는데, 컴파일된 그래프가 실제 커널의 진짜 출력을 그대로 돌려줬기 때문이다. 하지만 fake shape이 틀리면 뒤에 오는 연산이 잘못된 shape을 기준으로 컴파일된다. end-to-end 검사가 통과했다고 메타데이터가 맞다는 보장은 없다. 네 검사를 모두 돌려야 하는 이유이다.
- `bad_mutate`는 eager에서 아무 오류 없이 돈다. `test_schema`만 이 문제를 잡았다.

### 4.1 실제로 잡힌 버그: float64 승격

이 글을 쓰며 처음 만든 `scipy_gelu`는 `math.sqrt(2.0)` 대신 `np.sqrt(2.0)`을 썼다. 1장 `e1_break.py`의 `scipy_gelu`와 같은 줄이다. 그 판으로 2장 실험을 돌리자 compile 결과가 깨졌다.

```text
[custom_op] graph_count=1 graph_break_count=0
...
fwd max|diff|: nan
grad max|diff|: 1.52587890625e-05
```

(`e2_bug.out`에서 그래프 코드 줄을 줄였다.) 같은 판으로 `opcheck`를 돌리면 원인이 바로 나온다.

```text
[scipy_gelu (올바름)]
  test_schema                  SUCCESS
  test_autograd_registration   SUCCESS
  test_faketensor              When comparing the output of blog.scipy_gelu.default on FakeTensor and concrete Tensors, found mismatched tensor metadata: Dtypes torch.float64 and torch.float32 are not equal!
  test_aot_dispatch_dynamic    SUCCESS
```

`np.sqrt(2.0)`은 `np.float64` 스칼라이다. NumPy 2의 승격 규칙(NEP 50)에서 파이썬 `float`은 "약한" 스칼라라서 배열 dtype을 따른다. 그러나 `np.float64`는 강한 타입이라 float32 배열을 float64로 끌어올린다. 그래서 실제 출력은 float64였다. fake 커널은 `empty_like(x)`로 float32라고 답했다. compile된 코드는 float32라고 믿고 뒤 연산을 만든다. 실제로 float64 버퍼가 오자 결과가 `nan`이 됐다. eager에서는 dtype이 바뀐 줄도 모르고 다음 연산이 float64로 계산하므로 티가 나지 않는다. 메타데이터를 손으로 적는 API에서 이런 실수가 생긴다. 그래서 등록한 연산자마다 대표 입력으로 `opcheck`를 돌린다. `math.sqrt`로 바꾼 뒤에는 네 검사가 모두 통과했다(위 출력).

## 5. Triton 커널 감싸기: `triton_op`와 `wrap_triton`

1장에서 Triton 커널은 그대로 불러도 break가 나지 않았다. 그러면 Triton 커널을 등록할 이유가 있는가. `torch/_library/triton.py`의 `triton_op` docstring은 등록하지 않는 쪽을 먼저 권한다. 더 단순하기 때문이다. 연산자로 만드는 것은 이 커널이 내장 연산처럼 동작해야 할 때이다. 예를 들면 다음 경우이다.

- 텐서 서브클래스나 `TorchDispatchMode` 아래에서 어떻게 동작할지 정해야 할 때
- autograd 공식을 연산자에 붙여 두고 여러 곳에서 쓰고 싶을 때
- `torch.export` 결과에 이름 있는 연산자 노드로 남기고 싶을 때

이때 `custom_op`로도 감쌀 수 있다. 다만 그러면 커널이 불투명해진다. `triton_op`는 연산자를 만들되 Inductor가 안의 Triton 커널을 볼 수 있게 한다. 같은 #44 softmax 커널을 두 방식으로 감쌌다. 커널 코드는 [#44 글]({% post_url 2026-04-09-triton-fused-softmax %})의 `softmax_kernel`이다. 커널 안의 한글 주석만 ASCII로 바꿨다(이유는 5.1절).

```python
# ops.py (이어서)
import triton
from softmax_kernels import softmax_kernel, pick_num_warps

# custom_op: compile에게 불투명
@torch.library.custom_op("blog::softmax_opaque", mutates_args=())
def softmax_opaque(x: Tensor) -> Tensor:
    n_rows, n_cols = x.shape
    BLOCK = triton.next_power_of_2(n_cols)
    y = torch.empty_like(x)
    softmax_kernel[(n_rows,)](y, x, x.stride(0), y.stride(0), n_cols,
                              BLOCK_SIZE=BLOCK, num_warps=pick_num_warps(BLOCK))
    return y

@softmax_opaque.register_fake
def _(x):
    return torch.empty_like(x)

# triton_op: compile이 안의 커널을 본다
@torch.library.triton_op("blog::softmax", mutates_args=())
def softmax(x: Tensor) -> Tensor:
    n_rows, n_cols = x.shape
    BLOCK = triton.next_power_of_2(n_cols)
    y = torch.empty_like(x)
    torch.library.wrap_triton(softmax_kernel)[(n_rows,)](
        y, x, x.stride(0), y.stride(0), n_cols,
        BLOCK_SIZE=BLOCK, num_warps=pick_num_warps(BLOCK))
    return y

def _softmax_setup(ctx, inputs, output):
    ctx.save_for_backward(output)

def _softmax_backward(ctx, grad):
    (y,) = ctx.saved_tensors
    # dx = y * (g - sum(g*y))
    return y * (grad - (grad * y).sum(dim=1, keepdim=True))

softmax.register_autograd(_softmax_backward, setup_context=_softmax_setup)
softmax_opaque.register_autograd(_softmax_backward, setup_context=_softmax_setup)
```

`triton_op` 쪽에는 `register_fake`가 없다. 본문이 `torch.empty_like`과 `wrap_triton` 호출뿐이므로, FakeTensor로 본문을 그대로 실행하면 shape이 나온다. `wrap_triton`이 붙은 커널은 FakeTensor 아래에서 launch되지 않는다. 대신 커널 호출을 higher-order op(`triton_kernel_wrapper_mutation`)로 기록한다. softmax backward는 #44 글 6장의 공식 $$y \odot (g - \sum_j g_j y_j)$$를 PyTorch 연산으로 쓴 것이다. 4장 `opcheck`에서 `softmax triton_op`의 네 검사가 모두 통과했다.

`triton_op` 소스를 따라가면 차이가 보인다(`torch/_library/triton.py`).

1. `custom_op`을 똑같이 만든다. eager 경로는 `set_wrap_triton_enabled(False)`로 감싼다. 일반 텐서에 HOP dispatch를 거치면 docstring 기준 약 1 ms가 더 들기 때문이다. 이 경우 `wrap_triton`은 커널을 바로 launch한다.
2. `FunctionalTensorMode`에 `functional_decomp` 규칙을 하나 등록한다. compile(AOTAutograd functionalization) 중에는 연산자 노드를 남기지 않는다. 대신 본문을 그대로 실행해 안의 `wrap_triton` 커널 호출을 그래프에 풀어 넣는다.
3. `torch.export`에서는 이 분해를 끈다. 결과 그래프에 `blog::softmax` 연산자가 남는다. 직렬화할 그래프에 Triton 소스를 넣지 않기 위해서이다(소스 주석 `NOTE [Export custom triton op]`).

Inductor가 만든 코드에서 확인했다. 함수는 `(x @ w) * 0.125 + b → softmax → (h * 2 - 1).relu()`이다. `run_and_get_code`로 생성 코드를 받아 `call()` 함수 안의 커널 호출 줄만 골랐다.

```python
# e8_codegen.py
def make(sm):
    def f(x, w, b):
        h = (x @ w) * 0.125 + b
        h = sm(h)
        return (h * 2.0 - 1.0).relu()
    return f

x = torch.randn(64, 256, device="cuda"); w = torch.randn(256, 256, device="cuda"); b = torch.randn(256, device="cuda")
for name, sm in [("custom_op", ops.softmax_opaque), ("triton_op", ops.softmax), ("raw triton", triton_softmax)]:
    torch._dynamo.reset()
    _, codes = run_and_get_code(torch.compile(make(sm)), x, w, b)
    src = codes[0]
    call = src[src.index("def call("):]
    lines = [l.strip() for l in call.splitlines()
             if ("extern_kernels" in l or ".run(" in l or "torch.ops.blog" in l)]
    print(f"== {name}: 정의된 triton 커널 {len(re.findall(r'@triton.jit', src))}개")
    for l in lines:
        print("   ", l[:120])
```

```text
== custom_op: 정의된 triton 커널 2개
    extern_kernels.mm(arg0_1, arg1_1, out=buf0)
    triton_poi_fused_add_mul_softmax_opaque_0.run(buf1, arg2_1, 16384, stream=stream0)
    buf2 = torch.ops.blog.softmax_opaque.default(buf1)
    assert_size_stride(buf3, (64, 256), (256, 1), 'torch.ops.blog.softmax_opaque.default')
    assert_alignment(buf3, 16, 'torch.ops.blog.softmax_opaque.default')
    triton_poi_fused_mul_relu_sub_1.run(buf4, 16384, stream=stream0)
== triton_op: 정의된 triton 커널 3개
    extern_kernels.mm(arg0_1, arg1_1, out=buf1)
    triton_poi_fused_add_mul_0.run(buf2, arg2_1, 16384, stream=stream0)
    softmax_kernel_0.run(buf0, buf2, 256, 256, 256, 64, 1, 1, stream=stream0)
    triton_poi_fused_mul_relu_sub_1.run(buf0, buf4, 16384, stream=stream0)
== raw triton: 정의된 triton 커널 3개
    extern_kernels.mm(arg0_1, arg1_1, out=buf1)
    triton_poi_fused_add_mul_0.run(buf2, arg2_1, 16384, stream=stream0)
    softmax_kernel_0.run(buf0, buf2, 256, 256, 256, 64, 1, 1, stream=stream0)
    triton_poi_fused_mul_relu_sub_1.run(buf0, buf4, 16384, stream=stream0)
```

- `custom_op` 판의 생성 코드는 `torch.ops.blog.softmax_opaque.default(buf1)`를 부른다. 이 호출은 파이썬 dispatcher를 거쳐 본문 함수에 도착하고, 거기서 Triton 커널을 launch한다. 반환된 텐서는 `assert_size_stride`로 fake 커널이 말한 shape·stride와 맞는지 확인한다. 생성 코드에 정의된 Triton 커널은 앞뒤 pointwise 두 개뿐이다.
- `triton_op` 판은 #44의 `softmax_kernel` 소스를 생성 코드 안에 복사해 `softmax_kernel_0`으로 정의했다. 그리고 다른 Inductor 커널과 같은 방식으로 `.run(...)`을 바로 부른다. 연산자 dispatch와 shape 검사가 없다.
- `triton_op` 판의 호출 줄은 그냥 커널을 부른 판과 같다. compile 결과만 보면 `triton_op`는 등록하지 않은 커널과 같고, eager·export에서만 연산자로 보인다.

두 경우 모두 사용자 커널은 앞뒤 pointwise 연산과 합쳐지지 않았다. Inductor는 사용자 Triton 커널의 내부를 다시 쓰지 않는다. 그래서 `add·mul`과 `mul·relu·sub`는 각자 Inductor 커널이 됐다. `triton_op`에서 Inductor가 "볼 수 있다"는 말은 커널 호출을 생성 코드에 직접 넣고, 커널이 어느 버퍼를 읽고 쓰는지 안다는 뜻이다. 커널끼리 합친다는 뜻이 아니다. `triton_op` 판에서는 softmax 출력 `buf0`을 마지막 pointwise 커널이 바로 읽는다. `custom_op` 판에서는 그 사이에 dispatcher 호출과 shape 검사가 낀다.

### 5.1 이 환경의 함정: 커널 소스의 한글 주석

#44 글의 `softmax_kernels.py`를 그대로 import해 `triton_op` 판을 compile하면 이 환경에서 실패했다.

```text
Traceback (most recent call last):
  File "D:\pytorch-blog-lab\45-pytorch-torch-library-custom-op\e8_codegen.py", line 17, in <module>
    _, codes = run_and_get_code(torch.compile(make(sm)), x, w, b)
...
  File "D:\pytorch-blog-lab\.venv\Lib\site-packages\triton\runtime\jit.py", line 505, in __init__
    raise ValueError("@jit functions should be defined in a Python file") from e
torch._inductor.exc.InductorError: ValueError: @jit functions should be defined in a Python file
```

(`e8_ko_error.out`의 중간 스택을 줄였다.) Inductor는 사용자 커널 소스를 생성 코드 파일에 복사한다. 이 환경은 Inductor가 MSVC의 한글 출력을 읽을 수 있게 UTF-8 모드를 꺼 둔 상태이다. 그래서 생성 파일이 시스템 기본 인코딩(cp949)으로 저장됐다. `file` 명령은 이 파일을 "ISO-8859 text"로 판정했다. Triton의 `JITFunction`은 `inspect`로 소스를 다시 읽는데, 이때 UTF-8로 읽다가 한글 주석에서 실패한다. 실패 원인이 `ValueError`로 바뀌면서 위 문구가 나온다. 커널 함수 안의 주석을 ASCII로 바꾸자 같은 코드가 통과했다(위 출력). Windows에서 UTF-8 모드를 끈 환경에서만 생기는 문제로 보인다. 등록하지 않고 커널을 부른 판도 소스를 복사하므로 같은 영향을 받는다. `custom_op` 판은 커널 소스를 복사하지 않으므로 영향이 없었다.

## 6. 측정: graph break, custom_op, triton_op

같은 softmax 커널을 다섯 가지로 compile해서 시간을 쟀다. 함수는 5장과 같은 `(x @ w) * 0.125 + b → softmax → (h * 2 - 1).relu()`이다. "graph break" 판은 softmax 앞뒤에 `torch._dynamo.graph_break()`를 넣어, 외부 라이브러리 호출로 그래프가 갈린 상황을 흉내 냈다. 비교 기준으로 Inductor가 직접 만든 `torch.softmax` 판과 eager 판도 함께 쟀다.

측정 조건은 다음과 같다. RTX 3060, float32, `allow_tf32=False`이다. GPU 시간은 `triton.testing.do_bench`(워밍업 50 ms, 반복 300 ms)의 중앙값이다. CPU 쪽 호출 비용을 보려고 동기화 없이 200번 부른 뒤 한 번 동기화한 시간을 200으로 나눈 값(`loop`)도 적었다. 실험실 잠금 아래에서 한 번 실행했다. `loop` 값은 같은 컴퓨터의 다른 작업이 쓰는 CPU에 따라 흔들릴 수 있다.

```python
# e5_bench.py (일부)
def make(sm, brk=False):
    def f(x, w, b):
        h = x @ w
        h = h * 0.125 + b          # pointwise: 앞뒤로 융합 가능한 연산
        if brk:
            torch._dynamo.graph_break()
        h = sm(h)
        if brk:
            torch._dynamo.graph_break()
        return (h * 2.0 - 1.0).relu()
    return f
...
        ms = do_bench(lambda: g(x, w, b), warmup=50, rep=300, return_mode="median")
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(200):
            g(x, w, b)
        torch.cuda.synchronize(); per = (time.perf_counter() - t0) / 200 * 1e6
```

```text
64x256x256 eager torch.softmax                breaks=-  gpu_median=    31.7us loop=   219.2us/call maxerr=0.0e+00
64x256x256 eager raw triton                   breaks=-  gpu_median=    30.7us loop=   303.2us/call maxerr=2.4e-07
64x256x256 eager custom_op                    breaks=-  gpu_median=    30.7us loop=   335.5us/call maxerr=2.4e-07
64x256x256 eager triton_op                    breaks=-  gpu_median=    30.7us loop=   349.4us/call maxerr=2.4e-07
64x256x256 compile torch.softmax              breaks=0  gpu_median=    17.4us loop=   160.3us/call maxerr=2.4e-07
64x256x256 compile raw triton + graph break   breaks=2  gpu_median=    22.5us loop=   330.4us/call maxerr=2.4e-07
64x256x256 compile raw triton                 breaks=0  gpu_median=    22.5us loop=   233.4us/call maxerr=2.4e-07
64x256x256 compile custom_op                  breaks=0  gpu_median=    22.5us loop=   355.0us/call maxerr=2.4e-07
64x256x256 compile triton_op                  breaks=0  gpu_median=    22.5us loop=   209.4us/call maxerr=2.4e-07
4096x1024x1024 eager torch.softmax                breaks=-  gpu_median=  2027.5us loop=  2093.1us/call maxerr=0.0e+00
4096x1024x1024 eager raw triton                   breaks=-  gpu_median=  1736.7us loop=  2128.3us/call maxerr=9.5e-07
4096x1024x1024 eager custom_op                    breaks=-  gpu_median=  1725.4us loop=  2071.5us/call maxerr=9.5e-07
4096x1024x1024 eager triton_op                    breaks=-  gpu_median=  1729.5us loop=  2211.5us/call maxerr=9.5e-07
4096x1024x1024 compile torch.softmax              breaks=0  gpu_median=  1190.9us loop=  1459.7us/call maxerr=9.5e-07
4096x1024x1024 compile raw triton + graph break   breaks=2  gpu_median=  1766.4us loop=  1697.3us/call maxerr=9.5e-07
4096x1024x1024 compile raw triton                 breaks=0  gpu_median=  1403.9us loop=  1782.5us/call maxerr=9.5e-07
4096x1024x1024 compile custom_op                  breaks=0  gpu_median=  1408.0us loop=  1638.9us/call maxerr=9.5e-07
4096x1024x1024 compile triton_op                  breaks=0  gpu_median=  1404.9us loop=  1793.4us/call maxerr=9.5e-07
```

`maxerr`는 eager `torch.softmax` 판과의 최대 절대 오차이다. compile 판만 표로 옮겼다.

| compile 판 | graph break | 4096×1024 GPU 중앙값 (µs) | 64×256 loop (µs/호출) |
|---|---|---|---|
| `torch.softmax` (Inductor가 생성) | 0 | **1190.9** | **160.3** |
| Triton 직접 호출 + graph break | 2 | 1766.4 (반복 측정 1413.1) | 330.4 |
| Triton 직접 호출 | 0 | 1403.9 | 233.4 |
| `custom_op` | 0 | 1408.0 | 355.0 |
| `triton_op` | 0 | 1404.9 | 209.4 |

![compile 판별 시간](/assets/img/posts/pytorch-torch-library-custom-op/bench.webp)
_그림 3. 같은 Triton softmax를 다섯 가지로 compile한 시간. 큰 입력에서는 다섯 판이 거의 같고, 작은 입력에서는 break와 dispatcher 호출의 CPU 비용이 차이를 만든다. (출처: 직접 작성)_

표에서 읽은 내용은 다음과 같다.

- **graph break의 비용(큰 입력)**: 첫 측정에서 break 판은 1766 µs로 다른 판보다 361 µs 느렸다. 그런데 이 차이는 다시 재현되지 않았다. 두 판을 번갈아 5번씩 잰 중앙값은 break 판 1413.1 µs, break 없는 판 1411.1 µs였다(`e11_break_repeat.py`). 생성 코드를 보면 이유가 나온다. break 판도 Dynamo가 softmax 호출을 따로 그래프로 컴파일했다. 그래서 커널 구성이 `mm`, `fused_add_mul`, `softmax_kernel`, `fused_mul_relu_sub` 네 개로 같다(`e10_break_code.py`). 사용자 커널은 원래 앞뒤와 합쳐지지 않으므로, 이 위치의 break는 잃는 fusion이 없다. 그림 3 (a)의 break 막대는 반복 측정값이다.
- **큰 입력에서는 감싸는 방식이 GPU 시간에 영향이 없다**: Triton 직접 호출, `custom_op`, `triton_op`가 1404~1408 µs로 같다. 세 판 모두 같은 커널 네 개(mm, pointwise 2개, softmax)를 돌린다.
- **작은 입력에서는 호출 경로가 보인다**: 64×256에서 GPU 일은 수십 µs이다. 따라서 `loop`은 CPU가 커널을 내보내는 시간에 가깝다. `custom_op` 판은 355 µs로 `triton_op` 판(209 µs)보다 146 µs 느렸다. 5장 생성 코드에서 본 차이와 맞는다. `custom_op` 판은 파이썬 dispatcher → `CustomOpDef` 본문 → Triton launch를 거치고 `assert_size_stride`로 검사한다. `triton_op` 판은 생성 코드가 커널을 바로 launch한다. break 판(330 µs)도 break 없는 판(233 µs)보다 느렸다. 컴파일된 그래프 셋 사이를 파이썬이 오가는 비용으로 보인다. 이 측정은 한 번 실행한 값이고 CPU 부하에 따라 흔들릴 수 있다. 그래서 차이의 방향만 근거로 쓴다.
- **사용자 커널보다 Inductor가 나을 수 있다**: Inductor가 만든 `torch.softmax` 판이 두 크기 모두 가장 빨랐다. 이 판의 생성 코드는 확인하지 않았다. softmax를 앞뒤 pointwise와 합쳐 커널 수를 줄인 결과로 보인다. [#44 글]({% post_url 2026-04-09-triton-fused-softmax %})의 커널은 eager 기준으로는 `torch.softmax`보다 빠르다(1737 µs 대 2028 µs). 하지만 compile 안에서는 다른 연산과 합쳐지지 않는 불리함이 있다.

scipy GELU도 같은 방식으로 쟀다(1024×1024×1024, `do_bench` 워밍업 20 ms, 반복 300 ms).

```text
1024x1024x1024 eager scipy                        breaks=-  median= 35221.0us
1024x1024x1024 compile scipy (graph break)        breaks=3  median= 30819.3us
1024x1024x1024 compile custom_op scipy            breaks=0  median= 29571.1us
```

여기서는 `custom_op`의 이득이 4%(30.8 ms → 29.6 ms)뿐이다. 시간 대부분이 GPU→CPU 복사와 CPU의 scipy 계산이기 때문이다. 외부 라이브러리 호출을 `custom_op`로 감싸는 주된 이유는 속도가 아니다. `fullgraph=True`, `torch.export`, CUDA graph처럼 그래프 하나를 요구하는 기능을 쓸 수 있게 하는 것이 목적이다. 속도는 본문을 GPU 연산으로 바꿔야 해결된다.

## 7. C++ 쪽 등록: `TORCH_LIBRARY`

[#43 글]({% post_url 2026-03-27-pytorch-cpp-cuda-extension %})의 C++ 확장은 pybind11 함수였다. 그래서 1장에서 graph break를 냈다. C++ 커널을 compile과 함께 쓰려면 pybind11 대신 dispatcher에 직접 등록한다. 내장 ATen 연산이 쓰는 `TORCH_LIBRARY` 매크로이다. 아래 예는 `load_inline`으로 빌드했다. `is_python_module=False`를 주면 파이썬 모듈을 만들지 않고 DLL만 불러온다. 불러올 때 정적 초기화가 등록을 수행한다.

```python
# e9_cpp_library.py
cpp = r"""
#include <torch/library.h>
#include <ATen/ATen.h>

// CPU 커널: y = x * s + 1
at::Tensor scale_add(const at::Tensor& x, double s) {
  TORCH_CHECK(x.device().is_cpu(), "cpu only");
  return x * s + 1;
}

// 1) 스키마 정의
TORCH_LIBRARY(blog_cpp, m) {
  m.def("scale_add(Tensor x, float s) -> Tensor");
}
// 2) 장치별 구현
TORCH_LIBRARY_IMPL(blog_cpp, CPU, m) {
  m.impl("scale_add", &scale_add);
}
"""
load_inline(name="blog_cpp_ops", cpp_sources=[cpp], is_python_module=False,
            build_directory=None, verbose=False)

# 3) fake 커널은 파이썬에서 붙인다
@torch.library.register_fake("blog_cpp::scale_add")
def _(x, s):
    return torch.empty_like(x)

print(torch.ops.blog_cpp.scale_add.default._schema)
x = torch.randn(4, 8)
print(torch.ops.blog_cpp.scale_add(x, 2.0)[0, :3])

def f(x):
    return torch.ops.blog_cpp.scale_add(x.relu(), 2.0).sum()
ex = dynamo.explain(f)(x)
print(f"graph_count={ex.graph_count} graph_break_count={ex.graph_break_count}")
print(torch.library.opcheck(torch.ops.blog_cpp.scale_add.default, (x, 2.0)))
```

```text
blog_cpp::scale_add(Tensor x, float s) -> Tensor
tensor([ 0.0117,  1.9111, -0.1488])
graph_count=1 graph_break_count=0
{'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

파이썬 `custom_op`이 하던 일을 나눠서 한다.

- `TORCH_LIBRARY(ns, m)`의 `m.def`가 스키마를 정의한다. 스키마의 `float`은 C++에서 `double`, `int`는 `int64_t`이다.
- `TORCH_LIBRARY_IMPL(ns, CPU, m)`이 dispatch key별 구현을 등록한다. CUDA 구현은 같은 매크로에 `CUDA` 키로 등록한다. backward는 `Autograd` 키에 `torch::autograd::Function`을 쓰는 커널로 등록하거나, 파이썬에서 `torch.library.register_autograd("blog_cpp::scale_add", ...)`로 붙인다.
- fake 커널은 C++의 `Meta` 키로 써도 되고 파이썬 `register_fake`로 붙여도 된다. "Custom C++ and CUDA Operators" 튜토리얼 예제는 파이썬 쪽에서 붙인다. C++ 쪽에서 `m.set_python_module("모듈 이름")`을 부르면 fake 커널이 들어 있는 파이썬 모듈을 연산자와 묶을 수 있다(`torch/library.h`의 `Library::set_python_module`).

`TORCH_LIBRARY`로 등록한 연산자도 dispatcher 입장에서는 ATen 연산과 같은 대우를 받는다. 그래서 `torch.ops.blog_cpp.scale_add`가 그래프 노드 하나로 들어가고 `opcheck`도 같은 방식으로 돈다. pybind11 바인딩 없이 `torch.ops`로만 호출하므로, 모듈을 import하지 않아도 DLL만 불러오면 쓸 수 있다. 이 방식은 Python 버전에 묶이지 않는 휠을 만들 때(`py_limited_api`)도 쓰인다.

## 8. 함정과 체크리스트

- **먼저 그대로 compile해 본다**: PyTorch 2.11의 Dynamo는 numpy 코드와 Triton 커널을 추적한다(1장). `torch._dynamo.explain`이나 `TORCH_LOGS=graph_breaks`로 break가 실제로 나는지 확인한 뒤 등록한다. 다시 쓸 수 있으면 PyTorch 연산으로 다시 쓰는 것이 가장 낫다. 그래야 Inductor가 fusion할 수 있다.
- **break의 원인이 C 확장·외부 라이브러리이면 `custom_op`**: 본문은 불투명해지므로 앞뒤 fusion은 끊긴다. 그래도 그래프는 하나로 유지된다.
- **타입 힌트 필수**: `Tensor`, `int`, `float`, `bool`, `Optional[Tensor]`, `list[Tensor]` 등 스키마로 바꿀 수 있는 타입만 된다.
- **`mutates_args`를 정확히**: 입력을 제자리에서 바꾸면 그 인자 이름을 적는다. 빠뜨리면 eager에서는 멀쩡하고 compile에서 값이 틀린다. `opcheck`의 `test_schema`가 잡는다(4장 `bad_mutate`).
- **출력은 새 텐서**: 입력이나 입력의 view를 돌려주면 안 된다(4장 `bad_alias`). 필요하면 `.clone()`한다.
- **fake 커널은 dtype까지 맞춘다**: shape만 신경 쓰다 dtype을 놓치기 쉽다. numpy·scipy가 float64로 승격하는지 확인한다(4.1절의 `np.sqrt`).
- **fake 커널에서 데이터에 접근하지 않는다**: `.item()`, `.numpy()`, 커널 launch 금지이다. 값에 따라 출력 크기가 정해지면 `torch.library.get_ctx().new_dynamic_size()`를 쓴다.
- **backward도 compile 대상이다**: `register_autograd`의 backward를 PyTorch 연산으로 쓰면 함께 컴파일된다. 외부 라이브러리가 필요하면 backward 연산도 `custom_op`으로 등록한다.
- **`opcheck`는 대표 입력마다**: `requires_grad=True` 입력, 지원하는 모든 장치, 여러 shape로 돌린다. `opcheck`는 등록이 맞는지를 보고, 미분 공식이 수학적으로 맞는지는 `torch.autograd.gradcheck`가 본다. 둘 다 돌린다.
- **Triton 커널은 등록 없이 먼저**: 연산자로서의 의미(서브클래스, export 노드, autograd 공식)가 필요할 때만 `triton_op` + `wrap_triton`을 쓴다. 커널을 `custom_op`로 감싸면 Inductor가 커널을 보지 못하고 dispatcher 호출이 하나 더 생긴다(5장).
- **`triton_op` 안의 커널은 모두 `wrap_triton`으로**: `triton_op` docstring은 본문에 PyTorch가 이해하는 연산과 `wrap_triton`으로 감싼 Triton 커널 호출만 두라고 적는다. compile 중에는 FakeTensor로 본문을 실행하기 때문이다.
- **Windows + UTF-8 모드 꺼짐 환경에서는 Triton 커널 주석을 ASCII로**: 5.1절의 `@jit functions should be defined in a Python file` 오류가 난다.
- **같은 이름을 다시 정의하면 덮어쓴다**: `custom_op`은 같은 `namespace::name`이 이미 있으면 앞의 `Library`를 지우고 새로 등록한다(`custom_ops.py`의 `get_library_allowing_overwrite`). 노트북에서 셀을 다시 실행할 때는 편하지만, 두 라이브러리가 같은 이름을 쓰면 나중에 import한 쪽이 이긴다. namespace는 프로젝트 이름으로 정한다.
- **배포**: `torch.export` 결과에는 `custom_op`과 `triton_op` 모두 연산자 노드로 남는다. ONNX 같은 다른 형식으로 내보낼 때 이 노드를 어떻게 바꿀지는 [모델 배포 경로 비교]({% post_url 2026-12-11-pytorch-deployment-export-onnx-tensorrt %})에서 다룬다.

## 9. 정리

- `torch.compile` 안에서 graph break를 내는 사용자 연산은 Dynamo가 읽지 못하는 코드이다. scipy ufunc와 pybind11 함수가 그 예이다. 이 환경(PyTorch 2.11)에서 numpy 코드와 Triton 커널 호출은 break 없이 추적됐다.
- `torch.library.custom_op`은 함수를 `torch.ops.ns.name` 연산자로 등록한다. 스키마는 타입 힌트에서 추론하고, `mutates_args`는 직접 적는다. 이렇게 등록한 함수는 그래프 안에서 불투명한 노드 하나가 된다.
- compile에는 `register_fake`(출력 메타데이터)가 필요하다. 학습에는 `register_autograd`가 필요하다. 장치별 구현은 `register_kernel`로 더한다. 이 셋은 dispatcher의 Meta, Autograd, 장치 키에 각각 등록된다.
- `torch.library.opcheck`는 스키마, autograd 등록, fake 커널, compile 결과를 검사한다. 이 글을 쓰며 낸 float64 승격 버그도 `test_faketensor`가 바로 짚었다.
- Triton 커널은 등록 없이도 compile된다. 연산자로 만들 때는 `triton_op` + `wrap_triton`을 쓴다. 그래야 Inductor가 커널을 생성 코드에 직접 넣는다.
- C++ 커널은 `TORCH_LIBRARY`/`TORCH_LIBRARY_IMPL`로 등록하고 fake 커널은 파이썬에서 붙인다.

`custom_op`이 실제로 등록한 dispatch key들이 호출 순서에서 어떻게 선택되는지는 다음 글 [PyTorch Dispatcher 구조]({% post_url 2026-06-17-pytorch-dispatcher %})에서 다룬다.

## 참고 자료

- PyTorch 문서, "torch.library": <https://docs.pytorch.org/docs/stable/library.html>
- PyTorch 튜토리얼, "PyTorch Custom Operators" (landing page): <https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html>
- PyTorch 튜토리얼, "Custom Python Operators": <https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html>
- PyTorch 튜토리얼, "Custom C++ and CUDA Operators": <https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html>
- PyTorch 튜토리얼, "Using User-Defined Triton Kernels with torch.compile": <https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html>
- PyTorch 소스 `torch/_library/custom_ops.py`(`custom_op`, `CustomOpDef._register_to_dispatcher`, `register_kernel`): <https://github.com/pytorch/pytorch/blob/main/torch/_library/custom_ops.py>
- PyTorch 소스 `torch/_library/triton.py`(`triton_op`, `wrap_triton`): <https://github.com/pytorch/pytorch/blob/main/torch/_library/triton.py>
- PyTorch 소스 `torch/library.py`(`register_fake`, `register_autograd`, `opcheck`): <https://github.com/pytorch/pytorch/blob/main/torch/library.py>
- PyTorch 소스 `torch/_higher_order_ops/triton_kernel_wrap.py`: <https://github.com/pytorch/pytorch/blob/main/torch/_higher_order_ops/triton_kernel_wrap.py>
- PyTorch 소스 `aten/src/ATen/native/README.md`(스키마 문법): <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md>
- NumPy NEP 50, "Promotion rules for Python scalars": <https://numpy.org/neps/nep-0050-scalar-promotion.html>
