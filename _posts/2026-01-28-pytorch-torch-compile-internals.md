---
title: "[PyTorch] torch.compile 내부: TorchDynamo, AOTAutograd, Inductor와 graph break 잡기"
date: 2026-01-28 19:16:00 +0900
last_modified_at: 2026-07-31 22:54:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, torch-compile, torchdynamo, aotautograd, inductor, triton, graph-break, performance]
description: "torch.compile은 TorchDynamo가 파이썬 바이트코드를 FX 그래프와 guard로 바꾸고, AOTAutograd가 forward·backward를 ATen 그래프로 펼치고, Inductor가 Triton 커널을 만드는 세 단계로 동작한다. 각 단계의 출력을 로그로 직접 읽고, graph break와 재컴파일을 재현해 고치고, 작은 Transformer 블록에서 mode별 속도와 컴파일 시간을 잰다."
math: true
---

> - **먼저 읽을 글**: [Autograd 그래프 내부]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}), [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})
> - **다루는 API**: `torch.compile`, `torch._dynamo.explain`, `TORCH_LOGS`, `torch.compiler.disable`, `torch._dynamo.mark_dynamic`, `torch.cond`
{: .prompt-tip }

> 모델 한 줄에 `torch.compile`을 붙였더니 첫 step이 10초 넘게 걸렸다. 그 뒤 step도 기대만큼 빨라지지 않았다. 로그에는 `Recompiling function`과 `Graph break`가 섞여 나온다. 무엇이 그래프로 바뀌었고, 어디서 끊겼고, 무엇 때문에 다시 컴파일되는지를 알아야 고칠 수 있다. 이 글에서는 세 단계의 출력을 하나씩 직접 열어 본다.

## 1. 한 번 돌려 보기: 그래프와 guard

`torch.compile`은 함수를 바로 바꾸지 않는다. 함수가 처음 호출될 때 바이트코드를 분석해 그래프를 만든다. 그 과정을 보려면 `TORCH_LOGS` 환경 변수로 로그 채널을 켠다. 아래 실행에서는 `TORCH_LOGS_FORMAT="%(message)s"`로 줄머리의 시각·파일 표시를 뺐다.

```python
# exp1_basic.py
import torch

def f(x, y):
    a = torch.sin(x)
    b = torch.cos(y)
    return a * b + 1

cf = torch.compile(f)
x = torch.randn(8, device="cuda")
y = torch.randn(8, device="cuda")
out = cf(x, y)
print("max diff:", (out - f(x, y)).abs().max().item())
```

```bash
TORCH_LOGS_FORMAT="%(message)s" TORCH_LOGS="graph_code,guards" /d/pytorch-blog-lab/labpy exp1_basic.py
```

`graph_code` 채널은 TorchDynamo가 잡은 FX 그래프를 파이썬 코드 모양으로 보여 준다.

```text
TRACED GRAPH
 ===== __compiled_fn_1_40fd6821_45fb_40d4_82f1_a2de9042bbe8 =====
 D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\fx\_lazy_graph_module.py class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[8][1]cuda:0", L_y_: "f32[8][1]cuda:0"):
        l_x_ = L_x_
        l_y_ = L_y_

        # File: D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp1_basic.py:4 in f, code: a = torch.sin(x)
        a: "f32[8][1]cuda:0" = torch.sin(l_x_);  l_x_ = None

        # File: D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp1_basic.py:5 in f, code: b = torch.cos(y)
        b: "f32[8][1]cuda:0" = torch.cos(l_y_);  l_y_ = None

        # File: D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp1_basic.py:6 in f, code: return a * b + 1
        mul: "f32[8][1]cuda:0" = a * b;  a = b = None
        add: "f32[8][1]cuda:0" = mul + 1;  mul = None
        return (add,)
```

타입 주석 `"f32[8][1]cuda:0"`은 dtype, shape, stride, 장치 순서이다. 그래프의 노드는 아직 `torch.sin`, `a * b` 같은 torch 수준 호출이다. 파이썬 코드 줄 번호도 노드마다 남는다.

`guards` 채널은 이 그래프를 다시 써도 되는 조건 목록을 보여 준다. 긴 줄은 오른쪽을 잘랐다.

```text
GUARDS:

TREE_GUARD_MANAGER:
+- RootGuardManager
| +- LAMBDA_GUARD: torch._functorch.aot_autograd.utils.top_saved_tensors_hooks ids == None  # _dynamo\output_graph.py:964 in init_ambient_guards
| +- GLOBAL_STATE: ___check_global_state() against {"allow_bf16_reduce":0,"allow_fp16_reduce":0,"allow_tf32":false,"autocast_state":{"cached_enabled":true,"dtype":[15,5,5,15,5,5,15,15,5,5],"enabled":[false,false,false,false,false,
| +- TORCH_FUNCTION_MODE_STACK: ___check_torch_function_mode_stack()
| +- DEFAULT_DEVICE: utils_device.CURRENT_DEVICE == None                           # _dynamo\output_graph.py:951 in init_ambient_guards
| +- GuardManager: source=L['x'], accessed_by=FrameLocalsGuardAccessor(key='x', framelocals_idx=0), type=<class 'torch.Tensor'>, tag_safe=(True, False)
| | +- TENSOR_MATCH: check_tensor(L['x'], Tensor, DispatchKeySet(CUDA, BackendSelect, ADInplaceOrView, AutogradCUDA), torch.float32, device=0, requires_grad=False, size=[8], stride=[1])  # a = torch.sin(x)  # 38-pytorch-torch-comp
| | +- NO_HASATTR: hasattr(L['x'], '_dynamo_dynamic_indices') == False           # a = torch.sin(x)  # 38-pytorch-torch-compile-internals\exp1_basic.py:4 in f
| | +- NO_TENSOR_ALIASING: check_no_aliasing(L['x'], L['y'])
...(L['y']도 같은 형태라 줄임)
| +- GuardManager: source=G, accessed_by=GlobalsGuardAccessor, type=<class 'dict'>, tag_safe=(False, False)
| | +- GuardManager: source=G['torch'], accessed_by=DictGetItemGuardAccessor('torch'), type=<class 'module'>, tag_safe=(False, False)
| | | +- ID_MATCH: ___check_obj_id(G['torch'], 1964030217328), type=<module 'torch' from 'D:\\pytorch-blog-lab\\.venv\\Lib\\site-packages\\torch\\__init__.py'>  # a = torch.sin(x)  # 38-pytorch-torch-compile-internals\exp1_basic.p
| | | +- GuardManager: source=G['torch'].cos, accessed_by=GetAttrGuardAccessor(cos), type=<class 'builtin_function_or_method'>, tag_safe=(True, False)
| | | | +- ID_MATCH: ___check_obj_id(G['torch'].cos, 1964078522080), type=<built-in method cos of type object at 0x00007FFB21FA6F80>  # b = torch.cos(y)  # 38-pytorch-torch-compile-internals\exp1_basic.py:5 in f
...
Guard eval latency = 46.30 us
max diff: 1.1920928955078125e-07
```

guard는 세 종류로 나뉜다.

- **전역 상태**: grad mode, autocast, `allow_tf32`, 스레드 수 같은 값이다. `torch.no_grad()` 안에서 부르면 이 guard가 실패하고 그래프를 새로 만든다.
- **입력 텐서**: `TENSOR_MATCH`가 dtype, 장치, `requires_grad`, size, stride를 확인한다. size=[8]이 그대로 박혀 있다. 다른 크기가 들어오면 재컴파일된다(4장).
- **전역 객체**: `G['torch'].sin`의 id까지 확인한다. 누군가 `torch.sin`을 다른 함수로 바꿔 끼우면 그래프가 무효가 된다.

호출할 때마다 이 guard 트리를 먼저 검사한다. 이 실행에서 guard 검사 지연은 46.30 us로 찍혔다. guard 평가 대부분은 C++(`torch/csrc/dynamo/guards.cpp`)로 옮겨져 있다.

## 2. 원리: 세 단계 파이프라인

`torch.compile(model)`의 기본 backend는 `"inductor"`이다. 이 backend는 세 컴포넌트를 차례로 지난다.

![torch.compile 파이프라인](/assets/img/posts/pytorch-torch-compile-internals/pipeline.webp)
_그림 1. TorchDynamo가 파이썬 프레임을 가로채 FX 그래프와 guard를 만들고, AOTAutograd가 forward·backward ATen 그래프로 펼치고, Inductor가 커널 코드를 만든다. (출처: 직접 작성)_

### 2.1 TorchDynamo: 바이트코드에서 FX 그래프로

TorchDynamo는 CPython의 frame evaluation API(PEP 523)를 쓴다. 파이썬 인터프리터가 함수 프레임을 실행하기 직전에 Dynamo의 콜백이 불린다(`torch/_dynamo/eval_frame.py`의 `set_eval_frame`). 콜백은 프레임의 바이트코드를 한 명령씩 기호 실행(symbolic execution)한다. 이 일은 `torch/_dynamo/symbolic_convert.py`의 `InstructionTranslator`가 맡는다.

기호 실행 중에는 텐서를 실제 값 대신 `TensorVariable`로 다룬다. 텐서 연산을 만나면 FX 그래프에 노드를 추가한다. 파이썬 상수, 리스트, `nn.Module` 속성 같은 것은 Dynamo가 값을 알고 있으므로 그래프 밖에서 미리 계산해 버린다. 그 대신 "이 값이 그대로일 때만 유효하다"는 guard를 남긴다(`torch/_dynamo/guards.py`).

Dynamo가 따라갈 수 없는 명령을 만나면 **graph break**가 난다. 그때까지 모은 노드로 그래프 하나를 끝내고, 문제의 명령은 원래 파이썬으로 실행한다. 나머지 바이트코드는 `torch_dynamo_resume_in_<함수>_at_<줄>`이라는 새 함수로 만든다. 이 resume 함수가 호출되면 Dynamo가 다시 가로채 두 번째 그래프를 만든다. 결과 그래프와 guard, 수정된 바이트코드는 `torch/_dynamo/output_graph.py`의 `OutputGraph`가 묶는다.

### 2.2 AOTAutograd: forward와 backward를 미리 함께

Dynamo가 넘긴 그래프는 forward만 담고 있다. 학습에서는 backward도 컴파일해야 속도가 난다. AOTAutograd(`torch/_functorch/aot_autograd.py`의 `aot_module_simplified`)는 forward 그래프를 실제로 한 번 추적하면서 autograd가 만들 backward까지 함께 기록한다. 이 joint 그래프를 forward와 backward로 다시 자른다. 이때 하는 일은 세 가지이다.

- **ATen 수준으로 내리기**: `torch.sin` 같은 호출이 `torch.ops.aten.sin.default` 같은 ATen 연산으로 바뀐다. decomposition 표에 있는 연산은 더 작은 연산으로 풀린다.
- **functionalization**: in-place 연산과 view 변경을 함수형 연산으로 바꾼다. 컴파일러는 메모리 별칭(aliasing)을 신경 쓰지 않아도 된다.
- **partition**: backward에 필요한 텐서 중 무엇을 저장하고 무엇을 다시 계산할지 정한다. Inductor는 min-cut 기반 `min_cut_rematerialization_partition`(`torch/_functorch/partitioners.py`)을 쓴다.

직접 보려면 각 단계의 그래프를 출력하는 backend를 만들면 된다. `aot_autograd` 헬퍼에 forward·backward용 컴파일러를 넘긴다. 여기서 컴파일러는 그래프 코드를 출력만 하고 그대로 실행한다.

```python
# exp5_aot.py (import 줄임)
from torch._dynamo.backends.common import aot_autograd
from torch._decomp import core_aten_decompositions
from functorch.compile import make_boxed_func

def show(tag):
    def compiler(gm, example_inputs):
        print(f"----- {tag} graph -----")
        print(gm.code.strip())
        return make_boxed_func(gm.forward)
    return compiler

def dynamo_backend(gm, example_inputs):
    print("----- Dynamo FX graph (torch level) -----")
    print(gm.code.strip())
    return aot_autograd(fw_compiler=show("AOT forward"), bw_compiler=show("AOT backward"),
                        decompositions=core_aten_decompositions())(gm, example_inputs)

def f(x, w):
    return F.gelu(x @ w).sum()

x = torch.randn(4, 8, requires_grad=True)
w = torch.randn(8, 8, requires_grad=True)
cf = torch.compile(f, backend=dynamo_backend)
loss = cf(x, w)
loss.backward()
print("grad ok:", torch.allclose(w.grad, torch.autograd.grad(f(x, w), w)[0], atol=1e-5))
```

```text
----- Dynamo FX graph (torch level) -----
def forward(self, L_x_ : torch.Tensor, L_w_ : torch.Tensor):
    l_x_ = L_x_
    l_w_ = L_w_
    matmul = l_x_ @ l_w_;  l_x_ = l_w_ = None
    gelu = torch._C._nn.gelu(matmul);  matmul = None
    sum_1 = gelu.sum();  gelu = None
    return (sum_1,)
----- AOT forward graph -----
def forward(self, primals_1, primals_2):
    mm = torch.ops.aten.mm.default(primals_1, primals_2)
    gelu = torch.ops.aten.gelu.default(mm)
    sum_1 = torch.ops.aten.sum.dim_IntList(gelu, []);  gelu = None
    return (sum_1, primals_1, primals_2, mm)
----- AOT backward graph -----
def forward(self, primals_1, primals_2, mm, tangents_1):
    expand = torch.ops.aten.expand.default(tangents_1, [4, 8]);  tangents_1 = None
    mul = torch.ops.aten.mul.Tensor(mm, 0.7071067811865476)
    erf = torch.ops.aten.erf.default(mul);  mul = None
    add = torch.ops.aten.add.Tensor(erf, 1);  erf = None
    mul_1 = torch.ops.aten.mul.Tensor(add, 0.5);  add = None
    mul_2 = torch.ops.aten.mul.Tensor(mm, mm)
    mul_3 = torch.ops.aten.mul.Tensor(mul_2, -0.5);  mul_2 = None
    exp = torch.ops.aten.exp.default(mul_3);  mul_3 = None
    mul_4 = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
    mul_5 = torch.ops.aten.mul.Tensor(mm, mul_4);  mm = mul_4 = None
    add_1 = torch.ops.aten.add.Tensor(mul_1, mul_5);  mul_1 = mul_5 = None
    mul_6 = torch.ops.aten.mul.Tensor(expand, add_1);  expand = add_1 = None
    permute = torch.ops.aten.permute.default(primals_1, [1, 0]);  primals_1 = None
    mm_1 = torch.ops.aten.mm.default(permute, mul_6);  permute = None
    permute_1 = torch.ops.aten.permute.default(primals_2, [1, 0]);  primals_2 = None
    mm_2 = torch.ops.aten.mm.default(mul_6, permute_1);  mul_6 = permute_1 = None
    return (mm_2, mm_1)
grad ok: True
```

세 그래프를 비교하면 단계별 차이가 드러난다.

1. Dynamo 그래프의 `x @ w`는 `@` 연산자 그대로이고, AOT 그래프에서는 `aten.mm.default`가 된다.
2. forward 그래프는 손실 `sum_1` 말고도 `primals_1`, `primals_2`, `mm`을 돌려준다. backward에서 쓸 저장 텐서(saved tensor)이다. eager autograd라면 `GeluBackward` 노드가 `mm` 결과를 붙잡고 있었을 것이다([Autograd 그래프 내부]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}) 참고). 여기서는 저장 텐서가 그래프의 출력·입력으로 드러난다.
3. backward 그래프에는 GELU 미분이 `erf`, `exp`, `mul`로 풀려 있다. $$\frac{d}{dx}\mathrm{GELU}(x) = \Phi(x) + x\,\phi(x)$$에서 $$\Phi(x)=0.5\,(1+\mathrm{erf}(x/\sqrt{2}))$$가 `mul_1`, $$x\,\phi(x)$$가 `mul_5`이다. 상수 0.3989…는 $$1/\sqrt{2\pi}$$이다. backward는 별도의 `GeluBackward` 커널 호출이 아니라 Inductor가 fusion할 수 있는 원소별 연산 묶음이 된다.

functionalization은 in-place 연산을 넣어 보면 드러난다.

```python
# exp5_aot.py 이어서
def g(x):
    y = x.clone()
    y.mul_(2)          # in-place
    y[0] = 0           # 인덱스 대입(in-place)
    return y.relu()
def fw_only(gm, ex):
    print(gm.code.strip()); return make_boxed_func(gm.forward)
print("----- functionalized graph (g) -----")
torch.compile(g, backend=aot_autograd(fw_compiler=fw_only))(torch.randn(4))
```

```text
----- functionalized graph (g) -----
def forward(self, arg0_1):
    clone = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    mul = torch.ops.aten.mul.Tensor(clone, 2);  clone = None
    _tensor_constant0 = self._tensor_constant0
    lift_fresh_copy = torch.ops.aten.lift_fresh_copy.default(_tensor_constant0);  _tensor_constant0 = None
    select_1 = torch.ops.aten.select.int(mul, 0, 0)
    copy = torch.ops.aten.copy.default(select_1, lift_fresh_copy);  select_1 = lift_fresh_copy = None
    select_scatter = torch.ops.aten.select_scatter.default(mul, copy, 0, 0);  mul = copy = None
    relu = torch.ops.aten.relu.default(select_scatter);  select_scatter = None
    return (relu,)
```

`y.mul_(2)`는 새 텐서를 만드는 `aten.mul.Tensor`가 됐다. `y[0] = 0`은 view에 쓰는 연산이었는데, "0번 행을 바꾼 새 텐서를 만든다"는 `select_scatter`로 바뀌었다. 그래프 안에는 밑줄로 끝나는 in-place 연산이 하나도 없다. 변형 연산은 `torch/_subclasses/functional_tensor.py`의 `FunctionalTensor`와 C++ functionalization 커널이 처리한다.

### 2.3 Inductor: ATen 그래프에서 커널로

Inductor(`torch/_inductor/compile_fx.py`의 `compile_fx`)는 AOTAutograd가 준 ATen 그래프를 받아 먼저 자체 IR로 바꾼다. 그다음 `torch/_inductor/scheduler.py`의 `Scheduler`가 노드를 묶는다. 원소별(pointwise) 연산과 reduction을 한 커널로 합치는 것이 **fusion**이다. 묶음마다 GPU에서는 Triton 커널(`torch/_inductor/codegen/triton.py`), CPU에서는 C++/OpenMP 커널을 생성한다. 행렬곱과 convolution은 기본 mode에서 cuBLAS·cuDNN을 그대로 부른다(`extern_kernels`). 5장에서 실제 생성 코드를 본다.

## 3. graph break 재현과 해결

graph break 하나마다 그래프가 둘로 갈린다. 경계에서는 컴파일된 코드에서 파이썬으로 나왔다가 다시 들어간다. 경계를 넘는 텐서는 메모리에 써야 하므로 그 사이의 fusion 기회도 사라진다. 먼저 `torch._dynamo.explain`으로 원인을 모아 본다. 이 함수는 넘겨받은 함수를 실제로 한 번 실행하면서 그래프 수, break 수, 이유를 모은다.

```python
# exp2_explain.py
import torch
import torch._dynamo as dynamo
import scipy

def f_print(x):
    y = x.relu()
    print("debug", y.shape)          # 1) print
    return y * 2

def f_item(x):
    y = x.sum()
    s = y.item()                      # 2) .item()
    return x * s

def f_branch(x):
    if x.sum() > 0:                   # 3) 데이터 의존 분기
        return x.sin()
    return x.cos()

def f_lib(x):
    y = x.cos()
    z = scipy.special.erf(y.cpu().numpy())   # 4) 추적 못 하는 라이브러리
    return torch.from_numpy(z).to(x.device) + 1

x = torch.randn(16, device="cuda")
for fn in [f_print, f_item, f_branch, f_lib]:
    dynamo.reset()
    ex = dynamo.explain(fn)(x)
    print(f"=== {fn.__name__}: graphs={ex.graph_count}, breaks={ex.graph_break_count}, ops={ex.op_count}")
    for i, br in enumerate(ex.break_reasons):
        print(f"  [{i}] {br.reason.splitlines()[0][:160]}")
        fs = br.user_stack[-1]
        print(f"      at {fs.name}:{fs.lineno}  {fs.line}")
```

```text
debug torch.Size([16])
=== f_print: graphs=2, breaks=1, ops=1
  [0] Failed to trace builtin operator
      at f_print:8  print("debug", y.shape)          # 1) print
=== f_item: graphs=2, breaks=1, ops=1
  [0] Unsupported Tensor.item() call with capture_scalar_outputs=False
      at f_item:13  s = y.item()                      # 2) .item()
=== f_branch: graphs=2, breaks=1, ops=1
  [0] generic_jump TensorVariable()
      at f_branch:17  if x.sum() > 0:                   # 3) 데이터 의존 분기
=== f_lib: graphs=2, breaks=1, ops=2
  [0] Unsupported method call
      at f_lib:23  z = scipy.special.erf(y.cpu().numpy())   # 4) 추적 못 하는 라이브러리
```

네 함수 모두 그래프 2개, break 1개가 났다. 원인 문자열에 break의 종류가 나온다.

- `print`: Dynamo가 부작용 있는 내장 함수를 그래프에 넣지 못한다.
- `.item()`: 텐서 값을 파이썬 숫자로 꺼내는 순간, 그 뒤 코드는 실제 값에 따라 달라질 수 있다. 기본 설정(`capture_scalar_outputs=False`)에서는 여기서 끊는다. GPU 텐서라면 이 지점에서 동기화도 일어난다([CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}) 참고).
- `if x.sum() > 0`: 분기 방향이 텐서 값에 달려 있다. `generic_jump TensorVariable()`은 조건부 점프 명령의 조건이 텐서라서 추적을 멈췄다는 뜻이다.
- `scipy.special.erf`: Dynamo가 모르는 C 확장 함수이다. 안을 들여다볼 수 없으므로 그래프 밖에서 실행한다.

`TORCH_LOGS="graph_breaks"`를 켜면 break마다 더 긴 설명과 사용자 코드 traceback이 나온다. `graph_code`와 함께 켜면 그래프가 어떻게 나뉘었는지 보인다. 그래프 구조만 볼 때는 `backend="eager"`를 쓰면 Inductor 컴파일을 건너뛰어 빠르다.

```python
# exp2b_break_graphs.py
def f_print(x):
    y = x.relu()
    print("debug", y.shape)          # graph break
    return y * 2

cf = torch.compile(f_print, backend="eager")   # 그래프 구조만 본다
cf(torch.randn(16))
```

```text
Graph break in user code at D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp2b_break_graphs.py:5
Graph Break Reason: Encountered graph break when attempting to trace CALL: a function call, e.g. f(x, y):

Failed to trace builtin operator
  Explanation: Dynamo does not know how to trace builtin operator `print` with argument types ['str', 'Size'] (has_kwargs False)
  Hint: Avoid calling builtin `print` with argument types ['str', 'Size']. Consider using an equivalent alternative function/method to `print`.
  Hint: If you are attempting to call a logging function (e.g. `print`), you can try adding it to `torch._dynamo.config.reorderable_logging_functions`.
  Hint: Please report an issue to PyTorch.
...(Developer debug context, 안내 링크, traceback 줄임)

TRACED GRAPH
 ===== __compiled_fn_2_dd4ffc1c_cf07_47fa_a787_cea7b4037a19 =====
 D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\fx\_lazy_graph_module.py class GraphModule(torch.nn.Module):
    def forward(self, L_x_: "f32[16][1]cpu"):
        l_x_ = L_x_

        # File: D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp2b_break_graphs.py:4 in f_print, code: y = x.relu()
        y: "f32[16][1]cpu" = l_x_.relu();  l_x_ = None
        return (y,)


TRACED GRAPH
 ===== __compiled_fn_5_cd125709_3ac9_484a_b9c5_bf0ccc5ed871 =====
 D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\fx\_lazy_graph_module.py class GraphModule(torch.nn.Module):
    def forward(self, L_y_: "f32[16][1]cpu"):
        l_y_ = L_y_

        # File: D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp2b_break_graphs.py:6 in torch_dynamo_resume_in_f_print_at_5, code: return y * 2
        mul: "f32[16][1]cpu" = l_y_ * 2;  l_y_ = None
        return (mul,)


debug torch.Size([16])
```

첫 그래프는 `relu`에서 끝나고 `y`를 돌려준다. 두 번째 그래프의 위치 표시는 `torch_dynamo_resume_in_f_print_at_5`이다. 2.1절에서 말한 resume 함수가 실제로 만들어져 Dynamo에 다시 잡혔다는 뜻이다. `y`는 두 그래프 사이에서 메모리에 쓰였다가 다시 읽힌다.

### 3.1 고치는 방법

원인별로 고친 함수를 같은 방식으로 확인했다.

```python
# exp3_fix.py (import 줄임)
def f_item_fixed(x):
    s = x.sum()                 # 텐서로 유지
    return x * s

def f_branch_fixed(x):
    return torch.where(x.sum() > 0, x.sin(), x.cos())

def f_branch_cond(x):
    return torch.cond(x.sum() > 0, lambda t: t.sin(), lambda t: t.cos(), (x,))

@torch.compiler.disable
def log_shape(y):
    print("debug", y.shape)

def f_print_disabled(x):
    y = x.relu()
    log_shape(y)
    return y * 2

x = torch.randn(16, device="cuda")
for fn in [f_item_fixed, f_branch_fixed, f_branch_cond, f_print_disabled]:
    dynamo.reset()
    ex = dynamo.explain(fn)(x)
    print(f"=== {fn.__name__}: graphs={ex.graph_count}, breaks={ex.graph_break_count}")
    for br in ex.break_reasons:
        print("   reason:", br.reason.splitlines()[0][:120])

# capture_scalar_outputs로 .item()을 그래프 안에
dynamo.reset()
torch._dynamo.config.capture_scalar_outputs = True
def f_item(x):
    s = x.sum().item()
    return x * s
ex = dynamo.explain(f_item)(x)
print(f"=== f_item + capture_scalar_outputs: graphs={ex.graph_count}, breaks={ex.graph_break_count}")
torch._dynamo.config.capture_scalar_outputs = False

# fullgraph=True: graph break를 오류로
dynamo.reset()
def f_print(x):
    y = x.relu()
    print("debug")
    return y * 2
try:
    torch.compile(f_print, fullgraph=True)(x)
except Exception as e:
    print("=== fullgraph=True ->", type(e).__name__)
    print("\n".join(str(e).splitlines()[:8]))
```

```text
=== f_item_fixed: graphs=1, breaks=0
=== f_branch_fixed: graphs=1, breaks=0
=== f_branch_cond: graphs=1, breaks=0
debug torch.Size([16])
=== f_print_disabled: graphs=2, breaks=1
   reason: Skip calling `torch.compiler.disable()`d function
=== f_item + capture_scalar_outputs: graphs=1, breaks=0
=== fullgraph=True -> Unsupported
Failed to trace builtin operator
  Explanation: Dynamo does not know how to trace builtin operator `print` with argument types ['str'] (has_kwargs False)
  Hint: Avoid calling builtin `print` with argument types ['str']. Consider using an equivalent alternative function/method to `print`.
  Hint: If you are attempting to call a logging function (e.g. `print`), you can try adding it to `torch._dynamo.config.reorderable_logging_functions`.
  Hint: Please report an issue to PyTorch.

  Developer debug context: builtin print [<class 'torch._dynamo.variables.constant.ConstantVariable'>] False
```

원인별 결과를 표로 정리했다.

| 원인 | Before | After | break |
|---|---|---|---|
| `.item()` | 파이썬 숫자로 꺼내 곱함 | 0차원 텐서 그대로 곱함 | 1 → **0** |
| `.item()` (값이 꼭 필요할 때) | 기본 설정 | `capture_scalar_outputs=True` | 1 → **0** |
| 데이터 의존 `if` | 파이썬 `if` | `torch.where` (두 쪽 다 계산) | 1 → **0** |
| 데이터 의존 `if` (계산이 큰 분기) | 파이썬 `if` | `torch.cond` (한쪽만 실행) | 1 → **0** |
| `print`, 외부 라이브러리 | 함수 안에서 직접 호출 | `@torch.compiler.disable` 함수로 격리 | 1 → 1 |

`torch.compiler.disable`은 break를 없애지 않는다. 표시한 함수 안으로 Dynamo가 들어가지 않게 할 뿐이다. 원래 그 안에서 break가 여러 번 나거나 추적 자체가 오래 걸리는 경우에 쓴다. 디버깅용 `print`는 지우는 편이 낫다. 로깅을 남겨야 하면 `torch._dynamo.config.reorderable_logging_functions`에 함수를 등록하는 방법도 있다. 이 설정은 로그 호출을 그래프 실행 뒤로 미뤄 break를 피한다(위 Hint 문구).

`torch.where`는 두 분기를 모두 계산한다. 분기 한쪽이 무거우면 `torch.cond`가 맞다. `torch.cond`는 두 분기를 각각 하위 그래프로 추적하고 실행 때 하나만 돌린다. PyTorch 2.11의 `torch.cond` docstring(`torch/_higher_order_ops/cond.py`)은 이 함수를 prototype 기능으로 표시하고, 두 분기의 출력 shape·dtype이 같아야 한다고 적는다.

`fullgraph=True`는 break가 나는 순간 `Unsupported` 예외를 낸다. 모델 전체를 그래프 하나로 만들어야 하는 경우(CUDA Graph, `torch.export`)에 쓰고, 개발 중에 break가 새로 생기지 않게 막는 용도로도 쓴다.

## 4. 재컴파일과 dynamic shapes

guard가 실패하면 Dynamo는 같은 함수를 다시 컴파일한다. 가장 흔한 원인은 입력 shape이다. 배치 크기 8, 16, 32, 64를 차례로 넣고 컴파일 횟수를 셌다. `CompileCounter`는 backend가 불린 횟수(=만든 그래프 수)를 세는 테스트용 backend이다.

```python
# exp4_recompile.py
import torch
import torch._dynamo as dynamo
from torch._dynamo.testing import CompileCounter

def f(x):
    return (x * 2).relu().sum(dim=-1)

def run(label, compile_kw, shapes, mark=False):
    dynamo.reset()
    cnt = CompileCounter()
    cf = torch.compile(f, backend=cnt, **compile_kw)
    for n in shapes:
        x = torch.randn(n, 64)
        if mark:
            torch._dynamo.mark_dynamic(x, 0)
        cf(x)
    print(f"{label:28s} shapes={shapes} -> frame_count={cnt.frame_count}")

shapes = [8, 16, 32, 64]
run("default(dynamic=None)", {}, shapes)
run("dynamic=False", {"dynamic": False}, shapes)
run("mark_dynamic(x, 0)", {}, shapes, mark=True)
```

```text
Recompiling function f in D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp4_recompile.py:5
    triggered by the following guard failure(s):
    - 0/0: tensor 'x' size mismatch at index 0. expected 8, actual 16
Recompiling function f in D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp4_recompile.py:5
    triggered by the following guard failure(s):
    - 0/0: tensor 'x' size mismatch at index 0. expected 8, actual 16
Recompiling function f in D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp4_recompile.py:5
    triggered by the following guard failure(s):
    - 0/1: tensor 'x' size mismatch at index 0. expected 16, actual 32
    - 0/0: tensor 'x' size mismatch at index 0. expected 8, actual 32
Recompiling function f in D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp4_recompile.py:5
    triggered by the following guard failure(s):
    - 0/2: tensor 'x' size mismatch at index 0. expected 32, actual 64
    - 0/1: tensor 'x' size mismatch at index 0. expected 16, actual 64
    - 0/0: tensor 'x' size mismatch at index 0. expected 8, actual 64
default(dynamic=None)        shapes=[8, 16, 32, 64] -> frame_count=2
dynamic=False                shapes=[8, 16, 32, 64] -> frame_count=4
mark_dynamic(x, 0)           shapes=[8, 16, 32, 64] -> frame_count=1
```

`TORCH_LOGS="recompiles"` 로그가 세 설정의 출력과 섞여 있다. 첫 묶음은 기본 설정, 다음 세 묶음은 `dynamic=False`에서 나왔다. `0/0`, `0/1`은 "프레임 0의 0번째, 1번째 컴파일 결과"이다. 새 입력이 오면 캐시된 결과의 guard를 하나씩 검사하고, 모두 실패해야 재컴파일한다.

| 설정 | 동작 | 그래프 수 (shape 4종) |
|---|---|---|
| `dynamic=None` (기본) | 첫 번째는 정적, shape이 바뀌면 그 차원을 동적으로 다시 컴파일(automatic dynamic) | 2 |
| `dynamic=False` | 항상 정적. shape마다 새 그래프 | 4 |
| `mark_dynamic(x, 0)` | 처음부터 0번 차원을 동적으로 | **1** |

기본 설정의 두 번째 그래프를 `graph_code`와 `dynamic` 로그로 보면 shape 자리에 기호가 들어가 있다.

```python
# exp4b_dynamic_graph.py
cf = torch.compile(f, backend="eager")
for n in [8, 16]:
    cf(torch.randn(n, 64))
```

```text
...(첫 그래프는 f32[8, 64] 정적 그래프라 줄임)
create_symbol s77 = 16 for L['x'].size()[0] [2, int_oo] return (x * 2).relu().sum(dim=-1)  # 38-pytorch-torch-compile-internals\exp4b_dynamic_graph.py:4 in f (_dynamo\variables\builder.py:4049 in <lambda>), for more info run with TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL="s77" or to suppress this message run with TORCHDYNAMO_EXTENDED_ADVICE="0"
TRACED GRAPH
 ===== __compiled_fn_3_98eff847_df17_4b7c_8a0c_b84ce2fefc5f =====
 D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\fx\_lazy_graph_module.py class GraphModule(torch.nn.Module):
    def forward(self, s77: "Sym(s77)", L_x_: "f32[s77, 64][64, 1]cpu"):
        l_x_ = L_x_
        # File: D:\pytorch-blog-lab\38-pytorch-torch-compile-internals\exp4b_dynamic_graph.py:4 in f, code: return (x * 2).relu().sum(dim=-1)
        mul: "f32[s77, 64][64, 1]cpu" = l_x_ * 2;  l_x_ = None
        relu: "f32[s77, 64][64, 1]cpu" = mul.relu();  mul = None
        sum_1: "f32[s77][1]cpu" = relu.sum(dim = -1);  relu = None
        return (sum_1,)
produce_guards
```

배치 차원이 `s77`이라는 기호(SymInt)가 됐다. 기호의 범위는 `[2, int_oo]`이다. 크기 0과 1은 범위에서 빠진다. PyTorch는 0·1 크기를 특수하게 다루므로(broadcast, 빈 텐서) 이 두 값은 따로 특수화한다(0/1 specialization). 배치 크기 1이 들어오면 동적 그래프가 있어도 정적 그래프를 하나 더 만든다는 뜻이다.

재컴파일 횟수에는 상한이 있다. `torch/_dynamo/config.py`의 `recompile_limit`가 8이다. 한 함수가 8번 넘게 재컴파일되면 Dynamo는 경고를 내고 그 함수를 eager로 실행한다. 학습 중에 갑자기 느려지는 원인 중 하나가 이것이다. 가변 길이 시퀀스라면 padding으로 길이 버킷을 몇 개로 줄이거나 `mark_dynamic`을 쓴다. dynamic 그래프는 shape을 상수로 박아 둘 수 없으므로 정적 그래프보다 커널이 조금 느릴 수 있다.

shape 말고도 재컴파일을 부르는 것이 많다. 1장의 guard 목록에 있던 항목들이다. `model.train()`·`model.eval()` 전환, `requires_grad` 변경, `torch.no_grad()` 여부, 모듈 속성으로 둔 파이썬 정수·문자열 값의 변화가 여기에 든다. `TORCH_LOGS="recompiles"`가 실패한 guard를 정확히 알려 준다.

## 5. Inductor가 만든 Triton 코드 읽기

`TORCH_LOGS="output_code"`를 켜면 Inductor가 생성한 파이썬 모듈 전체가 출력된다. 행렬곱 뒤에 bias 더하기, GELU, 스케일·이동을 붙인 함수를 컴파일했다.

```python
# exp6_output_code.py
import torch

def f(x, w, b):
    y = x @ w                      # 행렬곱 -> 외부 커널(cuBLAS)
    y = y + b                      # 이하 pointwise는 한 커널로 fusion 기대
    y = torch.nn.functional.gelu(y)
    return y * 0.5 + 1.0

x = torch.randn(256, 512, device="cuda")
w = torch.randn(512, 512, device="cuda")
b = torch.randn(512, device="cuda")
cf = torch.compile(f)
out = cf(x, w, b)
torch.cuda.synchronize()
print("max diff:", (out - f(x, w, b)).abs().max().item())
```

출력은 160줄이다. 그중 Triton 커널과 이를 부르는 `call` 함수만 옮긴다. 커널 앞의 `@triton_heuristics.pointwise(...)` 장식자 인자(장치 정보, autotune 설정)는 줄였다.

```text
triton_poi_fused_add_gelu_mul_0 = async_compile.triton('triton_poi_fused_add_gelu_mul_0', '''
import triton
import triton.language as tl
...(import, @triton_heuristics.pointwise 인자 줄임)
@triton.jit
def triton_poi_fused_add_gelu_mul_0(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 512)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tmp11 = tmp10 * tmp3
    tmp12 = tmp11 + tmp8
    tl.store(in_out_ptr0 + (x2), tmp12, None)
''', device_str='cuda')
...
    def call(self, args):
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        assert_size_stride(arg0_1, (256, 512), (512, 1))
        assert_size_stride(arg1_1, (512, 512), (512, 1))
        assert_size_stride(arg2_1, (512, ), (1, ))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((256, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [y], Original ATen: [aten.mm]
            extern_kernels.mm(arg0_1, arg1_1, out=buf0)
            del arg0_1
            del arg1_1
            buf1 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [y_1, y_2, mul, add_1], Original ATen: [aten.add, aten.gelu, aten.mul]
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_gelu_mul_0.run(buf1, arg2_1, 131072, stream=stream0)
            del arg2_1
        return (buf1, )
...
Output code written to: C:\Users\qesdf\AppData\Local\Temp\torchinductor_qesdf\sq\csqbi6g4et26kiwg5x4tdlzzjdclphmpw3ekuhu4x2375av5qhlv.py
max diff: 2.384185791015625e-07
```

이 코드에서 읽을 것은 다섯 가지이다.

1. **커널 이름**: `triton_poi_fused_add_gelu_mul_0`에서 `poi`는 pointwise, `fused_add_gelu_mul`은 합친 ATen 연산이다. reduction이 섞이면 `red`, persistent reduction이면 `per`가 붙는다.
2. **fusion 결과**: `y + b`, `gelu`, `* 0.5`, `+ 1.0` 네 연산이 커널 하나가 됐다. eager라면 원소별 커널 4개가 각각 256×512 텐서를 읽고 썼다. 여기서는 `tl.load` 2번(행렬곱 결과, bias)과 `tl.store` 1번뿐이다. 중간 결과는 레지스터(`tmp2`~`tmp12`)에만 있다.
3. **bias broadcast**: `x0 = xindex % 512`로 bias의 열 위치를 계산한다. `eviction_policy='evict_last'`는 여러 블록이 다시 읽을 bias를 캐시에 오래 남기라는 힌트이다.
4. **행렬곱은 외부 커널**: `extern_kernels.mm`이 cuBLAS를 부른다. 기본 mode에서는 행렬곱을 Triton으로 만들지 않는다. `max-autotune` mode에서는 Triton 행렬곱 템플릿과 cuBLAS를 실제로 돌려 보고 빠른 쪽을 고른다. 단, 템플릿 사용 조건에 SM 수 검사가 있다(`torch/_inductor/utils.py`의 `is_big_gpu`, 기준 68개 = RTX 3080). RTX 3060은 SM이 28개라서 이 환경에서는 `Not enough SMs to use max_autotune_gemm mode` 경고가 나고 행렬곱은 계속 cuBLAS로 간다.
5. **버퍼 재사용**: `buf1 = buf0; del buf0  # reuse`와 커널 인자 이름 `in_out_ptr0`은 행렬곱 결과 버퍼에 최종 결과를 덮어쓴다는 뜻이다. 출력용 메모리를 따로 잡지 않는다.

`call` 함수 맨 앞의 `assert_size_stride`는 Inductor가 가정한 shape·stride를 런타임에 확인한다. 커널 안의 `xnumel = 131072`처럼 크기가 상수로 박혀 있는 것은 정적 shape으로 컴파일했기 때문이다. 4장의 dynamic 그래프였다면 이 크기는 상수가 아니라 실행할 때 넘기는 인자가 된다.

생성된 파일은 로그 마지막 줄의 경로(`%TEMP%\torchinductor_<사용자>\...`)에 남는다. 파일에는 직접 실행했을 때 그 커널만 벤치마크하는 코드도 들어 있다. 이 디렉터리가 Inductor의 FX graph cache와 Triton 커널 캐시이기도 하다. 6장에서 캐시 유무에 따라 첫 실행 시간이 어떻게 달라지는지 잰다. Triton 커널을 직접 짜는 방법은 [Triton으로 fused softmax 커널 작성]({% post_url 2026-04-09-triton-fused-softmax %})에서 다룬다.

## 6. mode 비교와 측정

`mode`는 Inductor 설정 묶음이다. 정의는 `torch/_inductor/__init__.py`의 `list_mode_options`에 있다. `reduce-overhead`는 `triton.cudagraphs=True`, `max-autotune`은 여기에 `max_autotune=True`, `coordinate_descent_tuning=True`를 더한다.

측정 대상은 pre-LN Transformer 블록 4층(d=512, head 8, SDPA, FP32, `dynamic=False`)이다(`bench.py`, `bench_alt.py`). 측정 중 같은 PC의 다른 프로그램(게임)이 GPU를 쓰고 있었다. 그래서 정상 상태 시간은 eager 모델과 compile 모델을 한 프로세스에서 10회씩 번갈아 10라운드 재고(워밍업 10회), CUDA Event 시간의 중앙값을 비교했다. 절대 시간보다 비율을 봐야 한다.

| 경우 | eager | default | reduce-overhead | max-autotune |
|---|---|---|---|---|
| 추론 B=1, T=64 | 1.00× | 1.36× | 2.95× | **3.20×** |
| 추론 B=16, T=256 | 1.00× | 1.00× | 1.01× | **1.01×** |
| 학습 step B=16, T=256 | 1.00× | 1.02× | 1.02× | **1.04×** |

![mode별 속도 향상](/assets/img/posts/pytorch-torch-compile-internals/speedup.webp)
_그림 2. 작은 입력에서는 CUDA Graph가 있는 mode가 3배 가까이 빨랐고, 행렬곱이 대부분인 큰 입력에서는 차이가 거의 없었다. (출처: 직접 작성)_

작은 입력에서 이득이 큰 이유는 커널 실행 오버헤드이다. profiler로 B=1 forward 한 번의 CUDA 커널 수를 세면 eager 56개, default 49개였다(`count_kernels.py`). LayerNorm·residual 더하기가 `triton_per_fused_add_addmm_native_layer_norm_view_1` 같은 커널로 합쳐졌다. 이 크기에서는 커널마다 CPU 쪽 실행 비용이 GPU 계산보다 커서, CUDA Graph로 실행 전체를 한 번에 내보내는 `reduce-overhead`가 크게 앞선다. B=16에서는 FP32 행렬곱(cuBLAS)이 시간 대부분을 차지하는데, 5장에서 본 것처럼 행렬곱은 compile 뒤에도 같은 cuBLAS 커널이라 차이가 0~4%에 그쳤다. 이 GPU에서는 `max-autotune`의 Triton 행렬곱 템플릿도 꺼져 있다(SM 28개 < 68개).

첫 호출 시간(컴파일 포함)은 캐시 디렉터리를 비운 새 프로세스에서 한 번씩 쟀다(`bench.py`, 다른 실험과 동시에 돌리지 않음, 반복 1회라 대략값).

| 첫 호출 | eager | default | reduce-overhead | max-autotune | default (캐시 있음) |
|---|---|---|---|---|---|
| 추론 B=1 | 0.12 s | 4.5 s | 8.6 s | 19.8 s | 1.7 s |
| 추론 B=16 | 0.02 s | 3.3 s | 5.7 s | 21.6 s | **0.29 s** |
| 학습 step | 0.13 s | 10.2 s | 18.3 s | 68.7 s | **0.51 s** |

![첫 호출 시간](/assets/img/posts/pytorch-torch-compile-internals/compile_time.webp)
_그림 3. max-autotune은 후보 커널을 실제로 돌려 보느라 학습 step 첫 호출이 약 69초 걸렸고, 캐시가 남아 있으면 default의 첫 호출은 1초 안팎으로 줄었다. (출처: 직접 작성)_

학습 step은 forward·backward 그래프를 둘 다 컴파일하므로 추론보다 오래 걸린다. 캐시가 있을 때 B=1 첫 호출이 1.7초로 남는 것은 그 프로세스의 첫 컴파일이라 Dynamo 추적과 Triton·CUDA 초기화가 들어가기 때문으로 보인다. 그래프를 분석하는 Dynamo 단계는 캐시되지 않고 매번 다시 돈다.

## 7. 함정과 체크리스트

- **첫 step 시간으로 판단하지 않는다**: 컴파일은 첫 호출 때 일어난다. 학습 루프 벤치마크는 워밍업을 몇 step 넣고 잰다. 학습 모델은 forward·backward 그래프를 따로 컴파일하므로 backward의 첫 호출도 느리다.
- **graph break부터 센다**: `torch._dynamo.explain(model)(x)`로 그래프 수와 이유를 본다. 학습 step 함수 안의 `loss.item()` 로깅, 디버그 `print`, 데이터 의존 `if`가 흔한 원인이다. break가 남아도 동작은 맞지만 그래프 경계마다 fusion이 끊긴다.
- **break 없애기 순서**: 텐서로 유지 → `torch.where`/`torch.cond` → `capture_scalar_outputs` → `torch.compiler.disable`로 격리. 배포·CUDA Graph용이면 `fullgraph=True`로 회귀를 막는다.
- **재컴파일 로그를 켠다**: `TORCH_LOGS="recompiles"`를 쓴다. shape, `train()`/`eval()`, `no_grad`, `requires_grad`, 파이썬 상수 속성이 guard에 들어간다. `recompile_limit`(기본 8)을 넘으면 그 함수는 경고를 내고 eager로 돈다.
- **가변 shape**: 기본 automatic dynamic이 두 번째 shape부터 동적 그래프를 만든다. 첫 shape부터 동적으로 하려면 `mark_dynamic`을 쓴다. 크기 0·1은 따로 특수화된다.
- **`reduce-overhead`의 조건**: CUDA Graph는 입력 주소·shape이 고정되어야 하고, 출력 텐서는 다음 replay 때 덮어쓰인다. 출력을 step 사이에 보관하려면 `.clone()`한다. 자세한 제약은 CUDA Graphs 글에서 다룬다.
- **`max-autotune`은 컴파일이 길다**: 후보 커널을 실제로 돌려 보고 고른다. 이 환경(SM 28개)에서는 행렬곱 템플릿이 꺼져 있어 얻는 것이 적었다. 큰 GPU에서는 결과가 다를 수 있다.
- **캐시를 살린다**: Inductor 캐시(`TORCHINDUCTOR_CACHE_DIR`, 기본 `%TEMP%\torchinductor_<사용자>`)가 있으면 두 번째 실행부터 컴파일 시간이 크게 준다. 컨테이너·CI에서는 이 디렉터리를 보존하거나 공유한다.
- **수치 차이**: Inductor는 연산 순서를 바꾸고 fusion하므로 eager와 마지막 자리가 다를 수 있다(이 글 실험에서 FP32 최대 차이 2.4e-7). 정확도 비교는 허용 오차로 한다.
- **Windows**: PyTorch 튜토리얼 "How to use torch.compile on Windows CPU/XPU"는 Inductor의 C++ 코드 생성에 C++ 컴파일러(MSVC)가 필요하다고 안내한다. 이 환경은 MSVC(cl.exe)와 `triton-windows` 패키지로 CPU·CUDA 코드 생성을 모두 돌렸다.

## 8. 정리

`torch.compile`은 세 단계로 동작한다. TorchDynamo는 PEP 523 hook으로 프레임을 가로채 바이트코드를 기호 실행하고 FX 그래프와 guard를 만든다. 따라갈 수 없는 코드를 만나면 graph break를 내고 나머지를 resume 함수로 넘긴다. AOTAutograd는 forward와 backward를 ATen 연산 그래프로 펼치고, in-place 연산을 함수형으로 바꾸고, backward에 저장할 텐서를 정한다. Inductor는 원소별 연산을 묶어 Triton 커널을 만들고 행렬곱은 cuBLAS에 맡긴다.

이 환경에서 재 보니 이득은 커널 실행 오버헤드가 두드러지는 작은 입력에서 컸고, 행렬곱이 대부분인 큰 입력에서는 작았다. 첫 실행 비용은 default mode 학습 step 기준 약 10초(max-autotune은 약 69초)였고, 캐시가 있으면 0.5초로 줄었다. 작은 입력 추론은 reduce-overhead로 2.95배 빨라졌다.

다음 글 [CUDA Graphs]({% post_url 2026-02-04-pytorch-cuda-graphs %})에서는 `reduce-overhead` mode 안에서 쓰이는 CUDA Graph를 직접 capture·replay해 본다. 직접 만든 연산을 `torch.compile`에 graph break 없이 넣는 방법은 [torch.library로 커스텀 op 등록과 torch.compile 호환]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})에서 다룬다.

## 참고 자료

- PyTorch 문서, `torch.compile` — <https://docs.pytorch.org/docs/stable/generated/torch.compile.html>
- PyTorch 문서, torch.compiler 개요 — <https://docs.pytorch.org/docs/stable/torch.compiler.html>
- PyTorch 문서, TorchDynamo Deep Dive — <https://docs.pytorch.org/docs/stable/torch.compiler_dynamo_deepdive.html>
- PyTorch 문서, Dynamic Shapes — <https://docs.pytorch.org/docs/stable/torch.compiler_dynamic_shapes.html>
- PyTorch 문서, torch.compile Troubleshooting — <https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html>
- PyTorch 문서, `torch.cond` — <https://docs.pytorch.org/docs/stable/generated/torch.cond.html>
- PyTorch 문서, `torch._logging.set_logs` (`TORCH_LOGS` 채널) — <https://docs.pytorch.org/docs/stable/generated/torch._logging.set_logs.html>
- PyTorch 튜토리얼, Introduction to torch.compile — <https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>
- PyTorch 튜토리얼, How to use torch.compile on Windows CPU/XPU — <https://docs.pytorch.org/tutorials/unstable/inductor_windows.html>
- PEP 523, Adding a frame evaluation API to CPython — <https://peps.python.org/pep-0523/>
- Ansel et al., PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation (ASPLOS 2024) — <https://docs.pytorch.org/assets/pytorch2-2.pdf>
- PyTorch 소스, `torch/_dynamo/eval_frame.py`, `symbolic_convert.py`, `output_graph.py`, `guards.py`, `config.py` — <https://github.com/pytorch/pytorch/tree/main/torch/_dynamo>
- PyTorch 소스, `torch/_functorch/aot_autograd.py`, `partitioners.py` — <https://github.com/pytorch/pytorch/tree/main/torch/_functorch>
- PyTorch 소스, `torch/_inductor/compile_fx.py`, `scheduler.py`, `codegen/triton.py`, `utils.py`(`is_big_gpu`), `__init__.py`(`list_mode_options`) — <https://github.com/pytorch/pytorch/tree/main/torch/_inductor>
