---
title: "[PyTorch] 모델 배포 경로 비교: TorchScript, torch.export, ONNX, TensorRT"
date: 2026-12-11 23:01:00 +0900
categories: [PyTorch, Deployment]
tags: [pytorch, deployment, torchscript, torch-export, aotinductor, onnx, onnxruntime, tensorrt]
description: "학습한 PyTorch 모델을 파이썬 밖이나 더 빠른 런타임에서 돌리는 경로는 TorchScript, torch.export와 AOTInductor, ONNX와 ONNX Runtime, TensorRT로 나뉜다. ResNet-50과 작은 Transformer를 네 경로로 내보내고, trace가 분기를 굳히는 실패를 재현하고, RTX 3060에서 정확도와 latency를 비교한다."
---

> - **먼저 읽을 글**: [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %}), [torch.library 커스텀 op]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})
> - **다루는 API**: `torch.jit.trace`, `torch.jit.script`, `torch.export.export`, `torch.export.Dim`, `torch.cond`, `torch._inductor.aoti_compile_and_package`, `torch.onnx.export`, `onnxruntime.InferenceSession`
{: .prompt-tip }

> 학습을 마친 모델을 서비스에 올리려고 한다. 추론 서버는 파이썬 없이 C++로 돌려야 하고, latency는 지금보다 줄여야 한다. 검색하면 TorchScript, `torch.export`, ONNX, TensorRT가 모두 나온다. 어느 글은 TorchScript로 저장하라고 하고, 어느 글은 TorchScript가 deprecated라고 한다. 같은 모델을 네 경로로 직접 내보내 보면 무엇이 깨지고 무엇이 빨라지는지 알 수 있다.

## 1. 배포 경로 지도

PyTorch 2.11 기준으로 eager 모델을 밖으로 꺼내는 길은 네 갈래이다.

1. **TorchScript**: `torch.jit.trace`나 `torch.jit.script`로 TorchScript IR을 만들고 `.pt`로 저장한다. C++ libtorch의 `torch::jit::load`로 불러 파이썬 없이 실행한다. PyTorch 2.5부터 문서에 deprecated로 표시되어 있다.
2. **torch.export → AOTInductor**: `torch.export.export`가 모델을 ATen 연산만 남은 그래프인 `ExportedProgram`으로 만든다. `torch._inductor.aoti_compile_and_package`가 이 그래프를 Inductor로 컴파일해 공유 라이브러리(.so/.pyd)가 든 `.pt2` 패키지를 만든다. C++에서는 `AOTIModelPackageLoader`로 불러 실행한다.
3. **ONNX → ONNX Runtime**: `torch.onnx.export`가 ONNX 파일을 만든다. 2.9부터 `dynamo=True`가 기본값이고, 이 경로도 내부에서 `torch.export`로 그래프를 얻는다. ONNX Runtime이 이 파일을 CUDA Execution Provider(EP)나 TensorRT EP로 실행한다.
4. **TensorRT**: NVIDIA의 추론 최적화 라이브러리이다. ONNX 파일을 TensorRT 엔진으로 빌드한다. 이 글에서는 ONNX Runtime의 TensorRT EP를 거쳐 쓴다. 이 EP는 ONNX 그래프 가운데 TensorRT가 받는 부분을 엔진으로 빌드하고, 나머지를 CUDA EP에 넘긴다.

`torch.compile`은 같은 Inductor를 쓰지만 파이썬 프로세스 안에서 JIT으로 컴파일한다. 산출물을 파일로 내보내는 경로가 아니므로 비교 기준으로만 둔다.

![배포 경로 지도](/assets/img/posts/pytorch-deployment-export-onnx-tensorrt/map.webp)
_그림 1. eager 모델에서 출발하는 배포 경로이다. torch.export가 AOTInductor와 ONNX의 공통 입구이다. (출처: 직접 작성)_

| 경로 | 산출물 | 실행 런타임 | 파이썬 없이 실행 | 동적 shape 선언 |
|---|---|---|---|---|
| TorchScript trace | `.pt`(TorchScript IR) | libtorch | 가능 | 따로 없음(trace한 연산을 그대로 기록) |
| TorchScript script | `.pt` | libtorch | 가능 | 따로 없음 |
| torch.export | `.pt2`(ExportedProgram) | PyTorch(`ep.module()`) | 아니오(중간 표현) | `Dim` |
| AOTInductor | `.pt2`(컴파일된 .so/.pyd + 가중치) | libtorch + AOTI 런타임 | 가능 | `Dim`(export에서 물려받음) |
| ONNX | `.onnx`(+ `.onnx.data`) | ONNX Runtime, TensorRT 등 | 가능 | `dynamic_shapes`의 `Dim` |

## 2. 데이터 의존 분기: trace가 분기를 굳히는 문제

경로를 가르는 첫 번째 기준은 제어 흐름이다. 입력 값에 따라 갈라지는 분기가 있는 모듈로 네 방법을 시험했다.

```python
import torch, warnings
warnings.simplefilter("always")

class Gate(torch.nn.Module):
    # 입력 값에 따라 갈라지는 데이터 의존 분기
    def forward(self, x):
        if x.sum() > 0:
            return x * 2
        return -x

m = Gate()
pos, neg = torch.ones(3), -torch.ones(3)

print("== 1) torch.jit.trace: 양수 입력으로 trace")
traced = torch.jit.trace(m, (pos,))
print("eager(neg) :", m(neg))
print("traced(neg):", traced(neg))
print(traced.code)

print("== 2) torch.jit.script")
scripted = torch.jit.script(m)
print("scripted(neg):", scripted(neg))

print("== 3) torch.export.export")
try:
    torch.export.export(m, (pos,))
except Exception as e:
    msg = str(e).splitlines()
    print(type(e).__name__ + ":", "\n".join(msg[:3]))

print("== 4) torch.cond로 고친 뒤 export")
class GateCond(torch.nn.Module):
    def forward(self, x):
        return torch.cond(x.sum() > 0, lambda x: x * 2, lambda x: -x, (x,))
ep = torch.export.export(GateCond(), (pos,))
print("exported(neg):", ep.module()(neg))
print(ep.graph_module.code.strip())
```

```text
== 1) torch.jit.trace: 양수 입력으로 trace
eager(neg) : tensor([1., 1., 1.])
traced(neg): tensor([-2., -2., -2.])
def forward(self,
    x: Tensor) -> Tensor:
  return torch.mul(x, CONSTANTS.c0)

== 2) torch.jit.script
scripted(neg): tensor([1., 1., 1.])
== 3) torch.export.export
GuardOnDataDependentSymNode: Could not guard on data-dependent expression Eq(u0, 1) (unhinted: Eq(u0, 1)).  (Size-like symbols: none)

consider using data-dependent friendly APIs such as guard_or_false, guard_or_true and statically_known_true.
== 4) torch.cond로 고친 뒤 export
exported(neg): tensor([1., 1., 1.])
def forward(self, x):
    sum_1 = torch.ops.aten.sum.default(x)
    gt = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
    true_graph_0 = self.true_graph_0
    false_graph_0 = self.false_graph_0
    cond = torch.ops.higher_order.cond(gt, true_graph_0, false_graph_0, (x,));  gt = true_graph_0 = false_graph_0 = x = None
    getitem = cond[0];  cond = None
    return (getitem,)
```

네 결과는 서로 다르다.

- **trace**는 예시 입력으로 한 번 실행하며 지나간 연산만 기록한다. 양수 입력으로 trace했으므로 `x * 2` 쪽만 남았다. `traced.code`에는 `if`가 없고 `torch.mul(x, CONSTANTS.c0)` 한 줄뿐이다. 음수 입력에는 오류 없이 틀린 답 `-2`를 돌려준다. 표준 오류에는 `TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect`가 찍힌다. 이 경고를 놓치면 배포 뒤에야 문제를 발견한다.
- **script**는 파이썬 소스를 TorchScript 컴파일러로 해석해 `if`를 그대로 옮긴다. 음수 입력에도 맞는 답을 낸다. 대신 TorchScript가 지원하는 파이썬 부분집합만 쓸 수 있다.
- **torch.export**는 `x.sum() > 0`의 값을 추적 시점에 알 수 없는 기호 `u0`로 둔다. 분기하려면 이 값에 guard를 걸어야 하는데, 데이터에 의존하는 값이라 guard를 걸 수 없다. 그래서 틀린 그래프를 만드는 대신 `GuardOnDataDependentSymNode`로 멈춘다.
- **torch.cond**로 두 분기를 함수로 넘기면 export가 두 분기를 모두 하위 그래프(`true_graph_0`, `false_graph_0`)로 담는다. 실행 시점에 조건을 계산해 하나를 고른다.

trace와 export는 실패하는 모습이 다르다. trace는 조용히 틀리고, export는 시끄럽게 멈춘다. 배포 산출물에서는 시끄럽게 멈추는 쪽이 다루기 쉽다.

PyTorch 2.11에서 `torch.jit.trace`와 `torch.jit.script`를 부르면 `DeprecationWarning: torch.jit.script is deprecated. Please switch to torch.compile or torch.export.`가 나온다(`torch/jit/_script.py`, `torch/jit/_trace.py`). 새 프로젝트에서 TorchScript를 고를 만한 경우는 기존 libtorch 서버를 유지해야 할 때 정도이다.

## 3. ExportedProgram 들여다보기

이 글의 실험 모델은 두 개이다. 하나는 torchvision ResNet-50(가중치 무작위 초기화, 입력 3×224×224)이다. 다른 하나는 직접 만든 작은 Transformer 인코더이다. 어휘 8000개, d=256, 헤드 4개, 블록 4개, 길이 128 토큰이고, 어텐션은 `F.scaled_dot_product_attention`을 쓴다. 배치 축만 동적으로 두고 Transformer를 export해 결과물을 확인했다.

```python
import torch, collections
from torch.export import Dim
from models import transformer, example   # 실험 폴더의 모델 정의

m = transformer()
x = example("transformer", 4, "cpu")
ep = torch.export.export(m, (x,), dynamic_shapes=({0: Dim("batch", min=1, max=64)},))
print(type(ep).__name__)
print("inputs :", [s.arg.name for s in ep.graph_signature.input_specs][:3], "...", len(ep.graph_signature.input_specs), "개")
print("user   :", ep.graph_signature.user_inputs)
print("range  :", ep.range_constraints)
ops = collections.Counter(str(n.target) for n in ep.graph.nodes if n.op == "call_function")
print("ops    :", ops.most_common(6))
try:
    ep.module()(example("transformer", 65, "cpu"))
except Exception as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0][:150])
```

```text
ExportedProgram
inputs : ['p_pos', 'p_emb_weight', 'p_blocks_0_ln1_weight'] ... 55 개
user   : ('ids',)
range  : {s23: VR[1, 64]}
ops    : [('aten.linear.default', 17), ('<built-in function getitem>', 12), ('aten.add.Tensor', 9), ('aten.layer_norm.default', 9), ('aten.view.default', 4), ('aten.permute.default', 4)]
AssertionError: Guard failed: ids.size()[0] <= 64
```

`ExportedProgram`은 세 부분으로 이루어진다.

- **graph**: ATen 연산 노드의 FX 그래프이다. 파이썬 코드, 모듈 호출, hook은 남지 않는다. `nn.Linear`는 `aten.linear.default`, `nn.LayerNorm`은 `aten.layer_norm.default`가 된다.
- **graph_signature**: 그래프 입력 55개 가운데 54개가 파라미터(`p_` 접두어)이고 사용자 입력은 `ids` 하나이다. 가중치도 그래프 입력으로 다루므로, 같은 그래프에 다른 가중치를 넣을 수 있다.
- **range_constraints**: `Dim("batch", min=1, max=64)`는 기호 `s23`의 범위 `[1, 64]`가 되었다. 범위를 벗어난 배치 65를 넣으면 `Guard failed: ids.size()[0] <= 64`로 거부한다.

`Dim`을 주지 않으면 export는 예시 입력의 shape을 상수로 굳힌다. 동적 shape을 쓰려면 해당 축을 명시해야 한다. `torch.export.Dim.AUTO`를 쓰면 동적으로 둘 수 있는 축을 export가 스스로 고르게 할 수도 있다(`torch/export/dynamic_shapes.py`).

## 4. 같은 모델을 네 경로로 내보내기

두 모델을 같은 스크립트에서 네 경로로 내보냈다. 예시 입력은 배치 4이고, 배치 축은 `Dim`으로 1~64를 허용했다. 앞부분의 import와 크기 계산 함수는 줄였다.

```python
import os
os.environ.setdefault("CUDA_HOME", os.path.abspath("cuda_home"))  # 4.2절 참고
os.environ["LINK"] = os.path.abspath("cuda_home/lib/x64/cudart.lib")
import torch
from torch.export import Dim
# ... (모델 생성, rec(): 걸린 시간과 파일 크기 기록)
AOTI_CFG = {"aot_inductor.package_constants_in_so": False,
            "aot_inductor.package_constants_on_disk_format": "binary_blob"}  # 4.2절 참고

with torch.no_grad():
    # 1) TorchScript trace
    ts = torch.jit.trace(m, (x4,)); ts.save(f"art/{name}.ts.pt")
    # 2) torch.export: 배치 축만 동적
    batch = Dim("batch", min=1, max=64)
    ep = torch.export.export(m, (x4,), dynamic_shapes=({0: batch},))
    torch.export.save(ep, f"art/{name}.pt2")
    # 3) AOTInductor: ExportedProgram -> 컴파일된 .pt2 패키지
    torch._inductor.aoti_compile_and_package(ep, package_path=f"art/{name}.aoti.pt2", inductor_configs=AOTI_CFG)
    # 4) ONNX (dynamo=True가 기본값)
    torch.onnx.export(m, (x4,), f"art/{name}.onnx", dynamic_shapes=({0: batch},), opset_version=18)
```

| 경로 | ResNet-50 시간 | ResNet-50 크기 | Transformer 시간 | Transformer 크기 |
|---|---|---|---|---|
| TorchScript trace | 1.4 s | 98.0 MB | 0.5 s | 20.1 MB |
| torch.export | 3.5 s | 100.6 MB | 2.4 s | 20.1 MB |
| AOTInductor | 44.5 s | 99.0 MB | 39.0 s | 20.6 MB |
| ONNX (opset 18) | 7.0 s | 97.5 MB | 7.8 s | 20.1 MB |

내보내기 시간은 다른 GPU 실험과 겹치지 않게 한 번씩 잰 값이다. AOTInductor 행은 4.2절의 `binary_blob` 설정으로 다시 만들 때 잰 값이다. 크기는 대부분 FP32 가중치이다(ResNet-50 파라미터 약 2,560만 개 × 4바이트 ≈ 98 MB). AOTInductor는 Inductor 컴파일과 MSVC C++ 빌드를 거치므로 다른 경로보다 5배 이상 오래 걸린다.

### 4.1 ONNX 파일 확인

```python
import onnx, collections
m = onnx.load("art/transformer.onnx")
print("opset  :", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
i = m.graph.input[0]
print("input  :", i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
print("ops    :", collections.Counter(n.op_type for n in m.graph.node).most_common(8))
# torch.cond -> ONNX If (2장의 GateCond)
torch.onnx.export(GateCond(), (torch.ones(3),), "art/gate.onnx")
print("gate   :", [n.op_type for n in onnx.load("art/gate.onnx").graph.node])
```

```text
opset  : [('ai.onnx', 18)]
input  : ids ['batch', 128]
ops    : [('Add', 29), ('MatMul', 24), ('Slice', 24), ('Reshape', 16), ('Mul', 16), ('Transpose', 12), ('Squeeze', 12), ('LayerNormalization', 9)]
gate   : ['ReduceSum', 'Greater', 'If']
```

입력 이름은 `forward`의 인자 이름 `ids`를 그대로 따른다. 첫 축에는 `Dim`의 이름 `batch`가 기호 차원(`dim_param`)으로 남았다. `scaled_dot_product_attention`은 ONNX의 `MatMul`·`Softmax` 조합으로 풀렸다. 2장의 `torch.cond`는 ONNX `If` 노드가 된다.

`torch.onnx.export` 문서(PyTorch 2.11)는 `dynamo=True`일 때 ExportedProgram을 얻는 순서를 다음과 같이 적는다. 이미 ExportedProgram이면 그대로 쓰고, 아니면 `torch.export.export(..., strict=False)`, 그다음 `strict=True`를 시도한다. 실패하면 옛 TorchScript 기반 exporter로 넘어가던 `fallback` 옵션은 2.11에서 제거됐다(`torch/onnx/__init__.py`). 따라서 export가 실패하는 모델은 ONNX로도 내보낼 수 없다. 2장의 데이터 의존 분기가 있으면 두 경로가 모두 막힌다.

### 4.2 이 환경에서 겪은 문제: CUDA 툴킷 없는 Windows의 AOTInductor

AOTInductor는 생성한 C++ 래퍼를 컴파일러로 빌드해 공유 라이브러리를 만든다. Linux에서는 g++와 CUDA 툴킷을 쓰고, Windows에서는 MSVC(cl.exe)를 쓴다. 이 PC에는 CUDA 툴킷이 설치되어 있지 않아서 처음에 두 번 실패했다.

1. `OSError: CUDA_HOME environment variable is not set.` 래퍼가 `cuda.h`, `cuda_runtime_api.h`를 include하기 때문이다. pip 휠 `nvidia-cuda-runtime-cu12`, `nvidia-cuda-nvcc-cu12`, `nvidia-cuda-cccl-cu12`의 `include` 폴더를 한 폴더로 모으고, driver API용 `cuda.lib`를 넣어 `CUDA_HOME`으로 지정했다.
2. `error LNK2019: cudaMalloc ... 확인할 수 없는 외부 기호`. `torch/_inductor/cpp_builder.py`는 Windows 교차 컴파일(`cross_target_platform == "windows"`)일 때만 `cudart`를 링크 목록에 넣는다. 일반 Windows 빌드에서는 빠진다. torch에 들어 있는 `cudart64_12.dll`의 export 목록(`dumpbin /exports`)으로 `lib /def`를 돌려 import library `cudart.lib`를 만들었다. 이 파일은 MSVC 링커의 `LINK` 환경 변수로 넘겼다.

세 번째 문제는 시간이었다. 처음에는 Transformer의 AOTInductor 컴파일에 285.3초가 걸렸다. ResNet-50은 30분이 지나도 끝나지 않았다. py-spy로 스택을 보니 `AotCodeCompiler.compile`의 `format_consts_to_cpp`(`torch/_inductor/codecache.py`)에 머물러 있었다. 이 함수는 가중치를 `.so`에 넣으려고 바이트 하나하나를 `"{c}, "` 문자열로 이어 붙여 C++ 배열 소스를 만든다. Linux에서는 `format_consts_to_gnu_asm`이 1 KB가 넘는 가중치를 `.space`로 자리만 잡은 어셈블리로 만든다. 그다음 빌드된 오브젝트 파일에서 표식 값을 찾아 그 위에 가중치 바이트를 그대로 덮어쓴다. 같은 파일의 주석대로 Windows에서는 "ASM build is not supported"여서 바이트 배열 C++ 경로로 간다. 100 MB 가중치라면 문자열을 1억 번 이어 붙이고 수백 MB짜리 C++ 소스를 컴파일하게 된다.

이 문제는 가중치를 공유 라이브러리 밖에 두면 풀린다. `aot_inductor.package_constants_in_so=False`를 주고 `package_constants_on_disk_format`으로 디스크 형식을 고르면 가중치가 `.pt2` 안의 별도 파일로 저장된다. `torch/_inductor/config.py`는 두 옵션을 모두 Experimental로 표시한다. 형식은 두 가지이다.

- `"pickle_weights"`: 가중치를 텐서마다 따로 pickle한다. 설정 주석에 따르면 지금은 파이썬의 `aoti_load_package`로만 불러올 수 있다. 컴파일 시간은 Transformer가 285.3초에서 21.8초로, ResNet-50이 26.1초로 줄었다. 그러나 이 환경에서는 불러온 모델을 실행하는 순간 `aoti_torch__reinterpret_tensor`에서 접근 위반(0xC0000005)으로 프로세스가 죽었다. `Linear` 두 개짜리 모델에서도 똑같이 죽었다.
- `"binary_blob"`: 가중치 전체를 바이너리 파일 하나로 둔다. 같은 작은 모델이 정상 실행됐고 eager와 비교한 최대 오차는 0.0이었다.

그래서 이 글의 AOTInductor 산출물은 `binary_blob` 패키지로 다시 만들었고 측정도 이 패키지로 했다. 위 표의 AOTInductor 시간도 이 설정에서 잰 값이다. 여기 적은 동작은 PyTorch 2.11 Windows 빌드에서 확인했다. Linux에서는 기본 설정(가중치를 .so에 포함)이 일반적인 경로이다.

### 4.3 ONNX Runtime GPU EP가 조용히 CPU로 떨어지는 문제

설치된 `onnxruntime-gpu` 1.32는 `get_available_providers()`에 `TensorrtExecutionProvider`와 `CUDAExecutionProvider`를 보여 준다. 그런데 실제로 세션을 만들면 둘 다 실패하고 CPU로 실행된다.

```text
Error loading "...\onnxruntime\capi\onnxruntime_providers_cuda.dll" which depends on "cublasLt64_13.dll" which is missing.
Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 13.*, and the latest MSVC runtime.
EP Error ... Please install TensorRT libraries as mentioned in the GPU requirements page ...
Falling back to ['CPUExecutionProvider'] and retrying.
TensorrtExecutionProvider -> ['CPUExecutionProvider']
CUDAExecutionProvider -> ['CPUExecutionProvider']
```

위 출력은 실제 로그에서 경로 앞부분을 줄인 것이다. 이 휠은 CUDA 13용으로 빌드되었다. torch 2.11+cu128이 싣고 있는 CUDA 12 DLL로는 로드되지 않는다. 오류는 경고로만 찍히고 `InferenceSession`은 예외 없이 만들어진다. 그래서 `providers`를 확인하지 않으면 CPU 속도를 GPU 결과로 착각한다.

공용 venv에 pip 휠로 CUDA 13 런타임(`nvidia-cublas` 13.11, `nvidia-cuda-runtime` 13.5, `nvidia-cudnn-cu13` 9.29, `nvidia-cufft`, `nvidia-curand`)을 더 설치해 해결했다. TensorRT 쪽도 버전을 맞춰야 했다. TensorRT EP DLL을 검색해 보면 `nvinfer_10.dll`, `nvonnxparser_10.dll`을 찾게 되어 있다. 그래서 최신 `tensorrt-cu13` 11.5 대신 10.16.1.11을 설치했다. 불러오는 순서는 다음과 같다.

```python
import os, onnxruntime as ort, tensorrt_libs
d = os.path.dirname(tensorrt_libs.__file__)
os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
ort.preload_dlls(directory="")   # "" = torch/lib(CUDA 12)보다 nvidia site-packages(CUDA 13)를 먼저 찾는다
s = ort.InferenceSession("art/transformer.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
assert s.get_providers()[0] == "CUDAExecutionProvider"   # 조용한 CPU 폴백 방지
```

```text
CUDAExecutionProvider -> ['CUDAExecutionProvider', 'CPUExecutionProvider'] (1, 4)
TensorrtExecutionProvider -> ['TensorrtExecutionProvider', 'CPUExecutionProvider'] (1, 4)
```

`onnxruntime.preload_dlls`의 docstring에는 기본값(`directory=None`)일 때 "호환되는 PyTorch의 lib 폴더"를 먼저 찾는다고 적혀 있다. PyTorch와 ORT의 CUDA 주 버전이 다를 때는 `directory=""`로 그 단계를 건너뛰어야 한다. 한 프로세스에 CUDA 12 런타임(torch)과 CUDA 13 런타임(ORT)이 함께 올라가지만, 이 실험에서는 같은 텐서 메모리를 IOBinding으로 주고받아도 문제가 없었다.

## 5. 정확도 일치

측정 스크립트(`bench2.py`)는 같은 입력을 각 경로에 넣고 eager FP32 출력과 비교한 최대 절대 오차를 기록했다. ResNet-50은 가중치가 무작위라 출력 크기가 크다(배치 32 출력의 최댓값 111.6). 그래서 출력 최댓값으로 나눈 상대 오차를 같이 적는다. 수치는 배치 32 기준이다.

| 경로 | ResNet-50 최대 오차 | 상대 오차 | Transformer 최대 오차 | 상대 오차 |
|---|---|---|---|---|
| TorchScript | 0 | 0 | 0 | 0 |
| torch.compile | 1.85e-2 | 1.7e-4 | 8.9e-8 | 2.7e-7 |
| AOTInductor | 1.85e-2 | 1.7e-4 | 7.5e-8 | 2.3e-7 |
| ORT CUDA EP FP32 | 3.88e-2 | 3.5e-4 | 6.5e-5 | 2.0e-4 |
| ORT TensorRT EP FP32 | 4.24e-2 | 3.8e-4 | 1.0e-4 | 3.1e-4 |
| eager FP16 | 5.93e-2 | 5.3e-4 | 2.1e-4 | 6.4e-4 |
| ORT TensorRT EP FP16 | 1.35e-1 | 1.2e-3 | 6.1e-4 | 1.9e-3 |

- TorchScript는 eager와 같은 ATen 커널을 같은 순서로 부르므로 오차가 0이다.
- Transformer에서 `torch.compile`과 AOTInductor의 오차는 1e-7 수준이다. FP32 반올림 차이만 남았다. 둘은 같은 Inductor 코드 생성을 쓰므로 ResNet-50에서도 오차가 같다(1.85e-2).
- ResNet-50에서 FP32 경로끼리도 상대 오차가 1e-4대인 것은 합성곱 커널 선택이 다르기 때문으로 보인다. PyTorch는 cuDNN 합성곱에 TF32를 기본으로 허용한다(`torch.backends.cudnn.allow_tf32=True`). TensorRT도 FP32 엔진에서 TF32를 기본으로 허용한다. 같은 FP32라도 어떤 커널이 TF32를 쓰는지가 경로마다 다르다. 이 실험은 TF32를 끄지 않았다.
- FP16 경로의 상대 오차는 1e-3 수준이다. 무작위 가중치 모델이라 top-1 일치율 같은 과제 정확도는 재지 않았다. 학습된 모델이라면 검증 세트에서 과제 지표를 다시 확인해야 한다.

배포 전 확인은 두 단계로 나눈다. 첫째, FP32 경로는 eager 출력과 상대 오차 1e-4 안팎으로 맞는지 본다. 둘째, FP16이나 INT8로 낮춘 엔진은 과제 지표로 판단한다. INT8 보정은 [양자화 글]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %})에서 다룬다.

## 6. 측정: RTX 3060 latency

측정 조건은 다음과 같다. RTX 3060 12GB에서 배치 1과 32를 쟀다. ResNet-50 입력은 224×224 FP32, Transformer 입력은 길이 128 토큰이다. 경로마다 배치별로 워밍업 20회 뒤 100회를 재고 중앙값을 적었다. 매 호출 앞뒤로 `torch.cuda.synchronize()`를 부르고 `time.perf_counter`로 쟀다. ORT 경로는 IOBinding으로 GPU 텐서를 그대로 묶어 호스트 복사를 뺐다. TensorRT EP는 배치 1~32 최적화 프로파일(`trt_profile_min/opt/max_shapes`)로 엔진을 한 번 빌드하고 캐시한 뒤 쟀다. `torch.compile`은 기본 mode이다.

측정 시점에 사용자 PC의 다른 프로그램(시뮬레이터)이 GPU를 쓰고 있었다. 측정 직전 GPU 사용률은 Transformer 78%, ResNet-50 88%였다. 그래서 여덟 경로를 한 프로세스에 모두 올렸다. 10라운드 동안 라운드마다 순서를 섞어 10회씩 번갈아 재서, 부하가 모든 경로에 고르게 걸리게 했다. 이 표는 경로끼리의 상대 비교로 읽어야 한다. 절댓값은 GPU를 혼자 쓸 때보다 크다. 같은 날 앞서 ORT 경로만 따로 잰 Transformer 배치 1 값은 CUDA EP 1.80 ms, TensorRT EP FP32 1.19 ms, FP16 1.31 ms였다. 번갈아 잰 아래 표에서는 6.7 ms, 6.4 ms, 5.3 ms이다. 배치 1의 절댓값은 부하의 영향을 크게 받았다.

| 경로 | ResNet-50 b1 (ms) | ResNet-50 b32 (ms) | b32 처리량 (img/s) | Transformer b1 (ms) | Transformer b32 (ms) |
|---|---|---|---|---|---|
| eager FP32 | 9.23 | 68.08 | 470 | 6.79 | 20.16 |
| TorchScript | 6.63 | 69.85 | 458 | 6.69 | 18.85 |
| torch.compile | 5.70 | 52.28 | 612 | 6.91 | 18.76 |
| AOTInductor | 4.05 | 52.19 | 613 | 6.12 | 15.49 |
| ORT CUDA EP FP32 | 4.06 | 57.87 | 553 | 6.72 | 27.15 |
| ORT TensorRT EP FP32 | 7.14 | 37.23 | 859 | 6.36 | 15.08 |
| eager FP16 | 11.44 | 38.83 | 824 | 6.78 | 7.50 |
| ORT TensorRT EP FP16 | **2.15** | **12.81** | **2498** | **5.31** | **6.93** |

![경로별 latency](/assets/img/posts/pytorch-deployment-export-onnx-tensorrt/bench.webp)
_그림 2. 경로별 latency 중앙값이다. 주황색이 FP16 경로이다. 다른 프로그램이 GPU를 쓰는 상태에서 번갈아 잰 상대 비교 값이다. (출처: 직접 작성)_

- **배치 32에서는 런타임 최적화의 차이가 드러난다.** ResNet-50은 TensorRT FP16이 eager FP32보다 5.3배 빠르다(68.08 → 12.81 ms). FP32만 놓고 보면 TensorRT EP 37.23 ms, AOTInductor·compile 52 ms, ORT CUDA EP 57.87 ms 순이다. TensorRT는 엔진 빌드 때 층 융합과 커널 자동 선택(tactic 선택)을 한다. 그 대가로 ResNet-50 엔진 빌드에 FP32 124.7초, FP16 161.8초가 걸렸다. 캐시가 있으면 세션 생성이 1~3초로 줄었다.
- **AOTInductor와 `torch.compile`은 같은 속도이다.** 둘 다 Inductor가 만든 커널을 쓴다. 다른 점은 컴파일 시점이다. `torch.compile`은 프로세스를 띄울 때마다 12~21초 컴파일하고, AOTInductor는 미리 만든 패키지를 불러와 워밍업을 마치기까지 1~3초가 걸렸다.
- **Transformer FP16은 eager에서도 크게 빨라진다.** eager FP16(7.50 ms)과 TensorRT FP16(6.93 ms)의 차이가 작다. 이 모델은 계산 대부분이 `aten.linear`(행렬곱 17개)이고, FP16 행렬곱은 eager에서도 cuBLAS 텐서 코어로 간다. ResNet-50은 반대로 eager FP16(38.83 ms)과 TensorRT FP16(12.81 ms)의 차이가 3배이다. TensorRT 쪽 이득의 큰 부분은 합성곱·BatchNorm·ReLU를 하나로 묶는 융합에서 나온 것으로 보인다.
- **ORT CUDA EP는 Transformer 배치 32에서 eager보다 느렸다**(27.15 ms vs 20.16 ms). ORT CUDA EP는 ONNX로 풀린 어텐션(`MatMul`, `Softmax`, `Transpose`)을 노드마다 실행한다. eager는 `scaled_dot_product_attention`을 융합 커널 하나로 실행한다. ORT CUDA EP가 느린 것은 이 차이 때문으로 보인다. ORT의 그래프 최적화 수준과 어텐션 융합(`com.microsoft` 도메인의 Attention 연산자) 설정은 바꾸지 않았다.
- **배치 1은 결론을 내기 어렵다.** 배치 1에서는 커널 계산보다 실행 준비와 GPU 시간 배분이 시간을 좌우한다. 부하가 있는 상태에서는 p90이 중앙값보다 2~4 ms 크다. ResNet-50 TensorRT FP32(7.14 ms)가 ORT CUDA EP(4.06 ms)보다 느리게 나온 것도 이 잡음 범위 안에 있다. 배치 1 latency가 목표라면 GPU를 혼자 쓰는 환경에서 다시 재야 한다.

[CUDA Graphs 글]({% post_url 2026-02-04-pytorch-cuda-graphs %})의 방법을 쓰면 배치 1의 실행 준비 비용을 더 줄일 수 있다. TensorRT EP의 `trt_cuda_graph_enable`, `torch.compile`의 `mode="reduce-overhead"`가 그 옵션이다. 이 글에서는 재지 않았다.

## 7. 선택 가이드

측정과 내보내기 결과를 바탕으로 상황별 경로를 표로 정리했다. 표의 판단은 이 실험과 공식 문서를 근거로 글쓴이가 내린 것이다.

| 상황 | 권하는 경로 | 이유 |
|---|---|---|
| 파이썬 서버를 유지하고 더 빠르게 | `torch.compile` | 코드 수정이 가장 적다. 프로세스마다 컴파일 시간이 든다(이 실험 12~21초) |
| 파이썬 서버, 시작 시간도 줄이기 | `torch.export` → AOTInductor | compile과 같은 커널을 미리 빌드해 1~3초에 불러온다 |
| 파이썬 없는 C++ 서버(PyTorch 생태계 유지) | AOTInductor + `AOTIModelPackageLoader` | libtorch만 있으면 된다. custom op도 그대로 쓴다 |
| NVIDIA GPU에서 최대 처리량 | ONNX → TensorRT(EP 또는 trtexec) | 이 실험의 최고 값. 엔진 빌드가 길고, GPU·TensorRT 버전마다 다시 빌드한다 |
| 여러 하드웨어·언어(C#, Java, 웹) | ONNX → ONNX Runtime | EP만 바꿔 CPU·GPU·DirectML 등에서 같은 파일을 쓴다 |
| 기존 libtorch 서버 유지 | TorchScript | deprecated이다. 새 모델은 export 계열로 옮긴다 |
| 모바일·엣지(Android, iOS, MCU) | `torch.export` → ExecuTorch | PyTorch가 온디바이스 추론용으로 내놓은 런타임이다. 이 글에서는 실험하지 않았다 |

ExecuTorch는 `torch.export`가 만든 ExportedProgram을 edge dialect로 낮추고, XNNPACK·Core ML·Vulkan 같은 백엔드에 넘겨 `.pte` 파일을 만든다(ExecuTorch 문서). AOTInductor, ONNX, ExecuTorch가 모두 `torch.export`를 입구로 쓴다. 그래서 어느 경로를 고르든 모델을 export할 수 있게 만들어 두는 작업이 먼저 필요하다. 2장의 데이터 의존 분기를 `torch.cond`로 바꾸는 일이 그 작업의 예이다.

## 8. 함정과 체크리스트

### 8.1 커스텀 op은 ONNX 번역 함수가 필요하다

[torch.library 글]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})처럼 `torch.library.custom_op`으로 등록하고 `register_fake`를 붙인 op은 `torch.export`를 통과한다. 그래프에 `blog.scaled_relu.default` 노드가 그대로 남는다. AOTInductor도 이 노드를 C++ shim으로 호출한다. 그러나 ONNX에는 대응하는 연산이 없다.

```python
@torch.library.custom_op("blog::scaled_relu", mutates_args=())
def scaled_relu(x: torch.Tensor, s: float) -> torch.Tensor:
    return torch.relu(x) * s
@scaled_relu.register_fake
def _(x, s):
    return torch.empty_like(x)

class M(torch.nn.Module):
    def forward(self, x):
        return scaled_relu(x, 2.0)

x = torch.randn(4)
ep = torch.export.export(M(), (x,))
print([str(n.target) for n in ep.graph.nodes if n.op == "call_function"])
try:
    torch.onnx.export(M(), (x,), "art/custom.onnx")
except Exception as e:
    print(type(e).__name__ + ":", [l for l in str(e).splitlines() if "blog" in l][:2])

# 해결: ONNX Script로 번역 함수를 등록
from onnxscript import opset18 as op
def scaled_relu_onnx(x, s: float):
    return op.Mul(op.Relu(x), op.CastLike(s, x))
torch.onnx.export(M(), (x,), "art/custom.onnx",
                  custom_translation_table={torch.ops.blog.scaled_relu.default: scaled_relu_onnx})
print([n.op_type for n in onnx.load("art/custom.onnx").graph.node])
```

```text
['blog.scaled_relu.default']
ConversionError: ["<class 'torch.onnx._internal.exporter._errors.DispatchError'>: No ONNX function found for <OpOverload(op='blog.scaled_relu', overload='default')>. Failure message: No decompositions registered for the real-valued input", "<class 'torch.onnx._internal.exporter._errors.ConversionError'>: Error when translating node %scaled_relu : [num_users=1] = call_function[target=torch.ops.blog.scaled_relu.default](args = (%x, 2.0), kwargs = {}). See the stack trace for more information."]
['Relu', 'Mul']
```

`custom_translation_table`에 ONNX Script 함수를 등록하면 `Relu`, `Mul` 두 노드로 번역된다. 상수 `CastLike`는 최적화 단계에서 접혔다. ONNX 연산으로 표현할 수 없는 커널이라면 ONNX Runtime 커스텀 op이나 TensorRT plugin을 따로 만들어야 한다. 이 경우 런타임마다 구현을 하나씩 유지해야 한다.

### 8.2 체크리스트

- **trace 경고를 오류로 다룬다.** `TracerWarning`은 trace가 입력과 무관한 상수를 기록했다는 뜻이다. TorchScript를 유지해야 한다면 `warnings.simplefilter("error", torch.jit.TracerWarning)`로 실패하게 만든다.
- **동적 축을 명시한다.** export와 ONNX 모두 `Dim`을 주지 않은 축은 예시 입력 크기로 고정된다. 배치뿐 아니라 시퀀스 길이 축도 필요하면 선언한다. `Dim`의 `max`를 넘는 입력은 `Guard failed`로 거부된다.
- **ONNX 동적 축과 TensorRT 프로파일을 맞춘다.** ONNX 파일의 `batch` 축이 동적이어도 TensorRT 엔진은 최적화 프로파일 범위 안에서만 동작한다. 범위를 벗어난 shape은 엔진 재빌드나 실행 실패로 이어진다. 이 실험의 ResNet-50 엔진 빌드는 2분이 넘게 걸렸으므로, 서비스 중 재빌드는 큰 지연이 된다.
- **opset을 정한다.** 이 글은 `opset_version=18`로 내보냈다. 배포 대상 런타임이 지원하는 opset인지 확인한다. 연산자가 opset마다 달라지는 경우가 있다(예: `LayerNormalization`은 opset 17부터 표준 연산자이다).
- **EP가 실제로 붙었는지 확인한다.** `InferenceSession.get_providers()`의 첫 항목을 assert한다. 4.3절처럼 DLL이 없으면 경고만 내고 CPU로 실행한다.
- **CUDA 주 버전을 맞춘다.** `onnxruntime-gpu`, TensorRT, PyTorch는 각자 자기 CUDA 런타임을 쓴다. 이 환경에서는 PyTorch가 CUDA 12.8, ORT가 CUDA 13이었고, TensorRT는 ORT가 링크한 주 버전(10)이 필요했다.
- **커스텀 op은 런타임마다 구현이 필요하다.** export·AOTInductor는 `torch.library` 등록만으로 되지만, ONNX는 번역 함수(8.1절), TensorRT는 plugin이 필요하다.
- **TensorRT 엔진은 이식되지 않는다.** 엔진 캐시는 빌드한 GPU 아키텍처와 TensorRT 버전에 묶인다. 배포 서버와 같은 GPU에서 빌드하거나 서버에서 처음 빌드한다.
- **Windows AOTInductor**: CUDA 툴킷과 `cudart` 링크가 필요하다. 가중치는 `.so` 밖(`binary_blob`)에 둔다(4.2절).

## 9. 정리

- TorchScript는 PyTorch 2.5부터 deprecated이다. trace는 데이터 의존 분기를 조용히 굳혀 틀린 답을 낸다. script는 분기를 지키지만 파이썬 부분집합만 받는다.
- `torch.export`는 ATen 그래프, 파라미터 시그니처, `Dim` 범위를 담은 `ExportedProgram`을 만든다. 데이터 의존 분기에서는 멈추고, `torch.cond`로 고치면 통과한다. AOTInductor, ONNX(`dynamo=True`), ExecuTorch가 모두 이 그래프를 입구로 쓴다.
- RTX 3060에서 번갈아 잰 상대 비교로는, 배치 32에서 ORT TensorRT EP FP16이 가장 빨랐다(ResNet-50 12.81 ms, eager FP32의 5.3배). FP32에서는 TensorRT EP, AOTInductor·compile, ORT CUDA EP 순이었다. AOTInductor는 `torch.compile`과 같은 속도를 내면서 컴파일을 미리 끝내 둔다.
- 정확도는 FP32 경로끼리 상대 오차 1e-4 안팎, FP16은 1e-3 수준이었다.
- Windows에서는 ORT GPU EP의 조용한 CPU 폴백, AOTInductor의 CUDA 툴킷 의존과 가중치 임베딩 속도, `pickle_weights` 실행 실패를 따로 처리해야 했다.

이 글로 시리즈 50편을 마친다. 모델을 낮은 정밀도로 줄이는 방법은 [양자화 글]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %}), Inductor 내부는 [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 이어 읽는다.

## 참고 자료

- PyTorch 문서, [torch.export](https://docs.pytorch.org/docs/stable/export.html)
- PyTorch 문서, [AOTInductor: Ahead-Of-Time Compilation for Torch.Export-ed Models](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html)
- PyTorch 문서, [torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- PyTorch 문서, [TorchScript](https://docs.pytorch.org/docs/stable/jit.html)
- PyTorch 문서, [Control Flow - Cond](https://docs.pytorch.org/docs/stable/cond.html)
- PyTorch 소스: [torch/export/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/export/__init__.py), [torch/export/dynamic_shapes.py](https://github.com/pytorch/pytorch/blob/main/torch/export/dynamic_shapes.py), [torch/_inductor/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/__init__.py), [torch/_inductor/codecache.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codecache.py), [torch/_inductor/cpp_builder.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/cpp_builder.py), [torch/_inductor/config.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py), [torch/onnx/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/onnx/__init__.py), [torch/jit/_trace.py](https://github.com/pytorch/pytorch/blob/main/torch/jit/_trace.py)
- ONNX Runtime 문서, [CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), [TensorRT Execution Provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html), [I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)
- NVIDIA, [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html)
- PyTorch, [ExecuTorch](https://docs.pytorch.org/executorch/stable/index.html)
