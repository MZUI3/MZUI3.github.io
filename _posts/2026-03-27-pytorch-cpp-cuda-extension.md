---
title: "[PyTorch] C++/CUDA 커스텀 연산 만들기: torch.utils.cpp_extension"
date: 2026-03-27 22:58:00 +0900
last_modified_at: 2026-07-31 22:54:00 +0900
categories: [PyTorch, Custom Ops]
tags: [pytorch, cpp-extension, cuda, nvrtc, pybind11, aten, autograd, custom-op]
description: "torch.utils.cpp_extension의 load_inline·load·setup.py 세 경로로 fused bias+GeLU 연산을 C++로 만들고, ATen API·AT_DISPATCH·autograd 연결·gradcheck를 확인한다. nvcc가 없는 Windows 환경에서는 NVRTC로 GPU 커널을 런타임 컴파일해 PyTorch 현재 스트림에 올린다."
math: true
---

> - **먼저 읽을 글**: [C 확장 vs Cython vs pybind11]({% post_url 2025-03-22-python-c-extension-cython-pybind11 %}), [torch.autograd.Function]({% post_url 2025-04-24-pytorch-custom-autograd-function %})
> - **다루는 API**: `torch.utils.cpp_extension.load_inline`, `load`, `CppExtension`, `CUDAExtension`, `BuildExtension`, `AT_DISPATCH_FLOATING_TYPES`, `TORCH_CHECK`, `torch::autograd::Function`, `c10::cuda::getCurrentCUDAStream`
{: .prompt-tip }

> Transformer FFN의 `F.gelu(x + b)` 한 줄은 GPU에서 커널 두 개로 돈다. 첫 커널이 `x + b`를 메모리에 쓰고, 두 번째 커널이 그 값을 다시 읽어 GeLU를 계산한다. 두 연산을 커널 하나로 합치고 싶어서 C++ 확장을 만들기 시작하면 곧 질문이 쌓인다. `load_inline`과 `setup.py`는 무엇이 다른가. `at::Tensor`에서 원소에는 어떻게 접근하는가. dtype마다 함수를 따로 써야 하는가. backward는 어디에 붙이는가. 그리고 이 컴퓨터처럼 `nvcc`가 없으면 CUDA 커널은 포기해야 하는가.

이 글은 fused bias+GeLU 하나를 예제로 삼아 이 질문에 차례로 답한다. $$x \in \mathbb{R}^{N \times C}$$, $$b \in \mathbb{R}^{C}$$일 때 연산은 다음과 같다.

$$
y_{ij} = \mathrm{GeLU}(x_{ij} + b_j) = u \cdot \Phi(u), \quad u = x_{ij} + b_j, \quad \Phi(u) = \tfrac{1}{2}\left(1 + \mathrm{erf}(u/\sqrt{2})\right)
$$

backward에 필요한 도함수는 $$\mathrm{GeLU}'(u) = \Phi(u) + u\,\phi(u)$$이고, 여기서 $$\phi(u) = e^{-u^2/2}/\sqrt{2\pi}$$이다. 그러므로 $$\partial L/\partial x_{ij} = g_{ij}\,\mathrm{GeLU}'(u)$$, $$\partial L/\partial b_j = \sum_i \partial L/\partial x_{ij}$$이다.

## 1. 빌드 경로 세 가지

`torch.utils.cpp_extension`(소스: `torch/utils/cpp_extension.py`)은 C++/CUDA 소스를 PyTorch 헤더·라이브러리와 함께 컴파일해 파이썬 모듈(Windows에서는 `.pyd`)로 만든다. 입구는 세 가지이다.

| 방식 | 입력 | 빌드 시점 | 주 용도 |
|---|---|---|---|
| `load_inline` | 파이썬 문자열 | 첫 호출(JIT) | 실험, 노트북, 짧은 연산 |
| `load` | `.cpp`·`.cu` 파일 | 첫 호출(JIT) | 개발 중인 확장 |
| `setup.py` + `CppExtension`/`CUDAExtension` | 파일 | `pip install`·`build_ext` | 배포, 패키지 |

세 경로 모두 마지막에는 ninja 빌드 파일을 쓰고 같은 컴파일러를 부른다. 차이는 앞단에 있다.

![cpp_extension 빌드 경로](/assets/img/posts/pytorch-cpp-cuda-extension/build-paths.webp)
_그림 1. 세 입구는 build.ninja에서 만나고, .cpp는 cl.exe가, .cu는 nvcc가 컴파일한다. JIT 경로는 소스·플래그 해시로 버전을 매기고 빌드 폴더 잠금(FileBaton)을 잡는다. (출처: 직접 작성)_

### 1.1 load_inline: 문자열에서 바로

가장 짧은 경로이다. C++ 함수를 문자열로 주고 `functions`에 바인딩할 이름을 적는다.

```python
from torch.utils.cpp_extension import load_inline

cpp_src = r"""
torch::Tensor scaled_add(torch::Tensor a, torch::Tensor b, double alpha) {
  TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch: ", a.sizes(), " vs ", b.sizes());
  return a + alpha * b;
}
"""

t0 = time.perf_counter()
mod = load_inline(
    name="inline_demo",
    cpp_sources=cpp_src,
    functions=["scaled_add"],   # pybind11 바인딩을 자동 생성
    build_directory=BUILD,
)
print(f"load_inline: {time.perf_counter() - t0:.2f} s")
print("module file:", os.path.basename(mod.__file__))
a, b = torch.ones(3), torch.arange(3.0)
print(mod.scaled_add(a, b, 2.0))
print(mod.scaled_add.__doc__.strip().splitlines()[0])
try:
    mod.scaled_add(a, torch.ones(4), 1.0)
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
print("build dir:", sorted(os.listdir(BUILD)))
```

빌드 폴더를 비우고 처음 실행한 출력이다.

```text
load_inline: 23.67 s
module file: inline_demo.pyd
tensor([1., 3., 5.])
scaled_add(arg0: torch.Tensor, arg1: torch.Tensor, arg2: typing.SupportsFloat) -> torch.Tensor
RuntimeError: shape mismatch: [3] vs [4]
build dir: ['.ninja_deps', '.ninja_log', 'build.ninja', 'inline_demo.exp', 'inline_demo.lib', 'inline_demo.pyd', 'main.cpp', 'main.o']
```

같은 스크립트를 한 번 더 실행하면 빌드를 건너뛴다.

```text
load_inline: 0.34 s
module file: inline_demo.pyd
...
```

첫 실행의 23.67 s는 거의 전부 `torch/extension.h`를 컴파일하는 시간이다. 이 헤더는 ATen 전체와 pybind11, autograd API를 끌어온다. 두 번째 실행의 0.34 s는 해시 비교와 `.pyd` import 시간이다. 이 수치는 다른 작업과 CPU를 나눠 쓰는 상태에서 한 번 잰 값이라 대략의 크기로만 봐야 한다.

빌드 폴더의 `main.cpp`를 열면 `load_inline`이 덧붙인 코드가 보인다.

```cpp
#include <torch/extension.h>

torch::Tensor scaled_add(torch::Tensor a, torch::Tensor b, double alpha) {
  TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch: ", a.sizes(), " vs ", b.sizes());
  return a + alpha * b;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("scaled_add", torch::wrap_pybind_function(scaled_add), "scaled_add");
}
```

맨 앞의 `#include`와 맨 뒤의 `PYBIND11_MODULE` 블록이 자동으로 생긴 부분이다(`load_inline` 본문, `cpp_sources.insert(0, '#include <torch/extension.h>')`와 `module_def` 생성 부분). `TORCH_EXTENSION_NAME`은 빌드 플래그 `-DTORCH_EXTENSION_NAME=inline_demo`로 들어오는 매크로이다. 모듈 이름과 파일 이름이 이 값으로 맞춰진다. `torch::wrap_pybind_function`은 C++ 예외(`c10::Error`)를 파이썬 `RuntimeError`로 바꿔 준다. 위 출력의 마지막 오류가 그 결과이다.

### 1.2 load: 파일에서

`load`는 같은 일을 파일 목록으로 한다. 이 글의 본 예제는 `csrc/fused_gelu.cpp` 하나이다.

```python
from torch.utils.cpp_extension import load

ext = load(name="fused_gelu_cpu", sources=[os.path.join(HERE, "csrc", "fused_gelu.cpp")],
           build_directory=BUILD, extra_cflags=["/O2"], verbose=False)
```

`build_directory`를 주지 않으면 `_get_build_directory`가 정한 위치를 쓴다. 환경 변수 `TORCH_EXTENSIONS_DIR`가 있으면 그 아래, 없으면 사용자 캐시 폴더(`torch_extensions`) 아래 `py312_cu128/<name>` 같은 폴더이다. 파이썬 버전과 CUDA 버전이 폴더 이름에 들어가므로 둘을 바꾸면 다시 빌드된다.

JIT 경로의 재빌드 판단은 `_jit_compile`이 한다. `JIT_EXTENSION_VERSIONER.bump_version_if_changed`가 소스 파일 내용과 빌드 인자(`extra_cflags`, `extra_ldflags`, include 경로)를 해시한다. 해시가 바뀌면 버전을 올리고 모듈 이름을 `<name>_v1`처럼 바꿔 새로 빌드한다. 이미 import한 모듈은 같은 프로세스에서 다시 불러올 수 없기 때문이다. 여러 프로세스가 같은 확장을 동시에 빌드하지 않도록 빌드 폴더에 `lock` 파일(`FileBaton`)도 잡는다. `torchrun`으로 프로세스 여러 개를 띄울 때 한 프로세스만 빌드하고 나머지는 기다리는 것도 이 잠금 덕분이다. 빌드 도중 죽은 프로세스가 `lock`을 남기면 다음 실행이 영원히 기다린다. 이때는 그 파일을 지우면 된다.

### 1.3 setup.py: 배포용

패키지로 배포하려면 setuptools 확장으로 쓴다.

```python
# setup_cpu/setup.py
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="fused_gelu_ext",
    ext_modules=[
        CppExtension(
            name="fused_gelu_ext",
            sources=["../csrc/fused_gelu.cpp"],
            extra_compile_args={"cxx": ["/O2", "/utf-8"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
```

`CppExtension`은 `setuptools.Extension`에 PyTorch include 경로와 링크 라이브러리(`c10`, `torch`, `torch_cpu`, `torch_python`)를 채워 주는 함수이다. `CUDAExtension`은 여기에 `cudart`, `c10_cuda`, `torch_cuda`를 더한다. `BuildExtension`은 컴파일러를 고르고 `.cu` 파일을 nvcc로 보내며 기본으로 ninja를 쓴다.

이 환경에서 처음 실행하면 바로 멈춘다.

```bash
python setup.py build_ext --inplace
```

```text
running build_ext
    raise UserWarning(msg)
UserWarning: It seems that the VC environment is activated but DISTUTILS_USE_SDK is not set.This may lead to multiple activations of the VC env.Please set `DISTUTILS_USE_SDK=1` and try again.
```

`vcvars64.bat`으로 MSVC 환경을 이미 켠 셸이기 때문이다. `BuildExtension`은 `VSCMD_ARG_TGT_ARCH`가 있는데 `DISTUTILS_USE_SDK`가 없으면 setuptools가 VC 환경을 한 번 더 켜려 한다고 보고 중단한다(`cpp_extension.py`의 `BuildExtension._check_abi`). 안내대로 변수를 넣으면 빌드된다.

```bash
DISTUTILS_USE_SDK=1 python setup.py build_ext --inplace
```

```text
running build_ext
building 'fused_gelu_ext' extension
[1/1] cl /showIncludes /nologo /O2 /W3 /GL /DNDEBUG /MD -ID:\pytorch-blog-lab\.venv\Lib\site-packages\torch\include ...
copying build\lib.win-amd64-cpython-312\fused_gelu_ext.cp312-win_amd64.pyd -> 
```

출력은 관련 줄만 남겼다. 결과 파일 이름에 `cp312-win_amd64`가 붙는다. JIT 경로의 `fused_gelu_cpu.pyd`와 달리 파이썬 ABI 태그가 들어간 일반 확장 모듈 이름이다. `import fused_gelu_ext`로 불러 참조 구현과 비교하면 `True`가 나온다. PyTorch C++ ABI는 버전마다 바뀌므로 이렇게 만든 휠은 빌드에 쓴 torch 버전에서만 동작한다.

## 2. C++ 구현: ATen API로 fused 연산 쓰기

### 2.1 입력 검사와 TORCH_CHECK

`fused_gelu.cpp`의 앞부분이다.

```cpp
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cmath>

void check_inputs(const at::Tensor& x, const at::Tensor& b) {
  TORCH_CHECK(x.device().is_cpu(), "x must be a CPU tensor, got ", x.device());
  TORCH_CHECK(x.dim() == 2, "x must be 2-D (N, C), got dim=", x.dim());
  TORCH_CHECK(b.dim() == 1 && b.size(0) == x.size(1),
              "b must have shape (C,) = (", x.size(1), "), got ", b.sizes());
  TORCH_CHECK(x.scalar_type() == b.scalar_type(), "dtype mismatch: ", x.scalar_type(), " vs ", b.scalar_type());
}
```

`TORCH_CHECK(cond, ...)`는 조건이 거짓이면 뒤의 인자를 이어 붙여 `c10::Error`를 던진다. 인자는 `operator<<`로 출력할 수 있으면 무엇이든 된다. `IntArrayRef`(`sizes()`)와 `ScalarType`도 사람이 읽을 수 있는 형태로 찍힌다. 커스텀 연산의 오류 메시지는 대개 shape·dtype·device 검사에서 나오므로 여기서 값을 같이 찍어 두면 디버깅이 짧아진다.

`at::Tensor`와 `torch::Tensor`는 같은 타입이다. `torch/extension.h`가 둘 다 쓸 수 있게 한다.

### 2.2 AT_DISPATCH와 accessor

forward 본문이다.

```cpp
at::Tensor fused_bias_gelu_forward(const at::Tensor& x_in, const at::Tensor& b_in) {
  check_inputs(x_in, b_in);
  auto x = x_in.contiguous();
  auto b = b_in.contiguous();
  auto y = at::empty_like(x);
  const int64_t N = x.size(0), C = x.size(1);

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_bias_gelu_forward", [&] {
    auto xa = x.accessor<scalar_t, 2>();   // 2차원 accessor: 범위·stride를 안다
    auto ba = b.accessor<scalar_t, 1>();
    auto ya = y.accessor<scalar_t, 2>();
    at::parallel_for(0, N, 16, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        for (int64_t j = 0; j < C; ++j) {
          scalar_t u = xa[i][j] + ba[j];
          ya[i][j] = u * scalar_t(0.5) * (scalar_t(1) + std::erf(u * scalar_t(kInvSqrt2)));
        }
      }
    });
  });
  return y;
}
```

`at::Tensor`는 dtype을 런타임 값(`ScalarType`)으로 들고 있다. C++ 코드는 컴파일 시점에 타입이 정해져야 한다. `AT_DISPATCH_FLOATING_TYPES`가 이 간극을 메운다. `ATen/Dispatch.h`의 정의를 따라가면 다음과 같이 펼쳐진다.

```cpp
#define AT_DISPATCH_CASE_FLOATING_TYPES(...)            \
  AT_DISPATCH_CASE(at::ScalarType::Double, __VA_ARGS__) \
  AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__)

#define AT_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, AT_DISPATCH_CASE_FLOATING_TYPES(__VA_ARGS__))
```

`AT_DISPATCH_SWITCH`는 `switch (TYPE)`문이고, `AT_DISPATCH_CASE`는 `case` 하나마다 `using scalar_t = double;`(또는 `float`)를 선언한 뒤 람다를 부른다. 그래서 람다 안의 `scalar_t`가 case마다 다른 타입으로 컴파일된다. 목록에 없는 dtype은 `default`로 가서 `"<NAME>" not implemented for '<dtype>'` 오류를 낸다. half·bfloat16까지 받으려면 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)`를 쓴다. 이때 내부 누적은 `at::opmath_type<scalar_t>`(half → float)로 하는 것이 일반적이다.

원소 접근은 두 가지로 했다. forward는 `accessor<scalar_t, 2>()`를 썼다. `TensorAccessor`는 sizes·strides를 들고 `xa[i][j]`를 `data[i*stride0 + j*stride1]`로 바꾼다. 차원 수와 타입은 생성할 때 한 번 검사한다. backward는 `data_ptr<scalar_t>()`로 raw 포인터를 받아 `i * C + j`를 직접 계산했다. 바로 앞에서 `contiguous()`를 불렀으므로 stride를 무시해도 된다. `contiguous()`를 빼고 raw 포인터를 쓰면 전치된 입력에서 틀린 값을 읽는다. accessor는 stride를 따르므로 그 경우에도 값은 맞다.

`at::parallel_for(begin, end, grain_size, f)`는 ATen 스레드 풀(OpenMP 빌드면 OpenMP)에 범위를 나눠 준다. `grain_size`는 한 작업 단위의 최소 길이이다. 여기서는 행 16개 단위이다. 스레드 수는 `torch.get_num_threads()`를 따른다.

### 2.3 pybind11 바인딩

파일 끝에서 함수 세 개를 내보낸다.

```cpp
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &fused_bias_gelu_forward, "fused bias+GeLU forward (CPU)");
  m.def("backward", &fused_bias_gelu_backward, "fused bias+GeLU backward (CPU)");
  m.def("fused_bias_gelu", &fused_bias_gelu, "fused bias+GeLU with C++ autograd");
}
```

`torch/extension.h`는 `at::Tensor` ↔ `torch.Tensor` 변환용 pybind11 type caster를 포함한다. `std::vector<at::Tensor>`는 파이썬 리스트로, `double`은 `float`로 바뀐다. pybind11 자체의 동작은 [C 확장 vs Cython vs pybind11]({% post_url 2025-03-22-python-c-extension-cython-pybind11 %})에서 다룬다.

검사 코드가 실제로 막는지 확인했다.

```python
for args in [(torch.randn(4, 3), torch.randn(5)), (torch.randn(4, 3), torch.randn(3, dtype=torch.float64))]:
    try:
        ext.forward(*args)
    except RuntimeError as e:
        print("RuntimeError:", str(e).splitlines()[0])
try:
    ext.forward(torch.randn(4, 3, dtype=torch.float16), torch.randn(3, dtype=torch.float16))
except RuntimeError as e:
    print("RuntimeError:", str(e).splitlines()[0])
```

```text
RuntimeError: b must have shape (C,) = (3), got [5]
RuntimeError: dtype mismatch: Float vs Double
RuntimeError: "fused_bias_gelu_forward" not implemented for 'Half'
```

세 번째 오류의 문자열 `"fused_bias_gelu_forward"`는 `AT_DISPATCH_FLOATING_TYPES`에 넘긴 두 번째 인자이다. 이 이름은 오류 메시지와 프로파일러에만 쓰이므로 함수 이름과 맞춰 두면 찾기 쉽다.

## 3. autograd 연결

C++ 함수 `forward`·`backward`는 그냥 텐서를 받아 텐서를 돌려준다. autograd 그래프에는 아무것도 기록되지 않는다. 그래프에 붙이는 방법은 두 가지이다.

### 3.1 파이썬 torch.autograd.Function으로 감싸기

[torch.autograd.Function]({% post_url 2025-04-24-pytorch-custom-autograd-function %}) 글의 방식을 그대로 쓴다.

```python
class FusedBiasGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b):
        ctx.save_for_backward(x, b)
        return ext.forward(x, b)

    @staticmethod
    def backward(ctx, g):
        x, b = ctx.saved_tensors
        gx, gb = ext.backward(g, x, b)
        return gx, gb
```

backward의 C++ 쪽은 `grad_x`를 원소별로 계산하고, `grad_b`는 `gx.sum(0)`으로 ATen에 맡긴다. 열 방향 reduction을 직접 짜면 스레드 사이 합산을 따로 처리해야 한다. 이미 있는 연산을 쓰는 편이 짧고 빠르다.

```cpp
std::vector<at::Tensor> fused_bias_gelu_backward(const at::Tensor& g_in, const at::Tensor& x_in,
                                                 const at::Tensor& b_in) {
  // ... (검사, contiguous, empty_like 생략)
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_bias_gelu_backward", [&] {
    const scalar_t* gp = g.data_ptr<scalar_t>();
    const scalar_t* xp = x.data_ptr<scalar_t>();
    const scalar_t* bp = b.data_ptr<scalar_t>();
    scalar_t* gxp = gx.data_ptr<scalar_t>();
    at::parallel_for(0, N, 16, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        for (int64_t j = 0; j < C; ++j) {
          const int64_t k = i * C + j;
          scalar_t u = xp[k] + bp[j];
          scalar_t cdf = scalar_t(0.5) * (scalar_t(1) + std::erf(u * scalar_t(kInvSqrt2)));
          scalar_t pdf = std::exp(scalar_t(-0.5) * u * u) * scalar_t(kInvSqrt2Pi);
          gxp[k] = gp[k] * (cdf + u * pdf);
        }
      }
    });
  });
  auto gb = gx.sum(0);
  return {gx, gb};
}
```

### 3.2 C++ torch::autograd::Function

같은 구조를 C++에서도 쓸 수 있다. `torch/csrc/autograd/custom_function.h`의 `torch::autograd::Function<T>`이다.

```cpp
struct FusedBiasGeluFn : public torch::autograd::Function<FusedBiasGeluFn> {
  static at::Tensor forward(torch::autograd::AutogradContext* ctx, at::Tensor x, at::Tensor b) {
    ctx->save_for_backward({x, b});
    return fused_bias_gelu_forward(x, b);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grads) {
    auto saved = ctx->get_saved_variables();
    auto out = fused_bias_gelu_backward(grads[0], saved[0], saved[1]);
    return {out[0], out[1]};
  }
};

at::Tensor fused_bias_gelu(const at::Tensor& x, const at::Tensor& b) {
  return FusedBiasGeluFn::apply(x, b);
}
```

`apply`는 forward를 autograd를 끈 상태로 부르고, 출력에 `CppNode<FusedBiasGeluFn>`을 `grad_fn`으로 붙인다(같은 헤더의 `Function<T>::apply`와 `CppNode`). backward 단계에서 파이썬 인터프리터를 거치지 않으므로 GIL을 잡지 않는다. C++만으로 학습 루프를 도는 LibTorch 프로그램에서도 그대로 쓸 수 있다.

### 3.3 검증: allclose와 gradcheck

두 방식을 참조 구현 `F.gelu(x + b)`와 비교했다. 같은 상위 기울기 `g`로 backward를 한 뒤 기울기도 비교한다.

```python
torch.manual_seed(0)
x = torch.randn(256, 512)
b = torch.randn(512)
for name, fn in [("python Function", FusedBiasGelu.apply), ("C++ Function", ext.fused_bias_gelu)]:
    xr, br = x.clone().requires_grad_(), b.clone().requires_grad_()
    xe, be = x.clone().requires_grad_(), b.clone().requires_grad_()
    yr, ye = reference(xr, br), fn(xe, be)
    g = torch.randn_like(yr)
    yr.backward(g)
    ye.backward(g)
    print(f"[{name}] fwd allclose={torch.allclose(ye, yr, atol=1e-6)} max|dy|={(ye - yr).abs().max():.2e} "
          f"dx={(xe.grad - xr.grad).abs().max():.2e} db={(be.grad - br.grad).abs().max():.2e}")
    print(f"  grad_fn = {type(ye.grad_fn).__name__}")

xd = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
bd = torch.randn(16, dtype=torch.float64, requires_grad=True)
print("gradcheck python Function:", torch.autograd.gradcheck(FusedBiasGelu.apply, (xd, bd)))
print("gradcheck C++ Function   :", torch.autograd.gradcheck(ext.fused_bias_gelu, (xd, bd)))
```

```text
load: 22.09 s
[python Function] fwd allclose=True max|dy|=4.77e-07 dx=9.54e-07 db=7.63e-06
  grad_fn = FusedBiasGeluBackward
[C++ Function] fwd allclose=True max|dy|=4.77e-07 dx=9.54e-07 db=7.63e-06
  grad_fn = CppFunction
gradcheck python Function: True
gradcheck C++ Function   : True
```

float32에서 차이는 $$10^{-7}$$ 수준이다. PyTorch CPU의 GeLU 커널은 SIMD 벡터화된 erf 구현을 쓰고, 이 확장은 스칼라 `std::erf`를 쓴다. 마지막 비트가 다른 것은 이 때문으로 보인다. `grad_b`의 차이(7.63e-06)가 조금 큰 것은 행 256개를 더하는 순서가 다르기 때문이다. `gradcheck`는 float64 입력에서 유한 차분으로 만든 수치 Jacobian과 backward가 만든 해석 Jacobian을 비교한다. float32로 돌리면 유한 차분 오차 때문에 정상 구현도 실패하므로 float64로 돌린다. `AT_DISPATCH_FLOATING_TYPES`가 double을 포함하는 것이 여기서 쓸모가 있다.

출력의 `grad_fn` 이름에서 두 방식의 차이가 드러난다. 파이썬 방식은 클래스 이름에 `Backward`가 붙은 `FusedBiasGeluBackward` 노드를 만들고, C++ 방식은 `CppFunction`이라는 이름의 노드를 만든다.

| | 파이썬 `autograd.Function` | C++ `torch::autograd::Function` |
|---|---|---|
| backward 실행 | 파이썬 인터프리터(GIL 필요) | C++만 |
| LibTorch(파이썬 없음) | 불가 | 가능 |
| 디버깅 | `pdb`, print | C++ 디버거 |
| `torch.compile` 호환 | 이 상태로는 graph break 가능 | 불투명한 호출 |

두 방식 모두 `torch.compile`이 안을 들여다보지 못한다. 컴파일러와 같이 쓰려면 `torch.library`로 연산자를 등록하고 fake 구현(shape 추론)을 붙여야 한다. 이 내용은 [torch.library로 커스텀 op 등록]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})에서 다룬다. 등록된 연산자가 CPU·CUDA·Autograd 키로 나뉘어 호출되는 구조는 [PyTorch Dispatcher 구조]({% post_url 2026-06-17-pytorch-dispatcher %})에 정리했다.

## 4. CUDA 커널

### 4.1 정식 경로: CUDAExtension과 .cu 파일

GPU 버전은 보통 `.cu` 파일에 커널과 launch 코드를 같이 쓴다. 아래는 이 글에 쓰려고 작성한 `csrc/fused_gelu_cuda.cu`이다.

```cpp
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

template <typename scalar_t>
__global__ void fused_bias_gelu_fwd_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ b,
                                           scalar_t* __restrict__ y, int64_t n, int64_t C) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  for (; i < n; i += (int64_t)blockDim.x * gridDim.x) {   // grid-stride loop
    scalar_t u = x[i] + b[i % C];
    y[i] = u * scalar_t(0.5) * (scalar_t(1) + erf(u * scalar_t(0.70710678118654752440)));
  }
}

at::Tensor fused_bias_gelu_forward_cuda(const at::Tensor& x_in, const at::Tensor& b_in) {
  TORCH_CHECK(x_in.is_cuda() && b_in.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x_in.dim() == 2 && b_in.dim() == 1 && b_in.size(0) == x_in.size(1), "shape mismatch");
  c10::cuda::CUDAGuard guard(x_in.device());           // 입력이 있는 GPU를 현재 장치로
  auto x = x_in.contiguous(), b = b_in.contiguous();
  auto y = at::empty_like(x);
  const int64_t n = x.numel(), C = x.size(1);
  const int threads = 256;
  const int blocks = (int)std::min<int64_t>((n + threads - 1) / threads, 65535);
  auto stream = at::cuda::getCurrentCUDAStream();      // PyTorch의 현재 스트림에 올린다
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_bias_gelu_forward_cuda", [&] {
    fused_bias_gelu_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        x.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n, C);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
```

GPU 쪽에서 새로 생기는 요소는 네 가지이다.

1. **그리드와 블록**: 스레드 256개짜리 블록을 원소를 모두 덮을 만큼 띄운다. 블록 수에 상한을 두고 커널 안에서 grid-stride loop로 남은 원소를 돈다. 이렇게 하면 원소 수가 그리드 한계를 넘어도 같은 커널로 처리된다.
2. **AT_DISPATCH와 템플릿 커널**: CPU 때와 같은 매크로가 `scalar_t`를 정하고, `fused_bias_gelu_fwd_kernel<scalar_t>`가 dtype별로 인스턴스화된다.
3. **스트림**: `at::cuda::getCurrentCUDAStream()`이 돌려주는 스트림에 커널을 올린다. 기본 스트림(`0`)에 올리면 사용자가 `with torch.cuda.stream(s):` 안에서 부를 때 앞선 연산과 순서가 어긋난다. 스트림 의미론은 [CUDA 스트림과 이벤트]({% post_url 2025-04-14-pytorch-cuda-streams-events %})에서 다룬다.
4. **장치 가드와 오류 검사**: `CUDAGuard`는 범위 안에서 현재 장치를 입력의 장치로 바꾼다. GPU가 여러 개일 때 `cuda:1` 텐서를 `cuda:0`에서 처리하는 실수를 막는다. `C10_CUDA_KERNEL_LAUNCH_CHECK()`는 `cudaGetLastError()`로 launch 설정 오류를 바로 잡는다. 커널 실행 중 오류는 비동기로 나중에 드러난다.

### 4.2 이 환경에서 빌드해 본 결과

이 컴퓨터에는 CUDA Toolkit이 설치되어 있지 않다. PyTorch 휠은 CUDA 런타임 DLL(`cudart64_12.dll` 등)만 담고, 컴파일러 `nvcc`는 담지 않는다. `.cu` 파일을 `load`에 넘기면 `_find_cuda_home`이 먼저 실패한다.

```python
print("torch.version.cuda :", torch.version.cuda)
print("CUDA_HOME          :", ce.CUDA_HOME)
print("_find_cuda_home()  :", ce._find_cuda_home())
try:
    ce.load(name="fused_gelu_cuda", sources=[os.path.join(HERE, "csrc", "fused_gelu_cuda.cu")],
            build_directory=os.path.join(HERE, "build", "cuda"))
except Exception as e:
    print(type(e).__name__ + ":", str(e).strip().splitlines()[-1])
```

```text
torch.version.cuda : 12.8
CUDA_HOME          : None
_find_cuda_home()  : None
OSError: CUDA_HOME environment variable is not set. Please set it to your CUDA install root.
```

`_find_cuda_home`은 `CUDA_HOME`·`CUDA_PATH` 환경 변수, `PATH`의 `nvcc`, Windows 기본 설치 경로(`C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*.*`) 순서로 찾는다. 셋 다 없으면 `None`이다.

다음으로 pip 휠로 nvcc를 구하는 방법을 시도했다. NVIDIA는 `nvidia-cuda-nvcc-cu12` 휠을 배포한다. Linux 휠에는 `nvcc`가 들어 있어 `CUDA_HOME`을 휠 폴더로 잡아 빌드하는 사례가 있다. 그러나 Windows용 12.8.93 휠을 설치해 보면 `bin`에는 `ptxas.exe` 하나, `nvvm/bin`에는 `nvvm64_40_0.dll`뿐이다. `nvcc.exe`와 프런트엔드 `cicc`가 없고, `nvidia-cuda-runtime-cu12` 휠에는 링크용 `cudart.lib`가 없다. `CUDA_HOME`을 이 폴더로 잡고 다시 빌드하면 ninja가 `nvcc`를 실행하지 못한다.

```text
torch.version.cuda : 12.8
CUDA_HOME          : D:\pytorch-blog-lab\.venv\Lib\site-packages\nvidia\cuda_nvcc
_find_cuda_home()  : D:\pytorch-blog-lab\.venv\Lib\site-packages\nvidia\cuda_nvcc
RuntimeError: ninja: build stopped: subcommand failed.
```

빌드 폴더의 로그에는 `CreateProcess failed: The system cannot find the file specified.`가 남는다. 대신 이때 만들어진 `build.ninja`를 보면 `CUDAExtension`이 nvcc에 무엇을 넘기는지 그대로 알 수 있다. 관련 줄만 줄여 옮긴다.

```text
nvcc = D:\pytorch-blog-lab\.venv\Lib\site-packages\nvidia\cuda_nvcc\bin\nvcc
cuda_cflags = -Xcudafe --diag_suppress=dll_interface_conflict_dllexport_assumed ... -Xcompiler /MD
  -DTORCH_EXTENSION_NAME=fused_gelu_cuda -DTORCH_API_INCLUDE_EXTENSION_H ...
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__
  -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr
  -gencode=arch=compute_86,code=compute_86 -gencode=arch=compute_86,code=sm_86 -std=c++17
ldflags = /DLL c10.lib c10_cuda.lib torch_cpu.lib torch_cuda.lib -INCLUDE:?warp_size@cuda@at@@YAHXZ torch.lib
  ... torch_python.lib ... cudart.lib
```

`-gencode` 두 줄은 `_get_cuda_arch_flags`가 만든다. `TORCH_CUDA_ARCH_LIST`가 없으면 지금 꽂힌 GPU의 compute capability(RTX 3060은 8.6)를 읽어 `sm_86` 기계어(SASS)와 `compute_86` PTX를 같이 넣는다. 배포용 휠을 만들 때는 `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9+PTX"`처럼 대상 GPU를 모두 적어야 한다. 빌드한 컴퓨터의 GPU만 들어가면 다른 GPU에서 `no kernel image is available for execution on the device`가 난다. `__CUDA_NO_HALF_OPERATORS__` 등은 CUDA의 `__half` 연산자를 끄고 PyTorch의 `c10::Half`를 쓰게 하는 정의이다.

이 실험은 시스템에 프로그램을 설치하지 않고 진행했으므로 CUDA Toolkit도 설치하지 않았다. Toolkit이 있으면 위 `.cu`는 `load(..., sources=["fused_gelu_cuda.cu"])` 한 줄, 또는 `CUDAExtension(name, ["fused_gelu_cuda.cu"])`로 빌드된다. 이 경로는 이 글에서 실행하지 않았다.

### 4.3 대체 실험: C++ 확장 + NVRTC

nvcc가 없어도 GPU 코드를 컴파일할 수 있는 부품은 이미 있다. NVRTC(NVIDIA Runtime Compilation)는 CUDA C++ 문자열을 프로그램 실행 중에 PTX나 cubin으로 컴파일하는 라이브러리이다. PyTorch CUDA 휠은 `torch/lib/nvrtc64_120_0.dll`을 포함한다. PyTorch 자신도 jiterator가 런타임에 만드는 원소별 커널을 이것으로 컴파일한다(`aten/src/ATen/cuda/nvrtc_stub/ATenNVRTC.h`). 커널을 GPU에 올리는 Driver API(`cuModuleLoadData`, `cuLaunchKernel`)는 그래픽 드라이버의 `nvcuda.dll`에 있다.

그래서 C++ 확장은 cl.exe로만 빌드하고, 커널 소스는 문자열 상수로 넣어 첫 호출 때 NVRTC로 컴파일하는 구조를 만들었다.

![nvcc 경로와 NVRTC 경로](/assets/img/posts/pytorch-cpp-cuda-extension/nvcc-vs-nvrtc.webp)
_그림 2. CUDAExtension은 빌드할 때 nvcc가 cubin을 만들어 .pyd에 넣는다. NVRTC 경로는 .pyd에 소스 문자열만 두고, 첫 호출 때 현재 GPU의 아키텍처로 컴파일해 Driver API로 올린다. (출처: 직접 작성)_

커널 문자열은 4.1의 `.cu`와 같은 템플릿 커널이다. backward 커널도 같이 넣었다.

```cpp
const char* kSource = R"CUDA(
template <typename T>
__global__ void bias_gelu_fwd(const T* __restrict__ x, const T* __restrict__ b, T* __restrict__ y,
                              long long n, long long C) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += (long long)blockDim.x * gridDim.x) {
    T u = x[i] + b[i % C];
    y[i] = u * T(0.5) * (T(1) + erf(u * T(0.70710678118654752440)));
  }
}
template <typename T>
__global__ void bias_gelu_bwd(/* ... g, x, b, gx, n, C */) { /* 2장의 backward 식 */ }
)CUDA";
```

import 라이브러리(`.lib`)가 없으므로 NVRTC와 Driver API 함수는 `LoadLibraryA`·`GetProcAddress`로 꺼낸다. 함수 포인터 타입은 헤더의 선언에서 `decltype`으로 얻는다. 헤더 `nvrtc.h`·`cuda.h`는 각각 `nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu12` 휠에 들어 있다.

```cpp
struct Api {
  decltype(&nvrtcCreateProgram) createProgram;
  decltype(&nvrtcCompileProgram) compileProgram;
  decltype(&nvrtcGetCUBIN) getCUBIN;
  decltype(&nvrtcGetLoweredName) getLoweredName;
  decltype(&cuModuleLoadData) moduleLoadData;
  decltype(&cuLaunchKernel) launchKernel;
  // ... (나머지 생략)
};

std::string init(const std::string& nvrtc_dll) {
  HMODULE hn = LoadLibraryA(nvrtc_dll.c_str());
  HMODULE hc = LoadLibraryA("nvcuda.dll");  // 드라이버가 설치한 Driver API
  sym(hn, "nvrtcCreateProgram", api.createProgram);
  sym(hc, "cuLaunchKernel", api.launchKernel);
  // ...
}
```

컴파일은 dtype과 GPU 아키텍처 조합마다 한 번 하고 결과를 캐시한다. 템플릿 커널은 C++ 이름 맹글링 때문에 심볼 이름을 미리 알 수 없다. `nvrtcAddNameExpression`으로 `"bias_gelu_fwd<float>"`를 등록하면 NVRTC가 그 인스턴스를 만들고, `nvrtcGetLoweredName`이 맹글링된 실제 이름을 알려 준다. `AT_DISPATCH`가 컴파일 시점에 하던 템플릿 인스턴스화를 여기서는 런타임에 한다.

```cpp
const std::string T = dtype == at::kFloat ? "float" : "double";
const std::string fwd_name = "bias_gelu_fwd<" + T + ">";
const std::string arch = "--gpu-architecture=sm_" + std::to_string(sm);  // 현재 GPU에서 읽은 값

nvrtcProgram prog;
NVRTC_CHECK(api.createProgram(&prog, kSource, "bias_gelu.cu", 0, nullptr, nullptr));
NVRTC_CHECK(api.addNameExpression(prog, fwd_name.c_str()));  // 템플릿 인스턴스를 이름으로 요청
const char* opts[] = {arch.c_str(), "--std=c++17", "-default-device"};
nvrtcResult rc = api.compileProgram(prog, 3, opts);
// ... 실패하면 nvrtcGetProgramLog로 컴파일 로그를 TORCH_CHECK 메시지에 담는다
NVRTC_CHECK(api.getCUBIN(prog, cubin.data()));
NVRTC_CHECK(api.getLoweredName(prog, fwd_name.c_str(), &fwd_lowered));  // 맹글링된 실제 심볼 이름
CU_CHECK(api.moduleLoadData(&k.module, cubin.data()));
CU_CHECK(api.moduleGetFunction(&k.fwd, k.module, fwd_lowered));
```

launch는 PyTorch의 현재 스트림에 한다. `cudaStream_t`와 Driver API의 `CUstream`은 같은 객체를 가리키는 핸들이라 형변환만 하면 된다.

```cpp
void launch(CUfunction f, void** args, int64_t n) {
  const int threads = 256;
  const int64_t blocks = std::min<int64_t>((n + threads - 1) / threads, 65535LL * 16);
  // PyTorch가 지금 쓰는 스트림에 올린다. 다른 스트림이면 앞선 연산과 순서가 깨진다
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  CU_CHECK(api.launchKernel(f, (unsigned)blocks, 1, 1, threads, 1, 1, 0, (CUstream)stream, args, nullptr));
}

at::Tensor forward(const at::Tensor& x_in, const at::Tensor& b_in) {
  check(x_in, b_in);
  c10::DeviceGuard guard(x_in.device());  // 현재 장치 = 입력 장치 (c10_cuda.dll의 구현을 가상 호출)
  auto x = x_in.contiguous(), b = b_in.contiguous();
  auto y = at::empty_like(x);
  long long n = x.numel(), C = x.size(1);
  const auto& k = get_kernels(x.scalar_type());
  void *xp = x.data_ptr(), *bp = b.data_ptr(), *yp = y.data_ptr();
  void* args[] = {&xp, &bp, &yp, &n, &C};
  launch(k.fwd, args, n);
  return y;
}
```

Driver API는 현재 CUDA context가 필요하다. PyTorch는 Runtime API로 장치마다 primary context를 쓴다. `DeviceGuard`가 `cudaSetDevice`를 부르면 그 context가 현재 스레드에 잡힌다. `cuModuleLoadData`로 올린 모듈도 같은 primary context에 속하므로 PyTorch가 할당한 메모리 포인터를 그대로 쓸 수 있다.

파이썬 쪽 빌드는 `load`에 헤더 경로와 `c10_cuda.lib`만 더한다. `.cu` 파일이 없으므로 `with_cuda`는 거짓이고 nvcc를 찾지 않는다.

```python
SITE = os.path.dirname(os.path.dirname(torch.__file__))
CUDA_INC = [os.path.join(SITE, "nvidia", "cuda_runtime", "include"),   # cuda.h, cuda_runtime_api.h
            os.path.join(SITE, "nvidia", "cuda_nvcc", "include"),      # crt/host_config.h
            os.path.join(SITE, "nvidia", "cuda_nvrtc", "include")]     # nvrtc.h
NVRTC_DLL = os.path.join(os.path.dirname(torch.__file__), "lib", "nvrtc64_120_0.dll")  # torch에 들어 있는 것

ext = load(name="nvrtc_gelu", sources=[os.path.join(HERE, "csrc", "nvrtc_gelu.cpp")],
           extra_include_paths=CUDA_INC, extra_cflags=["/O2", "/utf-8"],
           extra_ldflags=["c10_cuda.lib"], build_directory=BUILD, verbose=False)
print(ext.init(NVRTC_DLL))
```

이 구성이 빌드되기까지 오류 세 개를 거쳤다. 모두 Windows에서 C++ 확장을 쓸 때 다시 만날 수 있는 오류이다. 두 번째 오류는 6장 체크리스트에도 옮겼다.

1. `cuda_runtime.h(82): fatal error C1083: 'crt/host_config.h'`: `cuda_runtime.h`가 nvcc 휠의 `include/crt`를 찾는다. include 경로에 `cuda_nvcc/include`를 더해 해결했다.
2. `error C2065`(`stream`이 선언되지 않았다는 오류)와 `fatal error C1075`(`{`의 짝이 없다는 오류): 코드에는 문제가 없었다. MSVC는 BOM 없는 소스를 시스템 코드 페이지(cp949)로 읽는다. 그러면 한글로 끝나는 `//` 주석의 마지막 바이트가 줄바꿈과 엮여 다음 줄까지 주석이 된다. `cpp_extension`이 기본으로 넣는 `/wd4819`가 그 경고(C4819)를 숨긴다. `/utf-8`을 주어 해결했다.
3. `LNK2019: cudaDeviceSynchronize ... CUDAGuardImpl::synchronizeDevice`: `c10/cuda/CUDAGuard.h`는 인라인 함수 안에서 `cudaSetDevice` 등을 직접 부르므로 `cudart.lib`가 필요하다. 휠에는 이 파일이 없다. 장치 종류와 무관한 `c10::DeviceGuard`로 바꿔 해결했다. 이 가드는 `c10_cuda.dll`에 등록된 CUDA 구현을 가상 함수로 호출한다.

빌드 후 정확도·gradcheck·스트림을 확인했다.

```python
class FusedBiasGeluCUDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b):
        ctx.save_for_backward(x, b)
        return ext.forward(x, b)

    @staticmethod
    def backward(ctx, g):
        x, b = ctx.saved_tensors
        return tuple(ext.backward(g, x, b))

# ... (3.3과 같은 비교·gradcheck 코드, device="cuda", x: 1024x768)
for dt, sm, ms, nbytes in ext.stats():
    print(f"NVRTC compile {dt:7s} sm_{sm}: {ms:7.1f} ms, cubin {nbytes} bytes")

s = torch.cuda.Stream()
with torch.cuda.stream(s):
    x2 = torch.randn(4096, 4096, device=dev)  # s에서 생성
    y2 = ext.forward(x2, b.new_zeros(4096))  # 같은 s에 launch → 순서 보장
s.synchronize()
print("custom stream result ok:", torch.allclose(y2, F.gelu(x2), atol=1e-6))
```

```text
load (cl.exe only): 21.77 s
NVRTC 12.8
float32 fwd allclose=True max|dy|=0.00e+00 dx=0.00e+00 db=0.00e+00
gradcheck (float64, cuda): True
NVRTC compile Float   sm_86:   128.3 ms, cubin 22760 bytes
NVRTC compile Double  sm_86:   100.6 ms, cubin 18792 bytes
custom stream result ok: True
RuntimeError: only float32/float64
```

GPU에서는 차이가 0이다. CUDA의 `erff`는 PyTorch GPU GeLU 커널이 쓰는 함수와 같고, 연산 순서도 같기 때문으로 보인다. 첫 호출의 NVRTC 컴파일은 dtype당 약 0.1 s이다. 같은 프로세스에서 두 번째 호출부터는 캐시된 `CUfunction`을 쓰므로 이 비용이 없다. 프로세스를 새로 띄우면 다시 컴파일한다. 학습처럼 오래 도는 프로그램에서는 무시할 크기이지만 짧은 CLI 도구에서는 체감된다. 사용자 스트림 안의 `torch.randn` 결과를 같은 스트림의 커널이 읽었고 값이 맞았다.

같은 방식을 파이썬에서 쓰는 비공개 API도 PyTorch 2.11에 있다. `torch.cuda._compile_kernel`(`torch/cuda/__init__.py`)은 NVRTC로 컴파일한 커널을 파이썬 호출 객체로 돌려준다.

```python
src = r"""
extern "C" __global__ void bias_gelu_fwd(const float* x, const float* b, float* y, long long n, long long C) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)blockDim.x * gridDim.x) {
    float u = x[i] + b[i % C];
    y[i] = u * 0.5f * (1.0f + erff(u * 0.70710678118654752440f));
  }
}
"""
kern = torch.cuda._compile_kernel(src, "bias_gelu_fwd")
print(type(kern).__name__)
x = torch.randn(1024, 768, device="cuda")
b = torch.randn(768, device="cuda")
y = torch.empty_like(x)
n = x.numel()
kern(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), args=[x, b, y, n, x.size(1)])
torch.cuda.synchronize()
print("allclose:", torch.allclose(y, F.gelu(x + b), atol=1e-6), "max diff:", (y - F.gelu(x + b)).abs().max().item())
```

이 함수도 CUDA 헤더 경로를 `CUDA_HOME`에서 찾으므로, 그대로 실행하면 `OSError: CUDA_HOME environment variable is not set`이 난다. `CUDA_HOME`을 휠의 `nvidia/cuda_runtime` 폴더로 잡고 실행한 출력이다.

```text
_CudaKernel
allclose: True max diff: 0.0
```

밑줄로 시작하는 비공개 API라서 다음 버전에서 이름이나 인자가 바뀔 수 있다. 연산자 등록, dtype 디스패치, autograd 연결은 직접 해야 한다.

## 5. 측정: 파이썬 조합 vs 커스텀 연산

측정은 RTX 3060 12GB(PyTorch 2.11, CUDA 12.8), float32에서 했다. GPU는 워밍업 20회 뒤 `torch.cuda.Event`로 200회(forward+backward는 50회) 평균을 5묶음 재고 중앙값을 적었다. CPU는 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=1.0)`의 중앙값이고 스레드는 8개이다. 다른 작업이 돌지 않는 상태에서 쟀다.

### 5.1 GPU: 커널 두 개 → 하나

```text
1024x1024  fwd py 0.0708 ms (118 GB/s) | ext 0.0445 ms (189 GB/s) | add only 0.0329 ms || fwd+bwd py 0.2759 ms | ext 0.2454 ms
4096x4096  fwd py 1.0198 ms (132 GB/s) | ext 0.5568 ms (241 GB/s) | add only 0.4999 ms || fwd+bwd py 2.7348 ms | ext 2.2712 ms
8192x8192  fwd py 4.0147 ms (134 GB/s) | ext 2.2339 ms (240 GB/s) | add only 2.0010 ms || fwd+bwd py 10.8760 ms | ext 9.0493 ms
python: 2 kernels -> ['_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kerne', '_ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_18Ge']
ext: 1 kernels -> ['_Z13bias_gelu_fwdIfEvPKT_S2_PS0_xx']
```

| 크기 | forward `F.gelu(x + b)` | forward 확장 | `x + b`만 | fwd+bwd 파이썬 | fwd+bwd 확장 |
|---|---|---|---|---|---|
| 1024×1024 | 0.0708 ms | **0.0445 ms** | 0.0329 ms | 0.2759 ms | **0.2454 ms** |
| 4096×4096 | 1.0198 ms | **0.5568 ms** | 0.4999 ms | 2.7348 ms | **2.2712 ms** |
| 8192×8192 | 4.0147 ms | **2.2339 ms** | 2.0010 ms | 10.8760 ms | **9.0493 ms** |

GB/s는 forward가 `x`를 한 번 읽고 `y`를 한 번 쓴다고 보고 계산한 실효 대역폭이다(`b`는 무시). 프로파일러가 센 커널 수는 파이썬 조합 2개, 확장 1개이다. 큰 크기에서 forward는 약 1.8배 빨라졌고, 확장의 시간은 `x + b` 하나(커널 1개, 같은 양의 메모리 이동)와 거의 같다. 이 연산은 메모리 대역폭에 따라 시간이 정해지므로, 중간 텐서 `x + b`를 쓰고 다시 읽는 왕복을 없앤 만큼 빨라진 것으로 봐야 한다. forward+backward의 이득은 약 17%로 작다. backward에서 `grad_b = gx.sum(0)` reduction과 autograd의 기울기 누적 커널이 그대로 남기 때문이다.

### 5.2 CPU: 합쳐도 느릴 수 있다

```text
threads: 8
1024x1024 python: F.gelu(x + b)    median    0.233 ms  (runs=5)
1024x1024 C++ ext forward          median    8.933 ms  (runs=12)
4096x4096 python: F.gelu(x + b)    median   15.487 ms  (runs=7)
4096x4096 C++ ext forward          median  137.610 ms  (runs=8)
```

CPU에서는 반대 결과가 나왔다. C++ 확장이 1024×1024에서 약 38배, 4096×4096에서 약 9배 느리다. 2장의 루프는 원소마다 스칼라 `std::erf`를 부른다. ATen의 CPU GeLU 커널은 `at::vec::Vectorized`로 AVX2 레지스터 하나에 float 8개씩 erf를 계산한다. 같은 루프 구조에서 본문만 바꿔 이 설명을 확인했다(`06_cpu_why.py`, 4096×4096 float32, `load_inline`으로 빌드).

```python
# 같은 parallel_for 루프에서 본문만 다르다 (C++ 소스는 생략)
#   loop_add: yp[k] = xp[k] + bp[j]
#   loop_erf: yp[k] = std::erf(xp[k] + bp[j])
for label, stmt in [("ATen  x + b", "x + b"), ("C++   loop x + b", "m.loop_add(x, b)"),
                    ("ATen  torch.erf(x)", "torch.erf(x)"), ("C++   loop erf(x + b)", "m.loop_erf(x, b)")]:
    t = benchmark.Timer(stmt=stmt, globals={"x": x, "b": b, "m": m, "torch": torch},
                        num_threads=torch.get_num_threads()).blocked_autorange(min_run_time=1.0)
    print(f"{label:24s} median {t.median * 1e3:8.3f} ms")
```

```text
threads: 8 | CPU capability: AVX2
ATen  x + b              median    7.888 ms
C++   loop x + b         median   10.053 ms
ATen  torch.erf(x)       median    8.032 ms
C++   loop erf(x + b)    median  132.407 ms
```

erf가 없는 덧셈 루프는 ATen과 비슷한 시간이 걸린다(10.1 ms 대 7.9 ms). 덧셈은 메모리 대역폭에 따라 시간이 정해지기 때문이다. erf를 넣으면 ATen은 거의 그대로(8.0 ms)이고 스칼라 루프는 132 ms로 늘어난다. 커널 수를 줄여 아끼는 메모리 왕복보다 erf 벡터화를 잃은 손해가 훨씬 크다. CPU용 fused 연산은 `at::vec::Vectorized<scalar_t>`나 `at::native::cpu_kernel_vec` 같은 ATen의 벡터화 도구로 써야 이득을 기대할 수 있다.

![측정 결과](/assets/img/posts/pytorch-cpp-cuda-extension/bench.webp)
_그림 3. GPU에서는 fused 커널이 forward 시간을 약 절반으로 줄였고, CPU에서는 스칼라 루프 확장이 ATen 벡터화 커널보다 크게 느렸다. 세로축은 로그 축이다. (출처: 직접 작성)_

## 6. 함정과 체크리스트

빌드

- Windows에서는 MSVC 환경(`vcvars64.bat`)이 켜진 셸에서 빌드한다. `setup.py`는 여기에 `DISTUTILS_USE_SDK=1`이 더 필요하다(1.3).
- 소스에 한글 주석이 있으면 `extra_cflags=["/utf-8"]`(setup.py는 `extra_compile_args={"cxx": ["/utf-8"]}`)를 준다. 없으면 줄이 사라지는 컴파일 오류가 엉뚱한 위치에서 난다(4.3).
- `windows.h`를 include하면 `min`·`max` 매크로가 `std::min`을 깨뜨린다. `#define NOMINMAX`를 먼저 둔다.
- `.cu` 파일이 하나라도 있으면 nvcc와 `CUDA_HOME`이 필요하다. PyTorch 휠의 CUDA 버전(`torch.version.cuda`)과 Toolkit의 major 버전을 맞춘다. `setup.py` 경로에서는 `BuildExtension`의 `_check_cuda_version`이 major가 다르면 오류를 낸다.
- 배포할 바이너리는 `TORCH_CUDA_ARCH_LIST`로 대상 GPU를 모두 적는다(4.2).
- JIT 빌드가 멈춰 있으면 빌드 폴더의 `lock` 파일이 남았는지 본다(1.2).
- 새로 빌드한 `.pyd`를 처음 불러올 때 Windows Smart App Control이 `DLL load failed`를 낼 수 있다. 이 환경에서는 같은 실행을 한 번 더 하면 통과했다. 이번 글의 빌드에서는 한 번도 나지 않았다.

C++ 코드

- 입력 검사는 `TORCH_CHECK`로 하고 shape·dtype·device 값을 메시지에 넣는다.
- raw 포인터(`data_ptr`)를 쓰기 전에 `contiguous()`를 부른다. accessor는 stride를 따르지만 비연속 입력은 느리다.
- `AT_DISPATCH_FLOATING_TYPES`는 float·double만 받는다. AMP에서 쓰려면 half·bfloat16을 추가하고 누적 타입을 따로 둔다.
- GPU 커널은 `getCurrentCUDAStream()`에 올리고, 장치 가드로 현재 장치를 맞춘다.
- launch 직후 `C10_CUDA_KERNEL_LAUNCH_CHECK()`(NVRTC 경로는 `cuLaunchKernel` 반환값 검사)를 한다. 커널 안의 잘못된 메모리 접근은 나중 동기화 지점에서 터지므로 디버깅할 때는 `CUDA_LAUNCH_BLOCKING=1`을 켠다.

검증

- 참조 구현은 PyTorch 연산 조합으로 쓰고 `allclose`로 forward·backward를 같이 비교한다.
- `gradcheck`는 float64 작은 입력으로 돌린다.
- 비연속 입력(전치), 크기가 블록 배수가 아닌 입력, `C=1` 같은 경계 shape도 비교한다.

## 7. 정리

- `load_inline`·`load`·`setup.py`는 같은 ninja 빌드로 모이고, 차이는 소스 입력 방식과 빌드 시점에 있다. JIT 경로는 소스·플래그 해시로 재빌드를 판단하고 빌드 폴더 잠금을 잡는다.
- C++ 본문은 `TORCH_CHECK`로 입력을 막고, `AT_DISPATCH_*`로 dtype별 템플릿을 만들고, accessor나 `data_ptr`로 원소를 다룬다.
- autograd는 파이썬 `autograd.Function`으로 감싸거나 C++ `torch::autograd::Function`으로 붙인다. 어느 쪽이든 `gradcheck`(float64)로 확인한다.
- CUDA 커널은 nvcc가 있으면 `CUDAExtension`으로 빌드한다. 이 환경처럼 nvcc가 없으면 NVRTC로 런타임 컴파일하고 Driver API로 PyTorch 현재 스트림에 올리는 방법이 동작했다.

커널 하나를 CUDA C++로 직접 쓰는 비용은 크다. 블록 크기, 메모리 접근, reduction을 모두 손으로 맞춰야 한다. 다음 글 [Triton으로 fused softmax 커널 작성]({% post_url 2026-04-09-triton-fused-softmax %})에서는 같은 fused 커널을 파이썬 문법의 Triton으로 쓴다. 이 글의 연산을 `torch.compile`과 함께 쓰려면 [torch.library로 커스텀 op 등록]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})이 필요하다.

## 참고 자료

- PyTorch 문서, [torch.utils.cpp_extension](https://docs.pytorch.org/docs/stable/cpp_extension.html)
- PyTorch 튜토리얼, [Custom C++ and CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
- PyTorch 문서, [C++ Autograd: Using custom autograd function in C++](https://docs.pytorch.org/tutorials/advanced/cpp_autograd.html)
- PyTorch 소스, [torch/utils/cpp_extension.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/cpp_extension.py): `load_inline`, `_jit_compile`, `_find_cuda_home`, `_get_cuda_arch_flags`, `_get_build_directory`
- PyTorch 소스, [aten/src/ATen/Dispatch.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/Dispatch.h): `AT_DISPATCH_FLOATING_TYPES`
- PyTorch 소스, [torch/csrc/autograd/custom_function.h](https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/custom_function.h): `torch::autograd::Function`, `CppNode`
- PyTorch 소스, [c10/cuda/CUDAStream.h](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDAStream.h): `getCurrentCUDAStream`
- PyTorch 소스, [aten/src/ATen/cuda/nvrtc_stub/ATenNVRTC.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/nvrtc_stub/ATenNVRTC.h)
- NVIDIA, [NVRTC User Guide](https://docs.nvidia.com/cuda/nvrtc/index.html)
- NVIDIA, [CUDA Driver API: Module Management, Execution Control](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)
- pybind11 문서, [First steps](https://pybind11.readthedocs.io/en/stable/basics.html)
