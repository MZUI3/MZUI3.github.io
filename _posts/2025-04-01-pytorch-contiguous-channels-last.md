---
title: "[PyTorch] contiguous()와 channels_last: contiguous()가 필요한 순간과 NHWC 메모리 포맷"
date: 2025-04-01 21:08:00 +0900
last_modified_at: 2026-03-28 16:24:00 +0900
categories: [PyTorch, Tensor & Memory]
tags: [pytorch, contiguous, channels-last, memory-format, stride, cudnn, tensor-core, amp]
math: true
description: "view 오류가 나는 조건을 stride로 설명하고, 비연속 텐서가 실제로 느려지는 경우와 그렇지 않은 경우를 측정한다. 같은 shape에 다른 stride를 주는 channels_last(NHWC) 포맷이 cuDNN에서 왜 빠른지 커널 이름과 ResNet-50 처리량으로 확인한다."
---

> - **먼저 읽을 글**: [텐서의 stride와 storage]({% post_url 2025-03-28-pytorch-tensor-stride-storage %})
> - **다루는 API**: `Tensor.is_contiguous`, `Tensor.contiguous`, `Tensor.view`, `Tensor.reshape`, `torch.channels_last`, `Tensor.to(memory_format=...)`, `nn.Module.to(memory_format=...)`
{: .prompt-tip }

> `x.transpose(1, 2).view(B, T, -1)` 한 줄에서 "view size is not compatible with input tensor's size and stride" 오류가 난다. 검색하면 `.contiguous()`를 붙이라는 답이 나오고, 붙이면 실제로 돌아간다. 그런데 그 `.contiguous()`가 무엇을 복사했는지, 매번 붙여도 되는지는 알려 주지 않는다. 같은 시기에 "CNN은 `channels_last`로 바꾸면 빨라진다"는 말도 듣는다. 이 역시 shape는 그대로 두고 stride만 바꾸는 일이다. 두 이야기는 같은 질문으로 모인다. 텐서 원소가 메모리에 어떤 순서로 놓여 있고, 그 순서가 커널에 왜 중요한가.

## 1. 문제 재현: 전치한 텐서에 view를 부르면

storage·stride의 기본 구조는 [텐서의 stride와 storage]({% post_url 2025-03-28-pytorch-tensor-stride-storage %})에서 다뤘다. 여기서는 "연속(contiguous)"이 정확히 무슨 조건인지부터 확인한다. 아래 코드는 실험 폴더의 `e01_contiguous.py` 일부이다(2장에서 쓰는 부분은 뺐다).

```python
import torch

x = torch.arange(12).reshape(3, 4)
t = x.t()                       # 전치: storage는 그대로, stride만 바뀐다
print("x  shape", tuple(x.shape), "stride", x.stride(), "contiguous", x.is_contiguous())
print("xT shape", tuple(t.shape), "stride", t.stride(), "contiguous", t.is_contiguous())
print("같은 storage?", x.untyped_storage().data_ptr() == t.untyped_storage().data_ptr())

try:
    t.view(12)
except RuntimeError as e:
    print("RuntimeError:", e)

c = t.contiguous()
print("contiguous() 복사?", c.data_ptr() != t.data_ptr(), "stride", c.stride())
r = t.reshape(12)
print("reshape 복사?", r.data_ptr() != t.data_ptr())
r2 = x.reshape(2, 6)
print("연속 텐서 reshape 복사?", r2.data_ptr() != x.data_ptr())
print("x.contiguous() is x:", x.contiguous() is x)
```

```text
x  shape (3, 4) stride (4, 1) contiguous True
xT shape (4, 3) stride (1, 4) contiguous False
같은 storage? True
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
contiguous() 복사? True stride (3, 1)
reshape 복사? True
연속 텐서 reshape 복사? False
x.contiguous() is x: True
```

출력에서 네 가지를 읽을 수 있다.

- `t`는 `x`와 같은 storage를 쓰고 stride만 (1, 4)로 바뀌었다. 이 순간 `is_contiguous()`가 `False`가 된다.
- `view(12)`는 복사 없이 새 shape를 만들어야 한다. `t`의 원소를 행 우선으로 펴면 storage 순서 (0, 4, 8, 1, …)가 필요하고, 이 순서는 stride 하나로 표현할 수 없다. 그래서 오류가 난다.
- `t.contiguous()`는 새 메모리에 행 우선 순서로 복사하고 stride (3, 1)을 돌려준다. `reshape`는 view가 가능하면 view를, 불가능하면 이 복사를 한다.
- 이미 연속인 `x`에 `contiguous()`를 부르면 복사 없이 `x` 자신을 돌려준다. `aten/src/ATen/native/TensorProperties.cpp`의 `contiguous`는 `self.is_contiguous_or_false(memory_format)`가 참이면 `self`를 그대로 반환하고, 아니면 `self.clone(memory_format)`을 부른다(v2.11.0 태그 기준).

마지막 항목에서 보듯 `contiguous()`를 습관적으로 붙여도 이미 연속인 텐서에서는 비용이 없다. 비용은 비연속 텐서에서만 생기고, 그때는 텐서 전체를 복사한다. 복사 비용은 3장에서 잰다.

## 2. contiguous의 정의와 view가 되는 조건

### 2.1 is_contiguous()가 보는 것

`is_contiguous()`는 매번 계산하지 않고 `TensorImpl`에 저장된 플래그를 읽는다. 플래그는 shape·stride가 바뀔 때 `c10/core/Contiguity.h`의 `_compute_contiguous`로 다시 계산된다. 설치된 헤더(`torch/include/c10/core/Contiguity.h`)의 본체는 다음과 같다.

```cpp
template <typename T>
bool _compute_contiguous(ArrayRef<T> sizes, ArrayRef<T> strides, T numel) {
  if (numel == 0) {
    return true;
  }
  T expected_stride = 1;
  for (int64_t d = int64_t(sizes.size()) - 1; d >= 0; d--) {
    const auto& size_d = sizes[d];
    if (size_d == 1) {
      continue;
    }
    if (strides[d] != expected_stride) {
      return false;
    }
    expected_stride *= size_d;
  }
  return true;
}
```

마지막 차원부터 거꾸로 가며 stride가 1, size[-1], size[-1]×size[-2], …와 같은지 본다. 즉 "행 우선(row-major)으로 빈칸 없이 놓였는가"를 검사한다. 원소가 0개인 텐서는 항상 연속이고, 크기가 1인 차원의 stride는 검사하지 않는다. 크기 1인 차원에서는 한 칸도 움직이지 않아 stride 값이 의미가 없기 때문이다.

여러 연산이 만든 텐서에 이 정의를 적용해 본다(`e01_contiguous.py`, `a = torch.randn(4, 6, 8)`).

```python
a = torch.randn(4, 6, 8)
cases = {
    "a[:, :, ::2]": a[:, :, ::2],
    "a[:, 1:3]": a[:, 1:3],
    "a[1:3]": a[1:3],
    "a.transpose(1, 2)": a.transpose(1, 2),
    "a.permute(2, 0, 1)": a.permute(2, 0, 1),
    "a[:, :, 0]": a[:, :, 0],
    "a.expand(2, 4, 6, 8)": a.unsqueeze(0).expand(2, 4, 6, 8),
    "a.unsqueeze(1)": a.unsqueeze(1),
    "a[:, 0:1]": a[:, 0:1],
}
for k, v in cases.items():
    print(f"{k:22s} shape={str(tuple(v.shape)):16s} stride={str(v.stride()):16s} contiguous={v.is_contiguous()}")

s = torch.randn(3, 1, 5)
s2 = s.as_strided((3, 1, 5), (5, 999, 1))   # 크기 1 차원에 엉뚱한 stride
print("size-1 dim stride 999:", s2.stride(), "contiguous", s2.is_contiguous())
```

```text
a[:, :, ::2]           shape=(4, 6, 4)        stride=(48, 8, 2)       contiguous=False
a[:, 1:3]              shape=(4, 2, 8)        stride=(48, 8, 1)       contiguous=False
a[1:3]                 shape=(2, 6, 8)        stride=(48, 8, 1)       contiguous=True
a.transpose(1, 2)      shape=(4, 8, 6)        stride=(48, 1, 8)       contiguous=False
a.permute(2, 0, 1)     shape=(8, 4, 6)        stride=(1, 48, 8)       contiguous=False
a[:, :, 0]             shape=(4, 6)           stride=(48, 8)          contiguous=False
a.expand(2, 4, 6, 8)   shape=(2, 4, 6, 8)     stride=(0, 48, 8, 1)    contiguous=False
a.unsqueeze(1)         shape=(4, 1, 6, 8)     stride=(48, 48, 8, 1)   contiguous=True
a[:, 0:1]              shape=(4, 1, 8)        stride=(48, 8, 1)       contiguous=False
size-1 dim stride 999: (5, 999, 1) contiguous True
```

비연속 텐서를 만드는 연산은 세 종류로 나뉜다.

| 종류 | 예 | stride에 생기는 일 |
|---|---|---|
| 차원 순서 바꾸기 | `transpose`, `permute`, `t()`, `mT` | stride가 내림차순이 아니게 된다 |
| 가운데 자르기·건너뛰기 | `a[:, 1:3]`, `a[..., ::2]`, `a[:, :, 0]`, `narrow` | 행과 행 사이에 빈칸이 생긴다 |
| 원소 재사용 | `expand`, 브로드캐스트 결과 view | stride 0이 생긴다 |

첫 차원만 자르는 `a[1:3]`은 offset만 바뀌므로 연속이다. `a.unsqueeze(1)`은 새 차원의 stride가 48이지만 크기가 1이라 검사에서 빠진다. 반대로 `a[:, 0:1]`은 크기 1 차원 때문이 아니라 첫 차원의 stride가 48(원래 행 6개분)이라서 비연속이다.

### 2.2 view는 연속이 아니어도 될 때가 있다

`view`의 조건은 "연속이어야 한다"보다 넓다. `aten/src/ATen/TensorUtils.cpp`의 `computeStride`는 기존 shape를 "안에서는 stride가 이어지는 차원 묶음(chunk)"으로 나눈다. 그다음 새 shape의 차원들이 이 묶음 경계를 넘지 않고 원소 수가 맞게 나뉘는지 본다. 묶음 안에서 차원 $$i$$와 $$i+1$$은 $$\text{stride}[i] = \text{stride}[i+1] \times \text{size}[i+1]$$일 때 이어진다. 오류 메시지의 "spans across two contiguous subspaces"는 이 묶음 경계를 넘는다는 뜻이다.

![view가 되는 조건](/assets/img/posts/pytorch-contiguous-channels-last/view-merge-rule.webp)
_그림 1. `a[:, 1:3]`은 8칸짜리 연속 구간 두 개로 이루어진다. 각 구간 안을 합치는 `view(2, 8)`은 되고, 두 구간을 하나로 합치는 `view(16)`은 실패한다. (출처: 직접 작성)_

`e01_contiguous.py`의 뒷부분에서 같은 규칙을 3차원 텐서로 확인한다.

```python
b = a[:, 1:3]                   # (4, 2, 8), stride (48, 8, 1)
print("b stride", b.stride(), "contiguous", b.is_contiguous())
for shp in [(4, 16), (8, 8)]:
    try:
        v = b.view(*shp)
        print(f"b.view{shp} -> OK stride {v.stride()} 같은 메모리 {v.data_ptr() == b.data_ptr()}")
    except RuntimeError as e:
        print(f"b.view{shp} -> RuntimeError")
```

```text
b stride (48, 8, 1) contiguous False
b.view(4, 16) -> OK stride (48, 1) 같은 메모리 True
b.view(8, 8) -> RuntimeError
```

`b`는 비연속이지만 뒤 두 차원은 $$8 = 1 \times 8$$이라 한 묶음이다. 그래서 `view(4, 16)`은 복사 없이 된다. 앞 두 차원은 $$48 \neq 8 \times 2$$라서 묶음이 갈리고, 둘을 합치는 `view(8, 8)`은 실패한다. 이 차이 때문에 "비연속이면 `view`가 안 된다"는 말은 정확하지 않다. 비연속 텐서에서 `view`가 되기도 하고 안 되기도 하므로, 어떤 shape이든 받아야 하는 코드라면 `reshape`를 쓰는 편이 안전하다.

### 2.3 contiguous()와 reshape 중 무엇을 쓰나

| 상황 | 선택 | 이유 |
|---|---|---|
| 결과가 원본과 메모리를 공유해야 한다 | `view` | 공유가 안 되면 오류로 알려 준다 |
| shape만 바꾸면 되고 공유 여부는 상관없다 | `reshape` | view가 되면 복사하지 않는다 |
| 같은 텐서를 여러 번 `view`·커널에 넘긴다 | `contiguous()` 한 번 후 재사용 | 복사를 한 번으로 줄인다 |
| `data_ptr()`로 메모리를 직접 읽는 C++/CUDA 확장 | `contiguous()` | 커널이 행 우선 배치를 가정한다 |

[torch.reshape 문서](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html)는 `reshape`의 결과가 view인지 복사본인지에 기대는 코드를 쓰지 말라고 적는다. 결과를 고쳐 쓸 생각이면 `reshape` 뒤에 `clone()`을 붙인다.

## 3. 비연속 텐서는 얼마나 느린가

"비연속 텐서는 느리다"는 말도 흔하다. 실제로 재 본다. `e02_noncontig_cost.py`는 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=1.0)`의 중앙값을 적는다. 요소별 연산과 리덕션은 4096×4096 FP32, matmul은 GPU 2048×2048, CPU 1024×1024이다. CPU는 8스레드이다. 아래는 측정 코드의 핵심 부분이다(`t_ms`는 `Timer`를 감싼 함수이다).

```python
N = 4096
x = torch.randn(N, N, device=dev)
xt = torch.randn(N, N, device=dev).t()           # 전치 view (비연속)
xs = torch.randn(N, 2 * N, device=dev)[:, ::2]   # 2칸 간격 슬라이스 (비연속)
rows.append(("x * 2 + 1 (연속)", t_ms("x * 2 + 1", g)))
rows.append(("x * 2 + 1 (전치 view)", t_ms("xt * 2 + 1", g)))
rows.append(("x * 2 + 1 (::2 슬라이스)", t_ms("xs * 2 + 1", g)))
rows.append(("x + x.t()", t_ms("x + x.t()", g)))
rows.append(("x.sum(-1) (연속)", t_ms("x.sum(-1)", g)))
rows.append(("x.sum(-1) (전치 view)", t_ms("xt.sum(-1)", g)))
rows.append(("xt.contiguous() 복사", t_ms("xt.contiguous()", g)))
# matmul: A @ B, A @ B.t(), A @ B[:, ::2]
```

```text
2.11.0+cu128 NVIDIA GeForce RTX 3060 CPU threads 8
== cuda (fp32, 요소별·리덕션 4096x4096) ==
x * 2 + 1 (연속)                  0.828 ms
x * 2 + 1 (전치 view)             0.828 ms
x * 2 + 1 (::2 슬라이스)            1.027 ms
x + x.t()                       1.124 ms
x.sum(-1) (연속)                  0.212 ms
x.sum(-1) (전치 view)             0.212 ms
xt.contiguous() 복사              1.007 ms
A @ B (연속, 2048)                2.328 ms
A @ B.t() (전치 view, 2048)       2.379 ms
A @ B[:, ::2] (2048)            2.460 ms
== cpu (fp32, 요소별·리덕션 4096x4096) ==
x * 2 + 1 (연속)                 12.128 ms
x * 2 + 1 (전치 view)            12.777 ms
x * 2 + 1 (::2 슬라이스)           17.925 ms
x + x.t()                      77.890 ms
x.sum(-1) (연속)                  3.215 ms
x.sum(-1) (전치 view)            11.594 ms
xt.contiguous() 복사             24.861 ms
A @ B (연속, 1024)               18.712 ms
A @ B.t() (전치 view, 1024)      18.576 ms
A @ B[:, ::2] (1024)           19.074 ms
```

연속 대비 배율로 정리하면 다음과 같다.

| 연산 | GPU | CPU |
|---|---|---|
| `x * 2 + 1`, 전치 view | 1.00배 | 1.05배 |
| `x * 2 + 1`, `::2` 슬라이스 | 1.24배 | 1.48배 |
| `x + x.t()` (배치가 다른 두 텐서) | 1.36배 | 6.42배 |
| `x.sum(-1)`, 전치 view | 1.00배 | 3.61배 |
| `A @ B.t()` | 1.02배 | 0.99배 |
| `A @ B[:, ::2]` | 1.06배 | 1.02배 |
| `xt.contiguous()` 자체 | 1.22배 (`x * 2 + 1` 대비) | 2.05배 (`x * 2 + 1` 대비) |

결과는 "비연속이면 느리다"와 다르다. 비용은 비연속 여부보다 메모리를 어떤 순서로 읽느냐에 달려 있다.

- **전치 view의 요소별 연산은 비용이 없다.** 요소별 연산은 `TensorIterator`가 처리한다. `aten/src/ATen/TensorIterator.cpp`의 `reorder_dimensions`는 입력의 stride를 보고 차원 순서를 다시 정한다. 소스 주석에는 입력에 적용된 permutation을 복원하려 한다고 적혀 있다. 전치된 `xt`는 내부에서 "stride가 작은 차원부터" 도는 순서로 바뀌어 연속 텐서처럼 순회된다. 출력도 같은 배치로 만들어진다(4.3의 `xt*2 stride (1, 32)` 출력).
- **`::2` 슬라이스는 읽기 낭비가 있다.** 필요한 원소가 한 칸씩 떨어져 있어, 캐시 라인·메모리 트랜잭션으로 읽는 바이트의 절반을 버린다.
- **배치가 다른 두 텐서를 섞으면 비싸다.** `x + x.t()`는 두 입력 중 어느 쪽 순서로 돌아도 한쪽은 열 방향으로 읽어야 한다. GPU는 1.36배로 버티지만 CPU는 캐시 미스가 쌓여 6.4배가 된다.
- **matmul은 전치를 공짜로 처리한다.** BLAS의 GEMM은 행렬마다 "전치해서 읽어라"라는 플래그(`transa`, `transb`)를 받는다. `B.t()`는 플래그만 바꾸면 되므로 차이가 없다. `B[:, ::2]`처럼 플래그로 표현할 수 없는 배치는 복사가 필요하다. 작은 CPU 행렬로 `torch.profiler`를 돌려 보면(`e02b_matmul_copy.py`) `A @ B.t()`의 연산 목록에는 `aten::mm`만 있고, `A @ B[:, ::2]`에는 `aten::clone`과 `aten::copy_`가 더 붙는다. GPU의 0.13 ms 차이가 이 복사 비용이다.
- **`contiguous()`는 공짜가 아니다.** 전치 텐서를 연속으로 바꾸는 복사는 GPU에서 `x * 2 + 1` 한 번보다 비싸다. CPU에서는 2배 넘게 비싸다.

GPU 요소별 연산 0.828 ms는 64 MiB를 읽고 64 MiB를 쓰는 시간으로, 약 162 GB/s이다. 요소별 연산은 메모리 대역폭에 묶이므로 비용 차이는 "버리는 바이트가 얼마인가"로 설명된다.

정리하면 `contiguous()`를 쓰는 기준은 "비연속이면 붙인다"가 아니라 "다음 연산이 연속을 요구하거나, 같은 텐서를 여러 번 비효율적으로 읽을 때 붙인다"이다. 같은 이유로 CNN 텐서에도 "차원 순서를 바꿔 놓으면 어떤 커널은 더 빨리 읽는다"는 성질이 있다. 이렇게 순서를 바꾼 포맷이 channels_last이다.

## 4. NCHW와 NHWC: 같은 shape, 다른 stride

### 4.1 channels_last는 stride 순서만 바꾼다

PyTorch의 4차원 이미지 텐서는 shape가 항상 (N, C, H, W)이다. **메모리 포맷(memory format)**은 이 shape를 그대로 두고 원소를 메모리에 놓는 순서만 정한다. 기본값 `torch.contiguous_format`은 W가 가장 안쪽인 NCHW 순서이다. `torch.channels_last`는 C가 가장 안쪽인 NHWC 순서이다. `e03_channels_last.py`로 확인한다.

```python
x = torch.randn(2, 3, 4, 5)                       # N, C, H, W
y = x.to(memory_format=torch.channels_last)
print("NCHW shape", tuple(x.shape), "stride", x.stride())
print("NHWC shape", tuple(y.shape), "stride", y.stride())
print("y.is_contiguous()", y.is_contiguous(),
      "| y.is_contiguous(channels_last)", y.is_contiguous(memory_format=torch.channels_last))
print("값이 같은가", torch.equal(x, y), "| 같은 메모리인가", x.data_ptr() == y.data_ptr())
# 메모리에 놓인 순서를 직접 보기: N=1, C=3, H=2, W=2
s = torch.arange(12).reshape(1, 3, 2, 2)
s_cl = s.to(memory_format=torch.channels_last)
print("NCHW 메모리 순서", s.as_strided((12,), (1,)).tolist())
print("NHWC 메모리 순서", s_cl.as_strided((12,), (1,)).tolist())
# channels_last는 permute한 NHWC 텐서와 메모리가 같다
z = x.permute(0, 2, 3, 1).contiguous()            # (N, H, W, C) 연속
print("NHWC 연속 텐서를 permute로 되돌린 stride", z.permute(0, 3, 1, 2).stride())
print("contiguous(memory_format=channels_last) stride", x.contiguous(memory_format=torch.channels_last).stride())
print("y.contiguous() stride (NCHW로 되돌아감)", y.contiguous().stride())
```

```text
NCHW shape (2, 3, 4, 5) stride (60, 20, 5, 1)
NHWC shape (2, 3, 4, 5) stride (60, 1, 15, 3)
y.is_contiguous() False | y.is_contiguous(channels_last) True
값이 같은가 True | 같은 메모리인가 False
NCHW 메모리 순서 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
NHWC 메모리 순서 [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
NHWC 연속 텐서를 permute로 되돌린 stride (60, 1, 15, 3)
contiguous(memory_format=channels_last) stride (60, 1, 15, 3)
y.contiguous() stride (NCHW로 되돌아감) (60, 20, 5, 1)
```

![NCHW와 NHWC 메모리 배치](/assets/img/posts/pytorch-contiguous-channels-last/nchw-nhwc-layout.webp)
_그림 2. 같은 (1, 3, 2, 2) 텐서를 두 포맷으로 놓은 모습이다. NCHW는 채널 평면을 하나씩 이어 붙이고, NHWC는 한 픽셀의 채널 값 3개를 붙여 놓는다. (출처: 직접 작성)_

출력에서 다음을 확인할 수 있다.

- `y`의 shape와 값은 `x`와 같다. `y[n, c, h, w]`로 읽는 코드는 바꿀 필요가 없다. 바뀐 것은 stride (60, 1, 15, 3)뿐이고, `to(memory_format=...)`는 그 순서로 새 메모리에 복사한다.
- channels_last 텐서는 `is_contiguous()`가 `False`이다. 기본 인자가 `contiguous_format`이기 때문이다. channels_last 기준으로 물으려면 `is_contiguous(memory_format=torch.channels_last)`를 쓴다.
- `y.contiguous()`는 인자가 없으면 NCHW로 되돌린다. channels_last 모델 안에서 습관처럼 붙인 `.contiguous()`는 포맷을 조용히 되돌리는 복사가 된다.
- `x.permute(0, 2, 3, 1).contiguous()`로 만든 (N, H, W, C) 텐서를 다시 `permute(0, 3, 1, 2)` 하면 channels_last와 같은 stride가 나온다. channels_last는 "NHWC로 연속인 메모리를 NCHW 인덱스로 보는 view"와 같다.

`is_contiguous(memory_format=torch.channels_last)`의 검사는 `Contiguity.h`의 `_compute_channels_last_contiguous_2d`가 한다. 2.1의 `_compute_contiguous`와 같은 방식이고, 차원을 도는 순서만 `{1, 3, 2, 0}`(C, W, H, N)이다.

### 4.2 모호한 shape: C=1이나 H=W=1

크기 1인 차원의 stride를 검사하지 않는 규칙은 메모리 포맷에도 그대로 적용된다. 그래서 어떤 shape에서는 두 포맷이 동시에 참이 된다.

```python
for shp in [(8, 1, 4, 4), (8, 16, 1, 1), (1, 3, 4, 5)]:
    a = torch.randn(*shp)
    b = a.to(memory_format=torch.channels_last)
    print(f"{str(shp):14s} NCHW텐서: cont={a.is_contiguous()} cl={a.is_contiguous(memory_format=torch.channels_last)}"
          f" | CL텐서 stride={b.stride()} cont={b.is_contiguous()} cl={b.is_contiguous(memory_format=torch.channels_last)}")
```

```text
(8, 1, 4, 4)   NCHW텐서: cont=True cl=True | CL텐서 stride=(16, 1, 4, 1) cont=True cl=True
(8, 16, 1, 1)  NCHW텐서: cont=True cl=True | CL텐서 stride=(16, 1, 16, 16) cont=True cl=True
(1, 3, 4, 5)   NCHW텐서: cont=True cl=False | CL텐서 stride=(60, 1, 15, 3) cont=False cl=True
```

C=1인 흑백 이미지와 H=W=1인 global pooling 출력은 두 포맷의 메모리 배치가 같아서 `is_contiguous`가 두 질문 모두에 참을 돌려준다. N=1은 모호하지 않다. 배치 크기 1 추론에서도 channels_last는 구분된다.

연산이 출력 포맷을 정할 때는 `TensorBase::suggest_memory_format()`을 쓴다. 이 함수는 `is_strides_like_channels_last()` 플래그를 본다. 그 플래그를 계산하는 `c10/core/MemoryFormat.h`의 `is_channels_last_strides_2d_s4`에는 모호한 경우를 다루는 주석이 있다. 주석은 N111 텐서 같은 경우 "Fallback to NCHW as default layout for ambiguous cases"라고 적고, 이것을 "the flaw of implicit memory_format from strides"라고 부른다. 즉 포맷은 텐서에 따로 저장된 속성이 아니라 stride에서 추론하는 값이고, 모호하면 NCHW로 본다. [Channels Last 튜토리얼](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)도 이런 shape에서 `contiguous(memory_format=...)`가 아무 일도 하지 않을 수 있다고 적고, 명시적 변환에는 `to`를 쓰라고 권한다.

### 4.3 요소별 연산은 입력의 포맷을 따른다

3장에서 본 `TensorIterator`의 차원 재배치는 출력 stride에도 적용된다. 입력이 channels_last면 출력도 channels_last이다. 두 입력의 포맷이 다르면 순서가 중요하다.

```python
xt = torch.randn(64, 32).t()
print("xt*2 stride", (xt * 2).stride(), "| xt stride", xt.stride())
print("y+1 channels_last 유지?", (y + 1).is_contiguous(memory_format=torch.channels_last))
print("x+y (NCHW+NHWC) 결과 stride", (x + y).stride(), "| y+x", (y + x).stride())
```

```text
xt*2 stride (1, 32) | xt stride (1, 32)
y+1 channels_last 유지? True
x+y (NCHW+NHWC) 결과 stride (60, 20, 5, 1) | y+x (60, 1, 15, 3)
```

`x + y`는 NCHW, `y + x`는 NHWC를 낸다. `TensorIterator.cpp`의 "[Computing output strides]" 주석에는 입력이 추가된 순서대로 우선권을 준다고 적혀 있다("Precedence is given to the inputs in the order they were added"). 첫 입력의 stride가 출력 배치를 정한다. ResNet의 residual 덧셈 `out + identity`에서 한쪽만 NCHW로 남아 있으면 덧셈 순서에 따라 포맷이 바뀐다. 6장에서 모델 단위로 다시 본다.

## 5. cuDNN과 Tensor Core가 NHWC를 선호하는 이유

### 5.1 conv 하나의 커널 목록

cuDNN이 실제로 어떤 커널을 고르는지 `torch.profiler`로 본다. `e04_propagation_kernels.py`의 뒷부분은 64→64 채널, 3×3 conv 하나를 입력 32×64×56×56에서 돌린다. `cudnn.benchmark=True`로 워밍업 10회 뒤 20회를 프로파일링하고 회당 GPU 시간과 커널 이름을 출력한다.

```python
for dtype in [torch.float16, torch.float32]:
    for name, mf in [("NCHW", torch.contiguous_format), ("NHWC", CL)]:
        c = nn.Conv2d(64, 64, 3, padding=1, bias=False).to(dev, dtype).to(memory_format=mf)
        i = inp.to(dtype).contiguous(memory_format=mf)
        for _ in range(10):
            c(i)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                c(i)
            torch.cuda.synchronize()
        # key_averages()에서 CUDA 커널만 골라 회당 시간과 이름을 출력 (생략)
```

```text
== torch.float16 NCHW: GPU 시간 503.4 us/회 ==
   1회   319.6 us  sm86_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize128x64x32_stage4_war
   2회   102.0 us  _ZN5cudnn19engines_precompiled16nchwToNhwcKernelI6__halfS2_fLb0ELb1EL21cudnnKernelDataType
   1회    81.8 us  _ZN5cudnn19engines_precompiled16nhwcToNchwKernelI6__halfS2_fLb1ELb0EL21cudnnKernelDataType
== torch.float16 NHWC: GPU 시간 322.0 us/회 ==
   1회   322.0 us  sm86_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize128x64x32_stage4_war
== torch.float32 NCHW: GPU 시간 824.8 us/회 ==
   1회   822.2 us  _5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1
   1회     2.6 us  _ZN5cudnn8winograd27generateWinogradTilesKernelILi0EffEEvNS0_27GenerateWinogradTilesParams
== torch.float32 NHWC: GPU 시간 888.7 us/회 ==
   1회   709.4 us  _ZN17cutlass__5x_cudnn6KernelI66cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhw
   2회   179.3 us  _ZN5cudnn19engines_precompiled20convertTensor_kernelIfffL21cudnnKernelDataType_t2EEEvT1_PK
```

(커널 이름은 출력 폭 90자에서 잘렸다.)

FP16에서는 두 포맷 모두 같은 Tensor Core 커널 `sm86_xmma_fprop_implicit_gemm_..._nhwckrsc_nhwc`가 돈다. 이름의 `nhwc`가 보여 주듯 이 커널은 NHWC 입력만 받는다. NCHW 입력이 오면 cuDNN이 앞뒤로 `nchwToNhwcKernel`(입력과 weight, 2회)과 `nhwcToNchwKernel`(출력, 1회)을 붙인다. 이 변환이 183.8 µs로 conv 본체의 57%이다. NHWC 입력은 변환 없이 본체만 돌아 1.56배 빠르다.

[NVIDIA Convolutional Layers User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html)의 "Tensor Layouts In Memory: NCHW vs NHWC" 절에도 같은 내용이 있다. Tensor Core용 conv 구현은 NHWC를 요구하고, NCHW는 자동 transpose를 거쳐 처리되며 그 오버헤드는 텐서가 클수록 커진다는 설명이다. 같은 문서는 FP16에서 채널 수 C와 K를 8의 배수로 맞추라고 권한다.

FP32는 결과가 다르다. NCHW는 Tensor Core를 쓰지 않는 Winograd 커널을 골랐고, NHWC는 TF32 Tensor Core 커널(`tensorop_s1688fprop_optimized_tf32`)에 FP32→TF32 변환 커널 2회를 붙였다. 이 conv 하나에서는 NHWC가 8% 느렸다. TF32 conv는 PyTorch 기본값(`torch.backends.cudnn.allow_tf32=True`)에서 켜져 있다. 그래도 cuDNN은 포맷에 따라 전혀 다른 알고리즘을 고를 수 있고, 그 선택이 항상 NHWC에 유리하지는 않다.

### 5.2 왜 NHWC가 GEMM에 맞는가

cuDNN의 `implicit_gemm`은 conv를 행렬곱으로 바꿔 계산한다. 출력 한 픽셀은 입력의 (C×R×S) 원소와 필터의 (C×R×S) 원소를 내적한 값이다. 이때 GEMM의 축약 축(K축)은 C×R×S이다. NHWC에서는 한 픽셀의 C개 채널 값이 메모리에 붙어 있다(그림 2 아래 줄). 그래서 Tensor Core에 넣을 채널 묶음을 연속으로 읽어 올 수 있다. NCHW에서는 같은 C개 값이 H×W 간격으로 흩어져 있어 이 묶음을 모으려면 transpose가 필요하다. 커널 이름의 `nhwckrsc`(입력 NHWC, 필터 KRSC)도 C가 가장 안쪽인 배치를 뜻한다.

이 설명은 NVIDIA 문서의 레이아웃 설명과 커널 이름에서 읽어 낸 해석이다. cuDNN 커널의 내부 구현은 공개되어 있지 않다.

### 5.3 ResNet-50 처리량

`e05_resnet50_bench.py`로 torchvision ResNet-50(가중치 없음)을 batch 32, 224×224 합성 데이터에서 잰다. 모델과 입력을 모두 같은 포맷으로 바꾼다. 학습은 forward·backward·SGD(momentum 0.9) 한 스텝이다. FP16은 `GradScaler`를 쓴다. 추론은 `model.eval()`과 `torch.inference_mode()`이다. 각 설정은 워밍업 10스텝 뒤 20스텝 시간을 CUDA Event로 재고 이를 3번 반복한 중앙값을 적는다. `cudnn.benchmark=True`이다. 정밀도는 네 가지이다. "FP32(TF32 끔)"은 `cudnn.allow_tf32=False`, "FP32"는 PyTorch 기본값(conv TF32 켬), AMP는 `torch.autocast`의 FP16·BF16이다.

```python
def bench(prec, mf):
    torch.backends.cudnn.allow_tf32 = prec != "fp32-notf32"
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(prec)
    model = torchvision.models.resnet50().to(dev).to(memory_format=mf)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler(enabled=prec == "fp16")
    x = torch.randn(BS, 3, 224, 224, device=dev).contiguous(memory_format=mf)

    def train_step():
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = lossf(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
    # infer_step, 워밍업·CUDA Event 측정 부분은 생략
```

첫 결과는 예상과 달랐다.

```text
2.11.0+cu128 cuDNN 91900 NVIDIA GeForce RTX 3060
batch 32, 224x224, warmup 10, 20회 x 3번 반복의 중앙값
fp16         NCHW train:   334.0 img/s  (범위 333.6~335.4)  peak 1.70 GB
fp16         NCHW infer:   996.3 img/s  (범위 994.7~1013.9)  peak 0.50 GB
fp16         NHWC train:    37.8 img/s  (범위 37.8~37.8)  peak 1.70 GB
fp16         NHWC infer:  1195.4 img/s  (범위 1192.2~1195.5)  peak 0.49 GB
bf16         NCHW train:   302.4 img/s  (범위 302.3~304.0)  peak 1.70 GB
bf16         NCHW infer:   942.5 img/s  (범위 940.9~958.1)  peak 0.50 GB
bf16         NHWC train:   374.8 img/s  (범위 372.9~375.3)  peak 1.70 GB
bf16         NHWC infer:  1167.4 img/s  (범위 1166.6~1192.5)  peak 0.49 GB
```

```text
fp32         NCHW train:   184.5 img/s  (범위 184.3~184.5)  peak 2.88 GB
fp32         NCHW infer:   566.1 img/s  (범위 565.6~571.5)  peak 0.64 GB
fp32         NHWC train:    31.9 img/s  (범위 31.9~31.9)  peak 2.88 GB
fp32         NHWC infer:   588.0 img/s  (범위 587.9~594.0)  peak 0.64 GB
fp32-notf32  NCHW train:   152.8 img/s  (범위 152.5~152.9)  peak 2.89 GB
fp32-notf32  NCHW infer:   496.1 img/s  (범위 495.9~496.1)  peak 0.64 GB
fp32-notf32  NHWC train:    29.7 img/s  (범위 29.7~29.7)  peak 2.90 GB
fp32-notf32  NHWC infer:   383.7 img/s  (범위 381.7~383.7)  peak 0.64 GB
```

두 번째 블록은 별도 실행(`fp32 fp32-notf32`)에서 머리 두 줄을 뺀 출력이다. AMP 추론은 예상대로 NHWC가 빠르다. 그런데 학습은 AMP FP16과 FP32에서 NHWC가 NCHW보다 5~9배 느리고, AMP BF16에서만 NHWC가 1.24배 빠르다. 범위가 거의 0이라 측정 잡음은 아니다.

### 5.4 원인: 학습 모드 BatchNorm의 cuDNN 경로

`e06_profile_slow.py`로 NHWC 학습 3스텝을 `torch.profiler`에 걸고 CUDA 시간 순으로 정렬했다. 표는 열 일부만 옮긴다.

```text
===== fp16 NHWC: aten 연산별 CUDA 시간 상위 (3스텝 합) =====
                                                        Name  ...   Self CUDA   Self CUDA %    CUDA total  ...  # of Call
                             aten::cudnn_batch_norm_backward  ...      1.439s        55.68%        1.439s  ...        159
_ZN5cudnn21bn_bw_1C11_singlereadI6__halfLi512ELb0ELi3ELi2...  ...      1.277s        49.42%        1.277s  ...        156
                                      aten::cudnn_batch_norm  ...   965.788ms        37.38%     965.788ms  ...        159
_ZN5cudnn24bn_fw_tr_1C11_singlereadI6__halfLi512ELb0ELi2E...  ...   965.728ms        37.38%     965.728ms  ...        159
...
Self CUDA time total: 2.584s

===== bf16 NHWC: aten 연산별 CUDA 시간 상위 (3스텝 합) =====
                                  aten::convolution_backward  ...      76.580ms        31.14%      76.580ms  ...        159
                                     aten::cudnn_convolution  ...      38.469ms        15.64%      38.469ms  ...        159
                            aten::native_batch_norm_backward  ...      34.803ms        14.15%      34.966ms  ...        159
...
Self CUDA time total: 245.945ms
```

FP16 NHWC에서는 BatchNorm이 `aten::cudnn_batch_norm`으로 가고 forward와 backward를 합쳐 GPU 시간의 93%를 쓴다. BF16 NHWC에서는 같은 BatchNorm이 `aten::native_batch_norm_backward`(PyTorch 자체 CUDA 커널)로 가고, conv가 가장 큰 항목으로 돌아온다.

경로가 갈리는 이유는 소스에 있다. `aten/src/ATen/native/Normalization.cpp`의 `_select_batch_norm_backend`는 입력이 CUDA이고 BF16이 아니면(FP16이면 weight가 FP32일 때) cuDNN을 고른다. autocast의 BatchNorm은 FP16 입력과 FP32 weight 조합이라 이 조건에 맞는다. 그다음 `aten/src/ATen/native/cudnn/BatchNorm.cpp`의 `getCudnnBatchNormMode`가 "학습 모드이고 입력이 ChannelsLast면" `CUDNN_BATCHNORM_SPATIAL_PERSISTENT` 모드를 고른다. NCHW 학습과 eval은 `CUDNN_BATCHNORM_SPATIAL`이다. 이 환경(cuDNN 9.19, RTX 3060 sm_86)에서는 persistent 모드가 `bn_fw_tr_1C11_singleread`·`bn_bw_1C11_singleread` 커널로 실행되는데, 이 커널들이 매우 느렸다.

BatchNorm 하나만 떼어 확인한다(`e07_bn_micro.py`, `BatchNorm2d(256)`, 입력 32×256×56×56, train 모드 forward+backward, 10회×5번의 중앙값). `torch.backends.cudnn.flags(enabled=False)`로 cuDNN을 끄면 PyTorch 자체 커널로 간다.

```text
BatchNorm2d(256), 입력 32x256x56x56, train 모드, forward+backward 1회 (10회 x 5번의 중앙값)
torch.float32   NCHW cudnn=True :   3.804 ms  (출력 NCHW)
torch.float32   NCHW cudnn=False:   3.909 ms  (출력 NCHW)
torch.float32   NHWC cudnn=True :  67.851 ms  (출력 NHWC)
torch.float32   NHWC cudnn=False:   3.712 ms  (출력 NHWC)
torch.float16   NCHW cudnn=True :   1.962 ms  (출력 NCHW)
torch.float16   NCHW cudnn=False:   2.206 ms  (출력 NCHW)
torch.float16   NHWC cudnn=True :  58.625 ms  (출력 NHWC)
torch.float16   NHWC cudnn=False:   2.020 ms  (출력 NHWC)
torch.bfloat16  NCHW cudnn=True :   2.237 ms  (출력 NCHW)
torch.bfloat16  NCHW cudnn=False:   2.213 ms  (출력 NCHW)
torch.bfloat16  NHWC cudnn=True :   2.038 ms  (출력 NHWC)
torch.bfloat16  NHWC cudnn=False:   2.068 ms  (출력 NHWC)
```

FP32·FP16 NHWC에서 cuDNN BatchNorm은 자체 커널보다 18~29배 느리다. BF16은 `cudnn=True`여도 처음부터 자체 커널로 가므로 차이가 없다. 이것은 이 버전 조합에서 관찰한 성능 문제이다. 다른 GPU나 cuDNN 버전에서도 같은지는 이 환경에서 확인하지 못했다. 다만 PyTorch 2.11 소스가 channels_last 학습에만 persistent 모드를 고르는 것은 GPU·cuDNN 버전과 무관한 사실이므로, channels_last로 바꾼 뒤 학습이 느려지면 BatchNorm부터 프로파일링해 볼 만하다.

### 5.5 BatchNorm만 cuDNN을 끄고 다시 재기

conv는 cuDNN을 그대로 쓰고 BatchNorm만 자체 커널로 보내도록 `forward`를 감싼다.

```python
def bn_without_cudnn(model):
    # BatchNorm만 cuDNN을 끄고 PyTorch 자체 CUDA 커널로 돌린다
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            f = m.forward
            def fwd(x, f=f):
                with torch.backends.cudnn.flags(enabled=False):
                    return f(x)
            m.forward = fwd
    return model
```

```text
2.11.0+cu128 cuDNN 91900 NVIDIA GeForce RTX 3060
BatchNorm cuDNN 끔 | batch 32, 224x224, warmup 10, 20회 x 3번 반복의 중앙값
fp32         NCHW train:   180.7 img/s  (범위 180.1~180.8)  peak 2.88 GB
fp32         NCHW infer:   561.6 img/s  (범위 561.6~566.0)  peak 0.64 GB
fp32         NHWC train:   192.6 img/s  (범위 192.2~193.2)  peak 2.88 GB
fp32         NHWC infer:   588.2 img/s  (범위 587.6~593.8)  peak 0.64 GB
fp16         NCHW train:   308.3 img/s  (범위 308.2~309.9)  peak 1.71 GB
fp16         NCHW infer:   985.0 img/s  (범위 984.5~985.7)  peak 0.50 GB
fp16         NHWC train:   378.4 img/s  (범위 377.5~379.4)  peak 1.70 GB
fp16         NHWC infer:  1216.9 img/s  (범위 1215.8~1217.6)  peak 0.49 GB
```

네 정밀도의 결과를 표 하나로 모은다. 학습의 "NCHW"는 기본 설정 값이고, "NHWC"는 BatchNorm cuDNN을 끈 값이다. 배율은 NHWC÷NCHW이다. FP32(TF32 끔)과 BF16의 BatchNorm 수정 값은 별도 실행(`e05_bnfix2_out.txt`)에서 나왔다.

| 정밀도 | 학습 NCHW | 학습 NHWC (기본) | 학습 NHWC (BN cuDNN 끔) | 학습 배율 | 추론 NCHW | 추론 NHWC | 추론 배율 |
|---|---|---|---|---|---|---|---|
| FP32, TF32 끔 | 152.8 | 29.7 | 131.9 | 0.86배 | 496.1 | 383.7 | 0.77배 |
| FP32 (conv TF32) | 184.5 | 31.9 | 192.6 | 1.04배 | 566.1 | 588.0 | 1.04배 |
| AMP BF16 | 302.4 | 374.8 | 372.3 | 1.23배 | 942.5 | 1167.4 | 1.24배 |
| AMP FP16 | 334.0 | 37.8 | **378.4** | 1.13배 | 996.3 | **1195.4** | 1.20배 |

(단위 images/s, RTX 3060, ResNet-50, batch 32, 224×224. 학습 최대 메모리는 포맷과 무관하게 FP32 2.88~2.90 GB, AMP 1.70~1.71 GB였다.)

![ResNet-50 처리량](/assets/img/posts/pytorch-contiguous-channels-last/resnet50-throughput.webp)
_그림 3. 학습에서 NHWC는 BatchNorm이 cuDNN으로 갈 때(빨강) 크게 느려지고, BatchNorm만 자체 커널로 보내면(파랑) AMP에서 NCHW보다 빨라진다. 추론은 Tensor Core를 쓰는 정밀도에서만 NHWC가 빠르다. (출처: 직접 작성)_

표에서 읽을 수 있는 결론은 다음과 같다.

- **Tensor Core를 쓰는 정밀도에서만 이득이 있다.** AMP FP16·BF16에서 NHWC는 학습 1.13~1.23배, 추론 1.20~1.24배 빠르다. 5.1의 conv 하나에서 본 transpose 제거 효과가 모델 전체에 걸쳐 쌓인 결과이다.
- **TF32를 끈 FP32에서는 오히려 느리다.** Tensor Core가 없는 FP32 커널에서는 cuDNN이 NCHW용 Winograd 같은 알고리즘을 더 잘 갖추고 있어, NHWC가 학습 0.86배, 추론 0.77배로 떨어진다. 기본값(conv TF32)에서는 이득이 4%뿐이다.
- **AMP FP16 NCHW는 cuDNN BatchNorm이 더 빠르다.** BatchNorm cuDNN을 끄면 NCHW 학습은 334.0에서 308.3으로 내려간다(`e05_bnfix_out.txt`). 그래서 이 우회는 NHWC 모델에만 적용한다.

[Channels Last 튜토리얼](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)은 Volta GPU에서 apex AMP(O2)로 ResNet-50을 학습할 때 22% 넘게 빨라졌다고 적는다. 이 환경의 AMP 학습 13~23%는 그 범위와 비슷하다. 다만 튜토리얼 수치는 다른 GPU·버전에서 잰 값이다.

### 5.6 torch.compile을 쓰면

`torch.compile`의 Inductor는 BatchNorm을 기본 연산으로 분해해 자체 커널을 만든다(`torch/_inductor/decomposition.py`의 분해 목록에 `aten.native_batch_norm`이 있다). 그래서 5.4의 cuDNN BatchNorm 경로를 거치지 않을 것으로 예상할 수 있다. `e08_compile.py`로 AMP FP16 학습을 기본 cuDNN 설정 그대로 잰다(워밍업 10스텝, 20스텝×3번 중앙값).

```text
NHWC 첫 스텝(컴파일 포함) 97.9 s
NHWC compile fp16 train: 437.9 img/s (범위 434.9~439.5)
NCHW 첫 스텝(컴파일 포함) 69.0 s
NCHW compile fp16 train: 431.3 img/s (범위 431.1~434.2)
```

컴파일한 NHWC 모델은 eager에서 BatchNorm을 고친 값(378.4 img/s)보다도 빠르다. 컴파일하면 NCHW 모델도 431.3 img/s로 NHWC(437.9 img/s)와 1.5%밖에 차이가 나지 않는다. Inductor가 레이아웃을 스스로 바꾸기 때문이다. `torch/_inductor/config.py`의 `layout_optimization`은 CUDA에서 기본으로 켜져 있다(`TORCHINDUCTOR_LAYOUT_OPTIMIZATION`, ROCm은 꺼짐). `torch/_inductor/graph.py`의 `decide_layout_opt`는 그래프의 conv 노드를 보고 channels_last로 바꿀지 정한다. 컴파일 경로의 자세한 구조는 [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 다룬다. 이 글처럼 eager 모드에서 포맷을 직접 다루는 방법은 컴파일하지 않는 코드, 컴파일이 실패하는 모델, 첫 스텝 70~100초를 기다릴 수 없는 짧은 실험에 쓸모가 있다.

## 6. 모델 전체를 바꿀 때 주의할 점

### 6.1 포맷이 유지되는 연산과 끊기는 연산

입력 하나를 channels_last로 바꾼 뒤 연산 결과의 포맷을 출력한다(`e04_propagation_kernels.py` 앞부분, GPU, `x`는 8×64×32×32 channels_last). "둘 다"는 4.2의 모호한 shape이다.

```python
x = torch.randn(8, 64, 32, 32, device=dev).to(memory_format=CL)
conv = nn.Conv2d(64, 64, 3, padding=1).to(dev)            # weight는 NCHW 그대로
ops = {
    "conv(NHWC 입력, NCHW weight)": lambda: conv(x),
    "conv(NCHW 입력, NHWC weight)": lambda: F.conv2d(x.contiguous(), conv.weight.to(memory_format=CL), padding=1),
    "BatchNorm2d": lambda: bn(x),
    "GroupNorm": lambda: gn(x),
    # ... relu, pool, interpolate, cat, pad, pixel_shuffle, 덧셈, 생성 함수, permute, flatten
}
for k, f in ops.items():
    out = f()
    print(f"{k:30s} -> {fmt(out):10s} stride={out.stride()}")
```

```text
conv(NHWC 입력, NCHW weight)     -> NHWC       stride=(65536, 1, 2048, 64)
conv(NCHW 입력, NHWC weight)     -> NHWC       stride=(65536, 1, 2048, 64)
BatchNorm2d                    -> NHWC       stride=(65536, 1, 2048, 64)
GroupNorm                      -> NCHW       stride=(65536, 1024, 32, 1)
relu                           -> NHWC       stride=(65536, 1, 2048, 64)
max_pool2d                     -> NHWC       stride=(16384, 1, 1024, 64)
adaptive_avg_pool2d(1)         -> 둘 다        stride=(64, 1, 64, 64)
interpolate nearest            -> NHWC       stride=(262144, 1, 4096, 64)
interpolate bilinear           -> NHWC       stride=(262144, 1, 4096, 64)
torch.cat(dim=1)               -> NHWC       stride=(131072, 1, 4096, 128)
F.pad                          -> NHWC       stride=(73984, 1, 2176, 64)
pixel_shuffle(2)               -> NCHW       stride=(65536, 4096, 64, 1)
x + NCHW 텐서                    -> NHWC       stride=(65536, 1, 2048, 64)
NCHW 텐서 + x                    -> NCHW       stride=(65536, 1024, 32, 1)
x.clone()                      -> NHWC       stride=(65536, 1, 2048, 64)
torch.empty_like(x)            -> NHWC       stride=(65536, 1, 2048, 64)
torch.zeros(x.shape)           -> NCHW       stride=(65536, 1024, 32, 1)
x.permute(0, 2, 3, 1)          -> NCHW       stride=(65536, 2048, 64, 1)
x.flatten(1)                   -> 2D contiguous=True stride=(65536, 1)
```

결과를 묶으면 다음과 같다.

- conv는 입력과 weight 중 하나라도 channels_last면 channels_last를 낸다(PyTorch 2.11, CUDA 기준). BatchNorm·ReLU·pooling·interpolate·`cat`·`pad`도 포맷을 유지한다.
- `GroupNorm`과 `pixel_shuffle`은 NCHW로 되돌린다. 이 연산 뒤의 conv는 다시 NCHW 입력을 받아 5.1의 transpose를 붙인다. Diffusion U-Net·초해상도 모델처럼 GroupNorm이나 pixel_shuffle이 많은 모델은 이득이 줄어든다. 튜토리얼에도 지원하지 않는 연산이 포맷 전파를 멈추고 permutation 비용을 만든다는 설명이 있다.
- `torch.zeros(x.shape)`처럼 shape만 받아 새로 만드는 함수는 항상 NCHW이다. `empty_like`·`zeros_like`·`clone`은 입력 포맷을 따른다(`memory_format=torch.preserve_format`이 기본값이다). 모델 안에서 버퍼를 만들 때는 `*_like`를 쓴다.
- 덧셈은 4.3에서 본 대로 첫 입력의 포맷을 따른다. residual 경로에서 한쪽만 NCHW로 남아 있으면 `out + identity`인지 `identity + out`인지에 따라 포맷이 달라진다.
- `x.permute(0, 2, 3, 1)`은 (N, H, W, C) shape의 행 우선 연속 텐서가 된다(출력의 "NCHW"는 4차원 행 우선이라는 뜻이다). channels_last 텐서를 NHWC shape로 꺼내는 데는 복사가 필요 없다. 반대로 NCHW 텐서에서 같은 일을 하면 비연속이 된다. ViT 패치 임베딩이나 conv 뒤 LayerNorm을 붙일 때 이 차이가 드러난다.
- channels_last 텐서에서 `view`는 되는 것과 안 되는 것이 갈린다. 아래 `e04b_view_cl.py` 출력이 그 예이다.

```python
x = torch.randn(8, 64, 32, 32).to(memory_format=torch.channels_last)   # stride (65536, 1, 2048, 64)
for shp in [(8, 64, -1), (8, -1)]:
    try:
        v = x.view(*shp)
        print(f"x.view{shp} -> OK shape {tuple(v.shape)} stride {v.stride()}")
    except RuntimeError as e:
        print(f"x.view{shp} -> RuntimeError: {str(e)[:60]} ...")
print("x.flatten(1) stride", x.flatten(1).stride(), "같은 메모리?", x.flatten(1).data_ptr() == x.data_ptr())
```

```text
x.view(8, 64, -1) -> OK shape (8, 64, 1024) stride (65536, 1, 64)
x.view(8, -1) -> RuntimeError: view size is not compatible with input tensor's size and str ...
x.flatten(1) stride (65536, 1) 같은 메모리? False
```

H와 W는 stride가 (2048, 64)라 $$2048 = 64 \times 32$$로 한 묶음이다. 그래서 attention 블록에서 흔한 `view(N, C, H*W)`는 복사 없이 된다(결과는 비연속이다). C와 H는 $$1 \neq 2048 \times 32$$라서 묶음이 갈리고, 분류기 앞의 `x.view(x.size(0), -1)`이 실패한다. `flatten(1)`은 내부에서 `reshape`를 쓰므로 오류 없이 복사본을 만든다. 1장과 같은 오류가 반대 방향에서 난다.

### 6.2 모델과 입력 둘 다 바꾼다

`nn.Module.to(memory_format=...)`는 4·5차원 파라미터와 버퍼만 바꾼다(`torch/nn/modules/module.py`의 `to`가 `t.dim() in (4, 5)`일 때만 `memory_format`을 넘긴다). 작은 모델로 확인한다(`e04_propagation_kernels.py`).

```python
m = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.Flatten(), nn.LazyLinear(10)).to(dev)
m(torch.randn(1, 3, 8, 8, device=dev))          # LazyLinear 크기 확정
m = m.to(memory_format=CL)
for n, p in m.named_parameters():
    print(f"param {n:10s} dim={p.dim()} {fmt(p)}")
```

```text
param 0.weight   dim=4 NHWC
param 0.bias     dim=1 1D contiguous=True
param 1.weight   dim=1 1D contiguous=True
param 1.bias     dim=1 1D contiguous=True
param 3.weight   dim=2 2D contiguous=True
param 3.bias     dim=1 1D contiguous=True
```

conv weight만 NHWC가 되고 bias·BatchNorm·Linear는 그대로이다. 입력은 따로 바꿔야 한다. 6.1의 첫 두 줄처럼 conv는 한쪽만 channels_last여도 channels_last를 내지만, 첫 conv에서 입력을 변환하는 비용이 매 스텝 생긴다. 튜토리얼도 모델은 초기화(또는 로드) 뒤 한 번, 입력은 매번 바꾸라고 안내한다. 입력 변환은 DataLoader 쪽 pinned 버퍼에서 GPU로 옮길 때 같이 한다.

```python
model = model.to(device, memory_format=torch.channels_last)
for x, y in loader:
    x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
```

`non_blocking` 복사의 조건은 [pinned memory와 non_blocking]({% post_url 2025-04-19-pytorch-pinned-memory-non-blocking %})에서 다룬다.

## 7. 함정과 체크리스트

- `view` 오류가 나면 먼저 `reshape`로 바꾼다. `contiguous().view()`도 같은 일을 하지만 복사가 코드에 항상 드러난다. 결과가 원본과 메모리를 공유해야 하는 코드에서만 `view`를 고집한다.
- `.contiguous()`를 습관적으로 붙이지 않는다. 이미 연속이면 비용이 없지만, 비연속이면 전체 복사이다(GPU 4096² FP32에서 1.0 ms). channels_last 텐서에 인자 없이 붙이면 NCHW로 되돌리는 복사가 된다.
- 비연속 텐서 자체는 대부분 느리지 않다. 전치 view의 요소별 연산과 matmul은 비용이 없었다. 비싼 경우는 배치가 다른 텐서끼리 섞는 연산(`x + x.t()`, CPU 6.4배)과 축을 건너뛰는 슬라이스였다.
- channels_last 여부는 `x.is_contiguous(memory_format=torch.channels_last)`로 확인한다. `x.is_contiguous()`는 channels_last 텐서에서 `False`이다. C=1이나 H=W=1 텐서는 두 질문 모두 참이다.
- 모델(`model.to(memory_format=...)`)과 입력을 둘 다 바꾼다. 모델 안에서 텐서를 새로 만들 때는 `torch.zeros(shape)` 대신 `torch.zeros_like(x)`를 쓴다.
- channels_last의 이득은 Tensor Core를 쓰는 정밀도(AMP FP16·BF16, TF32)에서 나온다. TF32를 끈 FP32에서는 오히려 느렸다(RTX 3060 측정 학습 0.86배, 추론 0.77배).
- channels_last 학습이 느려지면 `torch.profiler`로 `cudnn_batch_norm`을 찾는다. PyTorch 2.11은 channels_last 학습 BatchNorm에 `CUDNN_BATCHNORM_SPATIAL_PERSISTENT`를 쓴다. 이 환경에서는 그 경로가 18~29배 느렸고, BatchNorm만 cuDNN을 끄거나 BF16 AMP를 쓰거나 `torch.compile`을 쓰면 피할 수 있었다.
- GroupNorm·pixel_shuffle처럼 NCHW로 되돌리는 연산 뒤에는 포맷이 끊긴다. 의심되는 구간은 6.1처럼 중간 텐서의 stride를 출력해 확인한다.
- channels_last 텐서에 `x.view(x.size(0), -1)`을 쓰면 실패한다. `flatten(1)`이나 `reshape`로 바꾼다. `view(N, C, -1)`은 되지만 결과는 비연속이다.
- `torch.compile`을 쓰면 Inductor의 `layout_optimization`이 conv 레이아웃을 정하므로, 직접 channels_last로 바꾼 효과가 거의 사라진다(이 환경에서 NCHW 431.3, NHWC 437.9 img/s).

## 8. 정리

연속(contiguous)은 "행 우선으로 빈칸 없이 놓였다"는 stride 조건이고, 크기 1 차원은 검사에서 빠진다. `view`는 이 조건보다 넓은 "합치는 차원끼리 stride가 이어진다"는 조건만 요구한다. 그래서 비연속 텐서에서도 될 때가 있다. `reshape`는 이를 자동으로 판단해 필요할 때만 복사한다. 비연속 텐서는 대부분 느리지 않다. 비용은 메모리를 읽는 순서가 엇갈릴 때 생긴다.

channels_last는 shape를 그대로 두고 stride를 (N, H, W, C) 순서로 바꾼다. RTX 3060에서 FP16 conv는 NCHW 입력에 transpose 커널 3개를 붙였고, NHWC는 Tensor Core 커널 하나로 끝나 1.56배 빨랐다. ResNet-50에서는 AMP 추론이 1.20~1.24배, AMP 학습이 1.13~1.23배 빨라졌다. 다만 학습 BatchNorm이 cuDNN persistent 경로로 가면 이 환경에서는 오히려 9배 느려졌고, TF32를 끈 FP32에서는 이득이 없었다. 포맷을 바꾼 뒤에는 처리량을 재고, 느려지면 프로파일러로 어느 연산이 범인인지 확인해야 한다.

다음 글 [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})는 `contiguous()`와 `to(memory_format=...)`가 만든 복사본이 GPU 메모리에서 어떻게 할당되고 재사용되는지 다룬다. AMP의 내부 동작은 [AMP 내부 동작: autocast와 GradScaler]({% post_url 2026-01-13-pytorch-amp-gradscaler %})에서 다룬다.

## 참고 자료

- PyTorch 문서, [Tensor Attributes: torch.memory_format](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch-memory-format)
- PyTorch 문서, [torch.Tensor.view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html), [torch.reshape](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html), [torch.Tensor.contiguous](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html), [torch.Tensor.is_contiguous](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.is_contiguous.html)
- PyTorch 튜토리얼, [Channels Last Memory Format in PyTorch](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
- PyTorch 소스, [c10/core/Contiguity.h](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/core/Contiguity.h): `_compute_contiguous`, `_compute_channels_last_contiguous_2d`
- PyTorch 소스, [c10/core/MemoryFormat.h](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/core/MemoryFormat.h): `is_channels_last_strides_2d_s4`
- PyTorch 소스, [aten/src/ATen/core/TensorBase.h](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/core/TensorBase.h): `suggest_memory_format`
- PyTorch 소스, [aten/src/ATen/native/TensorProperties.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/TensorProperties.cpp): `contiguous`
- PyTorch 소스, [aten/src/ATen/TensorUtils.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/TensorUtils.cpp): `computeStride_impl`
- PyTorch 소스, [aten/src/ATen/TensorIterator.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/TensorIterator.cpp): `reorder_dimensions`, "[Computing output strides]" 주석
- PyTorch 소스, [aten/src/ATen/native/Normalization.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/Normalization.cpp): `_select_batch_norm_backend`
- PyTorch 소스, [aten/src/ATen/native/cudnn/BatchNorm.cpp](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cudnn/BatchNorm.cpp): `getCudnnBatchNormMode`
- PyTorch 소스, [torch/_inductor/config.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/config.py): `layout_optimization`, [torch/_inductor/graph.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/graph.py): `decide_layout_opt`
- NVIDIA, [Convolutional Layers User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html): "Tensor Layouts In Memory: NCHW vs NHWC", "Channels In And Out"
