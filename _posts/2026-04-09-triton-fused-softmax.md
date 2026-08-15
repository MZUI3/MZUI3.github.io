---
title: "[PyTorch] Triton으로 fused softmax 커널 직접 작성하기: 메모리 왕복을 4분의 1로 줄이기"
date: 2026-04-09 22:30:00 +0900
last_modified_at: 2026-07-31 22:54:00 +0900
categories: [PyTorch, Custom Ops]
tags: [pytorch, triton, cuda, softmax, kernel-fusion, memory-bandwidth, online-softmax, torch-compile]
description: "softmax를 PyTorch 연산 다섯 개로 쓰면 행렬 전체를 DRAM에서 여덟 번 옮긴다. Triton으로 행 하나를 프로그램 하나가 처리하는 fused 커널을 써서 RTX 3060 이론 대역폭의 89%까지 끌어올리고, 행이 길 때의 한계와 torch.compile이 만든 코드를 비교한다."
math: true
---

> - **먼저 읽을 글**: [C++/CUDA 커스텀 연산 만들기]({% post_url 2026-03-27-pytorch-cpp-cuda-extension %}), [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %})
> - **다루는 API**: `triton.jit`, `tl.program_id`, `tl.arange`, `tl.load`/`tl.store`(mask), `tl.max`/`tl.sum`, `triton.testing.do_bench`
{: .prompt-tip }

> softmax를 수식 그대로 `x.max()`, `x - max`, `exp`, `sum`, 나눗셈으로 쓰면 결과는 `torch.softmax`와 같다. 그런데 4096×4096 float32 행렬에서 걸리는 시간은 네 배이다. GPU의 계산이 느려서가 아니라 연산 다섯 개가 각자 행렬 전체를 DRAM에서 읽고 다시 쓰기 때문이다. 이 글에서는 그 왕복을 한 번으로 줄이는 커널을 Triton으로 직접 쓰고 어디까지 빨라지는지, 어디서 막히는지 잰다.

## 1. 문제 재현: 연산 다섯 개짜리 softmax

행 방향 softmax는 수치 안정화를 위해 행의 최댓값을 먼저 뺀다.

$$\mathrm{softmax}(x)_j = \frac{e^{x_j - m}}{\sum_k e^{x_k - m}}, \quad m = \max_k x_k$$

이 식을 PyTorch 연산으로 옮기면 다음과 같다. 주석은 $$M \times N$$ 입력에서 각 연산이 DRAM에서 읽고 쓰는 원소 수이다.

```python
def naive_softmax(x):
    """PyTorch 연산 5개로 쓴 softmax (행 방향)"""
    x_max = x.max(dim=1)[0]            # 읽기 MN, 쓰기 M
    z = x - x_max[:, None]             # 읽기 MN+M, 쓰기 MN
    numerator = torch.exp(z)           # 읽기 MN, 쓰기 MN
    denominator = numerator.sum(dim=1) # 읽기 MN, 쓰기 M
    return numerator / denominator[:, None]  # 읽기 MN+M, 쓰기 MN
```

연산마다 따로 CUDA 커널이 뜨는지 `torch.profiler`로 확인했다(`count_kernels.py`, 4096×4096 float32, 워밍업 1회 뒤 1회 기록).

```python
x = torch.randn(4096, 4096, device="cuda")
for name, f in [("naive", naive_softmax), ("triton", triton_softmax)]:
    f(x); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        f(x); torch.cuda.synchronize()
    ev = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    print(f"{name}: CUDA 커널 {len(ev)}개")
    for e in ev:
        print(f"   {e.name[:70]:<70} {e.device_time:7.1f} us")
```

```text
naive: CUDA 커널 5개
   _ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_6MaxOpsIfEEj   218.8 us
   _ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_noc   407.6 us
   _ZN2at6native29vectorized_elementwise_kernelILi4EZZZNS0_15exp_kernel_c   408.2 us
   _ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_14func_wrapp   214.2 us
   _ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_noc   417.1 us
triton: CUDA 커널 1개
   softmax_kernel                                                           417.4 us
```

naive는 커널 5개에 합계 약 1666µs가 걸린다. 3장에서 만들 Triton 커널(`triton_softmax`)은 한 개로 417µs이다. 커널별로 보면 리덕션 커널(max, sum)은 MN을 읽고 M만 써서 약 215µs이고, 원소별 커널(빼기, exp, 나누기)은 MN을 읽고 MN을 써서 약 410µs이다. fused 커널 하나도 MN을 읽고 MN을 쓰므로 원소별 커널 하나와 시간이 같다. 시간이 계산량이 아니라 옮긴 바이트 수를 따라간다는 뜻이다.

### 1.1 메모리 이동량 계산

주석의 숫자를 더하면 naive softmax의 DRAM 이동량은 다음과 같다.

$$\text{읽기} = 5MN + 2M, \quad \text{쓰기} = 3MN + 2M$$

$$N \gg 1$$이면 약 $$8MN$$ 원소이다. 행 하나를 한 번 읽어 결과를 한 번 쓰는 커널이면 $$2MN$$이다. 이동량이 4분의 1이 되므로 메모리 대역폭에 묶인 연산이라면 약 4배 빨라질 것으로 예상할 수 있다. 위 프로파일에서 1666µs / 417µs = 4.0배이다.

![naive softmax와 fused softmax의 DRAM 이동량 비교](/assets/img/posts/triton-fused-softmax/memory-traffic.webp)
_그림 1. naive는 연산마다 DRAM에서 읽고 쓴다. fused 커널은 행을 한 번 읽어 중간값을 레지스터에 둔 채 결과만 쓴다. (출처: 직접 작성)_

softmax의 산술 강도(arithmetic intensity)를 따져 보면 연산은 원소당 exp 1번과 덧셈·뺄셈·비교·나눗셈 몇 번이다. 4바이트당 FLOP 수가 한 자릿수라서 RTX 3060에서 계산 유닛이 먼저 포화될 일은 없다. 그래서 이 글에서는 성능을 FLOP/s가 아니라 유효 대역폭(GB/s)으로 나타낸다. 유효 대역폭은 꼭 필요한 이동량 $$2 \cdot M \cdot N \cdot 4$$바이트를 걸린 시간으로 나눈 값으로 정의한다. naive처럼 실제로 더 많이 옮기는 구현은 이 값이 낮게 나온다.

RTX 3060의 이론 대역폭은 Triton이 돌려주는 장치 정보로 계산했다.

```python
props = driver.active.utils.get_device_properties(dev)
print({k: props[k] for k in props})
```

```text
{'max_shared_mem': 101376, 'max_num_regs': 65536, 'multiprocessor_count': 28, 'warpSize': 32, 'sm_clock_rate': 1807000, 'mem_clock_rate': 7501000, 'mem_bus_width': 192}
```

메모리 클럭 7501MHz에 GDDR6의 DDR 배수 2를 곱하면 핀당 15Gbps이고, 192비트 버스이므로 $$15 \times 192 / 8 = 360$$GB/s이다. 이 값을 그래프의 천장으로 쓴다.

## 2. Triton 프로그래밍 모델

CUDA C++에서는 스레드 하나가 할 일을 쓰고, 스레드 블록 안의 협력(shared memory, `__syncthreads`, warp shuffle)을 직접 짠다. Triton에서는 한 단계 위에서 프로그램(program) 하나가 할 일을 블록 단위 텐서 연산으로 쓴다. 프로그램 하나가 CUDA의 스레드 블록 하나에 대응하고, 블록 안에서 스레드에 일을 나누는 방법과 리덕션의 shared memory 사용은 컴파일러가 정한다(Triton 공식 문서 "Introduction"의 설명).

용어를 정리하면 다음과 같다.

| 개념 | Triton | 이 글의 softmax에서 |
|---|---|---|
| 런치 단위 | grid의 프로그램 하나 | 행 하나 |
| 내 위치 | `tl.program_id(axis)` | 행 번호 |
| 블록 안 오프셋 | `tl.arange(0, BLOCK_SIZE)` | 열 번호 0..BLOCK_SIZE-1 |
| 메모리 접근 | `tl.load(ptr + offsets, mask, other)` | 행 전체를 한 번에 읽는다 |
| 블록 리덕션 | `tl.max(x, axis=0)`, `tl.sum(x, axis=0)` | 행 최댓값·합 |
| 컴파일 상수 | `tl.constexpr` 인자 | `BLOCK_SIZE` |
| 병렬도 힌트 | 런치 인자 `num_warps` | 프로그램 하나의 warp 수 |

제약이 하나 있다. `tl.arange`의 길이는 컴파일 시점 상수이면서 2의 거듭제곱이어야 한다. 열 수가 781이면 블록은 1024로 올리고, 남는 칸은 mask로 막는다. 막힌 칸은 `tl.load`에서 읽지 않고 `other` 값으로 채운다. softmax에서는 `-inf`로 채우면 최댓값에 영향이 없고 $$e^{-\infty} = 0$$이라 합에도 영향이 없다.

![Triton grid와 mask](/assets/img/posts/triton-fused-softmax/program-grid.webp)
_그림 2. 행마다 프로그램 하나가 뜬다. 열 수 12를 BLOCK_SIZE 16으로 올리고, 넘치는 4칸은 mask=False로 읽지 않고 -inf로 채운다. (출처: 직접 작성)_

## 3. fused softmax 커널

커널 전체는 열 줄 남짓이다(`softmax_kernels.py`).

```python
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                       # 프로그램 하나 = 행 하나
    col = tl.arange(0, BLOCK_SIZE)               # 0..BLOCK_SIZE-1
    mask = col < n_cols                          # 2의 거듭제곱으로 올린 나머지 칸
    x = tl.load(in_ptr + row * in_row_stride + col, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                    # 수치 안정화
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + col, num / den, mask=mask)


def pick_num_warps(block_size):
    if block_size >= 8192:
        return 16
    if block_size >= 2048:
        return 8
    return 4


def triton_softmax(x, num_warps=None):
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    if num_warps is None:
        num_warps = pick_num_warps(BLOCK_SIZE)
    y = torch.empty_like(x)
    softmax_kernel[(n_rows,)](y, x, x.stride(0), y.stride(0), n_cols,
                              BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    return y
```

몇 가지 짚고 넘어간다.

- `in_ptr` 자리에 텐서를 넘기면 Triton 런처가 `data_ptr()`로 바꿔 넣는다. 포인터 산술은 원소 단위이다(`float*`에 1을 더하면 4바이트 이동).
- 행 시작 위치를 `n_cols`가 아니라 `stride(0)`로 계산한다. 그래야 `base[:, :1000]` 같은 view에서도 맞다. 열 방향은 연속(`stride(1) == 1`)이라고 가정했다. 열 stride가 1이 아닌 입력은 `.contiguous()`로 바꿔 넘겨야 한다.
- `BLOCK_SIZE`는 `tl.constexpr`이라 값이 바뀔 때마다 새로 컴파일된다. 열 수 781과 1000은 둘 다 1024로 올라가므로 같은 바이너리를 쓴다.
- `tl.max`와 `tl.sum`의 결과는 스칼라이고, `x - 스칼라`는 블록 전체로 브로드캐스트된다. 중간값 `x`, `num`은 DRAM에 쓰이지 않는다. 행 하나를 프로그램 하나가 맡았기 때문에 행 리덕션을 위해 프로그램 사이에 데이터를 주고받을 필요가 없다.

`num_warps`는 프로그램 하나에 들어가는 warp 수이다. 4이면 스레드 128개가 블록 하나를 나눠 맡는다. 블록 크기가 1024이고 warp가 4개이면 스레드당 8개 원소를 레지스터에 둔다. 위의 `pick_num_warps`처럼 블록이 클수록 warp를 늘리는 규칙은 Triton 공식 튜토리얼(02-fused-softmax)의 초기 판에도 있던 방식이다. 경계값(2048, 8192)은 글쓴이가 정했다. 4장에서 이 선택을 실제로 바꿔 가며 잰다.

### 3.1 정확성 확인

모양을 여러 가지로 바꿔 `torch.softmax`와 비교했다(`check_correct.py`). `online`은 6장에서 다룰 타일 반복 커널이다. 아래는 그 커널의 처음 판(최댓값 누산기를 `-inf`로 초기화한 판, `softmax_kernels_nanbug.py`)으로 돌린 출력이다.

```python
torch.manual_seed(0)
for shape in [(1823, 781), (4, 1), (7, 1000), (128, 4096), (33, 12345)]:
    x = torch.randn(*shape, device="cuda")
    ref = torch.softmax(x, dim=1)
    for name, fn in [("naive", naive_softmax), ("triton", triton_softmax),
                     ("online", triton_online_softmax)]:
        y = fn(x)
        err = (y - ref).abs().max().item()
        print(f"{str(shape):>12} {name:>6}  max|diff|={err:.2e}  "
              f"allclose={torch.allclose(y, ref, atol=1e-6, rtol=1e-5)}")

# 큰 값: 안정화가 없으면 exp가 넘친다
x = torch.tensor([[1000.0, 1001.0, 1002.0]], device="cuda")
print("big input  triton:", triton_softmax(x).tolist())
print("big input  no-max:", (x.exp() / x.exp().sum(1, keepdim=True)).tolist())

# 행 일부를 건너뛰는 view(stride(0) != n_cols)도 맞는지
base = torch.randn(64, 1024, device="cuda")
v = base[:, :1000]
print("view stride", v.stride(), "allclose:",
      torch.allclose(triton_softmax(v), torch.softmax(v, 1), atol=1e-6, rtol=1e-5))
```

```text
 (1823, 781)  naive  max|diff|=7.45e-09  allclose=True
 (1823, 781) triton  max|diff|=7.45e-09  allclose=True
 (1823, 781) online  max|diff|=nan  allclose=False
      (4, 1)  naive  max|diff|=0.00e+00  allclose=True
      (4, 1) triton  max|diff|=0.00e+00  allclose=True
      (4, 1) online  max|diff|=nan  allclose=False
   (7, 1000)  naive  max|diff|=1.86e-09  allclose=True
   (7, 1000) triton  max|diff|=1.86e-09  allclose=True
   (7, 1000) online  max|diff|=nan  allclose=False
 (128, 4096)  naive  max|diff|=9.31e-10  allclose=True
 (128, 4096) triton  max|diff|=1.86e-09  allclose=True
 (128, 4096) online  max|diff|=1.86e-09  allclose=True
 (33, 12345)  naive  max|diff|=2.33e-10  allclose=True
 (33, 12345) triton  max|diff|=4.66e-10  allclose=True
 (33, 12345) online  max|diff|=4.66e-10  allclose=True
big input  triton: [[0.09003056585788727, 0.2447284460067749, 0.6652408838272095]]
big input  no-max: [[nan, nan, nan]]
view stride (1024, 1) allclose: True
```

fused 커널은 모든 모양에서 최대 오차 1e-8 아래로 `torch.softmax`와 맞는다. 열 수 1처럼 블록이 거의 다 mask인 경우와 view 입력도 통과한다. 입력이 1000 근처이면 최댓값을 빼지 않은 식은 `exp(1000)`이 float32 범위(약 3.4e38)를 넘어 `inf / inf = nan`이 된다. 최댓값을 빼는 줄이 이를 막는다.

`online` 커널은 열 수가 타일(4096)보다 작은 모양에서만 `nan`이 났다. 원인은 6장에서 다룬다.

## 4. num_warps 선택

같은 커널을 `num_warps`만 바꿔 쟀다(`bench_warps.py`). 행 수 4096, float32, `triton.testing.do_bench`(워밍업 25ms, 측정 100ms, 중앙값)이다. 단위는 GB/s이다.

```python
for N in [1024, 4096, 8192, 16384]:
    x = torch.randn(M, N, device="cuda")
    row = {}
    for w in [1, 2, 4, 8, 16, 32]:
        ms = do_bench(lambda: triton_softmax(x, num_warps=w), warmup=25, rep=100, return_mode="median")
        row[w] = 2 * x.numel() * 4 / ms * 1e-6
    print(f"N={N:>6} " + " ".join(f"w{w}={g:6.1f}" for w, g in row.items()), flush=True)
```

```text
N=  1024 w1= 309.1 w2= 312.1 w4= 309.1 w8= 309.1 w16= 306.2 w32= 137.7
N=  4096 w1= 316.6 w2= 318.9 w4= 319.7 w8= 318.9 w16= 319.7 w32= 317.4
N=  8192 w1= 287.4 w2= 320.5 w4= 320.9 w8= 320.9 w16= 320.9 w32= 320.5
N= 16384 w1=  45.0 w2= 247.9 w4= 319.9 w8= 321.1 w16= 321.3 w32= 320.9
```

| 열 수 N | 스레드당 원소 수(w=1) | w=1 | w=4 | w=16 | w=32 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 32 | 309.1 | 309.1 | 306.2 | 137.7 |
| 8192 | 256 | 287.4 | **320.9** | **320.9** | 320.5 |
| 16384 | 512 | 45.0 | 319.9 | **321.3** | 320.9 |

대역폭이 떨어지는 경우는 두 가지이다.

- warp가 너무 적으면 스레드 하나가 블록의 원소를 너무 많이 맡는다. N=16384에서 warp 1개(스레드 32개)이면 스레드당 512개 float을 들고 있어야 한다. SM의 레지스터는 65536개이고 스레드당 최대 255개라서 넘치는 값은 로컬 메모리로 밀려난다(register spill). 로컬 메모리는 DRAM에 있으므로 2MN 이동이라는 전제가 깨지고 대역폭이 45GB/s로 떨어진다.
- warp가 너무 많으면 블록이 작은데 스레드만 많다. N=1024, w=32이면 스레드 1024개가 원소 1개씩 맡는다. 리덕션의 warp 간 단계가 길어지고, 스레드 1024개짜리 프로그램은 SM 하나(최대 1536 스레드)에 하나밖에 못 올라가 점유율(occupancy)이 떨어진다. 대역폭은 절반에도 못 미치는 137.7GB/s이다.

그 사이 넓은 구간은 거의 평평하다. 이 커널은 원소당 일이 적어서 "스레드당 원소 4~64개" 정도면 어떤 warp 수든 대역폭 천장에 닿는다. `pick_num_warps` 규칙(1024→4, 8192→16)은 평평한 구간 안에 있다. 다른 GPU에서는 평평한 구간의 위치가 다를 수 있으므로, 실제로는 `triton.autotune`에 후보 몇 개를 주고 고르게 하는 편이 안전하다.

## 5. 측정: 열 수별 유효 대역폭

다섯 가지 구현을 행 수 4096, float32에서 열 수를 256부터 16384까지 바꿔 쟀다(`bench.py`, 측정 조건은 4장과 같다). `torch.compile`은 열 수마다 `torch._dynamo.reset()` 뒤 `dynamic=False`로 새로 컴파일했다. 처음에는 컴파일 함수 하나를 모든 크기에 썼는데, 크기가 바뀔 때마다 재컴파일하다가 `recompile_limit (8)`에 걸려 N=12288부터 eager로 돌아가 버렸다. 재컴파일 한도는 [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 다룬다.

```python
fns = {"naive": naive_softmax, "torch.softmax": lambda x: torch.softmax(x, 1),
       "triton": triton_softmax, "online": triton_online_softmax,
       "compile": None}
for N in [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384]:
    x = torch.randn(M, N, device="cuda")
    line = f"N={N:>6}"
    for k, f in fns.items():
        if k == "compile":
            torch._dynamo.reset()
            f = torch.compile(lambda x: torch.softmax(x, dim=1), dynamic=False)
        ms = do_bench(lambda: f(x), warmup=25, rep=100, return_mode="median")
        gbs = 2 * x.numel() * x.element_size() / ms * 1e-6
        line += f"  {k}={gbs:6.1f}"
    print(line + "  (GB/s)", flush=True)
```

```text
N=   256  naive=  67.1  torch.softmax= 273.1  triton= 273.1  online=  61.1  compile= 165.3  (GB/s)
N=   512  naive=  70.7  torch.softmax= 296.5  triton= 296.2  online= 121.7  compile= 299.8  (GB/s)
N=  1024  naive=  75.9  torch.softmax= 304.8  triton= 310.5  online= 240.1  compile= 306.9  (GB/s)
N=  2048  naive=  78.1  torch.softmax= 312.6  triton= 315.2  online= 289.4  compile= 315.6  (GB/s)
N=  3072  naive=  78.6  torch.softmax= 287.2  triton= 317.1  online= 251.7  compile= 315.7  (GB/s)
N=  4096  naive=  78.9  torch.softmax= 308.7  triton= 318.0  online= 230.9  compile= 318.3  (GB/s)
N=  6144  naive=  71.9  torch.softmax= 317.4  triton= 318.9  online= 218.8  compile= 318.9  (GB/s)
N=  8192  naive=  74.8  torch.softmax= 316.6  triton= 318.9  online= 177.4  compile= 319.3  (GB/s)
N= 12288  naive=  76.8  torch.softmax= 277.6  triton= 320.1  online= 216.1  compile= 318.0  (GB/s)
N= 16384  naive=  78.0  torch.softmax= 232.7  triton= 319.3  online= 215.7  compile= 318.8  (GB/s)
```

![열 수별 softmax 유효 대역폭](/assets/img/posts/triton-fused-softmax/bandwidth.webp)
_그림 3. 행 수 4096, float32. fused 커널은 N=2048 이상에서 약 320GB/s(이론 360GB/s의 89%)에 머문다. naive는 이동량이 4배라 80GB/s 근처에 묶인다. (출처: 직접 작성)_

주요 지점을 표로 옮긴다(GB/s, 괄호는 이론 대역폭 360GB/s 대비 비율).

| 구현 | N=1024 | N=4096 | N=16384 |
|---|---:|---:|---:|
| naive (연산 5개) | 75.9 (21%) | 78.9 (22%) | 78.0 (22%) |
| `torch.softmax` | 304.8 (85%) | 308.7 (86%) | 232.7 (65%) |
| Triton fused (이 글) | **310.5 (86%)** | 318.0 (88%) | **319.3 (89%)** |
| Triton online (타일 4096) | 240.1 (67%) | 230.9 (64%) | 215.7 (60%) |
| `torch.compile` | 306.9 (85%) | **318.3 (88%)** | 318.8 (89%) |

결과를 정리한다.

- naive와 fused의 비율은 N=4096에서 318.0 / 78.9 = 4.0배이다. 1.1절의 이동량 계산(8MN 대 2MN)과 맞는다. naive의 "유효 대역폭" 80GB/s는 실제로 옮긴 양으로 환산하면 약 4배인 320GB/s이다. naive도 커널 하나하나는 대역폭 천장에서 돈다. 옮기는 양이 많을 뿐이다.
- fused 커널은 이론 대역폭의 89%에서 멈춘다. 같은 GPU에서 다른 구현(`torch.compile`)도 같은 값에서 멈추므로, 이 근처가 이 카드에서 읽기·쓰기 스트림이 낼 수 있는 실효 상한으로 보인다. DRAM 리프레시, 읽기·쓰기 전환 비용 등으로 실효 대역폭은 보통 이론값보다 낮다.
- N=256, 512에서는 모두 천장보다 낮다. 행이 1KB이면 프로그램 하나가 할 일이 적어서 프로그램 시작·종료 비용과 리덕션의 동기화가 상대적으로 커진다. 행 여러 개를 한 프로그램이 처리하면(2차원 블록) 나아질 여지가 있다. Inductor의 `XBLOCK`이 그 역할을 한다(7장).
- `torch.softmax`는 N=12288 이상에서 떨어진다. PyTorch의 CUDA softmax(`aten/src/ATen/native/cuda/SoftMax.cu`)는 열 수가 1024 이하이면 warp 하나가 행 하나를 레지스터에 두는 persistent 경로를 쓴다(`ATen/native/cuda/PersistentSoftmax.cuh`의 `dispatch_softmax_forward`, 주석과 assert에 "element_count <= 1024"가 있다). 그보다 긴 행은 스레드 블록이 행을 맡는 다른 경로로 간다. 글쓴이는 이 경로가 긴 행에서 입력을 여러 번 읽고, 그 읽기가 L2 캐시(RTX 3060은 3MB)를 벗어나면서 이동량이 늘어난 것으로 해석했다. 커널별 DRAM 바이트를 직접 잰 것은 아니다(Nsight Compute가 이 환경에 없다).
- 측정은 다른 프로그램(화면 출력)과 GPU를 같이 쓰는 상태에서 했다. 같은 스크립트를 두 번 돌렸을 때 `torch.compile` N=256이 274.2와 165.3, `torch.softmax` N=8192가 237.8과 316.6으로 크게 달랐다. 이렇게 한 지점만 튀는 값은 한 번만 재고 결론을 내지 않는다. Triton fused 커널의 값은 두 번의 차이가 1GB/s 안쪽이었다.

## 6. 한계: 행이 SRAM보다 길 때

fused 커널은 행 전체를 한 번에 레지스터에 올린다는 가정에 기댄다. 행이 길어지면 이 가정이 깨진다. 행 수를 256으로 줄이고 열 수를 32768부터 131072까지 늘렸다(`bench_warps.py` 뒷부분, 단위 GB/s).

```python
M2 = 256
for N in [32768, 65536, 131072]:
    x = torch.randn(M2, N, device="cuda")
    r = {}
    for name, f in [("torch.softmax", lambda: torch.softmax(x, 1)),
                    ("triton(1블록)", lambda: triton_softmax(x, num_warps=16)),
                    ("online", lambda: triton_online_softmax(x))]:
        ms = do_bench(f, warmup=10, rep=50, return_mode="median")
        r[name] = round(2 * x.numel() * 4 / ms * 1e-6, 1)
    print(f"M={M2} N={N}", r, flush=True)
```

```text
M=256 N=32768 {'torch.softmax': 165.5, 'triton(1블록)': 309.1, 'online': 212.8}
M=256 N=65536 {'torch.softmax': 162.6, 'triton(1블록)': 240.1, 'online': 215.2}
M=256 N=131072 {'torch.softmax': 163.1, 'triton(1블록)': 65.5, 'online': 216.3}
```

(원래 코드에는 실패를 잡는 `try/except`가 있으나 실패는 없었다.)

warp 16개(스레드 512개)로 N=131072 행을 들면 스레드당 256개 float이다. 스레드당 레지스터 상한 255개를 넘으므로 spill이 일어나고 65.5GB/s로 떨어진다. 컴파일 자체는 성공하고 결과도 맞기 때문에 성능 저하가 오류로 드러나지 않는다.

이럴 때는 행을 타일로 잘라 여러 번 돈다. 단순하게 짜면 최댓값을 구하는 패스, 합을 구하는 패스, 출력 패스로 입력을 세 번 읽는다. online softmax(Milakov & Gimelshein, 2018)는 최댓값과 합을 한 패스에서 같이 구한다. 타일을 볼 때마다 지금까지의 최댓값 $$m$$이 $$m'$$으로 바뀌면, 지금까지의 합 $$d$$를 $$e^{m - m'}$$만큼 줄여 새 기준에 맞춘다.

$$m' = \max(m, x_j), \qquad d' = d \cdot e^{m - m'} + e^{x_j - m'}$$

이렇게 하면 읽기 2번, 쓰기 1번(3MN)으로 끝난다. 같은 갱신 규칙을 출력 누적에까지 넓힌 것이 FlashAttention이다. FlashAttention은 행렬곱 결과를 바로 이 방식으로 정규화해서 attention 행렬을 DRAM에 쓰지 않는다([FlashAttention 원리와 SDPA 백엔드]({% post_url 2026-02-08-pytorch-flashattention-sdpa %})).

```python
@triton.jit
def online_softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                          TILE: tl.constexpr):
    row = tl.program_id(0)
    in_row = in_ptr + row * in_row_stride
    out_row = out_ptr + row * out_row_stride
    # 1차 패스: 타일을 돌며 최댓값 m과 합 d를 함께 갱신한다
    m = tl.full([TILE], -1e30, tl.float32)   # -inf로 두면 마스크 칸에서 -inf-(-inf)=nan
    d = tl.zeros([TILE], tl.float32)
    for start in range(0, n_cols, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(in_row + col, mask=col < n_cols, other=-float("inf"))
        m_new = tl.maximum(m, x)
        # 최댓값이 바뀌면 지금까지의 합을 exp(m - m_new)만큼 줄인다
        d = d * tl.exp(m - m_new) + tl.exp(x - m_new)
        m = m_new
    m_row = tl.max(m, axis=0)
    d_row = tl.sum(d * tl.exp(m - m_row), axis=0)
    # 2차 패스: 다시 읽어 정규화해 쓴다
    for start in range(0, n_cols, TILE):
        col = start + tl.arange(0, TILE)
        x = tl.load(in_row + col, mask=col < n_cols, other=-float("inf"))
        tl.store(out_row + col, tl.exp(x - m_row) / d_row, mask=col < n_cols)
```

이 커널은 원소 하나씩이 아니라 타일의 각 칸마다 $$m$$, $$d$$를 따로 들고 있다가 마지막에 칸끼리 합친다. 칸마다 독립적으로 갱신하면 루프 안에 리덕션이 없어 빠르다. 5·6장 측정에서 online은 N=2048 이상에서 행이 길어질수록 대체로 약 215GB/s로 모였고, N=131072에서 1블록 커널(65.5)과 `torch.softmax`(163.1)를 앞섰다. 읽기가 한 번 늘었으므로 2MN 기준 유효 대역폭의 상한은 이론적으로 $$320 \times 2/3 \approx 213$$GB/s이고, 측정값은 그 근처이다.

### 6.1 -inf 초기화가 만든 nan

3.1절의 `nan`은 누산기 `m`을 `-inf`로 초기화한 처음 판에서 나왔다. 열 수가 타일보다 작으면 타일의 뒤쪽 칸은 mask로 막혀 `x = -inf`이다. 그 칸에서는 `m = -inf`, `m_new = max(-inf, -inf) = -inf`이고, `exp(m - m_new) = exp(-inf - (-inf)) = exp(nan) = nan`이 된다. `nan`은 마지막 `tl.sum`에서 행 전체로 퍼진다. 열 수가 타일 크기 이상이면 첫 타일에서 모든 칸이 실제 값을 받아 `m`이 유한해진다. 그 뒤 타일에서 막힌 칸이 나와도 `exp(유한 - 유한)`이라 문제가 없다. 그래서 열 수 4096과 12345는 통과하고, 열 수가 4096보다 작은 모양만 실패했다.

고치는 방법은 두 가지이다. 이 글은 `-inf` 대신 유한한 큰 음수 `-1e30`으로 초기화했다. 그러면 `exp(-1e30 - (-1e30)) = 1`, `d = 0 * 1 + exp(-inf) = 0`으로 막힌 칸이 0으로 남는다. 다른 방법은 `m_new == -inf`인 칸을 `tl.where`로 따로 처리하는 것이다. 7장에서 보듯 Inductor는 두 번째 방법을 쓴다.

## 7. torch.compile이 만든 Triton 코드와 비교

`torch.compile`은 같은 `torch.softmax`를 Triton 커널 하나로 만든다. `torch._inductor.utils.run_and_get_code`로 생성 코드를 꺼냈다(`compile_code.py`).

```python
from torch._inductor.utils import run_and_get_code

f = torch.compile(lambda x: torch.softmax(x, dim=1), dynamic=False)
for N in [1024, 16384]:
    torch._dynamo.reset()
    x = torch.randn(4096, N, device="cuda")
    _, codes = run_and_get_code(f, x)
    open(f"inductor_{N}.py", "w", encoding="utf-8").write(codes[0])
```

N=1024에서 나온 커널 본문이다(생성 파일 `inductor_1024.py`의 66~94행).

```python
@triton.jit
def triton_per_fused__softmax_exp_prepare_softmax_online_sub_0(in_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4096
    r0_numel = 1024
    R0_BLOCK: tl.constexpr = 1024
    ...
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    ...
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    ...
    tmp0 = tl.load(in_ptr0 + (r0_1 + 1024*x0), None)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = triton_helpers.max2(tmp3, 1)[:, None].to(tl.float32)
    tmp6 = tmp1 - tmp5
    tmp7 = libdevice.exp(tmp6)
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tmp0 - tmp5
    tmp12 = libdevice.exp(tmp11)
    tmp13 = (tmp12 / tmp10)
    tl.store(out_ptr2 + (r0_1 + 1024*x0), tmp13, None)
```

(중간의 별칭 대입 몇 줄을 `...`로 줄였다.)

3장의 커널과 구조가 같다. 차이는 다음과 같다.

- 이름의 `per`는 persistent reduction이다. 리덕션 차원 전체(`R0_BLOCK = 1024`)를 한 번에 올린다. 3장 커널과 같은 방식이다.
- 블록이 2차원 `[XBLOCK, R0_BLOCK]`이다. 프로그램 하나가 행 `XBLOCK`개를 맡을 수 있고, `XBLOCK`은 autotune으로 정한다. 행이 짧을 때 프로그램당 일을 늘리는 장치이다.
- 크기를 상수로 박고 mask를 `None`으로 둔다. `dynamic=False`로 컴파일해 1024가 2의 거듭제곱인 것을 알기 때문이다. 3장 커널은 mask를 항상 계산한다.
- `exp(x - max)`를 두 번 계산한다(`tmp7`, `tmp12`). 레지스터에 `exp` 결과를 들고 있는 대신 다시 계산하는 쪽을 택했다. 메모리 대역폭에 묶인 커널에서는 계산을 한 번 더 해도 시간이 거의 늘지 않는다.

N=16384에서는 이름이 `triton_red_...`로 바뀌고 리덕션이 루프가 된다(`inductor_16384.py`의 일부).

```python
    _tmp2_max = tl.full([XBLOCK, R0_BLOCK], float('-inf'), tl.float32)
    _tmp2_sum = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        ...
        tmp0 = tl.load(in_ptr0 + (r0_1 + 16384*x0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])

        _tmp2_max_next, _tmp2_sum_next = triton_helpers.online_softmax_combine(
            _tmp2_max, _tmp2_sum, tmp1, False
        )

        _tmp2_max = tl.where(r0_mask, _tmp2_max_next, _tmp2_max)
        _tmp2_sum = tl.where(r0_mask, _tmp2_sum_next, _tmp2_sum)

    tmp2, tmp3 = triton_helpers.online_softmax_reduce(
        _tmp2_max, _tmp2_sum, 1, False)
    ...
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        ...
        tmp4 = tl.load(in_ptr0 + (r0_1 + 16384*x0), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp5 = tmp4 - tmp2
        tmp6 = libdevice.exp(tmp5)
        tmp7 = (tmp6 / tmp3)
        tl.store(out_ptr2 + (r0_1 + 16384*x0), tmp7, r0_mask)
```

6장에서 손으로 쓴 online softmax와 같은 2패스 구조이다. 커널 이름의 `prepare_softmax_online`이 그 표시이다. 볼 점이 몇 가지 더 있다.

- 막힌 칸은 `tl.where(r0_mask, 새 값, 이전 값)`으로 갱신을 건너뛴다. 6.1절의 `nan` 문제를 mask로 막는 방식이다. `torch/_inductor/runtime/triton_helpers.py`의 `online_softmax_combine`도 `out_max == float("-inf")`인 칸에서 배율을 1로 둔다.
- 1차 패스 load는 `eviction_policy='evict_last'`, 2차 패스는 `'evict_first'`이다. 1차 패스에서 읽은 행을 L2에 오래 남기라는 힌트를 주고, 2차 패스가 그 행을 L2에서 다시 읽기를 기대한다. 행 하나가 64KB(16384×4바이트)이고 동시에 도는 프로그램이 수십 개이면 L2 3MB 안에 들어갈 수 있다.
- 5장 측정에서 `torch.compile`은 N=16384에서 318.8GB/s로 3장의 1블록 커널(319.3)과 같았다. 2패스인데도 2MN 기준으로 천장에 닿았으므로, 두 번째 읽기가 대부분 L2에서 처리된 것으로 보인다. 6장에서 손으로 쓴 커널(타일 4096, `eviction_policy` 없음)이 215GB/s에 머문 것과 대비된다.

Inductor가 persistent와 loop 리덕션을 고르는 기준은 `torch/_inductor/choices.py`의 `should_use_persistent_reduction`에 있다. PyTorch 2.11 기준으로 안쪽 차원 리덕션(`ReductionHint.INNER`)은 리덕션 크기 1024가 문턱이다. 그래서 N=1024는 `per`, N=16384는 `red` 커널이 되었다. 손으로 쓴 커널은 이 선택과 `XBLOCK`, `num_warps`, eviction 힌트를 직접 정해야 한다. 같은 연산이라면 `torch.compile`이 이 글에서 손으로 쓴 커널과 같은 대역폭을 내므로, Triton을 직접 쓸 이유는 Inductor가 합치지 못하는 연산(커스텀 마스킹, 양자화된 입력, 특수한 리덕션)을 만들 때로 좁혀진다.

## 8. 함정과 체크리스트

- **`BLOCK_SIZE`는 2의 거듭제곱 상수**: `tl.arange(0, n)`의 `n`은 `tl.constexpr`이고 2의 거듭제곱이어야 한다. `triton.next_power_of_2`로 올리고 나머지는 mask로 막는다.
- **mask의 `other` 값은 연산에 맞게**: 최댓값 리덕션이면 `-inf`, 합 리덕션이면 `0`이다. softmax는 `-inf`가 둘 다 만족한다. 잘못 고르면 막힌 칸이 결과에 섞인다.
- **`-inf - (-inf) = nan`**: online 방식의 누산기를 `-inf`로 초기화하면 전부 막힌 칸에서 `nan`이 난다. 유한한 큰 음수로 초기화하거나 `tl.where`로 막는다. 행 길이가 타일의 배수인 입력만으로 시험하면 이 버그가 숨는다.
- **stride를 커널에 넘긴다**: 행 시작을 `row * n_cols`로 계산하면 슬라이스한 view에서 틀린다. 열 stride가 1이 아닌 입력은 미리 `.contiguous()`로 바꾼다.
- **`num_warps`는 스레드당 원소 수로 생각한다**: 블록 크기 / (32 × `num_warps`)가 너무 크면 register spill이 일어나고(4장 N=16384, w=1: 45GB/s), 너무 작으면 점유율이 떨어진다(N=1024, w=32: 137.7GB/s).
- **행이 길면 1블록 방식이 조용히 느려진다**: 결과는 맞고 오류도 없다. 행 길이 상한을 정해 두고, 넘으면 online 커널로 분기한다.
- **`constexpr` 값마다 재컴파일**: 열 수가 다양한 입력에서 `BLOCK_SIZE` 종류만큼 컴파일이 일어난다. 첫 호출이 느린 것은 컴파일 때문이다. `torch.compile`도 크기마다 재컴파일하다가 `recompile_limit`에 걸리면 eager로 돌아간다(5장).
- **측정은 `do_bench`나 `torch.cuda.Event`로**: Triton 커널 런치도 비동기이다. 파이썬 시계로 재면 런치 시간만 잰다([CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})).
- **Windows의 triton-windows**: 첫 컴파일 때 런처 C 파일을 MSVC로 빌드하는 메시지가 표준 오류에 찍힌다. 새로 빌드한 DLL이 처음 로드될 때 Smart App Control이 막으면 같은 명령을 한 번 더 돌린다.
- **역전파는 따로 써야 한다**: 이 커널은 순전파뿐이다. autograd에 넣으려면 `torch.autograd.Function`으로 감싸 backward 커널($$y \odot (g - \sum_j g_j y_j)$$ 형태)을 쓰거나, `torch.library.triton_op`으로 등록한다([torch.library로 커스텀 op 등록]({% post_url 2026-07-31-pytorch-torch-library-custom-op %})).

## 9. 정리

- naive softmax는 연산 다섯 개가 각자 DRAM을 왕복해 $$8MN$$ 원소를 옮긴다. fused 커널은 $$2MN$$을 옮긴다. RTX 3060에서 측정한 속도 차이는 4.0배로 이동량 비율과 같다.
- Triton에서는 행 하나를 프로그램 하나에 주고, `tl.arange` + mask로 블록을 만들고, `tl.max`·`tl.sum`으로 블록 리덕션을 쓴다. 커널 본문은 열 줄 남짓이다.
- 이 커널은 N=2048~16384에서 315~320GB/s, 이론 대역폭 360GB/s의 89%까지 냈다. `torch.compile`도 같은 값에 닿았다.
- 행이 레지스터에 들어가지 않을 만큼 길면(N=131072) 1블록 방식은 65.5GB/s로 떨어진다. online softmax는 최댓값과 합을 한 패스에서 구해 3MN 이동으로 버틴다. 같은 아이디어가 FlashAttention의 바탕이다.
- Inductor는 같은 softmax라도 짧은 행에는 persistent reduction, 긴 행에는 online 2패스 루프를 만든다. 막힌 칸을 `tl.where`로 처리하고, L2 eviction 힌트로 두 번째 읽기를 캐시에서 받는다.

다음 글은 `torch.add` 한 줄이 CPU·CUDA 커널, autograd, autocast를 어떻게 거쳐 가는지 다루는 [PyTorch Dispatcher 구조]({% post_url 2026-06-17-pytorch-dispatcher %})이다.

## 참고 자료

- Triton 공식 튜토리얼, "Fused Softmax": <https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html>
- Triton 공식 문서, "Introduction"(프로그래밍 모델): <https://triton-lang.org/main/programming-guide/chapter-1/introduction.html>
- Triton 언어 API(`tl.load`, `tl.arange`, `tl.max` 등): <https://triton-lang.org/main/python-api/triton.language.html>
- PyTorch Inductor persistent reduction 판단: <https://github.com/pytorch/pytorch/blob/main/torch/_inductor/choices.py>
- PyTorch persistent softmax: <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/PersistentSoftmax.cuh>
- Tillet, Kung, Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations", MAPL 2019: <https://doi.org/10.1145/3315508.3329973>
- Milakov, Gimelshein, "Online normalizer calculation for softmax", 2018: <https://arxiv.org/abs/1805.02867>
- Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022: <https://arxiv.org/abs/2205.14135>
- PyTorch CUDA softmax 구현: <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/SoftMax.cu>
- PyTorch Inductor Triton 도우미(`online_softmax_combine`, `online_softmax_reduce`): <https://github.com/pytorch/pytorch/blob/main/torch/_inductor/runtime/triton_helpers.py>
- PyTorch Inductor Triton 코드 생성: <https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/triton.py>
- triton-windows: <https://github.com/woct0rdho/triton-windows>
