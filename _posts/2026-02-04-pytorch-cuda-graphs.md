---
title: "[PyTorch] CUDA Graphs: 커널 실행 오버헤드 줄이기"
date: 2026-02-04 23:50:00 +0900
last_modified_at: 2026-05-03 20:59:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, cuda, cuda-graphs, launch-overhead, torch-compile, reduce-overhead, performance, gpu]
description: "작은 커널이 많아 GPU가 CPU의 launch를 기다리는 상황을 재현하고, torch.cuda.graph와 make_graphed_callables로 커널 묶음을 한 번에 띄운다. 정적 입력·출력, 동기화·동적 shape·난수 제약, 학습 스텝 전체 캡처, torch.compile reduce-overhead의 cudagraph trees를 실험으로 확인한다."
---

> - **먼저 읽을 글**: [CUDA 비동기 실행과 torch.cuda.synchronize()]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}), [torch.compile 내부]({% post_url 2026-01-28-pytorch-torch-compile-internals %})
> - **다루는 API**: `torch.cuda.CUDAGraph`, `torch.cuda.graph`, `torch.cuda.make_graphed_callables`, `torch.compile(mode="reduce-overhead")`, `torch.compiler.cudagraph_mark_step_begin`
{: .prompt-tip }

> 작은 MLP를 배치 32로 학습하는데 step 하나가 6 ms 넘게 걸린다. 배치를 64배로 키워도 step 시간은 거의 그대로이다. `nvidia-smi`의 GPU 사용률도 낮다. GPU가 계산하는 시간보다 CPU가 커널을 하나씩 큐에 넣는 시간이 더 길기 때문이다. 이 글에서는 그 launch 비용을 재고, CUDA Graph로 커널 수백 개를 launch 한 번에 넣어 step 시간을 0.58 ms로 줄이는 과정을 정리한다.

## 1. launch overhead 재현

[CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})에서 본 것처럼 PyTorch의 CUDA 연산은 커널을 큐에 넣고 바로 돌아온다. 커널이 크면 CPU가 다음 커널을 넣는 시간은 GPU 실행 뒤에 숨는다. 커널이 작으면 반대가 된다. GPU는 커널을 금방 끝내고 CPU가 다음 커널을 넣어 줄 때까지 기다린다. 이 상태를 **CPU launch bound**라고 부른다.

원소별 연산 `x * 1.0001 + 0.0001`을 100번 반복해 커널 200개를 만들었다. 원소 수를 바꿔 가며 eager 실행과 CUDA Graph replay를 번갈아 40번씩 재고 중앙값을 적었다. 이 글의 측정은 모두 Windows 11, RTX 3060 12GB, PyTorch 2.11.0(CUDA 12.8), float32에서 했다. "CPU" 열은 함수를 부르고 돌아오기까지 걸린 CPU 시간이고, 바깥 숫자는 `torch.cuda.synchronize()`까지 포함한 전체 시간이다.

```python
# e1_launch_overhead.py (그래프 캡처 부분은 3장에서 설명한다)
N = 100                      # 반복 1번에 커널 2개(mul, add) -> 커널 200개
def many_small_ops(x):
    for _ in range(N):
        x = x * 1.0001 + 0.0001
    return x

def wall_ms(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    t_cpu = time.perf_counter() - t0          # CPU가 함수에서 돌아오기까지
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3, t_cpu * 1e3

for numel in [256, 65_536, 1_048_576, 4_194_304]:
    x = torch.randn(numel, device="cuda")
    ...  # static_x 준비, 워밍업, 캡처 -> g, static_y
    for _ in range(40):                      # eager와 graph를 번갈아 실행
        a, b = wall_ms(lambda: many_small_ops(x)); e_tot.append(a); e_cpu.append(b)
        a, b = wall_ms(g.replay); g_tot.append(a); g_cpu.append(b)
    ...  # 중앙값 출력
```

```text
2.11.0+cu128 NVIDIA GeForce RTX 3060
numel=      256 eager   5.038 ms (CPU  4.962) | graph   0.306 ms (CPU  0.133) | x 16.5 | us/kernel eager  25.19 graph   1.53 | same=True
numel=   65,536 eager   4.566 ms (CPU  4.507) | graph   0.342 ms (CPU  0.124) | x 13.3 | us/kernel eager  22.83 graph   1.71 | same=True
numel=1,048,576 eager   6.334 ms (CPU  5.376) | graph   5.734 ms (CPU  0.141) | x  1.1 | us/kernel eager  31.67 graph  28.67 | same=True
numel=4,194,304 eager  22.812 ms (CPU  4.715) | graph  22.584 ms (CPU  0.162) | x  1.0 | us/kernel eager 114.06 graph 112.92 | same=True
```

출력에서 확인한 것은 세 가지이다.

- eager에서 CPU가 커널 200개를 넣는 데 4.5~5.4 ms가 걸렸다. 커널 하나에 약 23~27 µs 꼴이다. 이 시간에는 Python 인터프리터, dispatcher, 출력 텐서 할당, CUDA driver의 launch 호출이 모두 들어 있다. 원소 수와는 거의 관계가 없다.
- 원소 256개와 65,536개에서는 전체 시간이 CPU 시간과 같다. GPU 계산은 커널당 1.5~1.7 µs이므로, 전체 시간의 90% 넘게 GPU는 다음 커널을 기다렸다. CUDA Graph는 같은 일을 0.31~0.34 ms에 끝내 13~16배 빨랐다.
- 원소가 100만 개를 넘으면 커널 하나의 GPU 시간(28.7 µs, 113 µs)이 CPU launch 시간보다 길어진다. 이때는 launch가 GPU 실행 뒤에 숨으므로 CUDA Graph의 이득이 사라진다(1.0~1.1배).

replay의 CPU 시간은 원소 수와 관계없이 0.12~0.16 ms였다. 커널 200개를 넣는 데 CPU가 쓰는 시간이 약 35분의 1로 줄었다.

![커널 200개 실행 시간](/assets/img/posts/pytorch-cuda-graphs/launch-overhead.webp)
_그림 1. 커널이 작으면 eager 시간은 CPU의 launch 시간(점선)에 묶이고, CUDA Graph는 그 시간을 없앤다. 커널이 크면 두 방식의 시간이 같아진다. (출처: 직접 작성)_

## 2. CUDA Graph의 구조

CUDA Graph는 CUDA 10에서 들어온 기능이다. 커널 launch, 메모리 복사, 스트림 사이 의존성을 그래프 하나로 기록해 두고 그래프 전체를 launch 한 번으로 실행한다. NVIDIA는 이 기능을 짧은 커널이 많은 작업에서 CPU launch 비용과 커널 사이 빈틈을 줄이는 방법으로 소개한다(CUDA Programming Guide, CUDA Graphs 절).

PyTorch는 stream capture 방식을 쓴다. CUDA Graph를 만드는 과정은 다음과 같다.

1. **capture**: `cudaStreamBeginCapture`를 부른 스트림에 들어온 작업은 실행되지 않고 그래프(`cudaGraph_t`)의 노드로 기록된다. 커널 이름, launch 설정, 인자로 넘긴 포인터 값이 그대로 저장된다.
2. **instantiate**: 기록한 그래프를 검사하고 실행 가능한 형태(`cudaGraphExec_t`)로 만든다. 비용이 큰 단계라 한 번만 한다.
3. **replay**: `cudaGraphLaunch` 한 번으로 그래프의 모든 노드를 실행한다.

PyTorch의 `torch.cuda.CUDAGraph`가 이 세 단계를 감싼다. `torch/cuda/graphs.py`의 `CUDAGraph`는 C++ 클래스 `at::cuda::CUDAGraph`(`aten/src/ATen/cuda/CUDAGraph.cpp`)를 상속하고, `capture_begin`, `capture_end`, `replay`를 노출한다. 독스트링에 따르면 기본값 `keep_graph=False`에서는 `capture_end` 안에서 instantiate까지 끝내고 `cudaGraph_t`는 버린다.

![eager와 CUDA Graph의 launch 타임라인](/assets/img/posts/pytorch-cuda-graphs/timeline.webp)
_그림 2. eager에서는 커널마다 CPU launch가 앞서고 그 사이에 GPU가 쉰다. CUDA Graph는 replay() 한 번으로 커널 묶음을 넣는다. (출처: 직접 작성)_

capture는 커널을 실행하지 않고 포인터 값을 기록하므로, replay는 캡처 때와 같은 주소에서 같은 연산을 다시 한다. 여기서 CUDA Graph의 성질 세 가지가 나온다.

- 입력은 캡처 때 쓴 텐서의 메모리에 있어야 한다. 새 데이터는 그 텐서에 `copy_`로 넣는다(정적 입력, static input).
- 출력도 캡처 때 할당된 주소에 쓰인다. replay할 때마다 같은 메모리를 덮어쓴다(정적 출력, static output).
- 캡처 중에 할당된 텐서의 주소는 replay 내내 유효해야 한다. PyTorch는 캡처 중 할당을 그래프 전용 메모리 풀(private memory pool)에서 받고, 그래프가 살아 있는 동안 이 풀을 다른 할당에 내주지 않는다.

`torch.cuda.graph`의 `__enter__`를 보면 캡처 전에 하는 일을 알 수 있다. `torch.cuda.synchronize()`로 앞선 작업을 끝내고, `torch.cuda.empty_cache()`로 캐시를 비운 뒤, 사이드 스트림으로 바꿔 `capture_begin(pool=..., capture_error_mode=...)`을 부른다. 기본 스트림(legacy default stream)은 캡처할 수 없으므로 `graph`는 내부 사이드 스트림을 만들어 쓴다. 캐싱 할당기가 블록을 어떻게 나눠 주는지는 [CUDA 캐싱 할당기 글]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})에서 다뤘다.

![CUDA Graph 수명 주기](/assets/img/posts/pytorch-cuda-graphs/lifecycle.webp)
_그림 3. 워밍업 → capture → instantiate → replay. 캡처 중 할당은 그래프 전용 풀에서 받아 주소가 고정된다. (출처: PyTorch CUDA semantics 문서를 바탕으로 다시 그림)_

## 3. 기본 사용법: torch.cuda.graph

PyTorch 문서의 기본 패턴은 다음과 같다. 1장의 실험도 이 방식으로 캡처했다.

```python
static_x = x.clone()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):           # 사이드 스트림 워밍업
    for _ in range(3):
        many_small_ops(static_x)
torch.cuda.current_stream().wait_stream(s)

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_y = many_small_ops(static_x)

g.replay()                           # static_y에 결과가 쓰인다
```

캡처 전에 사이드 스트림에서 워밍업을 몇 번 돌리는 것은 처음 한 번만 일어나는 일을 캡처 밖으로 빼기 위해서이다. cuBLAS 핸들 생성, cuDNN benchmark, 옵티마이저 상태의 lazy 생성, 캐싱 할당기의 첫 `cudaMalloc`이 여기에 해당한다. `make_graphed_callables` 소스의 주석도 워밍업 목적을 "cudnn benchmarking and other lazy-initialization cuda work"를 캡처에서 빼는 것이라고 적는다.

### 정적 입력과 정적 출력

정적 입력을 잘못 다루면 어떻게 되는지, 정적 출력이 어떻게 덮어써지는지 확인했다(`e2_semantics.py`).

```python
def capture(fn, *static_inputs):
    ...  # 위 패턴: 사이드 스트림 워밍업 3회 후 torch.cuda.graph로 캡처
    return g, out

static_x = torch.zeros(4, device="cuda")
g, static_y = capture(lambda x: x * 2 + 1, static_x)
static_x.copy_(torch.tensor([1., 2., 3., 4.]))
g.replay(); print("copy_ 후 replay :", static_y.tolist())
new_x = torch.tensor([10., 20., 30., 40.], device="cuda")
static_x = new_x            # 이름만 바꿔 묶음 -> 그래프는 옛 주소를 읽는다
g.replay(); print("재할당 후 replay:", static_y.tolist())

sx = torch.tensor([1., 2., 3., 4.], device="cuda")
g, sy = capture(lambda x: x * 2 + 1, sx)
g.replay(); kept = sy                 # 참조만 보관
first = sy.clone()                    # 복사본 보관
sx.copy_(torch.tensor([100., 100., 100., 100.]))
g.replay()
print("참조로 보관:", kept.tolist(), "| clone 보관:", first.tolist(),
      "| 같은 주소:", kept.data_ptr() == sy.data_ptr())
```

```text
== [A] 정적 입력: 새 데이터는 copy_로 넣는다 ==
copy_ 후 replay : [3.0, 5.0, 7.0, 9.0]
재할당 후 replay: [3.0, 5.0, 7.0, 9.0]

== [B] 정적 출력: replay마다 같은 메모리를 덮어쓴다 ==
참조로 보관: [201.0, 201.0, 201.0, 201.0] | clone 보관: [3.0, 5.0, 7.0, 9.0] | 같은 주소: True
```

`static_x = new_x`는 Python 이름만 새 텐서에 묶는다. 그래프는 캡처 때 기록한 옛 주소를 읽으므로 결과가 바뀌지 않았고, 오류도 나지 않았다. 출력도 마찬가지이다. `kept`는 `sy`와 같은 메모리를 가리키므로 다음 replay의 결과(201)로 바뀌었다. 지난 결과를 남기려면 `clone()`해야 한다.

## 4. 캡처할 수 없는 것들

PyTorch CUDA semantics 문서는 캡처 가능한 코드의 조건을 "Constraints" 절에 모아 둔다. 요약하면 CPU와 동기화하지 않아야 하고, shape와 제어 흐름이 replay마다 같아야 하고, 캡처 중에 쓴 메모리 주소가 바뀌지 않아야 한다. 하나씩 재현했다.

### CPU 동기화

캡처 중인 스트림에서는 CPU가 GPU를 기다리는 동작이 금지된다. `.item()`, `print(tensor)`, `torch.cuda.synchronize()`, 출력 크기가 데이터에 달린 `torch.nonzero`를 캡처 안에서 불렀다. 캡처가 한 번 깨지면 그 프로세스의 CUDA 상태가 망가지므로 경우마다 새 프로세스로 실행했다(`e2c_sync_errors.py`).

```python
CASES = {
    ".item()": "y = x * (2 if x.sum().item() > 0 else 3)",
    "print(tensor)": "print(x)",
    "torch.cuda.synchronize()": "torch.cuda.synchronize()",
    "x.cpu()": "y = x.cpu()",
    "torch.nonzero(x)": "y = torch.nonzero(x)",
}
TEMPLATE = """
...
try:
    with torch.cuda.graph(g):
        {body}
except Exception as e:
    orig = e.__context__   # capture_end가 낸 예외가 원래 예외를 덮으므로 원인을 따로 본다
    ...
try:
    torch.ones(1, device="cuda") + 1; torch.cuda.synchronize(); print("  이후 CUDA 사용: 정상")
...
"""
```

```text
[.item()] 원인 : AcceleratorError: CUDA error: operation not permitted when stream is capturing
표면 : AcceleratorError: CUDA error: operation failed due to a previous error during capture
  이후 CUDA 사용: AcceleratorError CUDA error: operation failed due to a previous error during capture
[print(tensor)] 원인 : AcceleratorError: CUDA error: operation not permitted when stream is capturing
표면 : AcceleratorError: CUDA error: operation failed due to a previous error during capture
  이후 CUDA 사용: AcceleratorError CUDA error: operation failed due to a previous error during capture
[torch.cuda.synchronize()] 원인 : AcceleratorError: CUDA error: operation not permitted when stream is capturing
표면 : AcceleratorError: CUDA error: operation failed due to a previous error during capture
  이후 CUDA 사용: AcceleratorError CUDA error: operation failed due to a previous error during capture
[x.cpu()] 표면 : RuntimeError: Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned. Please use tensor.pi
  이후 CUDA 사용: 정상
[torch.nonzero(x)] 원인 : AcceleratorError: CUDA error: operation not permitted when stream is capturing
표면 : AcceleratorError: CUDA error: operation failed due to a previous error during capture
  이후 CUDA 사용: AcceleratorError CUDA error: operation failed due to a previous error during capture
```

두 가지를 알 수 있다.

첫째, 트레이스백 맨 아래에 찍히는 오류는 원인이 아니다. 동기화 호출이 `operation not permitted when stream is capturing`을 내면 `with` 블록을 빠져나가며 `capture_end`가 다시 예외를 낸다. Python은 뒤의 예외를 보여 주고 앞의 예외를 `__context__`에 둔다. 사용자 눈에 먼저 들어오는 메시지는 `operation failed due to a previous error during capture`이므로, 트레이스백 위쪽의 "During handling of the above exception" 앞부분을 읽어야 원인이 보인다.

둘째, 캡처가 깨지면 이후의 CUDA 호출도 같은 오류로 실패했다. 노트북에서 캡처를 시험하다 실패하면 커널을 다시 시작해야 한다. `x.cpu()`만 PyTorch가 복사 전에 먼저 검사해서 RuntimeError를 냈고, CUDA 상태도 멀쩡했다. 메시지대로 CPU 텐서가 pinned 메모리에 있으면 복사할 수 있다.

`.item()`은 로그 출력(`loss.item()`), gradient clipping의 norm 검사, 조기 종료 조건에 흔히 숨어 있다. 동기화 지점을 찾는 방법은 [CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})과 [프로파일링 도구 글]({% post_url 2025-03-27-python-profiling-tools %})에 정리했다.

### 데이터 의존 분기와 동적 shape

```python
def branchy(x):
    # 분기 조건을 CPU에서 미리 계산했다고 가정: 캡처 때 True
    return x * 10 if FLAG else x * -1
FLAG = True
sx = torch.ones(2, device="cuda")
g, sy = capture(branchy, sx)
FLAG = False
g.replay(); print("FLAG=False로 바꾼 뒤 replay:", sy.tolist(), "(여전히 x*10 경로)")
mask_sx = torch.tensor([1., -1.], device="cuda")
g2, sy2 = capture(lambda x: torch.where(x > 0, x * 10, x * -1), mask_sx)
mask_sx.copy_(torch.tensor([-5., 5.])); g2.replay()
print("torch.where로 바꾸면 GPU에서 분기:", sy2.tolist())

sx = torch.ones(4, device="cuda")
g, sy = capture(lambda x: x.sum(0, keepdim=True) * x, sx)
print("캡처 shape:", tuple(sx.shape), "출력 shape:", tuple(sy.shape))
try:
    sx.copy_(torch.ones(8, device="cuda"))
except Exception as e:
    print("길이 8 입력 copy_:", type(e).__name__, str(e).splitlines()[0][:90])
graphs = {}
for n in [4, 8, 16]:          # shape마다 그래프를 따로 만든다(버킷)
    xin = torch.ones(n, device="cuda")
    graphs[n] = (xin, *capture(lambda x: x.sum(0, keepdim=True) * x, xin))
print("shape별 그래프:", {n: tuple(v[2].shape) for n, v in graphs.items()})
```

```text
== [D] 데이터 의존 분기는 캡처 시점 값으로 굳는다 ==
FLAG=False로 바꾼 뒤 replay: [10.0, 10.0] (여전히 x*10 경로)
torch.where로 바꾸면 GPU에서 분기: [5.0, 50.0]

== [E] 동적 shape: 그래프는 캡처한 shape만 실행한다 ==
캡처 shape: (4,) 출력 shape: (4,)
길이 8 입력 copy_: RuntimeError The size of tensor a (4) must match the size of tensor b (8) at non-singleton dimension 0
shape별 그래프: {4: (4,), 8: (8,), 16: (16,)}
```

캡처는 Python 코드가 아니라 그 코드가 낸 커널 목록을 기록한다. 캡처 때 `if`가 고른 경로의 커널만 그래프에 들어가므로, 조건이 바뀌어도 replay는 같은 경로를 실행했다. 분기를 GPU 연산(`torch.where`, 마스크 곱)으로 바꾸면 두 경로를 모두 계산하고 결과를 고르므로 그래프 안에서 동작한다.

shape도 캡처 때 값으로 굳는다. 커널의 grid 크기와 포인터가 모두 고정되기 때문이다. 길이가 다른 입력은 정적 입력에 `copy_`할 수조차 없었다. 길이가 몇 가지로 정해져 있다면 shape마다 그래프를 하나씩 캡처하고 입력 길이에 맞는 그래프를 고른다. 가변 길이 입력은 가장 가까운 큰 버킷 크기로 padding해서 넣는다. LLM 추론 서버(vLLM 등)가 배치 크기 몇 가지로 그래프를 미리 캡처해 두는 것도 같은 방식이다. 그래프마다 전용 풀을 잡으므로 버킷 수만큼 메모리가 늘어난다. 여러 그래프가 `pool=`로 풀을 공유하면 이 비용을 줄일 수 있지만, 공유한 그래프들을 캡처한 순서대로 replay해야 안전하다(문서의 "Graph memory management" 절).

### 난수: Philox offset

dropout처럼 난수를 쓰는 커널을 캡처하면 replay마다 같은 마스크가 나오는지 확인했다.

```python
torch.manual_seed(0)
sx = torch.ones(8, device="cuda")
g, sy = capture(lambda x: torch.nn.functional.dropout(x, 0.5, training=True), sx)
masks = []
for _ in range(3):
    g.replay(); masks.append((sy > 0).int().tolist())
for m in masks: print("dropout mask:", m)
gen = torch.cuda.default_generators[0]
print("seed:", gen.initial_seed(), "| offset(캡처·replay 후):", gen.get_offset())
torch.manual_seed(0); g.replay(); a = sy.clone()
torch.manual_seed(0); g.replay(); b = sy.clone()
print("manual_seed(0) 후 replay 두 번 결과 같음:", torch.equal(a, b))
```

```text
== [F] 랜덤: replay마다 새 난수가 나오는가 ==
dropout mask: [0, 1, 0, 1, 1, 0, 1, 1]
dropout mask: [0, 0, 0, 0, 0, 1, 1, 0]
dropout mask: [1, 1, 0, 1, 0, 1, 1, 0]
seed: 0 | offset(캡처·replay 후): 24
manual_seed(0) 후 replay 두 번 결과 같음: True
```

replay마다 마스크가 달랐다. PyTorch의 CUDA 난수 생성기는 Philox 알고리즘을 쓰고, (seed, offset) 쌍으로 난수열의 위치를 정한다. 캡처된 커널에 offset이 상수로 굳어 있었다면 마스크가 매번 같았을 것이다. 출력에서 replay 뒤 offset이 24로 늘어 있으므로, replay할 때 PyTorch가 생성기의 offset을 진행시키고 그래프 안의 커널이 그 값을 읽는 것으로 해석할 수 있다. 문서에는 캡처 안의 난수 연산이 지원 대상으로 적혀 있다. `manual_seed(0)`로 생성기를 되돌리면 replay 결과도 재현되었다. 기본 생성기가 아닌 `torch.Generator`를 그래프 안에서 쓰려면 `CUDAGraph.register_generator_state(gen)`으로 등록해야 한다(`torch/_C/__init__.pyi`에 선언). 구현은 `aten/src/ATen/cuda/CUDAGeneratorImpl.cpp`와 `CUDAGraph.cpp`에 있다.

### 그 밖의 제약

문서에 적혀 있지만 이 글에서 따로 재현하지 않은 제약은 다음과 같다.

- 캡처 중 다른 스레드의 CUDA 작업: 기본 `capture_error_mode="global"`은 캡처 도중 다른 스레드가 `cudaMalloc` 같은 안전하지 않은 호출을 하면 오류를 낸다. `"thread_local"`, `"relaxed"`로 완화할 수 있지만 독스트링은 cudaStreamCaptureMode를 이해하지 못했다면 바꾸지 말라고 적는다.
- 그래프 밖에서 바꾼 CPU 쪽 상태(학습률 Python 변수, 스케줄러가 바꾼 float 값)는 replay에 반영되지 않는다. 바꿔야 하는 값은 GPU 텐서로 두고 그 값을 `copy_`나 `fill_`로 바꾼다. 옵티마이저의 `capturable=True`가 이 문제를 다룬다(5장).
- 그래프가 쓰는 텐서(파라미터 포함)를 교체하면 안 된다. `model.load_state_dict`는 제자리 복사이므로 괜찮지만, 파라미터 객체를 새로 만들면 그래프는 옛 메모리를 계속 쓴다.

## 5. 학습 스텝 전체 캡처

forward뿐 아니라 backward와 `optimizer.step()`까지 한 그래프에 넣을 수 있다. PyTorch 문서의 "Whole-network capture" 예제를 따라 8층 MLP(Linear-LayerNorm-GELU 반복, 폭 256)를 Adam으로 학습했다. 같은 초기값의 eager 모델과 20스텝 loss를 비교했다(`e3_train_capture.py`).

```python
model = make_mlp(W)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, capturable=True)  # 캡처하려면 capturable=True
static_x = torch.empty(B, W, device="cuda")
static_y = torch.empty(B, dtype=torch.long, device="cuda")

graph_losses = []
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):                 # 워밍업 3스텝(실제 학습 스텝으로 쓴다)
    for x, y in data[:3]:
        static_x.copy_(x); static_y.copy_(y)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(static_x), static_y); loss.backward(); opt.step()
        graph_losses.append(loss.item())
torch.cuda.current_stream().wait_stream(s)

g = torch.cuda.CUDAGraph()
opt.zero_grad(set_to_none=True)            # grad는 캡처 안에서 새로 할당된다(그래프 전용 풀)
with torch.cuda.graph(g):
    static_loss = loss_fn(model(static_x), static_y)
    static_loss.backward()
    opt.step()

for x, y in data[3:]:
    static_x.copy_(x); static_y.copy_(y)
    g.replay()
    graph_losses.append(static_loss.item())
```

```text
eager loss[:5] : [2.41974, 2.44209, 2.38267, 2.39808, 2.38662]
graph loss[:5] : [2.41974, 2.44209, 2.38267, 2.39808, 2.38662]
eager loss[-1] : 2.30003 | graph loss[-1]: 2.30003 | 20스텝 최대 차이: 0.00e+00
파라미터 최대 차이: 0.00e+00
학습 1스텝 (B=64, MLP 8층 폭 256, Adam): eager 4.394 ms | graph 0.555 ms | x7.9
```

20스텝의 loss와 최종 파라미터가 eager와 비트 단위로 같았다. 같은 커널을 같은 순서로 실행하므로 결과도 같다. 학습 1스텝 시간은 4.394 ms에서 0.555 ms로 7.9배 줄었다. 시간은 CUDA Event로 50번 잰 중앙값이다.

이 코드에서 짚을 점은 세 가지이다.

- `capturable=True`: 기본 Adam은 step 카운터를 CPU 텐서로 두고 bias correction을 CPU에서 계산한다. 이 값은 캡처 때 상수로 굳으므로 replay마다 step이 늘지 않는다. `capturable=True`는 step 카운터를 GPU 텐서로 두고 bias correction을 GPU에서 계산한다(`torch/optim/adam.py`의 "special device hosting for step" 주석: capturable과 fused가 둘 다 꺼져 있으면 step을 일부러 CPU에 둔다).
- `zero_grad(set_to_none=True)`를 캡처 직전에 부른다. 그러면 backward가 캡처 안에서 `.grad`를 새로 할당하고, 그 텐서는 그래프 전용 풀에 놓인다. replay마다 같은 `.grad` 메모리에 새 gradient가 덮어써지므로 그래프 안에서 `zero_grad`를 다시 부를 필요가 없다.
- loss를 로그로 남길 때만 `static_loss.item()`으로 동기화한다. 이 예제는 비교하려고 매 스텝 `.item()`을 불렀지만, 실제 학습에서는 몇 스텝마다 한 번 읽는다.

AMP의 `GradScaler`는 inf 검사 결과에 따라 step을 건너뛰는 CPU 쪽 분기가 있어 그대로는 전체 캡처가 어렵다. 이 내용은 [AMP 글]({% post_url 2026-01-13-pytorch-amp-gradscaler %})에서 다룬다.

### make_graphed_callables: 일부만 캡처

모델 일부에 동적 로직이 있어 전체를 캡처할 수 없으면 `torch.cuda.make_graphed_callables`로 캡처 가능한 부분만 그래프로 만든다. 소스(`torch/cuda/graphs.py`)를 보면 이 함수는 다음 순서로 동작한다.

1. 사이드 스트림에서 `num_warmup_iters`(기본 3)번 forward와 `torch.autograd.grad`를 돌린다.
2. callable마다 forward 그래프와 backward 그래프를 하나씩 캡처한다. 모두 같은 메모리 풀(`graph_pool_handle()`)을 쓰고, forward는 순서대로, backward는 역순으로 캡처한다.
3. 두 그래프를 `torch.autograd.Function`(내부 클래스 `Graphed`)으로 감싼다. `forward`는 입력 주소가 정적 입력과 다르면 `copy_`한 뒤 forward 그래프를 replay하고, `backward`는 backward 그래프를 replay한다.
4. `nn.Module`이면 `module.forward`를 `new_fwd`로 바꾼다. `new_fwd`는 모듈의 training 상태가 캡처 때와 같을 때만 그래프를 쓰고, 다르면 원래 forward를 부른다.

```python
body = make_mlp(W, depth=8)[:-1]          # 그래프로 만들 부분(8층)
head = nn.Linear(W, 10).cuda()            # eager로 남길 부분(동적 로직이 있다고 가정)
opt = torch.optim.SGD(list(body.parameters()) + list(head.parameters()), lr=0.1)
loss_fn = nn.CrossEntropyLoss()

sample = torch.randn(B, W, device="cuda", requires_grad=False)
gbody = torch.cuda.make_graphed_callables(body, (sample,))
print("type:", type(gbody).__name__, "| forward 교체:", gbody.forward.__name__)

x = torch.randn(B, W, device="cuda"); y = torch.randint(0, 10, (B,), device="cuda")
def step(m):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(head(m(x)), y); loss.backward(); opt.step()
    return loss
l = step(gbody); print("graphed step loss:", round(l.item(), 4))
# 새 텐서를 그대로 넘겨도 된다: 내부에서 정적 입력으로 copy 한다
print("다른 배치로 호출:", tuple(gbody(torch.randn(B, W, device="cuda")).shape))
try:
    gbody(torch.randn(2 * B, W, device="cuda"))
except Exception as e:
    print("배치 크기 바꾸면:", type(e).__name__, str(e).splitlines()[0][:100])
gbody.eval()
print("eval 모드에서는 원래 forward 사용:", tuple(gbody(torch.randn(3, W, device="cuda")).shape))
gbody.train()
...  # eager body_e와 번갈아 학습 1스텝 시간 측정
```

```text
type: Sequential | forward 교체: new_fwd
graphed step loss: 2.308
다른 배치로 호출: (64, 256)
배치 크기 바꾸면: RuntimeError The size of tensor a (64) must match the size of tensor b (128) at non-singleton dimension 0
eval 모드에서는 원래 forward 사용: (3, 256)
학습 1스텝 (body만 그래프, SGD): eager 3.655 ms | graphed callables 0.993 ms | x3.7
```

반환값은 원래의 `Sequential` 객체 그대로이고 `forward`만 바뀌었다. 새 텐서를 넘겨도 내부에서 정적 입력으로 복사하므로 `copy_`를 직접 부를 필요가 없다. 배치 크기는 캡처 때와 같아야 한다. eval 모드에서는 원래 forward로 돌아가므로 배치 3도 처리했다. 학습 1스텝은 3.7배 빨라졌다. head의 forward·backward와 SGD step은 여전히 eager로 launch되므로 전체 캡처(7.9배)보다 이득이 작다.

## 6. torch.compile의 reduce-overhead와 cudagraph trees

`torch.compile(mode="reduce-overhead")`는 Inductor가 만든 코드를 CUDA Graph로 감싼다. `torch/_inductor/__init__.py`의 `mode_options`에서 `"reduce-overhead"`는 `"triton.cudagraphs": True` 한 줄이다. `"max-autotune"`도 같은 옵션을 켠다. [torch.compile 내부 글]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 본 Dynamo → AOTAutograd → Inductor 파이프라인 끝에 CUDA Graph 단계가 붙는다.

이때 쓰는 구현이 **cudagraph trees**(`torch/_inductor/cudagraph_trees.py`)이다. 모듈 독스트링은 이 구조를 `make_graphed_callables`와 비슷한 안전장치로 소개한다. 여러 그래프가 메모리 풀 하나를 공유하고, graph break로 그래프가 여러 개로 나뉘어도 A → B, A → B'처럼 갈라지는 실행 경로를 트리로 관리한다. 함수 하나는 세 단계를 거친다(`ExecutionState`의 `WARMUP`, `RECORDING`, `EXECUTION`).

1. 첫 호출(warmup): 그래프 없이 실행해 lazy 초기화를 끝낸다.
2. 두 번째 호출(recording): CUDA Graph를 캡처한다.
3. 세 번째 호출부터(execution): replay한다.

### 측정: mode별 추론 시간

5장과 같은 MLP의 추론(`torch.no_grad()`)을 eager, 수동 CUDA Graph, `compile` 기본 mode, `reduce-overhead`로 비교했다(`e5_compile_modes.py`). 각각 10회 워밍업한 뒤 CUDA Event로 100번 재서 중앙값을 적었고, TF32 행렬곱을 켰다(`torch.set_float32_matmul_precision("high")`).

```text
B=   64 | eager 1.527 ms | manual graph 0.150 ms | compile default 1.225 ms | compile reduce-overhead 0.270 ms | 첫 3회 호출(컴파일 포함): {'default': '3.7s', 'reduce-overhead': '1.2s'}
B= 4096 | eager 1.640 ms | manual graph 1.315 ms | compile default 1.917 ms | compile reduce-overhead 1.200 ms | 첫 3회 호출(컴파일 포함): {'default': '2.5s', 'reduce-overhead': '1.5s'}
```

| 방식 | B=64 (ms) | B=4096 (ms) |
|---|---:|---:|
| eager | 1.527 | 1.640 |
| 수동 CUDA Graph | **0.150** | 1.315 |
| compile default | 1.225 | 1.917 |
| compile reduce-overhead | 0.270 | **1.200** |

배치 64에서 compile 기본 mode는 eager보다 20% 빨랐을 뿐이다. Inductor가 LayerNorm·GELU를 fusion해서 커널 수를 줄였지만, 남은 커널의 launch 비용과 Python 쪽 guard 검사가 여전히 시간 대부분을 차지한다. `reduce-overhead`는 0.270 ms로 eager의 5.7배 속도였다. 수동 그래프(0.150 ms)보다 느린 것은 호출마다 cudagraph trees가 입력 주소 검사, 정적 입력 복사, 출력 관리 같은 CPU 쪽 일을 하기 때문으로 보인다. 배치 4096에서는 GPU 계산이 커져 네 방식의 차이가 1.2~1.9 ms 범위로 좁혀졌다. 이 크기에서 compile 기본 mode가 eager보다 느렸던 원인은 따로 분석하지 않았다. "첫 3회 호출" 시간은 컴파일이 포함된 값이다. `reduce-overhead`는 같은 모델을 두 번째로 컴파일한 것이라 Inductor 캐시의 덕을 봤을 수 있으므로 두 mode의 컴파일 시간 비교로 읽으면 안 된다.

### 출력이 덮어써지는 문제

`reduce-overhead`에도 3장의 정적 출력 성질이 그대로 남는다. cudagraph trees는 이를 일부 감지해 준다(`e5b_trees_behavior.py`).

```python
def make_f():
    torch._dynamo.reset()
    @torch.compile(mode="reduce-overhead")
    def f(x):
        return (x * 2).sin() + 1
    return f
x = torch.randn(1024, device="cuda")

f = make_f()
a = f(x); b = f(x + 1)                       # (1) warmup 출력을 들고 recording
try:
    print("a.sum() =", a.sum().item())
except Exception as e:
    print(type(e).__name__ + ":", str(e)[:120], "...")

f = make_f()
for _ in range(3): f(x)                     # warmup -> record -> replay
ref_a = ((x * 2).sin() + 1).sum().item()     # eager 기준값
ref_b = (((x + 1) * 2).sin() + 1).sum().item()
a = f(x); b = f(x + 1)                       # (2) replay 단계
print(f"eager 기준 a={ref_a:.4f}, b={ref_b:.4f}")
print(f"보관한 a.sum()={a.sum().item():.4f} | b.sum()={b.sum().item():.4f} | 같은 주소: {a.data_ptr() == b.data_ptr()}")

torch.compiler.cudagraph_mark_step_begin(); a = f(x).clone()   # (3)
torch.compiler.cudagraph_mark_step_begin(); b = f(x + 1)
print(f"clone한 a.sum()={a.sum().item():.4f} | b.sum()={b.sum().item():.4f}")
```

```text
== (1) 1번째 호출(warmup) 출력을 들고 2번째 호출(record) ==
RuntimeError: Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run. Stack trace: File "D:\pytorc ...
== (2) replay 단계: 이전 출력이 조용히 덮어써진다 ==
eager 기준 a=984.5658, b=1180.2607
보관한 a.sum()=1180.2607 | b.sum()=1180.2607 | 같은 주소: True
== (3) clone 또는 mark_step_begin ==
clone한 a.sum()=984.5658 | b.sum()=1180.2607
```

(1)에서는 warmup 출력을 들고 다음 호출을 하자 명시적인 RuntimeError가 났다. (2)의 replay 단계에서는 오류 없이 `a`가 `b`의 값(1180.2607)으로 바뀌었다. `a`와 `b`의 주소가 같았다.

소스를 보면 두 경우가 갈리는 이유가 나온다. `CUDAGraphTreeManager._run`은 recording이나 warmup 상태에서 새 호출이 오면 `try_end_curr_recording`·`try_end_curr_warmup`을 부른다. 이 함수들은 `dealloc_current_path_weakrefs`로 이전 출력 텐서의 storage에 접근 오류 메시지를 심는다(`torch._C._set_storage_access_error_msg`). execution 상태에서 부르는 `try_end_curr_execution`은 경로 상태만 비우고 이 작업을 하지 않는다. 그래서 PyTorch 2.11에서는 replay 단계의 덮어쓰기가 오류 없이 지나간다. 이전 호출의 출력을 계속 쓸 거라면 (3)처럼 `clone()`한다. 한 iteration 안에서 같은 함수를 여러 번 부르면 `torch.compiler.cudagraph_mark_step_begin()`으로 iteration 경계를 직접 알린다.

### cudagraph를 건너뛰는 경우

`reduce-overhead`는 캡처할 수 없는 그래프를 만나면 오류 대신 CUDA Graph 없이 실행한다. 이유는 `torch._inductor.cudagraph_utils`의 `log_cudagraph_skip_and_bump_counter`가 경고 로그로 남기고, `counters["inductor"]["cudagraph_skips"]`를 하나 올린다.

```python
try_case("일반 함수", lambda x: x * 2 + 1, torch.randn(8, device="cuda"))
try_case("입력을 제자리 수정", lambda x: x.add_(1), torch.randn(8, device="cuda"))
try_case("CPU 연산 포함", lambda x, y: (x * 2, y * 2), torch.randn(8, device="cuda"), torch.randn(8))
```

```text
[일반 함수] cudagraph_skips=0 | 로그 없음
[입력을 제자리 수정] cudagraph_skips=1 | skipping cudagraphs due to mutated inputs (1 instances). Found from : 
   File "D:\pytorch-blog-lab\
[CPU 연산 포함] cudagraph_skips=0 | 로그 없음
```

입력을 제자리에서 바꾸는 함수는 `skipping cudagraphs due to mutated inputs` 경고와 함께 건너뛰었다. CPU 연산이 섞인 함수는 건너뛰지 않았다. PyTorch 2.11의 Inductor는 `graph_partition`이 기본으로 켜져 있어(`torch/_inductor/config.py`) CPU 연산을 그래프 밖 partition으로 떼어 내는 것으로 보인다. 건너뛰기는 성능만 떨어뜨리고 결과는 맞으므로 알아채기 어렵다. 속도가 기대만큼 나오지 않으면 `cudagraph_skips` 카운터나 `TORCH_LOGS="cudagraphs"` 로그를 먼저 본다. 공식 문서 "CUDAGraph Trees"는 dynamic shape 그래프가 shape마다 새로 기록되는 점과 `cudagraph_skip_dynamic_graphs`, `cudagraph_capture_sizes` 같은 설정도 설명한다(`torch/_inductor/config.py`의 `triton` 절).

## 7. 측정: 배치 크기별 효과

마지막으로 CUDA Graph의 효과가 언제 사라지는지 배치 크기를 바꿔 쟀다. 5장의 학습 스텝(MLP 8층 폭 256, Adam `capturable=True`, TF32)을 배치 1부터 32768까지 eager와 전체 캡처 그래프로 비교했다. 5회 워밍업한 뒤 eager와 graph를 번갈아 3라운드 쟀다. 라운드마다 CUDA Event로 30번 잰 중앙값을 구하고, 다시 그 중앙값을 적었다(`e6_batch_sweep.py`).

```text
B=     1 eager    5.534 ms | graph    0.474 ms | x11.67
B=     8 eager    5.768 ms | graph    0.544 ms | x10.61
B=    32 eager    6.840 ms | graph    0.579 ms | x11.82
B=   128 eager    6.651 ms | graph    0.650 ms | x10.24
B=   512 eager    6.129 ms | graph    0.911 ms | x 6.73
B=  2048 eager    6.277 ms | graph    2.463 ms | x 2.55
B=  8192 eager   10.024 ms | graph    8.889 ms | x 1.13
B= 32768 eager   26.919 ms | graph   25.647 ms | x 1.05
```

| 배치 | eager (ms) | CUDA Graph (ms) | 배수 |
|---:|---:|---:|---:|
| 1 | 5.534 | 0.474 | 11.67 |
| 32 | 6.840 | 0.579 | **11.82** |
| 128 | 6.651 | 0.650 | 10.24 |
| 512 | 6.129 | 0.911 | 6.73 |
| 2048 | 6.277 | 2.463 | 2.55 |
| 8192 | 10.024 | 8.889 | 1.13 |
| 32768 | 26.919 | 25.647 | 1.05 |

![배치 크기별 학습 1스텝 시간](/assets/img/posts/pytorch-cuda-graphs/batch-sweep.webp)
_그림 4. eager 시간은 배치 2048까지 5.5~6.8 ms로 평평하다. CPU launch가 병목이기 때문이다. CUDA Graph 시간은 배치에 따라 GPU 계산만큼 늘고, 배치 8192부터 두 선이 만난다. (출처: 직접 작성)_

eager 시간은 배치 1부터 2048까지 5.5~6.8 ms로 거의 평평했다. 이 구간의 step 시간은 GPU 계산량이 아니라 커널 수가 정한다. CUDA Graph 시간은 배치 1에서 0.474 ms로 시작해 배치에 따라 늘었다. 이 값이 이 모델의 실제 GPU 계산 시간에 가깝다. 배치 512까지는 GPU 계산이 1 ms 아래라 많게는 10배가 넘는 이득이 났다. 배치 2048에서는 GPU 계산(2.5 ms)이 CPU launch 시간(약 6 ms)의 40% 수준이 되어 이득이 2.55배로 줄었다. 배치 8192부터는 GPU 계산이 CPU launch보다 길어져 launch가 GPU 실행 뒤에 숨고, 이득이 사라졌다(1.05~1.13배).

eager 시간은 실행마다 흔들렸다. 같은 배치 64 학습 스텝이 5장에서는 4.394 ms였는데, 이 실험의 배치 32·128은 6.6~6.8 ms였다. CPU launch bound 구간의 eager 시간은 CPU 부하에 민감하다. 이 환경에서는 다른 프로세스가 CPU를 같이 쓰고 있었다. graph 시간은 실행 사이에 거의 차이가 없었다. 이 측정은 MLP 하나로 한 것이고, 그래프 이득이 사라지는 배치 크기는 모델의 커널 수와 커널 크기에 따라 달라진다.

## 8. 함정과 체크리스트

캡처 전 확인할 것:

- 프로파일러로 CPU launch bound인지 먼저 확인한다. GPU 타임라인에 커널 사이 빈틈이 많고, step 시간이 배치 크기에 거의 반응하지 않으면 CUDA Graph 후보이다. 큰 배치의 GPU bound 학습에서는 7장처럼 이득이 없다. 프로파일러 사용법은 [PyTorch Profiler·Nsight Systems 글]({% post_url 2026-02-17-pytorch-profiler-nsight %})에서 다룬다.
- 캡처 구간에서 `.item()`, `print(tensor)`, `.cpu()`, `torch.nonzero`, 불리언 마스크 인덱싱처럼 CPU와 동기화하거나 출력 shape가 데이터에 달린 연산을 없앤다.
- 데이터 의존 Python 분기를 `torch.where`나 마스크 연산으로 바꾼다.
- 입력 shape를 고정한다. 가변 길이는 버킷별 그래프와 padding으로 처리한다.
- 옵티마이저는 `capturable=True`로 만든다. 학습률을 바꾸려면 텐서 학습률과 제자리 갱신을 쓴다.
- 사이드 스트림에서 워밍업한 뒤 캡처한다. DDP는 `make_graphed_callables` 독스트링에 따르면 워밍업 11회가 필요하다.

실행 중 확인할 것:

- 새 입력은 `static_input.copy_(new)`로 넣는다. `static_input = new`는 오류 없이 무시된다.
- 정적 출력을 다음 replay 뒤에도 쓸 거라면 `clone()`한다. `reduce-overhead`의 replay 단계에서도 같은 일이 오류 없이 일어난다.
- 캡처가 실패하면 트레이스백의 첫 예외를 본다. 그 프로세스의 CUDA 상태는 망가졌으므로 새로 시작한다.
- `reduce-overhead`가 기대만큼 빠르지 않으면 `cudagraph_skips` 카운터와 `skipping cudagraphs due to ...` 경고를 확인한다.
- 그래프마다 전용 메모리 풀이 잡힌다. shape 버킷이 많으면 메모리가 늘어나므로 `pool=`로 공유하거나 버킷 수를 줄인다.

## 9. 정리

- 작은 커널 하나를 eager로 launch하는 CPU 비용은 이 환경에서 약 23~27 µs였다. 커널의 GPU 시간이 이보다 짧으면 GPU는 대부분의 시간을 기다린다.
- CUDA Graph는 커널 목록과 포인터를 기록해 두고 launch 한 번으로 다시 실행한다. 이 덕분에 커널 200개의 CPU 비용이 약 5 ms에서 0.12~0.16 ms로 줄었다. 대가는 정적 입력·출력, 고정 shape, 동기화 금지라는 제약이다.
- 학습 스텝 전체(forward·backward·Adam)를 캡처하면 결과는 eager와 비트 단위로 같았고, 배치 128 이하에서 7.9~11.8배 빨랐다. 배치 8192를 넘으면 이득이 1.1배 아래로 사라졌다.
- `torch.compile(mode="reduce-overhead")`는 cudagraph trees로 같은 일을 자동으로 한다. 캡처할 수 없는 그래프는 조용히 건너뛰고, replay 단계의 출력 덮어쓰기도 오류 없이 지나가므로 카운터와 `clone()`을 챙긴다.

다음 글 [FlashAttention 원리와 SDPA 백엔드]({% post_url 2026-02-08-pytorch-flashattention-sdpa %})에서는 커널 수가 아니라 메모리 왕복을 줄이는 최적화를 다룬다.

## 참고 자료

- PyTorch 문서, CUDA semantics: CUDA Graphs. <https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs>
- PyTorch 문서, `torch.cuda.make_graphed_callables`. <https://docs.pytorch.org/docs/stable/generated/torch.cuda.make_graphed_callables.html>
- PyTorch 문서, CUDAGraph Trees. <https://docs.pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html>
- PyTorch 문서, `torch.compile`. <https://docs.pytorch.org/docs/stable/generated/torch.compile.html>
- PyTorch 블로그, Accelerating PyTorch with CUDA Graphs (2021). <https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/>
- NVIDIA, CUDA C++ Programming Guide: CUDA Graphs. <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs>
- NVIDIA, CUDA Runtime API: cudaStreamCaptureMode. <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html>
- PyTorch 소스: `torch/cuda/graphs.py` (`CUDAGraph`, `graph`, `make_graphed_callables`). <https://github.com/pytorch/pytorch/blob/main/torch/cuda/graphs.py>
- PyTorch 소스: `aten/src/ATen/cuda/CUDAGraph.cpp`, `aten/src/ATen/cuda/CUDAGeneratorImpl.cpp`. <https://github.com/pytorch/pytorch/tree/main/aten/src/ATen/cuda>
- PyTorch 소스: `torch/_inductor/cudagraph_trees.py`, `torch/_inductor/cudagraph_utils.py`. <https://github.com/pytorch/pytorch/tree/main/torch/_inductor>
- PyTorch 소스: `torch/optim/adam.py` (`capturable`). <https://github.com/pytorch/pytorch/blob/main/torch/optim/adam.py>
