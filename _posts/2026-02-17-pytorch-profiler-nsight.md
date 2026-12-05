---
title: "[PyTorch] PyTorch Profiler와 Nsight Systems: GPU 병목 찾기"
date: 2026-02-17 21:52:00 +0900
last_modified_at: 2026-05-03 20:59:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, profiler, cuda, nsight-systems, nvtx, performance, torch-compile, dataloader]
description: "torch.profiler의 schedule·key_averages·chrome trace로 GPU가 노는 구간을 찾고, 병목 3가지를 넣은 학습 루프를 한 단계씩 고쳐 step 시간을 135ms에서 34.5ms로 줄인다. Nsight Systems는 NVTX와 nsys 명령을 문서 기준으로 정리한다."
---

> - **먼저 읽을 글**: [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}), [파이썬 코드 프로파일링]({% post_url 2025-03-27-python-profiling-tools %})
> - **다루는 API**: `torch.profiler.profile`, `torch.profiler.schedule`, `record_function`, `key_averages`, `export_chrome_trace`, `torch.cuda.nvtx`, `torch.cuda.memory._record_memory_history`
{: .prompt-tip }

> `nvidia-smi`를 보면 GPU 사용률이 30~40%에서 오르내린다. 배치를 키워도, 모델을 바꿔도 비슷하다. GPU가 무언가를 기다리고 있다는 것은 알겠는데, 그 무언가가 DataLoader인지, 로그를 찍는 `.item()`인지, 수백 개의 작은 커널을 띄우는 CPU인지는 `nvidia-smi`로 구분할 수 없다. 이 글은 이 질문에 프로파일러 출력으로 답하는 과정을 다룬다.

## 1. GPU가 기다리는 이유: 병목 6가지

PyTorch 학습 step은 CPU와 GPU가 나눠서 실행한다. CPU의 파이썬 코드가 연산자를 호출하면 dispatcher를 거쳐 CUDA 커널이 GPU 큐(stream)에 들어가고, CPU는 커널이 끝나기를 기다리지 않고 다음 줄로 넘어간다. 이 비동기 구조는 [CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})에서 다뤘다. GPU가 쉬는 시간은 "큐가 비어 있는 시간"이고 큐가 비는 원인은 아래 6가지로 나눌 수 있다.

![병목 유형 6가지](/assets/img/posts/pytorch-profiler-nsight/bottleneck-types.webp)
_그림 1. GPU 학습에서 자주 만나는 병목 유형과 trace에서 보이는 모습, 주로 쓰는 처방이다. (출처: 직접 작성)_

- **데이터 로딩**: CPU가 다음 배치를 만드는 동안 큐에 넣을 일이 없다. trace에서 CPU 쪽 `enumerate(DataLoader)#...` 구간이 길고 그 아래 GPU 줄이 비어 있다.
- **CPU launch bound**: 커널 하나하나는 짧은데 CPU가 커널을 띄우는 속도가 GPU의 실행 속도보다 느리다. GPU 줄에 촘촘한 틈이 생긴다.
- **동기화**: `.item()`, `print(tensor)`, `tensor.cpu()`, 불리언 마스크 인덱싱은 GPU가 끝날 때까지 CPU를 세운다. CPU가 서 있는 동안 다음 step의 커널이 큐에 쌓이지 않는다.
- **작은 커널 다수**: 원소별(elementwise) 연산을 따로따로 실행하면 커널 수가 많아지고, 같은 텐서를 메모리에서 여러 번 읽고 쓴다. launch bound와 대역폭 병목을 같이 만든다.
- **메모리 대역폭**: GPU는 바쁘지만 시간 대부분이 행렬곱이 아닌 원소별 커널에 쓰인다.
- **통신**: 분산 학습에서 all-reduce가 계산과 겹치지 않고 따로 시간을 쓴다. 이 글의 환경(GPU 1장)에서는 재현하지 않는다. [DDP 내부 글]({% post_url 2025-05-26-pytorch-ddp-internals %})에서 다룬다.

앞의 세 가지는 GPU 줄에 빈 곳이 생기는 병목이고, 뒤의 세 가지는 GPU가 바쁜데 일을 비효율적으로 하는 병목이다. 프로파일러는 둘을 구분하는 도구이다. 먼저 GPU 줄에 빈 곳이 있는지 보고, 있으면 그 시간에 CPU가 무엇을 하고 있었는지 본다.

## 2. torch.profiler 기본: schedule, record_function, key_averages

`torch.profiler`는 Kineto 라이브러리 위에서 CPU 연산자 호출과 CUPTI가 수집한 CUDA 커널·메모리 복사를 한 타임라인에 모은다. 구현은 `torch/profiler/profiler.py`의 `_KinetoProfile`과 `profile` 클래스이고, 실제 수집은 `torch.autograd.profiler.profile(use_kineto=True)`를 감싸서 한다(`_KinetoProfile.prepare_trace`).

학습 루프 전체를 기록하면 trace가 수백 MB로 커지고, 첫 몇 step에는 cuBLAS 초기화·캐싱 할당기 워밍업 같은 일회성 비용이 섞인다. 그래서 `schedule`로 기록할 step을 고른다. 아래는 MLP 하나를 10 step 돌리면서 프로파일러를 켠 최소 예이다.

```python
import torch, torch.nn as nn
from torch.profiler import profile, schedule, record_function, ProfilerActivity

model = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randn(256, 1024, device="cuda"); y = torch.randn(256, 1024, device="cuda")

def step():
    with record_function("forward"):
        loss = nn.functional.mse_loss(model(x), y)
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)

sched = schedule(skip_first=2, wait=1, warmup=2, active=3, repeat=1)
print([sched(s).name for s in range(10)])

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=sched,
    record_shapes=True,
    with_stack=True,
    on_trace_ready=lambda p: p.export_chrome_trace("out/basic_trace.json"),
) as prof:
    for _ in range(10):
        step()
        prof.step()          # step 경계를 프로파일러에 알린다

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8, max_name_column_width=42))
```

```text
['NONE', 'NONE', 'NONE', 'WARMUP', 'WARMUP', 'RECORD', 'RECORD', 'RECORD_AND_SAVE', 'NONE', 'NONE']
```

`schedule`이 돌려주는 함수는 step 번호를 받아 `ProfilerAction`을 돌려준다. `torch/profiler/profiler.py`의 `schedule_fn`을 보면 동작이 그대로 드러난다. 처음 `skip_first` step은 `NONE`이다. 이후 `wait + warmup + active` 길이의 주기 안에서 `wait` 구간은 `NONE`, `warmup` 구간은 `WARMUP`, 나머지는 `RECORD`이며 주기의 마지막 step만 `RECORD_AND_SAVE`이다. `RECORD_AND_SAVE`가 끝날 때 `on_trace_ready` 콜백이 불린다. `repeat=1`이면 주기를 한 번만 돌고 그 뒤는 다시 `NONE`이다. warmup 구간은 수집을 켜 두되 결과를 버리는 구간으로, 프로파일러 자체의 시작 비용이 기록에 섞이지 않게 한다. `warmup=0`이면 "Profiler won't be using warmup, this can skew profiler results" 경고가 뜬다.

`prof.step()`을 빼먹으면 schedule이 step 0에 머물러 아무것도 기록하지 않는다. 기록된 각 step은 `ProfilerStep#N`이라는 구간으로 trace에 남는다.

### key_averages 표 읽기

```text
------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                      Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                             ProfilerStep*         0.67%     268.900us        84.02%      33.647ms      11.216ms       0.000us         0.00%       8.223ms       2.741ms             3  
                 Optimizer.step#AdamW.step         0.00%       0.000us         0.00%       0.000us       0.000us       6.314ms        35.13%       6.314ms       2.105ms             3  
                                 optimizer         0.69%     276.200us         7.72%       3.091ms       1.030ms       0.000us         0.00%       6.272ms       2.091ms             3  
                 Optimizer.step#AdamW.step         4.48%       1.792ms         6.78%       2.715ms     904.867us       0.000us         0.00%       6.272ms       2.091ms             3  
autograd::engine::evaluate_function: Ad...         0.35%     141.900us         2.99%       1.198ms     199.617us       0.000us         0.00%       3.156ms     526.082us             6  
                            AddmmBackward0         0.22%      89.400us         2.07%     827.900us     137.983us       0.000us         0.00%       3.074ms     512.264us             6  
                                  aten::mm         0.86%     345.600us         1.50%     599.500us      66.611us       3.074ms        17.10%       3.074ms     341.509us             9  
                    ampere_sgemm_128x64_nt         0.00%       0.000us         0.00%       0.000us       0.000us       3.032ms        16.87%       3.032ms     336.908us             9  
------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 40.045ms
Self CUDA time total: 17.975ms
```

표의 열은 두 갈래이다.

- `Self CPU`는 그 이름의 구간 안에서 자식 연산자를 뺀 순수 CPU 시간이고, `CPU total`은 자식을 포함한 시간이다. `ProfilerStep*`의 `CPU total`은 기록한 step 전체의 CPU 시간 합이다.
- `Self CUDA`·`CUDA total`은 그 연산자가 띄운 GPU 커널의 실행 시간이다. 커널 이름(`ampere_sgemm_128x64_nt` 등)으로 된 행은 GPU 쪽 이벤트라서 CPU 열이 0이다.

`Optimizer.step#AdamW.step`이 두 번 나오는 것은 같은 구간이 CPU 쪽 `user_annotation`과 GPU 쪽 `gpu_user_annotation`으로 따로 기록되기 때문이다. `record_function`으로 이름 붙인 구간(`forward`, `backward`, `optimizer`)도 같다. GPU 쪽 행은 그 구간의 CPU 코드가 띄운 커널이 GPU에서 실제로 실행된 범위를 보여 준다. 위 표에서 `optimizer` 구간은 CPU에서 `CPU total` 기준으로 step당 약 1.0ms를 쓰지만, 그 구간이 띄운 커널은 GPU에서 step당 약 2.1ms를 쓴다. 표에서 AdamW 행의 `Self CUDA %`는 35%이다. 다만 분모에 warmup step의 커널도 들어 있어, 기록한 step만 보면 비중은 이보다 크다. `ProfilerStep*`의 CPU 시간(step당 11.2ms)이 GPU 시간(step당 2.7ms)보다 훨씬 큰 것은 이 예가 작은 데다, `with_stack=True`가 파이썬 함수 호출까지 기록해 CPU 쪽 오버헤드를 키우기 때문으로 보인다. 이 trace에는 `python_function` 이벤트가 1345개 들어 있었다.

정렬 기준(`sort_by`)은 질문에 맞춰 고른다. GPU에서 오래 걸리는 연산을 찾으려면 `self_cuda_time_total`, CPU에서 오래 걸리는 파이썬 코드를 찾으려면 `self_cpu_time_total`, 메모리를 많이 잡는 연산을 찾으려면 `self_cuda_memory_usage`(`profile_memory=True`일 때)를 쓴다.

### record_shapes와 with_stack

같은 연산자라도 입력 크기마다 비용이 다르다. `record_shapes=True`로 기록하고 `key_averages(group_by_input_shape=True)`로 묶으면 크기별로 행이 나뉜다. `with_stack=True`는 연산자를 호출한 파이썬 파일과 줄 번호를 남기고, `group_by_stack_n=N`은 호출 스택 위 N단계가 같은 것끼리 묶는다. 같은 MLP를 1 step 기록해 행렬곱 연산자의 묶음 결과만 꺼냈다(`exp1b_shapes.py`, 시간 열은 뺐다).

```python
for e in prof.key_averages(group_by_input_shape=True):
    if e.key in ("aten::addmm", "aten::mm"):
        print(f"{e.key:12s} calls={e.count}  shapes={e.input_shapes}")
for e in prof.key_averages(group_by_stack_n=3):
    if e.key == "aten::addmm":
        print(f"{e.key} calls={e.count}")
        for fr in e.stack:
            print("   ", fr)
ev = next(e for e in prof.events() if e.name == "aten::addmm")
print("stack frames:", len(ev.stack))
```

```text
== group_by_input_shape: aten::addmm / aten::mm
aten::addmm  calls=1  shapes=[[4096], [256, 1024], [1024, 4096], [], []]
aten::addmm  calls=1  shapes=[[1024], [256, 4096], [4096, 1024], [], []]
aten::mm     calls=1  shapes=[[256, 1024], [1024, 4096]]
aten::mm     calls=1  shapes=[[1024, 256], [256, 4096]]
aten::mm     calls=1  shapes=[[4096, 256], [256, 1024]]
== group_by_stack_n=3: aten::addmm
aten::addmm calls=2
== events(): aten::addmm 첫 호출의 stack
stack frames: 0
```

forward의 `aten::addmm` 두 번은 입력 크기가 달라 두 행으로 나뉘었다. backward의 `aten::mm` 세 번은 각각 입력 기울기와 가중치 기울기 계산이다. 첫 층의 입력 기울기는 필요 없어서 계산하지 않으므로 네 번이 아니라 세 번이다.

`group_by_stack_n=3`은 이 환경(PyTorch 2.11, Windows)에서 행을 나누지 못했다. 연산자 이벤트의 `stack`이 비어 있었다. `stack`은 C++ 쪽 `kineto_event.stack()`에서 채워진다(`torch/autograd/profiler.py`). 대신 파이썬 호출 정보는 chrome trace에 `python_function` 이벤트(`exp1_basic.py(12): step` 같은 이름)로 들어갔다. 어느 줄이 연산자를 불렀는지는 trace 타임라인에서 연산자 위에 쌓인 `python_function` 구간으로 확인한다. 4절의 TorchTidy도 이 이벤트로 소스 위치를 찾는다.

`schedule`의 `repeat`를 2 이상으로 두면 주기마다 결과를 새로 모은다. PyTorch 2.11에서는 "Profiler clears events at the end of each cycle" 경고가 뜨고, 앞 주기의 이벤트를 `key_averages`에 같이 남기려면 `acc_events=True`를 준다(`_KinetoProfile.__init__`의 인자).

## 3. chrome trace 읽기

`key_averages`는 합계이다. 시간 순서와 겹침은 사라진다. GPU가 언제 노는지 보려면 타임라인이 필요하다. `export_chrome_trace`가 쓰는 JSON은 Chrome Trace Event 형식이고, [Perfetto UI](https://ui.perfetto.dev)나 Chrome의 `chrome://tracing`에 끌어다 놓으면 열린다. TensorBoard 플러그인(`tensorboard_trace_handler`)도 같은 파일을 쓴다.

파일 안은 `traceEvents` 배열이다. 4절에서 기록할 원본 학습 루프의 trace(active 5 step)에서 `cat` 값을 세면 다음과 같다.

```python
import json, collections
ev = json.load(open("out/trace_A_baseline.json", encoding="utf-8"))["traceEvents"]
print(collections.Counter(e.get("cat") for e in ev))
```

```text
Counter({'cpu_op': 12015, 'ac2g': 6146, 'cuda_runtime': 3241, 'kernel': 2625, 'fwdbwd': 1920, 'gpu_memset': 260, 'user_annotation': 40, 'gpu_user_annotation': 20, 'gpu_memcpy': 15, None: 11, 'cuda_driver': 5, 'Trace': 1})
```

- `cpu_op`: aten 연산자 호출. CPU 스레드 줄에 그려진다.
- `cuda_runtime`: `cudaLaunchKernel`, `cudaMemcpyAsync`, `cudaStreamSynchronize` 같은 CUDA 런타임 API 호출이다.
- `kernel`, `gpu_memcpy`, `gpu_memset`: GPU에서 실제로 실행된 작업이다. GPU stream 줄에 그려진다.
- `ac2g`: CPU의 launch 호출과 그 커널을 잇는 화살표(flow event)이다. `fwdbwd`는 forward 연산과 그에 대응하는 backward 연산을 잇는다.
- `user_annotation`, `gpu_user_annotation`: `record_function`과 `ProfilerStep#N` 구간이다.

CPU 쪽 launch와 GPU 쪽 커널은 `correlation` 번호로 이어진다. 2절 trace에서 행렬곱 커널 하나를 골라 짝을 찾으면 다음과 같다.

```python
import json
d = json.load(open("out/basic_trace.json", encoding="utf-8"))
ev = d["traceEvents"]
rt = {e["args"]["correlation"]: e for e in ev
      if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
k = next(e for e in ev if e.get("cat") == "kernel" and "sgemm" in e["name"]
         and e["args"]["correlation"] in rt)
r = rt[k["args"]["correlation"]]
for e in (r, k):
    print(json.dumps({x: e.get(x) for x in ("ph", "cat", "name", "pid", "tid", "ts", "dur")}, ensure_ascii=False))
    print("   args:", json.dumps(e["args"], ensure_ascii=False)[:420])
print("launch->start delay us:", round(k["ts"] - r["ts"], 1))
```

```text
{"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 54684, "tid": 52460, "ts": 6811760558460.4, "dur": 13.9}
   args: {"External id": 7, "cbid": 211, "correlation": 674}
{"ph": "X", "cat": "kernel", "name": "ampere_sgemm_128x64_tn", "pid": 0, "tid": 7, "ts": 6811760563921.205, "dur": 306.398}
   args: {"External id": 7, "queued": 0, "device": 0, "context": 1, "stream": 7, "correlation": 674, "registers per thread": 122, "shared memory": 12800, "blocks per SM": 13.714286, "warps per SM": 54.857143, "grid": [32, 4, 3], "block": [128, 1, 1], "est. achieved occupancy %": 33}
launch->start delay us: 5460.8
```

`ts`와 `dur`의 단위는 마이크로초이다. `cudaLaunchKernel`은 CPU에서 13.9us 걸렸고, 커널은 그보다 5.5ms 뒤에 GPU에서 시작해 0.3ms 실행됐다. launch와 실행 사이의 5.5ms는 그 앞에 큐에 쌓인 커널이 GPU에서 처리되는 시간이다. CPU가 GPU보다 앞서 달리고 있다는 뜻이고, GPU가 쉬지 않는 이 상태가 정상이다. 반대로 launch 직후 커널이 바로 시작하고 커널 사이에 틈이 있으면 GPU가 CPU를 기다리는 상태이다. 커널 이벤트의 `args`에는 grid·block 크기, 스레드당 레지스터, 추정 occupancy도 들어 있다.

Perfetto 화면을 그대로 캡처하는 대신, 이 글은 trace JSON을 직접 읽어 필요한 줄만 다시 그린다. 구간 이벤트에서 `record_function` 구간(CPU 줄)과 `kernel`·`gpu_memcpy`·`gpu_memset`(GPU 줄)만 골라 `broken_barh`로 그린 것이 4절의 그림 2이다. GPU 바쁜 시간 비율은 기록한 step 범위 안의 GPU 작업 구간을 합집합으로 합친 길이를 step 범위 길이로 나눠 계산했다(`analyze.py`의 `union_len`).

## 4. 사례 실습: 병목 3개를 넣은 학습 루프

### 실험 코드

일부러 병목 세 가지를 넣은 학습 루프를 만들었다.

1. 데이터 로딩: uint8 이미지(3×72×72)를 CPU에서 무작위 crop(64×64)·좌우 반전·정규화하는 `Dataset`을 `num_workers=0`으로 읽는다.
2. 동기화: 매 step `loss.item()`으로 손실을 꺼내 더한다.
3. 작은 커널: LayerNorm과 tanh 근사 GELU를 원소별 연산 여러 개로 직접 쓴 블록 8개를 쌓는다.

```python
class AugImages(Dataset):
    """uint8 이미지를 CPU에서 crop·flip·정규화한다."""
    def __init__(self, n=4096, seed=0):
        rng = np.random.default_rng(seed)
        self.img = rng.integers(0, 256, size=(n, 3, 72, 72), dtype=np.uint8)
        self.lab = rng.integers(0, 10, size=n)
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
        self.std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

    def __len__(self):
        return 64 * len(self.img)   # 저장은 4096장, epoch는 64배로 길게

    def __getitem__(self, i):
        rng = np.random.default_rng(i)
        i = i % len(self.img)
        y0, x0 = rng.integers(0, 9, size=2)
        a = self.img[i, :, y0:y0 + 64, x0:x0 + 64].astype(np.float32) / 255.0
        if rng.random() < 0.5:
            a = a[:, :, ::-1]
        a = (a - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(a)), int(self.lab[i])


def my_layernorm(x, w, b, eps=1e-5):
    # 일부러 원소별 연산 여러 개로 쓴 LayerNorm
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdim=True)
    return xc * torch.rsqrt(var + eps) * w + b


def my_gelu(x):
    # tanh 근사 GELU를 원소별 연산으로 직접 쓴 것
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


class Block(nn.Module):          # d=1024, fc1: 1024→2048, fc2: 2048→1024
    def forward(self, x):
        return x + self.fc2(my_gelu(self.fc1(my_layernorm(x, self.w, self.b))))

# Net: Conv2d(3, 32, 8, stride=8) 패치 → Linear(2048, 1024) → Block×8 → Linear(1024, 10)
# (모듈 정의 일부 생략. 전체는 실험 폴더의 case.py)
```

학습 step에는 `record_function`으로 `data`, `fwd_bwd`, `opt`, `log` 네 구간 이름을 붙였다. 고친 판은 변형 이름과 설정만 바꾼다.

```python
VARIANTS = {
    # 이름: (num_workers, 매 step .item(), compile)
    "A_baseline":  (0, True, False),
    "B_workers":   (6, True, False),
    "C_noitem":    (6, False, False),
    "D_compile":   (6, False, True),
}

def train_steps(it, fwd, opt, per_step_item, n_steps, prof=None, log_every=20):
    # it: 학습 내내 하나만 쓰는 DataLoader iterator
    running = torch.zeros((), device="cuda")
    seen = 0
    for s in range(n_steps):
        with record_function("data"):
            xb, yb = next(it)
            xb = xb.cuda(non_blocking=True)
            yb = yb.cuda(non_blocking=True)
        with record_function("fwd_bwd"):
            loss = nn.functional.cross_entropy(fwd(xb), yb)
            loss.backward()
        with record_function("opt"):
            opt.step()
            opt.zero_grad(set_to_none=True)
        with record_function("log"):
            if per_step_item:
                seen += loss.item()          # 매 step 동기화
            else:
                running += loss.detach()     # GPU에 쌓아 두고
                if (s + 1) % log_every == 0:
                    seen += running.item()   # 20 step마다 한 번만 동기화
                    running.zero_()
        if prof is not None:
            prof.step()
    return seen
```

측정 조건은 다음과 같다. Windows 11, PyTorch 2.11.0(CUDA 12.8), RTX 3060 12GB에서 배치 512, FP32, AdamW(기본값인 foreach 구현)로 학습했다. 변형마다 워밍업 15 step(compile 포함) 뒤 60 step의 벽시계 시간을 `torch.cuda.synchronize()`로 감싸 재고 3번 반복해 중앙값을 쓴다. 이 측정 동안 프로파일러는 끈다. 그다음 `schedule(wait=1, warmup=3, active=5)`로 5 step을 따로 기록해 trace를 남긴다. 실행 스크립트는 `run_case.py`이고, A·B와 C·D를 프로세스 두 개로 나누고, GPU를 쓰는 다른 실험과 겹치지 않게 돌렸다.

```text
A_baseline   warmup    1.9s  step  135.20 ms  ['119.05', '135.20', '150.22']
B_workers    warmup    1.1s  step   48.05 ms  ['45.37', '48.05', '48.09']
C_noitem     warmup    1.8s  step   45.22 ms  ['45.60', '45.17', '45.22']
D_compile    warmup    3.1s  step   34.53 ms  ['34.53', '34.63', '33.94']
```

A의 세 반복이 119~150ms로 흩어진 것은 CPU에서 하는 데이터 전처리가 다른 프로세스의 CPU 사용에 영향을 받기 때문으로 보인다. GPU는 다른 실험과 겹치지 않게 했지만 CPU 16스레드는 다른 작업과 나눠 썼다. D의 워밍업 3.1s는 Inductor 캐시가 이미 있는 상태의 값이다(이 실험 전에 같은 모델을 여러 번 컴파일했다).

![변형 A~D의 trace 타임라인](/assets/img/posts/pytorch-profiler-nsight/timeline.webp)
_그림 2. 변형 A~D의 trace를 다시 그린 타임라인이다. 위 줄은 CPU의 record_function 구간, 아래 줄은 GPU 커널·복사이다. 빗금은 cudaStreamSynchronize이다. 네 그림의 가로축 축척이 같다. (출처: 직접 작성)_

### A 원본: GPU 34%, 데이터 대기와 동기화

원본의 `key_averages`를 `cpu_time_total`로 정렬한 표이다(active 5 step 합).

```text
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                          ProfilerStep*         0.10%     602.800us        85.97%     538.088ms     107.618ms       0.000us         0.00%     100.520ms      20.104ms             5  
                                                   data         0.08%     469.500us        47.58%     297.796ms      59.559ms       0.000us         0.00%       9.618ms       1.924ms             5  
enumerate(DataLoader)#_SingleProcessDataLoaderIter._...        42.28%     264.633ms        47.34%     296.301ms      59.260ms       0.000us         0.00%       0.000us       0.000us             5  
                                                fwd_bwd        23.22%     145.326ms        29.85%     186.814ms      37.363ms       0.000us         0.00%      44.479ms       8.896ms             5  
                                       cudaLaunchKernel         7.27%      45.481ms         7.27%      45.481ms      17.359us       0.000us         0.00%       0.000us       0.000us          2620  
                                             aten::item         0.12%     738.000us         6.69%      41.859ms      76.805us       0.000us         0.00%       7.039us       0.013us           545  
                                                    log         0.05%     293.800us         6.60%      41.322ms       8.264ms       0.000us         0.00%       7.039us       1.408us             5  
                              aten::_local_scalar_dense         0.05%     337.600us         6.57%      41.121ms      75.451us       7.039us         0.00%       7.039us       0.013us           545  
                                  cudaStreamSynchronize         6.48%      40.579ms         6.48%      40.579ms       8.116ms       0.000us         0.00%       0.000us       0.000us             5  
      autograd::engine::evaluate_function: MulBackward0         1.09%       6.825ms         5.89%      36.895ms     102.486us       0.000us         0.00%      26.091ms      72.475us           360  
                                              aten::mul         2.56%      16.018ms         5.43%      33.966ms      32.660us      27.542ms        14.99%      27.542ms      26.482us          1040  
    autograd::engine::evaluate_function: AddmmBackward0         0.32%       1.995ms         3.66%      22.926ms     254.736us       0.000us         0.00%      51.210ms     568.998us            90  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 625.875ms
Self CUDA time total: 183.783ms
```

읽는 순서는 이렇다.

- step 하나의 CPU 시간은 107.6ms(`ProfilerStep*`의 `CPU time avg`)이다. 그중 59.6ms가 `data` 구간이고, 거의 전부가 `enumerate(DataLoader)#_SingleProcessDataLoaderIter._next_data`의 Self CPU이다. 단일 프로세스 DataLoader가 메인 스레드에서 전처리를 하고 있다.
- `cudaStreamSynchronize`가 5번 호출됐고 한 번에 평균 8.1ms이다. step마다 한 번, `log` 구간의 `loss.item()`이다.
- `aten::item`은 545번(step당 109번) 불렸지만 동기화는 5번뿐이다. 나머지 104번은 AdamW의 foreach 구현이 CPU 텐서인 step 카운터를 `_get_value(step)`로 읽는 호출이다(`torch/optim/optimizer.py`의 `_get_value`가 `x.item()`을 부른다). 파라미터 텐서가 54개이고 bias correction 두 항에서 한 번씩 읽으니 step당 108번이다. 이 호출은 CPU 텐서라 동기화를 만들지 않는다. 동기화 여부는 `aten::item` 횟수가 아니라 `cudaStreamSynchronize` 횟수로 판단한다.
- GPU 커널 시간은 5 step에 183.8ms, step당 약 36.8ms이다. step 시간 107.6ms 중 GPU가 바쁜 비율은 34%이다.

그림 2의 A 줄을 보면 이 숫자가 그대로 보인다. 파란 `data` 구간 동안 GPU 줄이 비어 있고, 커널은 `fwd_bwd`가 시작해야 나온다. `log` 구간의 빗금(동기화) 동안 CPU는 GPU를 기다리고, 동기화가 끝난 뒤에는 다시 데이터를 만드느라 GPU가 논다. 데이터 로딩과 GPU 계산이 겹치지 않고 직렬로 이어진다.

PyTorch에는 trace에서 이런 패턴을 자동으로 찾는 `torch.profiler._pattern_matcher.report_all_anti_patterns`(TorchTidy)도 있다. 비공개 모듈이라 API가 바뀔 수 있다. 원본 루프를 `with_stack=True`로 2 step 기록하고 돌려 보면 다음과 같이 나온다(`exp4_tidy.py`).

```python
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             with_stack=True, record_shapes=True) as prof:
    it = iter(dl)   # __iter__ 호출이 trace에 들어가야 패턴이 잡힌다
    train_steps(it, fwd, opt, item, 2)
report_all_anti_patterns(prof, should_benchmark=False, print_enable=True)
```

```text
----------------------------------------TorchTidy Report----------------------------------------
Matched Events:
Detected DataLoader running with synchronized implementation. Please enable asynchronous dataloading by setting num_workers > 0 when initializing DataLoader.
[Source Code Location] case.py:95
Summary:
Synchronized DataLoader Pattern: 1 events matched.
----------------------------------------TorchTidy Report----------------------------------------
```

`SynchronizedDataLoaderPattern`은 `DataLoader.__iter__` → `_get_iterator` 아래에 `check_worker_number_rationality` 호출이 없으면 단일 프로세스 로더로 판정한다(`_pattern_matcher.py`의 `match`). 소스의 TODO 주석대로 그 로더가 실제 병목인지는 보지 않는다. 매 step `.item()`이나 원소별 연산 과다는 이 리포트가 잡지 못했다. 검사 항목이 정해진 몇 가지 패턴뿐이라 trace를 직접 읽는 일을 대신하지는 못한다.

### B: num_workers=6, GPU 81%

`num_workers=6`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=4`로 바꾸자 `data` 구간이 step당 0.54ms로, step 시간이 135.2ms에서 48.1ms로 줄었다. 워커 프로세스가 미리 만들어 둔 배치를 메인 프로세스는 큐에서 꺼내기만 한다. Windows는 `spawn` 시작 방식만 쓰므로 `Dataset` 객체가 워커마다 pickle로 전달되고, 학습 스크립트에 `if __name__ == "__main__":` 보호가 있어야 한다([멀티프로세싱 시작 방식 글]({% post_url 2025-03-06-python-multiprocessing-start-methods %})).

그림 2의 B 줄에서 GPU 줄은 거의 차 있지만 빗금 구간이 남아 있다. `cudaStreamSynchronize`는 여전히 step당 1번, 평균 8.0ms이다. 동기화가 일어나는 순간 GPU 큐에는 그 step의 커널만 남아 있고, 동기화가 풀린 뒤 CPU가 다음 step의 첫 커널을 띄울 때까지 GPU는 빈다. 그림의 GPU 줄에서 빗금이 끝나는 지점마다 보이는 좁은 틈이 그것이다.

### C: .item()을 20 step에 한 번, 이번에는 CPU가 따라오지 못한다

손실을 GPU 텐서에 더해 두고 20 step마다 한 번만 `.item()`을 부르면 `cudaStreamSynchronize`가 trace에서 사라진다. 벽시계 기준 step 시간은 48.1ms에서 45.2ms로 줄었다. 줄어든 폭(2.9ms)이 작은 이유는 B에서 이미 GPU가 81% 바빴기 때문이다.

그림 2의 C 줄은 다른 문제를 보여 준다. 동기화가 없어졌는데도 GPU 줄 중간에 큰 틈이 생겼고, CPU 줄의 `fwd_bwd` 구간이 B보다 길어졌다(step당 34.7ms → 53.1ms). 프로파일러가 켜진 상태에서는 연산자 호출마다 기록 비용이 붙어 CPU 쪽이 느려진다. step당 커널 525개를 띄우는 CPU 시간이 GPU의 실행 시간(B에서 step당 약 36ms)을 넘어서면 큐가 비고, GPU가 CPU를 기다린다. 이것이 CPU launch bound 상태이다. 프로파일러를 끈 벽시계 측정에서는 C가 B보다 빨랐으니 이 틈에는 프로파일러가 부풀린 부분이 섞여 있다. 그래도 "CPU 쪽 launch 시간이 GPU 시간과 비슷하다"는 신호로는 유효하다. 프로파일러 trace는 병목의 위치를 알려 주고, 개선 폭은 프로파일러를 끈 측정으로 확인해야 한다.

커널 크기를 보면 이유가 드러난다. 기록한 step 안에서 CPU가 launch한 커널을 `correlation`으로 짝지어 모으고, 행렬곱(이름에 `gemm`이 들어간 것)과 나머지로 나누면 다음과 같다(`kern_break.py`, step당 값).

```text
A_baseline  launches/step   525  kernel  34.79 ms/step  gemm  15.23  other  19.55  <10us   91  median  20.7us
B_workers   launches/step   525  kernel  36.00 ms/step  gemm  16.14  other  19.86  <10us   91  median  20.8us
C_noitem    launches/step   526  kernel  41.21 ms/step  gemm  18.04  other  23.17  <10us   92  median  20.8us
D_compile   launches/step   161  kernel  31.69 ms/step  gemm  19.23  other  12.46  <10us   48  median  34.0us
```

A~C에서 step당 커널 525개 중 행렬곱이 아닌 커널이 GPU 시간의 56%(A 기준 19.6ms)를 쓴다. 커널 실행 시간의 중앙값은 약 21us이고, 10us보다 짧은 커널이 91개이다. 같은 코드인 A·B·C의 커널 시간이 34.8~41.2ms로 흔들린다. 이 GPU는 화면 출력도 맡고 있고 실험 말고도 GPU를 쓴 작업이 있었을 수도 있어, 커널 시간 비교는 10~20% 오차를 감안하고 본다. 커널 수를 셀 때 GPU 쪽 `kernel` 이벤트를 시간 범위로 자르면 안 된다. 동기화가 없는 C·D에서는 CPU가 앞서 달려서, CPU 쪽 `ProfilerStep` 범위 안에 앞 step의 커널이 섞이고 뒤 step의 커널이 빠진다.

### D: torch.compile, launch 525번 → 161번

`torch.compile(model)`로 감싸면 Inductor가 LayerNorm·GELU를 이루는 원소별 연산을 Triton 커널 몇 개로 합친다(fusion). 컴파일 과정은 [torch.compile 내부 글]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 다룬다.

```text
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                          ProfilerStep*         0.24%     714.900us        43.95%     131.205ms      26.241ms       0.000us         0.00%     102.373ms      20.475ms             5  
                                  cudaDeviceSynchronize        37.33%     111.424ms        37.40%     111.644ms     111.644ms       0.000us         0.00%       0.000us       0.000us             1  
                                                fwd_bwd        22.88%      68.307ms        32.47%      96.935ms      19.387ms       0.000us         0.00%      38.299ms       7.660ms             5  
autograd::engine::evaluate_function: CompiledFunctio...         0.21%     617.200us        16.50%      49.248ms       9.850ms       0.000us         0.00%      65.935ms      13.187ms             5  
                               CompiledFunctionBackward         0.41%       1.216ms        16.29%      48.631ms       9.726ms       0.000us         0.00%      65.935ms      13.187ms             5  
## Call CompiledFxGraph f67tyxq6qdykvrulxtrge7sez4oq...         6.82%      20.359ms        15.88%      47.415ms       9.483ms       0.000us         0.00%      65.935ms      13.187ms             5  
                                                    opt         0.53%       1.596ms         9.81%      29.289ms       5.858ms       0.000us         0.00%      54.354ms      10.871ms             5  
                             Torch-Compiled Region: 0/0         0.52%       1.567ms         8.94%      26.681ms       5.336ms       0.000us         0.00%      38.241ms       7.648ms             5  
                                       CompiledFunction         0.51%       1.511ms         8.27%      24.692ms       4.939ms       0.000us         0.00%      38.241ms       7.648ms             5  
## Call CompiledFxGraph fkhp6epz5vxqwf3hcsytowijiaqi...         2.30%       6.863ms         7.77%      23.181ms       4.636ms       0.000us         0.00%      38.241ms       7.648ms             5  
                              Optimizer.step#AdamW.step         2.63%       7.852ms         6.18%      18.436ms       3.687ms       0.000us         0.00%      54.354ms      10.871ms             5  
                                               aten::mm         3.04%       9.064ms         5.93%      17.690ms      82.281us      75.986ms        32.00%      75.986ms     353.423us           215  
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 298.516ms
Self CUDA time total: 237.425ms
```

- `cudaDeviceSynchronize` 1번(111.6ms)은 `ProfilerStep` 바깥, 기록을 끝낼 때 불렸다. 동기화가 없는 D에서는 CPU가 GPU보다 몇 step 앞서 있어서, 기록을 마칠 때 큐에 남은 GPU 작업을 기다린 시간으로 보인다. 그래서 D의 `ProfilerStep` 평균(26.2ms)은 실제 step 시간보다 짧게 나온다.
- 표 위쪽은 `Torch-Compiled Region`, `CompiledFunction`, `## Call CompiledFxGraph ...` 같은 컴파일된 그래프 단위 행이 차지한다. 개별 aten 연산자 대신 그래프 하나가 한 행으로 잡힌다. 그래프 안의 커널을 보려면 trace를 연다.
- step당 launch 수가 525번에서 161번으로 줄었다. trace에서 `cudaLaunchKernel`은 step당 81번, `cuLaunchKernel`은 step당 80번이다. Inductor가 만든 Triton 커널은 런타임 API가 아니라 드라이버 API(`cuLaunchKernel`)로 띄워지므로 두 이름을 같이 세야 한다.
- 행렬곱이 아닌 커널 시간이 step당 19.6ms(A)에서 12.5ms로 줄었다. 원소별 연산을 합치면 중간 텐서를 메모리에 썼다가 다시 읽는 일이 줄어든다. 이 모델의 행렬곱은 FP32 `ampere_sgemm`이라 compile로는 빨라지지 않는다. D의 행렬곱 시간 19.2ms는 A·B의 15~16ms보다 크게 나왔다. compile 뒤 일부 행렬곱이 다른 커널(`ampere_sgemm_64x64_nt`)로 바뀐 영향과 측정 사이의 흔들림이 섞여 있어 이 실험만으로는 둘을 가르지 못했다.
- `fwd_bwd` 구간의 CPU 시간이 step당 19.4ms로 줄었고, GPU 바쁜 비율이 98%가 됐다. 벽시계 step 시간은 45.2ms에서 34.5ms로 줄었다.

![step 시간과 GPU 바쁜 비율](/assets/img/posts/pytorch-profiler-nsight/step-time.webp)
_그림 3. 변형별 step 시간 중앙값(막대, 프로파일러 끔)과 trace에서 계산한 GPU 바쁜 시간 비율(선, 프로파일러 켬)이다. (출처: 직접 작성)_

## 5. 측정 정리와 남은 병목

| 변형 | 바꾼 것 | step 시간(ms) | GPU 바쁜 비율 | step당 커널 | 동기화/step | `data` CPU(ms/step) |
|---|---|---:|---:|---:|---:|---:|
| A | 원본 | 135.2 | 34% | 525 | 1 | 59.6 |
| B | `num_workers=6` | 48.1 | 81% | 525 | 1 | 0.54 |
| C | `.item()` 20 step에 한 번 | 45.2 | 81% | 526 | 0 | 0.50 |
| D | `torch.compile` | **34.5** | **98%** | **161** | 0 | 0.70 |

step 시간은 프로파일러를 끈 60 step × 3회의 중앙값, 나머지 열은 프로파일러를 켠 5 step의 trace에서 계산했다. 커널 수는 CPU 쪽 launch 호출(`cudaLaunchKernel`+`cuLaunchKernel`) 수이다. C가 1번 많은 것은 `running += loss.detach()`의 덧셈 커널이다. A·B의 `loss.item()`은 커널이 아니라 장치→호스트 복사(`cudaMemcpyAsync`)를 쓴다.

D에서 GPU가 98% 바쁘다면 남은 병목은 GPU 계산 자체이다. 그런데 D의 커널 시간 합은 step당 31.7ms이고 벽시계 step 시간은 34.5ms이다. 남은 3ms가 어디서 오는지 알아보려고 DataLoader만 돌린 처리량과, GPU에 올려 둔 고정 배치로 학습만 돌린 속도를 따로 쟀다(`diag.py`, 60 step × 3회 중앙값).

```python
def static_batch(use_compile, n=60, reps=3):
    ...  # 모델·옵티마이저 준비, xb·yb는 GPU에 미리 올린 고정 배치
    for _ in range(reps):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); s.record()
        for _ in range(n):
            step()
        t_issue = time.perf_counter() - t0          # CPU가 n step을 큐에 넣는 데 걸린 시간
        e.record(); torch.cuda.synchronize()
        out.append(((time.perf_counter() - t0) / n * 1e3, t_issue / n * 1e3, s.elapsed_time(e) / n))
```

```text
loader only  num_workers= 6:  25.74 ms/batch
loader only  num_workers=12:  27.06 ms/batch
static batch compile=False: wall  43.59 ms/step  CPU issue  42.55  GPU(event)  43.59
static batch compile=True : wall  31.38 ms/step  CPU issue  28.88  GPU(event)  31.38
```

`CPU issue`는 60 step을 큐에 다 넣고 `synchronize` 전까지 걸린 CPU 시간이고, `GPU(event)`는 첫 step 앞과 마지막 step 뒤에 기록한 CUDA event 사이의 GPU 시간이다. 읽으면 다음과 같다.

- 고정 배치로 compile한 학습은 step당 31.4ms이고, D trace의 커널 시간 합(31.7ms)과 거의 같다. GPU 계산 시간이 하한이다.
- 같은 학습에서 CPU가 큐를 채우는 시간이 28.9ms로 GPU 시간의 92%이다. CPU가 조금만 느려져도 다시 launch bound가 된다. compile 전(42.6ms 대 43.6ms)은 이 비율이 98%였다. C 단계에서 프로파일러를 켜자 곧바로 launch bound로 보인 이유가 이것이다.
- DataLoader만 돌리면 배치 하나에 25.7ms가 걸린다. 학습 step(31.4ms)보다 빠르지만 여유가 18%뿐이다. 워커를 12개로 늘려도 27.1ms로 빨라지지 않았다. 워커 수가 아니라 메인 프로세스 쪽(배치 25MB를 공유 메모리로 받아 pinned 메모리로 옮기는 일)이나 다른 작업과 나눠 쓰는 CPU가 한계인 것으로 보인다. 이 부분은 이 실험으로 확인하지 못했다.
- D의 벽시계 34.5ms와 고정 배치 31.4ms의 차이 3.1ms가 실제 데이터 로딩이 남긴 몫이다.

다음 단계는 병목별로 다르다. GPU 계산은 AMP·TF32로 행렬곱을 줄인다([AMP 글]({% post_url 2026-01-13-pytorch-amp-gradscaler %})). CPU launch는 CUDA Graphs(`torch.compile(mode="reduce-overhead")`)나 `AdamW(fused=True)`로 줄인다([CUDA Graphs 글]({% post_url 2026-02-04-pytorch-cuda-graphs %})). 데이터는 uint8 그대로 GPU에 보낸 뒤 GPU에서 정규화해 전송량을 4분의 1로 줄인다([DataLoader 글]({% post_url 2026-02-23-pytorch-dataloader-bottleneck %})). 이 글에서는 이 세 가지를 측정하지 않았다.

## 6. 메모리 보기: profile_memory와 _record_memory_history

`profile_memory=True`를 주면 연산자마다 할당·해제한 메모리가 `CPU Mem`, `CUDA Mem`, `Self CUDA Mem` 열로 붙는다. 같은 모델의 학습 2 step을 기록하고 `self_cuda_memory_usage`로 정렬하면 원소별 곱셈이 할당을 가장 많이 한다(`exp3_memory.py`, 메모리 열만 남기고 앞 열은 줄였다).

```text
                                                   Name  ...      CUDA Mem  Self CUDA Mem    # of Calls  
-------------------------------------------------------  ...  ------------  ------------  ------------  
                                              aten::mul  ...       1.22 GB       1.22 GB           416  
                                               aten::mm  ...     380.08 MB     380.08 MB            72  
                                    aten::empty_strided  ...     272.45 MB     272.45 MB           110  
                                              aten::add  ...     192.03 MB     192.03 MB            80  
```

`aten::mul` 416번이 2 step 동안 1.22GB를 할당했다. 이 값은 할당량의 누적이지 동시에 잡은 양이 아니다. 같은 실행의 최대 할당량은 744.0MB였다(`torch.cuda.max_memory_allocated`). 원소별 연산마다 새 출력 텐서를 만들고, 그중 일부는 backward를 위해 저장된다. 4절 D에서 fusion이 이 중간 텐서를 줄였다.

시간에 따른 메모리 변화는 `prof.export_memory_timeline`으로 볼 수 있지만, PyTorch 2.11에서는 다음 경고가 뜬다.

```text
FutureWarning: `export_memory_timeline` is deprecated and will be removed in a future version. Please use `torch.cuda.memory._record_memory_history` and `torch.cuda.memory._export_memory_snapshot` instead.
```

권장 경로인 메모리 스냅샷에는 캐싱 할당기가 할당·해제 이벤트를 직접 기록한다. 프로파일러와 같이 켤 수 있다.

```python
torch.cuda.memory._record_memory_history(max_entries=100000)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             profile_memory=True, record_shapes=True, with_stack=True) as prof:
    for _ in range(2):
        with record_function("train_step"):
            step()
torch.cuda.memory._dump_snapshot("out/mem_snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)   # 기록 끄기
```

```text
snapshot keys: ['allocator_settings', 'device_traces', 'external_annotations', 'segments']
trace events: 2976 actions: ['alloc', 'free_completed', 'free_requested']
peak allocated (MB): 744.0
```

스냅샷 파일을 [pytorch.org/memory_viz](https://pytorch.org/memory_viz)에 끌어다 놓으면 시간에 따른 할당 그래프와 각 블록을 만든 호출 스택이 나온다. `segments`와 `device_traces`의 의미, 예약 메모리와 할당 메모리의 차이는 [CUDA 캐싱 할당기 글]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})에서 다뤘다. Windows에서는 실행을 시작할 때 `record_context_cpp is not support on non-linux non-x86_64 platforms` 경고가 떠서, 스냅샷의 스택에는 파이썬 프레임만 남고 C++ 프레임은 빠진다.

## 7. Nsight Systems: NVTX 범위와 nsys 명령

NVIDIA Nsight Systems(`nsys`)는 프로세스 전체를 시스템 수준에서 기록한다. CUDA API·커널뿐 아니라 OS 런타임 호출(`osrt`), cuDNN·cuBLAS 호출, CPU 스레드 상태, 여러 프로세스를 한 타임라인에 놓는다. torch.profiler가 PyTorch 연산자 이름을 아는 대신 PyTorch 프로세스 안만 본다면, Nsight Systems는 PyTorch를 모르는 대신 프로세스 밖까지 본다. DataLoader 워커 프로세스, NCCL 통신, 다른 프로세스와의 GPU 경쟁을 보려면 Nsight Systems가 필요하다.

이 환경에는 Nsight Systems가 설치되어 있지 않다. NVIDIA 공식 다운로드에서 따로 설치해야 하므로, 이 절의 명령과 옵션은 [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)(2026.6 판)를 기준으로 정리했고 직접 실행하지 않았다.

### NVTX로 구간 이름 붙이기

Nsight Systems는 `record_function` 이름을 모른다. 같은 구실을 하는 것이 NVTX(NVIDIA Tools Extension) 범위이다. PyTorch에서는 `torch.cuda.nvtx`가 이를 감싸고 있다(`torch/cuda/nvtx.py`).

```python
import torch.cuda.nvtx as nvtx

for s, (xb, yb) in enumerate(loader):
    if s == 50:
        torch.cuda.profiler.start()      # cudaProfilerStart: 여기부터 기록
    nvtx.range_push(f"step{s}")
    with nvtx.range("fwd_bwd"):          # range_push/range_pop을 묶은 컨텍스트 매니저
        loss = model(xb.cuda()).sum()
        loss.backward()
    with nvtx.range("opt"):
        opt.step(); opt.zero_grad()
    nvtx.range_pop()
    if s == 60:
        torch.cuda.profiler.stop()       # cudaProfilerStop: 기록 끝
        break
```

- `range_push`/`range_pop`은 같은 스레드 안에서 중첩되는 범위이고, 스레드를 넘나드는 범위는 `range_start`/`range_end`로 핸들을 주고받는다.
- `torch.cuda.profiler.start()`/`stop()`은 `cudaProfilerStart`/`cudaProfilerStop`을 부른다(`torch/cuda/profiler.py`). `nsys`의 `--capture-range=cudaProfilerApi`와 짝을 이뤄, torch.profiler의 `schedule`처럼 기록 구간을 고른다.
- 연산자마다 NVTX 범위를 자동으로 붙이려면 `torch.autograd.profiler.emit_nvtx()` 컨텍스트를 쓴다. `record_shapes=True`를 주면 범위 이름에 입력 크기가 붙는다. 연산자가 수백 개면 범위가 그만큼 생기고 오버헤드도 그만큼 붙는다.

### nsys 명령

```bash
# 기본: CUDA·NVTX·OS 런타임·cuDNN·cuBLAS를 기록해 report1.nsys-rep 생성
nsys profile -t cuda,nvtx,osrt,cudnn,cublas -o report1 python train.py

# cudaProfilerStart/Stop 사이만 기록
nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop -o report2 python train.py

# GUI 없이 요약 통계: 커널별·NVTX 범위별·CUDA API별 합계
nsys stats --report cuda_gpu_kern_sum --report nvtx_sum --report cuda_api_sum report1.nsys-rep
```

명령 옵션을 User Guide 기준으로 정리했다.

- `-t`/`--trace`로 기록할 API를 고르고, `-o`로 이름을 준 `.nsys-rep` 파일이 생긴다.
- `--capture-range`는 `none`(기본), `cudaProfilerApi`, `hotkey`, `nvtx` 중 하나이다.
- `--capture-range-end`는 `stop`, `stop-shutdown`(기본), `repeat[:N]` 등을 받는다. `stop`은 첫 기록 구간이 끝나면 수집을 멈추고 앱은 계속 실행한다.
- `--cuda-memory-usage=true`를 주면 커널의 GPU 메모리 사용량도 추적한다. 문서에는 이 옵션의 실행 시간 오버헤드가 클 수 있다고 적혀 있다.
- Windows 대상도 지원하지만 CLI를 관리자 권한으로 실행해야 한다. `-t`에 넣을 수 있는 값은 대상 OS마다 다르므로 Windows에서는 `nsys profile --help`로 확인한다.

`.nsys-rep`를 Nsight Systems GUI로 열면 4절 그림 2와 같은 모양의 타임라인이 나온다. 줄마다 CPU 스레드, CUDA API, GPU stream, NVTX 범위가 놓인다. 판단 방법은 torch.profiler와 같다. GPU 줄의 빈 곳을 먼저 찾고, 그 시각의 CPU 스레드와 NVTX 범위를 본다. `nsys stats`의 `cuda_gpu_kern_sum`은 2절 `key_averages`의 커널 행에, `nvtx_sum`은 `record_function` 행에 해당한다.

두 도구의 역할을 나름대로 정리하면 다음 표와 같다.

| 질문 | torch.profiler | Nsight Systems |
|---|---|---|
| 어느 PyTorch 연산자·파이썬 줄이 느린가 | 연산자 이름·입력 크기·스택이 바로 나온다 | NVTX(`emit_nvtx`)를 붙여야 보인다 |
| GPU가 노는 구간이 있는가 | chrome trace 타임라인 | 타임라인, CPU 스레드 상태까지 |
| DataLoader 워커·다른 프로세스 | 메인 프로세스만 | 프로세스 전체 |
| 설치 | PyTorch에 포함 | 별도 설치, Windows는 관리자 권한 |
| 메모리 | `profile_memory`, 메모리 스냅샷 | `--cuda-memory-usage` |

## 8. 함정과 체크리스트

- **프로파일러를 켠 시간으로 개선 폭을 재지 않는다**: 이 실험에서 C의 `fwd_bwd` CPU 시간은 프로파일러를 켜자 B보다 길게 나왔고, 벽시계 측정에서는 C가 B보다 빨랐다. trace로 병목 위치를 찾고, 개선 폭은 프로파일러를 끈 상태에서 `torch.cuda.synchronize()`나 `torch.cuda.Event`로 잰다.
- **`ProfilerStep` 범위는 CPU 기준이다**: 동기화가 없으면 CPU가 GPU보다 몇 step 앞서 가므로, 기록 범위 안에 앞 step의 커널이 섞인다. 짧은 active 구간의 GPU 비율·커널 수는 근사치로 본다.
- **warmup을 둔다**: `schedule`의 `warmup`을 0으로 두면 프로파일러 시작 비용이 기록에 섞인다. 첫 step에는 cuBLAS 핸들 생성, 캐싱 할당기 첫 할당, compile이 들어가므로 `skip_first`나 `wait`로 건너뛴다.
- **`prof.step()`을 루프 안에서 부른다**: 빠뜨리면 schedule이 진행하지 않는다.
- **동기화는 `cudaStreamSynchronize` 횟수로 센다**: `aten::item` 호출 수에는 CPU 텐서의 `.item()`(AdamW step 카운터 등)이 섞인다. [CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})의 `torch.cuda.set_sync_debug_mode("warn")`도 동기화 줄을 찾는 데 쓸 수 있다.
- **고치고 나면 다시 잰다**: B에서 데이터 병목을 없애자 동기화가, C에서 동기화를 없애자 CPU launch가 드러났다. 병목 하나를 고치면 다음 병목이 보인다.
- **CPU 줄이 길다고 병목은 아니다**: GPU 큐가 차 있으면 CPU가 데이터를 기다리는 시간은 GPU 실행과 겹친다. 항상 GPU 줄의 빈 곳에서 출발한다.
- **커널 이름은 맹글링되어 있다**: `_ZN2at6native29vectorized_elementwise_kernel...` 같은 이름은 C++ 템플릿 이름이다. 행렬곱은 `gemm`, Triton 커널은 `triton_` 접두어로 구분하면 충분하다.
- **trace 파일 크기**: `with_stack`, `record_shapes`, `profile_memory`를 모두 켜면 trace가 커진다. active step을 3~5개로 짧게 잡는다. 이 실험의 5 step trace(옵션 없이 CPU·CUDA만)는 2.4~6.6MB였다.
- **epoch 경계를 기록 범위에서 피한다**: 처음 실험에서는 데이터셋이 배치 8개 분량이라 측정 중에 `iter(dl)`을 여러 번 새로 만들었다. 새 iterator는 워커의 prefetch를 처음부터 다시 채우므로, `num_workers=6`인데도 그 step에서 100ms가 넘는 `data` 대기가 trace에 찍혔다. epoch를 길게 잡고 iterator를 하나만 쓰도록 고친 결과가 이 글의 수치이다. 실제 학습에서도 epoch 첫 step은 따로 본다.

## 9. 정리

- GPU 사용률이 낮을 때는 trace의 GPU 줄에서 빈 구간을 찾고, 그 시각에 CPU가 무엇을 하는지 본다. `key_averages` 표는 어디에 시간이 쓰였는지, chrome trace는 언제 GPU가 쉬었는지를 알려 준다.
- 병목 3개를 넣은 학습 루프에서 DataLoader 워커(135.2 → 48.1ms), `.item()` 정리(→ 45.2ms), `torch.compile`(→ 34.5ms) 순으로 고쳐 step 시간을 3.9배 줄였다. GPU 바쁜 비율은 34%에서 98%가 됐다.
- Nsight Systems는 이 환경에서 측정하지 못했다. NVTX 범위와 `cudaProfilerApi` 캡처를 코드에 넣어 두면, 설치된 환경에서 `nsys profile` 한 줄로 같은 분석을 프로세스 전체 범위로 넓힐 수 있다.

다음 글 [DataLoader 병목 해결]({% post_url 2026-02-23-pytorch-dataloader-bottleneck %})에서는 이 글 B 단계의 `num_workers`, `pin_memory`, `prefetch_factor`, 전처리 위치를 자세히 다룬다.

## 참고 자료

- [PyTorch Profiler 문서 (torch.profiler)](https://docs.pytorch.org/docs/stable/profiler.html)
- [PyTorch Profiler 레시피](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [Understanding CUDA Memory Usage (메모리 스냅샷)](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
- PyTorch 소스: [torch/profiler/profiler.py](https://github.com/pytorch/pytorch/blob/main/torch/profiler/profiler.py) (`schedule`, `_KinetoProfile`, `profile`), [torch/profiler/_pattern_matcher.py](https://github.com/pytorch/pytorch/blob/main/torch/profiler/_pattern_matcher.py), [torch/autograd/profiler.py](https://github.com/pytorch/pytorch/blob/main/torch/autograd/profiler.py) (`record_function`, `emit_nvtx`), [torch/autograd/profiler_util.py](https://github.com/pytorch/pytorch/blob/main/torch/autograd/profiler_util.py) (`EventList.table`), [torch/cuda/nvtx.py](https://github.com/pytorch/pytorch/blob/main/torch/cuda/nvtx.py), [torch/cuda/profiler.py](https://github.com/pytorch/pytorch/blob/main/torch/cuda/profiler.py), [torch/optim/optimizer.py](https://github.com/pytorch/pytorch/blob/main/torch/optim/optimizer.py) (`_get_value`)
- [Kineto (PyTorch 프로파일러 백엔드)](https://github.com/pytorch/kineto)
- [Perfetto UI](https://ui.perfetto.dev)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [Nsight Systems Analysis Guide (stats 리포트 목록)](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
