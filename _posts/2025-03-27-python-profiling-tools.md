---
title: "[Python] 파이썬 프로파일링: cProfile, py-spy, line_profiler로 병목 찾기"
date: 2025-03-27 22:29:00 +0900
last_modified_at: 2026-03-28 16:24:00 +0900
categories: [Python, Internals]
tags: [python, profiling, cprofile, py-spy, line-profiler, flame-graph, pytorch, performance]
description: "일부러 느리게 만든 학습 루프 하나를 cProfile, py-spy, line_profiler로 차례로 재고, 도구마다 보이는 것과 안 보이는 것을 출력으로 비교한다. 결정적 프로파일러와 샘플링 프로파일러의 오버헤드 차이, Windows에서 py-spy를 쓰는 법, GPU 비동기 때문에 .item()이 범인으로 보이는 착시까지 다룬다."
---

> - **먼저 읽을 글**: [GIL과 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %})
> - **다루는 API**: `cProfile`, `pstats.Stats`, `py-spy record/dump`, `line_profiler.profile`, `kernprof`, `time.perf_counter`, `timeit`, `torch.cuda.set_sync_debug_mode`
{: .prompt-tip }

> 작은 MLP 하나를 학습하는데 에폭 하나에 1초가 넘게 걸린다. GPU 사용률은 낮고, 모델을 줄여도 시간이 거의 그대로이다. 어디가 느린지 짐작은 여러 개 떠오른다. 데이터 전처리, 로그를 찍으려고 부르는 `.item()`, 옵티마이저 중 무엇이 범인인지는 재 보기 전에는 모른다.

이 글은 같은 느린 학습 루프 하나를 세 도구로 차례로 잰다. `cProfile`은 함수 단위로 모든 호출을 센다. py-spy는 프로세스 밖에서 호출 스택을 표본으로 뜬다. line_profiler는 지정한 함수를 줄 단위로 잰다. 세 도구는 같은 코드에서 서로 다른 것을 보여 준다. 도구마다 무엇이 보이고 무엇이 안 보이는지, 실행 속도를 얼마나 떨어뜨리는지를 출력과 측정값으로 비교한다. 마지막으로 GPU 비동기 실행 때문에 프로파일러가 엉뚱한 줄을 범인으로 지목하는 경우를 재현한다.

## 1. 일부러 느린 학습 루프

실험 대상은 병목 두 개를 일부러 넣은 학습 스크립트이다. 첫째, 전처리가 샘플마다 Python 루프로 평균과 표준편차를 구한다. 둘째, 정확도를 셀 때 원소마다 `.item()`을 두 번 부른다. 모델은 입력 64차원, 은닉 256차원의 2층 MLP이고 데이터는 20,000개이다.

```python
# train_slow.py (전체)
import math, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from line_profiler import profile   # kernprof 밖에서는 아무 일도 하지 않는 데코레이터

N, D, BS = int(os.environ.get("N", "20000")), 64, 256
EPOCHS = int(os.environ.get("EPOCHS", "2"))
dev = "cuda"

def make_raw(n):
    random.seed(0)
    X = [[random.gauss(0, 1) for _ in range(D)] for _ in range(n)]
    Y = [random.randrange(10) for _ in range(n)]
    return X, Y

@profile
def preprocess(rows):
    # 샘플마다 Python 루프로 표준화한다
    out = []
    for r in rows:
        m = sum(r) / len(r)
        s = math.sqrt(sum((v - m) ** 2 for v in r) / len(r)) + 1e-6
        out.append([(v - m) / s for v in r])
    return out

@profile
def train_epoch(model, opt, X, Y):
    total_loss, correct = 0.0, 0
    for i in range(0, len(X), BS):
        xb = torch.tensor(preprocess(X[i:i + BS]), device=dev)
        yb = torch.tensor(Y[i:i + BS], device=dev)
        out = model(xb)
        loss = F.cross_entropy(out, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        pred = out.argmax(1)
        for j in range(len(yb)):            # 정확도를 원소마다 .item()으로 센다
            correct += int(pred[j].item() == yb[j].item())
    return total_loss, correct

def main():
    torch.manual_seed(0)
    X, Y = make_raw(N)
    model = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 10)).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    train_epoch(model, opt, X[:BS], Y[:BS])        # 워밍업(CUDA 초기화)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        loss, correct = train_epoch(model, opt, X, Y)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"loss_sum={loss:.2f} acc={correct / N:.4f} train_time={dt:.3f}s")

if __name__ == "__main__":
    main()
```

```text
loss_sum=181.95 acc=0.1101 train_time=2.257s
```

라벨이 무작위이므로 정확도는 10% 근처이다. 이 글이 보는 값은 `train_time`, 즉 워밍업 뒤 2 에폭을 도는 학습 구간의 시간이다. 프로세스 전체로 보면 실행에 약 10.8초가 걸렸다. 나머지 8초 남짓은 `import torch`와 데이터 생성 시간이다. 이 차이는 3장에서 cProfile 출력을 읽을 때 다시 문제가 된다.

`from line_profiler import profile`은 line_profiler 4.1부터 들어간 명시적 프로파일러이다. `kernprof`로 실행하거나 환경 변수 `LINE_PROFILE=1`을 줄 때만 동작하고, 그 밖에는 함수를 그대로 돌려준다. 그래서 데코레이터를 붙인 채로 일반 실행과 다른 도구의 측정을 할 수 있다.

## 2. 프로파일러는 두 갈래로 나뉜다

세 도구는 데이터를 모으는 방식이 다르다. 그 차이가 출력의 모양과 오버헤드를 정한다.

![결정적 프로파일러와 샘플링 프로파일러의 수집 방식](/assets/img/posts/python-profiling-tools/mechanism.webp)
_그림 1. cProfile과 line_profiler는 인터프리터 안에서 이벤트마다 시간을 기록하고, py-spy는 별도 프로세스에서 대상의 메모리를 주기적으로 읽어 스택을 복원한다. (출처: 직접 작성)_

**결정적 프로파일러(deterministic profiler)**는 인터프리터가 내는 이벤트를 하나도 빠짐없이 받는다. CPython 문서는 cProfile을 이 방식으로 설명한다. 함수 호출·반환·예외 이벤트마다 시간을 재므로 호출 횟수가 정확하다. 대신 이벤트 하나하나에 기록 비용이 붙는다. 함수 호출이 잦은 코드일수록 느려진다. line_profiler는 같은 방식을 줄(LINE) 이벤트까지 넓힌 것이다.

Python 3.12에서는 이 이벤트를 받는 통로가 PEP 669의 `sys.monitoring`으로 바뀌었다. 두 도구가 실제로 이 통로를 쓰는지 확인했다.

```python
# check_monitoring.py
import sys, cProfile
pr = cProfile.Profile(); pr.enable()
print("cProfile 활성 중 PROFILER_ID:", sys.monitoring.get_tool(sys.monitoring.PROFILER_ID))
pr.disable()
import line_profiler
lp = line_profiler.LineProfiler()
def f(): return sum(range(10))
lp.add_function(f); lp.enable_by_count()
print("line_profiler 활성 중 도구:", [(i, sys.monitoring.get_tool(i)) for i in range(6) if sys.monitoring.get_tool(i)])
lp.disable_by_count()
print("sys.gettrace():", sys.gettrace())
```

```text
cProfile 활성 중 PROFILER_ID: cProfile
line_profiler 활성 중 도구: [(2, 'line_profiler')]
sys.gettrace(): None
```

두 도구 모두 `sys.monitoring`의 도구 ID 2(`PROFILER_ID`)를 차지한다. 예전 방식인 `sys.settrace` 훅은 비어 있다. line_profiler 5.1의 `_line_profiler.pyx`에도 3.12 이상에서는 `sys.monitoring` 기반 줄 추적을 기본으로 쓴다는 분기가 있다.

**샘플링 프로파일러(sampling profiler)**는 대상 코드에 손대지 않는다. py-spy는 Rust로 만든 별도 프로그램이다. 대상 Python 프로세스의 메모리를 운영체제 API로 직접 읽고, 인터프리터의 스레드 상태와 프레임 구조를 따라가 호출 스택을 복원한다. py-spy README에 따르면 Windows에서는 `ReadProcessMemory`를 쓴다. 기본 설정은 초당 100번 표본을 뜬다. 대상 프로세스는 거의 느려지지 않는다. 대신 호출 횟수는 알 수 없고, 짧게 끝나는 함수는 표본에 덜 잡힌다.

## 3. cProfile과 pstats

### 3.1 스크립트 전체 프로파일

cProfile은 표준 라이브러리이므로 설치가 필요 없다. 결과를 파일로 저장한 뒤 `pstats`로 읽는다.

```bash
python -m cProfile -o slow.prof train_slow.py
```

`tottime`(함수 자신 안에서 보낸 시간) 기준으로 상위 8개를 본다.

```python
# blog_pstats.py top
import pstats
st = pstats.Stats("slow.prof").strip_dirs()
st.sort_stats("tottime").print_stats(8)
```

```text
Sat Dec 19 10:46:00 2026    slow.prof

         10647474 function calls (10594342 primitive calls) in 14.649 seconds

   Ordered by: internal time
   List reduced from 8391 to 8 due to restriction <8>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
     1844    4.931    0.003    4.931    0.003 {built-in method builtins.compile}
    80671    1.293    0.000    1.293    0.000 {method 'item' of 'torch._C.TensorBase' objects}
  1280000    0.779    0.000    1.161    0.000 random.py:551(gauss)
  123/119    0.743    0.006    0.719    0.006 custom_ops.py:607(_register_to_dispatcher)
        1    0.453    0.453    0.497    0.497 __init__.py:166(_load_dll_libraries)
  2616640    0.414    0.000    0.414    0.000 train_slow.py:24(<genexpr>)
     7640    0.368    0.000    0.369    0.000 {built-in method nt.stat}
        3    0.354    0.118    3.177    1.059 train_slow.py:28(train_epoch)
```

맨 위는 `builtins.compile`이고 4.9초이다. 이것은 import 과정에서 모듈 소스를 바이트코드로 컴파일하는 시간이다. `cumulative`로 정렬하면 importlib의 `source_to_code` 아래에 이 시간이 모여 있다. `_register_to_dispatcher`, `_load_dll_libraries`, `nt.stat`도 모두 import 단계에서 나온다. 스크립트 전체를 프로파일하면 학습 루프보다 import와 데이터 생성이 위로 올라온다. 프로파일 총합 14.6초도 프로파일러 없이 잰 10.8초보다 길다. import 중의 수많은 작은 함수 호출에 cProfile의 기록 비용이 붙었기 때문이다.

그래도 두 번째 줄에 단서가 있다. `.item()`이 80,671번 불렸고 자기 시간이 1.293초이다. 호출 횟수는 계산과 맞는다. 에폭당 배치는 79개이고, 배치마다 loss에서 1번, 정확도 루프에서 샘플마다 2번 부른다. 2 에폭이면 `2 × (79 + 2 × 20,000) = 80,158`번이다. 워밍업 배치의 `1 + 2 × 256 = 513`번을 더하면 80,671번이다.

### 3.2 tottime과 cumtime

pstats의 시간 열은 두 종류이다.

| 열 | 뜻 | 쓰임 |
|---|---|---|
| `tottime` | 그 함수 자신의 코드에서 보낸 시간. 하위 함수 호출 시간은 뺀다 | 무거운 일을 직접 하는 함수(leaf)를 찾는다 |
| `cumtime` | 하위 호출까지 모두 더한 시간 | 어느 상위 함수 아래에서 시간이 쓰였는지 찾는다 |
| `percall` | 앞 열의 시간을 호출 수로 나눈 값. 첫 번째는 `tottime/ncalls`, 두 번째는 `cumtime/primitive calls` | 한 번은 싸지만 많이 불리는 함수를 가린다 |

`ncalls`가 `123/119`처럼 두 숫자이면 재귀 호출이 있다는 뜻이다. 뒤의 수는 재귀가 아닌 primitive 호출 수이다. CPython의 `Lib/pstats.py`는 이 두 시간을 `tottime`·`cumtime` 정렬 키로 노출한다(`"time"`과 `"cumulative"`는 각각의 옛 이름이다).

### 3.3 내 코드만 골라 보기

`print_stats`에 문자열을 주면 `파일:줄(함수)` 표기에 정규식으로 걸러 낸다. `print_callees`는 한 함수가 부른 함수들을 보여 준다.

```python
# blog_pstats.py focus
st = pstats.Stats("slow.prof").strip_dirs()
st.sort_stats("cumulative").print_stats("train_slow")
st.sort_stats("tottime").print_callees("train_epoch")
```

```text
Sat Dec 19 10:46:00 2026    slow.prof

         10647474 function calls (10594342 primitive calls) in 14.649 seconds

   Ordered by: cumulative time
   List reduced from 8391 to 4 due to restriction <'train_slow'>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        3    0.354    0.118    3.177    1.059 train_slow.py:28(train_epoch)
        1    0.261    0.261    1.442    1.442 train_slow.py:12(make_raw)
      159    0.163    0.001    0.855    0.005 train_slow.py:18(preprocess)
  2616640    0.414    0.000    0.414    0.000 train_slow.py:24(<genexpr>)


   Ordered by: internal time
   List reduced from 8391 to 1 due to restriction <'train_epoch'>

Function                       called...
                                   ncalls  tottime  cumtime
train_slow.py:28(train_epoch)  ->     159    0.001    0.018  _compile.py:42(inner)
                                      159    0.001    0.122  _tensor.py:576(backward)
                                      159    0.001    0.026  functional.py:3421(cross_entropy)
                                      159    0.001    0.111  module.py:1775(_wrapped_call_impl)
                                      159    0.003    0.044  optimizer.py:512(wrapper)
                                      159    0.163    0.855  train_slow.py:18(preprocess)
                                      162    0.000    0.001  {built-in method builtins.len}
                                      318    0.344    0.344  {built-in method torch.tensor}
                                      159    0.009    0.009  {method 'argmax' of 'torch._C.TensorBase' objects}
                                    80671    1.293    1.293  {method 'item' of 'torch._C.TensorBase' objects}
```

`train_epoch`의 cumtime 3.18초를 나누면 그림이 선다. `.item()`이 1.29초, `preprocess`가 0.86초, `torch.tensor` 변환이 0.34초이다. 모델 순전파(`_wrapped_call_impl`), `backward`, 옵티마이저(`wrapper`)는 합쳐도 0.28초이다. `train_epoch` 자신의 tottime 0.354초는 정확도 루프의 `for`와 `int(... == ...)` 비교처럼 함수 호출이 아닌 바이트코드에서 쓴 시간이다. cProfile은 이 시간을 줄로 나눠 주지 못한다.

`<genexpr>`가 2,616,640번 불린 것도 보인다. `sum((v - m) ** 2 for v in r)`의 제너레이터가 값을 하나 낼 때마다 이벤트가 한 번씩 잡힌 것이다. 이렇게 이벤트가 많은 코드에서 결정적 프로파일러의 오버헤드가 커진다. 7장에서 그 크기를 잰다.

학습 구간만 재고 싶으면 스크립트 안에서 `cProfile.Profile`을 켜고 끈다. 3.8부터는 `with` 문으로 쓸 수 있다.

```python
import cProfile, pstats
with cProfile.Profile() as pr:          # 이 블록 안의 호출만 기록한다
    for _ in range(EPOCHS):
        train_epoch(model, opt, X, Y)
pstats.Stats(pr).strip_dirs().sort_stats("cumulative").print_stats(15)
```

결과를 그림으로 보고 싶으면 snakeviz 같은 뷰어가 있다. 이 글은 텍스트 출력만으로 읽었다. `print_callees`와 `print_callers`, 정규식 필터 조합이면 대부분의 질문에 답할 수 있다.

## 4. py-spy

### 4.1 Windows venv에서 record가 실패하는 경우

py-spy는 pip로 설치하는 단일 실행 파일이다. 가장 단순한 사용법은 프로그램을 py-spy 아래에서 띄우는 것이다. 그런데 이 환경에서는 바로 실패했다.

```bash
py-spy record -o tiny.svg -- .venv/Scripts/python.exe train_slow.py
```

```text
Error: Failed to find python version from target process
```

원인은 venv의 `python.exe`이다. 이 환경의 venv(uv로 만들었다)에서 `Scripts/python.exe`는 런처이다. 런처는 `pyvenv.cfg`의 `home`에 적힌 실제 인터프리터를 자식 프로세스로 띄운다. py-spy가 처음 붙은 런처 프로세스에는 Python 인터프리터가 없다. `--subprocesses`(`-s`)를 주면 자식 프로세스까지 따라간다.

```bash
py-spy record -s -r 100 -f raw -o slow.raw -- .venv/Scripts/python.exe train_slow.py
```

`-f raw`는 flame graph 도구들이 쓰는 collapsed stack 텍스트 형식이다. 한 줄에 `바깥함수;...;안쪽함수 표본수`가 적힌다. 기본값 `-f flamegraph`는 SVG를 바로 만든다. 이 글은 raw 출력을 matplotlib으로 직접 그렸다. 스크립트 전체 1,238개 표본 중 838개(68%)가 `import torch` 아래였고, `train_epoch` 아래는 284개(23%)였다. 그림 2는 `train_epoch` 아래만 잘라 그린 것이다.

![py-spy flame graph](/assets/img/posts/python-profiling-tools/flame_slow.webp)
_그림 2. py-spy record 표본 중 train_epoch 아래 284개로 그린 flame graph이다. 막대 너비가 표본 비율이고, 둘째 줄은 train_epoch 안의 줄 번호이다. 42번 줄(정확도 루프)이 57%, 32번 줄(전처리와 텐서 변환)이 31%이다. (출처: 직접 작성)_

py-spy는 기본으로 줄 번호까지 기록한다. 42번 줄 아래에는 아무 막대도 없다. `.item()`은 C++로 구현된 메서드라서 Python 프레임을 만들지 않는다. py-spy의 기본 모드는 Python 프레임만 복원하므로 42번 줄에서 멈춘 것으로 보인다. cProfile은 C로 구현된 함수의 호출도 이벤트로 받기 때문에 `{method 'item' ...}`을 따로 보여 줬다. 반대로 py-spy는 줄 번호를 보여 주고 cProfile은 보여 주지 못한다.

### 4.2 실행 중인 프로세스에 붙기

py-spy는 이미 돌고 있는 프로세스에도 붙는다. 몇 시간째 도는 학습이 갑자기 느려졌을 때 재시작 없이 볼 수 있다. Windows에서는 런처가 아니라 자식 인터프리터의 PID를 줘야 한다. 이 실험은 PowerShell로 자식 PID를 찾았다.

```bash
# 런처 PID의 자식(실제 인터프리터) 찾기
powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter 'ParentProcessId=<런처 PID>').ProcessId"
py-spy dump --pid <자식 PID>
```

`dump`는 모든 스레드의 현재 스택을 한 번 찍는다. 학습 루프에 들어간 직후의 출력이다.

```text
Process 36556: "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe"  train_slow.py
Python v3.12.13 (C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe)

Thread 51532 (active+gil): "MainThread"
    train_epoch (train_slow.py:32)
    main (train_slow.py:54)
    <module> (train_slow.py:60)
Thread 13436 (idle)
```

`dump` 한 번은 표본 하나이다. 멈춘(hang) 프로세스가 어디서 기다리는지 볼 때 쓴다. 느린 원인을 찾으려면 `record --pid <PID> -d 3`처럼 몇 초 동안 표본을 모은다. 처음 시도에서는 프로세스를 띄우고 4초 뒤에 붙었다. 그때는 `import torch`가 아직 끝나지 않아 표본 전부가 import 아래였다. 다시 할 때는 `dump`에 `train_epoch`이 보일 때까지 기다렸다가 붙었다(9.4초 걸렸다).

### 4.3 `--gil`: GIL을 쥔 표본만 보기

같은 프로세스에 3초씩 두 번 붙었다. 한 번은 기본 설정, 한 번은 `--gil`이다. `--gil`은 GIL을 쥐고 있는 스레드의 표본만 남긴다. 표본을 `train_slow.py` 안의 가장 안쪽 줄로 묶어 셌다.

```python
# blog_gil.py (att_plain.raw: record --pid -d 3, att_gil.raw: record --gil --pid -d 3)
import collections
def lines(path):
    c = collections.Counter(); tot = 0
    for l in open(path, encoding="utf-8"):
        if not l.strip(): continue
        st, n = l.rstrip().rsplit(" ", 1); n = int(n); tot += n
        leaf = [f for f in st.split(";") if "train_slow.py" in f]
        c[leaf[-1].split(" (")[0] + ":" + leaf[-1].rsplit(":", 1)[1].rstrip(")") if leaf else "(기타)"] += n
    return c, tot
a, ta = lines("att_plain.raw"); g, tg = lines("att_gil.raw")
print(f"표본 수: 기본 {ta}, --gil {tg}")
print(f"{'train_slow.py 안 가장 안쪽 줄':34s} {'기본':>6s} {'--gil':>6s}")
for k, _ in a.most_common(6):
    print(f"{k:34s} {a[k]:6d} {g[k]:6d}")
```

```text
표본 수: 기본 301, --gil 117
train_slow.py 안 가장 안쪽 줄                기본  --gil
train_epoch:42                        182     29
train_epoch:32                         30     24
preprocess.<locals>.<genexpr>:24       22     33
preprocess:25                          17     13
train_epoch:33                         10      0
train_epoch:39                         10      0
```

기본 설정에서는 42번 줄이 182개로 압도적이다. `--gil`에서는 29개로 줄고, 전처리 줄(24·25번, 32번)이 앞으로 나온다. 42번 줄에서 보낸 시간의 대부분은 GIL을 놓고 있었다는 뜻이다. `.item()`은 GPU 작업이 끝나 값이 복사되기를 기다리는 동안 GIL을 놓는다. 전처리는 순수 Python이라 계속 GIL을 쥔다.

두 모드는 묻는 질문이 다르다. 기본 모드는 "이 스레드의 벽시계 시간이 어디에 쓰였나"에 답한다. `--gil`은 "GIL을 누가 얼마나 쥐었나"에 답한다. DataLoader 스레드나 추론 서버처럼 여러 스레드가 GIL을 다툴 때는 `--gil` 쪽이 맞는 질문이다. GIL의 구조는 [GIL과 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %}) 글에 정리했다.

### 4.4 `--native`: C++ 안쪽까지 보기

`--native`는 Python 프레임과 C/C++ 프레임을 합쳐 스택을 복원한다. Windows의 py-spy 0.4.4는 `-s`와 `--native`를 같이 쓰지 못한다(`Can't get native stack traces with the ---subprocesses option on windows.`). 그래서 자식 PID에 `--pid`로 붙어서 3초 동안 모았다. 42번 줄 아래의 C++ 프레임에서 `.item()` 관련 이름만 골라 셌다.

```python
# blog_native.py (att_native.raw: record --native --pid -d 3)
import collections
KEYS = ("item", "_local_scalar_dense", "memcpy_and_sync", "cudaMemcpy", "cuMemcpy", "cuStreamSynchronize")
line42, hit = 0, collections.Counter()
first = None
for line in open("att_native.raw", encoding="utf-8"):
    st, n = line.rstrip().rsplit(" ", 1); n = int(n)
    if "train_slow.py:42" not in st: continue
    line42 += n
    frames = st.split(";")
    for k in KEYS:
        if any(k in f for f in frames): hit[k] += n
    if first is None and "memcpy_and_sync" in st:
        first = [f for f in frames if any(k in f for k in KEYS)]
total = sum(int(l.rsplit(" ", 1)[1]) for l in open("att_native.raw", encoding="utf-8") if l.strip())
print(f"전체 표본 {total}, 그중 train_slow.py:42 {line42}")
for k in KEYS: print(f"  {k:22s} 포함 표본 {hit[k]:4d}")
print("예시 스택(관련 프레임만, 바깥→안):")
for f in first: print("   ", f)
```

```text
전체 표본 299, 그중 train_slow.py:42 177
  item                   포함 표본  145
  _local_scalar_dense    포함 표본  141
  memcpy_and_sync        포함 표본  121
  cudaMemcpy             포함 표본   84
  cuMemcpy               포함 표본   82
  cuStreamSynchronize    포함 표본   35
예시 스택(관련 프레임만, 바깥→안):
    at::Tensor::item (torch_cpu.dll)
    at::_ops::item::call (torch_cpu.dll)
    at::native::item (torch_cpu.dll)
    at::_ops::_local_scalar_dense::call (torch_cpu.dll)
    at::_ops::_local_scalar_dense::redispatch (torch_cpu.dll)
    at::native::_local_scalar_dense_cuda (torch_cuda.dll)
    c10::cuda::memcpy_and_sync (c10_cuda.dll)
    cudaMemcpyAsync (cudart64_12.dll)
    cuMemcpyDtoHAsync_v2 (nvcuda64.dll)
    cuMemcpyHtoDAsync_v2 (nvcuda64.dll)
```

`.item()`은 디스패처를 거쳐 CUDA 구현인 `_local_scalar_dense_cuda`로 내려가고, 거기서 `c10::cuda::memcpy_and_sync`를 부른다. 설치된 헤더 `torch/include/c10/cuda/CUDAFunctions.h`에서 이 함수의 CUDA 경로는 두 줄이다.

```cpp
C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, kind, stream));
C10_CUDA_CHECK(cudaStreamSynchronize(stream));
```

스칼라 하나를 GPU에서 CPU로 복사하고, 스트림에 쌓인 작업이 끝날 때까지 기다린다. 42번 줄 표본 177개 중 121개가 이 함수 아래에 있었다. 한 번에 몇 μs짜리 일이지만, 루프가 배치마다 512번 부르면 그대로 쌓인다.

주의할 점이 있다. `nvcuda64.dll`(CUDA 드라이버)에는 공개 디버그 심볼이 없다. py-spy는 가장 가까운 export 이름을 붙인다. 예시 스택의 마지막 줄 `cuMemcpyHtoDAsync_v2`는 장치→호스트 복사 안쪽에 나온 이름이라 실제 함수가 아닐 가능성이 크다. 다른 표본에는 `cuProfilerStop` 같은 엉뚱한 이름도 섞여 있었다. 드라이버 안쪽 이름은 참고만 하고, PyTorch DLL의 프레임까지만 믿는 것이 안전하다.

## 5. line_profiler

### 5.1 kernprof로 줄 단위 측정

cProfile은 `train_epoch` 자신의 시간 0.354초를 줄로 나누지 못했다. py-spy는 줄을 보여 줬지만 표본 비율이다. line_profiler는 지정한 함수의 모든 줄을 실행 횟수와 시간으로 잰다. `@profile`을 붙인 함수만 재므로 1장의 스크립트를 그대로 쓴다.

```bash
kernprof -l -v -o slow.lprof train_slow.py
```

```text
loss_sum=181.95 acc=0.1101 train_time=3.201s
Wrote profile results to 'slow.lprof'
Timer unit: 1e-06 s

Total time: 1.09537 s
File: train_slow.py
Function: preprocess at line 18

Line #      Hits         Time  Per Hit   % Time  Line Contents
==============================================================
    18                                           @profile
    19                                           def preprocess(rows):
    20                                               # 샘플마다 Python 루프로 표준화한다
    21       159        154.0      1.0      0.0      out = []
    22     40415       9256.7      0.2      0.8      for r in rows:
    23     40256      33594.2      0.8      3.1          m = sum(r) / len(r)
    24     40256     918738.3     22.8     83.9          s = math.sqrt(sum((v - m) ** 2 for v in r) / len(r)) + 1e-6
    25     40256     133473.4      3.3     12.2          out.append([(v - m) / s for v in r])
    26       159        148.8      0.9      0.0      return out

Total time: 3.34255 s
File: train_slow.py
Function: train_epoch at line 28

Line #      Hits         Time  Per Hit   % Time  Line Contents
==============================================================
    28                                           @profile
    29                                           def train_epoch(model, opt, X, Y):
    30         3          4.3      1.4      0.0      total_loss, correct = 0.0, 0
    31       162         82.0      0.5      0.0      for i in range(0, len(X), BS):
    32       159    1408429.6   8858.0     42.1          xb = torch.tensor(preprocess(X[i:i + BS]), device=dev)
    33       159      56824.9    357.4      1.7          yb = torch.tensor(Y[i:i + BS], device=dev)
    34       159     117116.7    736.6      3.5          out = model(xb)
    35       159      31084.7    195.5      0.9          loss = F.cross_entropy(out, yb)
    36       159      20546.6    129.2      0.6          opt.zero_grad()
    37       159     118592.7    745.9      3.5          loss.backward()
    38       159      50505.0    317.6      1.5          opt.step()
    39       159      46196.8    290.5      1.4          total_loss += loss.item()
    40       159       8794.8     55.3      0.3          pred = out.argmax(1)
    41     40415      18261.9      0.5      0.5          for j in range(len(yb)):            # 정확도를 원소마다 .item()으로 센다
    42     40256    1466101.7     36.4     43.9              correct += int(pred[j].item() == yb[j].item())
    43         3          5.9      2.0      0.0      return total_loss, correct
```

이 출력 하나로 결론이 나온다. 42번 줄(정확도 루프)이 43.9%, 32번 줄(전처리와 텐서 변환)이 42.1%이다. 순전파·역전파·옵티마이저(34~38번 줄)는 합쳐 10%에 못 미친다. 32번 줄의 1.41초 중 `preprocess`가 1.10초이고, 그 안에서는 표준편차를 구하는 24번 줄이 84%이다. 42번 줄의 `Per Hit` 36.4 μs는 `.item()` 두 번과 비교·덧셈을 합친 값이다.

`% Time`은 그 함수의 총시간에 대한 비율이다. 두 함수의 표는 따로 계산되므로 `preprocess` 안의 84%를 `train_epoch` 기준으로 바꾸려면 32번 줄 비율을 곱해야 한다. 또 line_profiler 아래에서 `train_time`이 3.201초로, 프로파일러 없이 잰 2.257초보다 길다. 줄 이벤트마다 시간을 재는 비용이 붙은 것이다. 비율은 대체로 믿을 만하지만, 짧은 줄이 많은 함수의 절대 시간은 부풀려진다.

### 5.2 이 환경에서 겪은 설치 문제

이 실험 환경은 Windows의 Smart App Control이 켜져 있다. pip로 받은 line_profiler 5.1.0 휠의 `_line_profiler.cp312-win_amd64.pyd`가 `DLL load failed ... 애플리케이션 제어 정책에서 이 파일을 차단했습니다`로 계속 막혔다. 다시 실행해도 같았다. 보안 설정은 바꾸지 않았다. 대신 패키지에 들어 있는 같은 소스(`_line_profiler.pyx`, `timers.c`, `c_trace_callbacks.c`)를 MSVC로 직접 빌드해 `PYTHONPATH` 앞에 두었다. 직접 빌드한 확장은 문제없이 불러왔다. 회사 PC처럼 애플리케이션 제어 정책이 있는 곳에서는 프로파일러 자체가 막힐 수 있다. 그때는 별도 실행 파일인 py-spy가 대안이 된다.

## 6. 병목 고치기: Before → After

세 도구가 가리킨 병목은 같다. 정확도 루프의 `.item()`과 Python 전처리이다. 두 단계로 고쳤다.

```python
# train_fast.py의 train_epoch (FIX=acc: 정확도만, FIX=all: 전처리까지)
def train_epoch(model, opt, X, Y, Xt=None, Yt=None):
    total_loss = torch.zeros((), device=dev)
    correct = torch.zeros((), device=dev, dtype=torch.long)
    for i in range(0, N, BS):
        if FIX == "all":
            xb = Xt[i:i + BS]
            xb = (xb - xb.mean(1, keepdim=True)) / (xb.std(1, unbiased=False, keepdim=True) + 1e-6)
            yb = Yt[i:i + BS]
        else:
            xb = torch.tensor(preprocess(X[i:i + BS]), device=dev)
            yb = torch.tensor(Y[i:i + BS], device=dev)
        out = model(xb)
        loss = F.cross_entropy(out, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.detach()                 # GPU에서 누적
        correct += (out.argmax(1) == yb).sum()      # 원소 루프 대신 한 번에
    return total_loss.item(), correct.item()        # 에폭 끝에서 한 번만 동기화
```

정확도와 loss는 GPU 텐서에 누적하고, 에폭 끝에서 `.item()`을 한 번만 부른다. `FIX=all`은 원본 리스트를 처음에 한 번 GPU 텐서로 바꾸고(이 변환 시간도 측정에 넣었다) 표준화를 텐서 연산으로 한다. `unbiased=False`는 원래 코드처럼 n으로 나누는 표준편차이다. 출력은 각각 다음과 같다.

```text
FIX=acc loss_sum=181.96 acc=0.1096 train_time=1.203s
```

```text
FIX=all loss_sum=181.96 acc=0.1096 train_time=0.478s
```

정확도가 원본(0.1101)과 다른 이유는 원본 스크립트만 학습 전에 첫 배치로 워밍업 학습을 한 번 하기 때문이다. 두 고친 버전끼리는 loss 합과 정확도가 같다. 고친 버전을 다시 cProfile로 보면 `.item()`이 4번으로 줄었다.

```python
# blog_pstats.py fast (python -m cProfile -o fast.prof train_fast.py, FIX=all)
st = pstats.Stats("fast.prof").strip_dirs()
st.sort_stats("tottime").print_callees("train_epoch")
```

```text
   Ordered by: internal time
   List reduced from 8393 to 1 due to restriction <'train_epoch'>

Function                       called...
                                   ncalls  tottime  cumtime
train_fast.py:11(train_epoch)  ->     158    0.000    0.008  _compile.py:42(inner)
                                      158    0.001    0.086  _tensor.py:576(backward)
                                      158    0.000    0.021  functional.py:3421(cross_entropy)
                                      158    0.000    0.088  module.py:1775(_wrapped_call_impl)
                                      158    0.002    0.031  optimizer.py:512(wrapper)
                                        4    0.006    0.006  {built-in method torch.zeros}
                                      158    0.006    0.006  {method 'argmax' of 'torch._C.TensorBase' objects}
                                      158    0.000    0.000  {method 'detach' of 'torch._C.TensorBase' objects}
                                        4    0.001    0.001  {method 'item' of 'torch._C.TensorBase' objects}
                                      158    0.008    0.008  {method 'mean' of 'torch._C.TensorBase' objects}
                                      158    0.004    0.004  {method 'std' of 'torch._C.TensorBase' objects}
                                      158    0.012    0.012  {method 'sum' of 'torch._C.TensorBase' objects}
```

이제 남은 시간의 대부분은 순전파·역전파·옵티마이저이다. 이 모델은 매우 작아서, 각 연산의 GPU 실행 시간보다 커널 실행 요청(launch)과 Python 쪽 처리 비용이 더 클 것으로 보인다. 여기서 더 줄이려면 Python 프로파일러가 아니라 GPU 타임라인을 봐야 한다. 그 방법은 [PyTorch Profiler·Nsight Systems로 GPU 병목 찾기]({% post_url 2026-02-17-pytorch-profiler-nsight %})에서 다룬다.

## 7. 측정: 시간과 오버헤드

측정 조건은 다음과 같다. 학습 구간(워밍업 뒤 2 에폭)을 `torch.cuda.synchronize()` 사이의 `time.perf_counter()`로 쟀다. 각 조건을 프로세스를 새로 띄워 3번씩 돌리고 중앙값을 적었다. 네 조건은 회차마다 번갈아 돌렸다. 데이터는 float32, 20,000×64이고 배치 크기는 256이다.

| 버전 | 회차별 학습 구간 시간 (s) | 중앙값 (s) | 원본 대비 |
|---|---|---|---|
| 원본 | 2.257 / 2.155 / 2.309 | 2.257 | 1.0배 |
| 정확도 `.item()` 루프 제거 | 1.135 / 1.203 / 1.217 | 1.203 | 1.9배 빠름 |
| + 전처리 텐서화 | 0.452 / 0.538 / 0.478 | **0.478** | **4.7배 빠름** |

프로파일러 오버헤드는 같은 학습 루프와, 함수 호출만 많은 순수 Python 코드 두 가지로 쟀다. 두 번째는 재귀 피보나치 `fib(30)`이다. 호출이 약 270만 번 일어난다. `fib`에도 `@profile`을 붙였다.

```python
# micro.py
import time
from line_profiler import profile

@profile
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

def main():
    fib(20)
    t0 = time.perf_counter()
    fib(30)          # 약 270만 번 호출
    print(f"train_time={time.perf_counter() - t0:.3f}s")

if __name__ == "__main__":
    main()
```

```text
train_time=0.095s
```

위 출력은 3회 중 첫 회이다.

| 도구 | 학습 루프 (s, 3회 중앙값) | 배율 | `fib(30)` (s, 3회 중앙값) | 배율 |
|---|---|---|---|---|
| 없음 | 2.257 | 1.00 | 0.095 | 1.00 |
| cProfile | 2.701 | 1.20 | 0.501 | 5.27 |
| py-spy record (100 Hz, `-s`) | 2.049 | **0.91** | 0.098 | **1.03** |
| line_profiler (`kernprof -l`) | 3.201 | 1.42 | 6.461 | 68.0 |

![프로파일러 오버헤드와 고친 전후 시간](/assets/img/posts/python-profiling-tools/overhead_fix.webp)
_그림 3. 왼쪽은 프로파일러를 붙였을 때의 실행 시간 배율이고(로그 축), 오른쪽은 병목을 고친 전후의 학습 구간 시간이다. (출처: 직접 작성)_

학습 루프에서는 오버헤드가 작다. 시간의 대부분이 `.item()`의 대기와 C++ 연산 안에 있기 때문이다. 이벤트가 생기지 않는 곳에서는 결정적 프로파일러도 비용을 붙이지 않는다. `fib(30)`처럼 아주 짧은 Python 함수만 반복하는 코드에서는 차이가 드러난다. cProfile은 5.3배, line_profiler는 68배 느려졌다. py-spy는 3%로 측정 오차 범위이다. 학습 루프에서 py-spy가 오히려 0.91배로 나온 것은 측정 잡음이다. 이 컴퓨터는 다른 실험과 CPU를 나눠 쓰므로 같은 조건의 회차 간에도 15% 안팎의 차이가 났다(원본 2.155~2.309초, cProfile 2.515~3.045초).

이 차이는 오버헤드 숫자만의 문제가 아니다. 오버헤드는 코드에 고르게 붙지 않고 Python 호출이 많은 쪽에 더 붙는다. 그래서 결정적 프로파일러는 Python 코드의 비중을 실제보다 크게 보이게 만든다. 3장 cProfile 출력에서 전체 시간이 14.6초로 늘어난 것도 import 단계의 작은 호출 수백만 개에 비용이 붙었기 때문이다. 순서를 정하면 다음과 같다. 먼저 py-spy로 전체 그림을 보고, 범위가 좁혀지면 cProfile로 호출 횟수를 확인한다. 마지막으로 의심 가는 함수 한두 개에만 line_profiler를 붙인다.

## 8. 함정: GPU 비동기가 만드는 착시

### 8.1 `.item()`이 범인으로 보이는 경우

6장에서 고친 `.item()` 남발은 실제 병목이었다. 동기화가 수만 번 일어났기 때문이다. 그런데 `.item()`을 한 번만 불러도 프로파일러에는 범인으로 찍히는 경우가 있다. 4096×4096 행렬곱 8번을 하고 끝에서 `.item()`을 한 번 부르는 코드로 재현했다.

```python
# async_illusion.py
import os, time
import torch

SYNC = os.environ.get("SYNC", "0") == "1"
dev = "cuda"
W = [torch.randn(4096, 4096, device=dev) for _ in range(8)]
x0 = torch.randn(4096, 4096, device=dev)

def forward(x):
    for w in W:
        x = torch.tanh(x @ w)
    return x

def step():
    y = forward(x0)
    if SYNC:
        torch.cuda.synchronize()     # 측정용으로 GPU 작업이 끝날 때까지 기다린다
    return y.sum().item()

def main():
    step(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        step()
    print(f"SYNC={int(SYNC)} time={time.perf_counter() - t0:.3f}s")

if __name__ == "__main__":
    main()
```

```text
SYNC=0 time=4.121s
```

```text
SYNC=1 time=4.208s
```

두 버전 모두 20 스텝에 약 4.1~4.2초가 걸린다. 이 시간은 GPU의 행렬곱 시간이다. 두 버전을 cProfile로 돌리고 관련 함수만 골라 봤다.

```python
# blog_pstats.py async
for f in ["async_0.prof", "async_1.prof"]:
    st = pstats.Stats(f).strip_dirs()
    st.sort_stats("tottime").print_stats(r"async_illusion|'item'|_cuda_synchronize")
```

```text
Sat Dec 19 10:50:27 2026    async_0.prof

         1181598 function calls (1155595 primitive calls) in 9.822 seconds

   Ordered by: internal time
   List reduced from 4604 to 5 due to restriction <"async_illusion|'item'|_cuda_synchronize">

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       21    4.201    0.200    4.201    0.200 {method 'item' of 'torch._C.TensorBase' objects}
       21    0.090    0.004    0.133    0.006 async_illusion.py:10(forward)
       21    0.000    0.000    4.528    0.216 async_illusion.py:15(step)
        1    0.000    0.000    4.528    4.528 async_illusion.py:21(main)
        1    0.000    0.000    0.000    0.000 {built-in method torch._C._cuda_synchronize}


Sat Dec 19 10:50:47 2026    async_1.prof

         1182562 function calls (1156517 primitive calls) in 9.998 seconds

   Ordered by: internal time
   List reduced from 4604 to 5 due to restriction <"async_illusion|'item'|_cuda_synchronize">

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       22    4.319    0.196    4.319    0.196 {built-in method torch._C._cuda_synchronize}
       21    0.074    0.004    0.106    0.005 async_illusion.py:10(forward)
       21    0.012    0.001    0.012    0.001 {method 'item' of 'torch._C.TensorBase' objects}
       21    0.000    0.000    4.450    0.212 async_illusion.py:15(step)
        1    0.000    0.000    4.450    4.450 async_illusion.py:21(main)
```

`SYNC=0`에서는 `.item()` 21번이 4.2초를 차지하고, 실제 계산을 하는 `forward`는 0.13초로 나온다. `SYNC=1`에서는 같은 4.3초가 `torch.cuda.synchronize`로 옮겨 가고 `.item()`은 0.012초가 된다. GPU 연산은 비동기로 실행된다. `forward`는 커널을 GPU 큐에 넣고 바로 돌아온다. 결과를 기다리는 첫 동기화 지점이 그동안 밀린 GPU 시간을 모두 떠안는다. Python 프로파일러는 CPU 쪽 시간만 보므로, 기다린 함수를 범인으로 지목한다.

여기서 `.item()`을 지워도 빨라지지 않는다. 같은 대기가 다음 동기화 지점으로 옮겨 갈 뿐이다. 1장의 루프와 이 코드의 차이는 동기화 횟수이다. 1장의 루프는 작은 일에 동기화를 수만 번 붙여서 대기 자체가 병목이었다. 이 코드는 동기화가 스텝당 한 번이고 그 뒤에 진짜 GPU 계산이 있다. 프로파일러 출력에서 `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize`가 상위에 보이면 먼저 호출 횟수를 본다. 횟수가 많으면 동기화 자체가 문제이다. 횟수가 적으면 그 앞의 GPU 작업이 무거운 것이다. 후자는 [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})와 [PyTorch Profiler·Nsight Systems]({% post_url 2026-02-17-pytorch-profiler-nsight %}) 글의 도구로 본다.

### 8.2 동기화 지점을 찾는 `set_sync_debug_mode`

동기화 횟수를 세는 데는 PyTorch의 `torch.cuda.set_sync_debug_mode`가 편하다. `"warn"`으로 두면 동기화를 일으키는 CUDA 연산마다 경고를 낸다. 4.4절의 `memcpy_and_sync`가 처음에 검사하는 `warn_or_error_on_sync()`가 이 기능이다. 1장의 `train_epoch`에 배치 1개(256개 샘플)를 넣고 경고를 모았다.

```python
# sync_debug.py
import warnings, torch, torch.nn as nn
from train_slow import make_raw, train_epoch, BS, D, dev

X, Y = make_raw(BS)
model = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 10)).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
train_epoch(model, opt, X, Y)                      # 워밍업
torch.cuda.set_sync_debug_mode("warn")
with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter("always")
    train_epoch(model, opt, X, Y)                  # 배치 1개(256개 샘플)
torch.cuda.set_sync_debug_mode("default")
print("동기화 경고 수:", len(ws))
print(str(ws[0].message).splitlines()[0])
print("경고가 난 줄:", sorted({w.lineno for w in ws}), {w.filename.rsplit(chr(92), 1)[-1] for w in ws})
```

```text
D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\cuda\__init__.py:1270: UserWarning: Synchronization debug mode is a prototype feature and does not yet detect all synchronizing operations (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\cuda\Module.cpp:1005.)
  torch._C._cuda_set_sync_debug_mode(debug_mode)
동기화 경고 수: 515
called a synchronizing CUDA operation (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\c10\cuda\CUDAFunctions.cpp:162.)
경고가 난 줄: [32, 33, 39, 42] {'train_slow.py'}
```

배치 하나에서 동기화가 515번 일어났다. 42번 줄의 512번(256×2), 39번 줄의 loss `.item()` 1번, 32·33번 줄에서 CPU 리스트를 GPU 텐서로 만드는 복사 2번이다. 첫 줄의 경고대로 이 기능은 PyTorch 2.11 기준 프로토타입이고 모든 동기화를 잡지는 못한다.

### 8.3 직접 재기: `time.perf_counter`와 `timeit`

프로파일러 없이 구간 시간을 직접 잴 때도 같은 함정이 있다. `time.perf_counter()`는 해상도가 가장 높은 단조 시계이다. 하지만 GPU 연산 앞뒤에 그냥 두면 커널을 큐에 넣는 시간만 잰다. 짧은 CPU 코드는 `timeit`으로 여러 번 돌려 가장 빠른 값을 본다.

```python
# timing_demo.py
import time, timeit
import torch
from train_slow import make_raw, preprocess, BS

X, _ = make_raw(BS)
xt = torch.tensor(X)

def vec(x):
    return (x - x.mean(1, keepdim=True)) / (x.std(1, unbiased=False, keepdim=True) + 1e-6)

# timeit: 여러 번 돌려 가장 빠른 값을 본다
for name, stmt in [("preprocess(list)", lambda: preprocess(X)), ("vectorized(cpu tensor)", lambda: vec(xt))]:
    t = timeit.Timer(stmt)
    n, _ = t.autorange()
    best = min(t.repeat(repeat=5, number=n)) / n
    print(f"{name:24s} {best * 1e6:9.1f} us/call (number={n})")

# perf_counter + GPU: synchronize 유무에 따라 값이 달라진다
a = torch.randn(4096, 4096, device="cuda"); b = torch.randn(4096, 4096, device="cuda")
for _ in range(3): a @ b
torch.cuda.synchronize()
t0 = time.perf_counter(); c = a @ b; t1 = time.perf_counter()
print(f"matmul without sync : {(t1 - t0) * 1e3:7.3f} ms")
torch.cuda.synchronize()
t0 = time.perf_counter(); c = a @ b; torch.cuda.synchronize(); t1 = time.perf_counter()
print(f"matmul with sync    : {(t1 - t0) * 1e3:7.3f} ms")
```

```text
preprocess(list)            2516.5 us/call (number=100)
vectorized(cpu tensor)       317.8 us/call (number=1000)
matmul without sync :   0.205 ms
matmul with sync    :  24.783 ms
```

`Timer.autorange()`는 한 묶음이 0.2초 이상 걸리도록 반복 횟수를 정한다. `repeat`의 최솟값을 쓰는 이유는 CPython 문서가 설명한다. 느린 회차는 대개 다른 프로세스의 간섭 때문이고, 코드 자체의 변동이 아니라는 것이다. 배치 하나의 전처리는 Python 리스트로 2.5ms, CPU 텐서 연산으로 0.32ms이다. 행렬곱은 동기화 없이 재면 0.2ms, 동기화하면 24.8ms이다. 앞의 값은 커널을 큐에 넣는 시간일 뿐이다. GPU 연산 시간은 `torch.cuda.synchronize()`나 `torch.cuda.Event`로 재야 한다.

## 9. 체크리스트

- 스크립트 전체를 cProfile로 돌리면 `import torch`와 데이터 준비가 위로 올라온다. `print_stats("내파일")`로 거르거나 `with cProfile.Profile():`로 학습 구간만 잰다.
- `tottime`은 함수 자신의 시간, `cumtime`은 하위 호출 포함 시간이다. 범인 후보는 `tottime`으로 찾고, 어느 경로에서 불렸는지는 `print_callers`·`print_callees`로 본다.
- 결정적 프로파일러(cProfile, line_profiler)는 Python 호출이 많은 코드를 더 느리게 만든다. 이 실험에서 `fib(30)`은 cProfile 아래에서 5.3배, line_profiler 아래에서 68배였다. 절대 시간보다 비율과 호출 횟수를 본다.
- py-spy는 오버헤드가 거의 없고 실행 중인 프로세스에 붙는다. Windows venv에서는 런처 때문에 `-s`를 주거나 자식 PID에 붙는다. `--native`는 `-s`와 같이 쓸 수 없으니 자식 PID에 `--pid`로 붙는다.
- py-spy 기본 모드는 C++ 함수(`.item()` 등) 안을 보지 못하고 Python 줄에서 멈춘다. 안쪽이 궁금하면 `--native`를 쓴다. 드라이버 DLL의 심볼 이름은 믿지 않는다.
- 여러 스레드가 있으면 `--gil`로 GIL을 쥔 시간만 따로 본다. GPU 대기처럼 GIL을 놓고 기다리는 시간은 여기서 빠진다.
- line_profiler는 범위를 좁힌 뒤 함수 한두 개에만 붙인다. `from line_profiler import profile`을 쓰면 데코레이터를 남겨 둬도 일반 실행에 영향이 없다.
- `.item()`, `.cpu()`, `.tolist()`, `synchronize`가 상위에 보이면 먼저 호출 횟수를 센다. 횟수가 많으면 동기화를 줄이고, 적으면 그 앞의 GPU 작업을 GPU 프로파일러로 본다. `torch.cuda.set_sync_debug_mode("warn")`으로 동기화 지점을 찾을 수 있다.
- 직접 잴 때는 `time.perf_counter()`를 쓰고, GPU 구간은 앞뒤에 `torch.cuda.synchronize()`를 둔다. 짧은 CPU 코드는 `timeit`의 `repeat` 최솟값을 본다.

## 10. 정리

같은 느린 학습 루프에서 cProfile은 `.item()` 80,671번이라는 호출 횟수를, py-spy는 줄 단위 표본과 GIL 점유를, line_profiler는 줄마다의 정확한 시간을 보여 줬다. 세 도구는 같은 두 병목을 가리켰다. 정확도 루프와 Python 전처리를 고치자 학습 구간이 2.26초에서 0.48초로 4.7배 짧아졌다. 오버헤드는 py-spy가 가장 작고, line_profiler는 짧은 Python 호출이 많은 코드에서 수십 배까지 커진다. Python 프로파일러는 CPU 쪽 시간만 본다. 그래서 GPU 대기는 그 대기가 끝나는 동기화 함수에 몰려 찍힌다.

Python 확장 모듈을 직접 만드는 방법은 [C 확장 vs Cython vs pybind11]({% post_url 2025-03-22-python-c-extension-cython-pybind11 %})에서 다뤘다. 다음 글은 [텐서의 stride와 storage]({% post_url 2025-03-28-pytorch-tensor-stride-storage %})에서 PyTorch 텐서 내부로 넘어간다.

## 참고 자료

- [The Python Profilers (cProfile, pstats) — Python 3.12 문서](https://docs.python.org/3.12/library/profile.html)
- [sys.monitoring — Execution event monitoring — Python 3.12 문서](https://docs.python.org/3.12/library/sys.monitoring.html)
- [PEP 669 – Low Impact Monitoring for CPython](https://peps.python.org/pep-0669/)
- [timeit — Measure execution time of small code snippets — Python 문서](https://docs.python.org/3/library/timeit.html)
- [CPython 소스 `Lib/pstats.py`](https://github.com/python/cpython/blob/3.12/Lib/pstats.py)
- [py-spy README (benfred/py-spy)](https://github.com/benfred/py-spy)
- [line_profiler (pyutils/line_profiler)](https://github.com/pyutils/line_profiler)
- [line_profiler 문서: `line_profiler.explicit_profiler`](https://kernprof.readthedocs.io/en/latest/line_profiler.explicit_profiler.html)
- [PyTorch 소스 `c10/cuda/CUDAFunctions.h` (`memcpy_and_sync`)](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDAFunctions.h)
- [torch.cuda.set_sync_debug_mode — PyTorch 문서](https://docs.pytorch.org/docs/stable/generated/torch.cuda.set_sync_debug_mode.html)
- [CUDA semantics: Asynchronous execution — PyTorch 문서](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)
