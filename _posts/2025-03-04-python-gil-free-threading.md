---
title: "[Python] GIL의 구조와 free-threaded 빌드: 스레드를 늘려도 빨라지지 않던 이유"
date: 2025-03-04 20:28:00 +0900
last_modified_at: 2026-03-28 16:24:00 +0900
categories: [Python, Internals]
tags: [python, gil, free-threading, pep-703, threading, cpython, pytorch, concurrency]
description: "순수 파이썬 CPU 작업은 GIL 때문에 스레드를 늘려도 빨라지지 않는다. GIL이 무엇을 지키는지, PEP 703 free-threaded 빌드(3.13t·3.14t)가 그것을 어떻게 대신하는지, 그 대가로 무엇이 비싸지는지를 3.14와 3.14t 실측으로 정리한다."
---

> - **다루는 API**: `threading`, `concurrent.futures.ThreadPoolExecutor`, `sys.getswitchinterval`, `sys._is_gil_enabled`, `sys._is_immortal`, `PYTHON_GIL`, `torch.set_num_threads`
{: .prompt-tip }

> 전처리 함수가 느려서 `ThreadPoolExecutor(max_workers=8)`로 감쌌다. 작업 관리자를 보면 CPU 하나만 바쁘게 돈다. 걸린 시간도 스레드 1개일 때와 같다. 같은 스레드 풀에서 `time.sleep`으로 기다리는 작업은 8스레드로 8배 가까이 빨라진다. 둘의 차이는 GIL(Global Interpreter Lock)이 언제 잡히고 언제 풀리는지에 있다.

이 글은 GIL이 무엇을 보호하고 언제 풀리는지 CPython 소스로 확인하고, PEP 703의 free-threaded 빌드가 GIL 없이 같은 것을 어떻게 지키는지 정리한다. 실측은 CPython 3.14.3 일반 빌드와 free-threaded 빌드(실행 파일 `python3.14t`)로 했다. free-threaded 빌드는 3.13에서 실험 단계로 처음 배포되었고, PEP 779에 따라 3.14부터 공식 지원 단계(phase II)가 되었다. 3.13t도 구조는 같지만 이 글의 수치는 모두 3.14t 기준이다.

## 1. 문제 재현: 스레드를 늘려도 시간이 그대로이다

총 작업량을 고정하고 스레드 수만 바꾼다. 작업은 정수 연산만 하는 순수 파이썬 루프이다. 800만 번 반복을 스레드 T개가 똑같이 나눠 맡는다.

```python
# bench_threads.py (발췌)
from concurrent.futures import ThreadPoolExecutor
import time

def work(n):
    # 순수 파이썬 정수 루프: 바이트코드만 돈다
    s = 0
    for i in range(n):
        s += i * i % 7
    return s

def run(total, t):
    chunk = total // t
    with ThreadPoolExecutor(max_workers=t) as ex:
        t0 = time.perf_counter()
        list(ex.map(work, [chunk] * t))
        return time.perf_counter() - t0
```

측정 조건은 다음과 같다. 실행할 때마다 새 프로세스를 띄우고 작업량 1/8로 워밍업한 뒤 한 번 잰다. 다른 작업의 배경 부하가 한 조건에 몰리지 않도록 빌드와 스레드 수를 번갈아 돌린다. 조건마다 7회 반복하고 중앙값을 적는다.

```text
build      T=1          T=2          T=4          T=8          T=16        
3.14       0.579s      0.552s      0.537s      0.541s      0.549s     
3.14t      0.544s      0.316s      0.174s      0.094s      0.065s     
3.14t+GIL  0.532s      0.549s      0.586s      0.573s      0.572s
```

일반 빌드(3.14)는 스레드를 16개로 늘려도 0.54~0.58초에 머문다. 8코어 CPU에서 코어 하나만 일한다는 뜻이다. 같은 코드가 free-threaded 빌드(3.14t)에서는 8스레드 0.094초, 16스레드 0.065초로 줄어든다. 세 번째 줄은 free-threaded 빌드에서 GIL을 다시 켠 경우이다(`PYTHON_GIL=1`, 4장). GIL이 켜지면 같은 실행 파일도 일반 빌드와 같은 모양이 된다. 차이를 만드는 것은 빌드가 아니라 GIL이다.

## 2. GIL이 보호하는 것

### 2.1 참조 카운트

CPython 객체는 모두 `PyObject` 헤더로 시작한다. 일반 빌드의 헤더는 참조 카운트 `ob_refcnt`와 타입 포인터 `ob_type` 두 필드로 되어 있고 크기는 16바이트이다(`Include/object.h`). 객체를 변수에 담거나 함수 인자로 넘길 때마다 `Py_INCREF`가 참조 카운트를 1 올린다. 카운트가 0이 된 객체는 즉시 해제된다. 3.14 일반 빌드의 `Py_INCREF`는 다음과 같다(`Include/refcount.h`에서 64비트 경로만 발췌).

```c
PY_UINT32_T cur_refcnt = op->ob_refcnt;
if (cur_refcnt >= _Py_IMMORTAL_INITIAL_REFCNT) {
    // the object is immortal
    return;
}
op->ob_refcnt = cur_refcnt + 1;
```

읽고 더하고 쓰는 평범한 메모리 연산이고 원자적(atomic) 명령이 아니다. 두 스레드가 같은 객체의 참조 카운트를 동시에 올리면 한쪽이 올린 값이 사라질 수 있다. 카운트가 실제보다 작아지면 아직 쓰는 객체가 해제되고, 커지면 메모리가 새어 나간다. 모든 `Py_INCREF`를 원자 연산으로 바꾸면 단일 스레드 코드가 크게 느려진다. CPython은 그 대신 "한 순간에 바이트코드를 실행하는 스레드는 하나"라는 규칙을 택했다. 그 규칙을 강제하는 락이 GIL이다. 참조 카운트뿐 아니라 `list`·`dict` 내부 상태, 할당기 pymalloc, 타입 캐시 같은 인터프리터 전역 상태도 이 규칙을 전제로 한다.

### 2.2 switch interval: GIL을 넘기는 방식

GIL을 잡은 스레드는 스스로 놓기 전까지 계속 실행한다. 기다리는 스레드는 `Python/ceval_gil.c`의 `take_gil()`에서 조건 변수를 정해진 시간만큼 기다린다. 그 시간 안에 GIL이 넘어오지 않으면 GIL을 가진 스레드에게 "놓으라"는 요청(drop request)을 건다.

```c
// Python/ceval_gil.c, take_gil() 발췌
int timed_out = 0;
COND_TIMED_WAIT(gil->cond, gil->mutex, interval, timed_out);

/* If we timed out and no switch occurred in the meantime, it is time
   to ask the GIL-holding thread to drop it. */
```

이 `interval`이 switch interval이다. 기본값은 5ms이고 `sys.getswitchinterval()`로 읽는다. 요청을 받은 스레드는 eval loop가 eval breaker를 확인하는 지점(루프 뒤로 점프, 함수 호출 등)에서 GIL을 내려놓는다. 4스레드가 CPU 작업을 나눠 맡아도 그림 1 위쪽처럼 5ms 단위로 차례를 돌 뿐이다. 총 실행 시간은 1스레드와 같고 GIL을 넘겨주는 비용만 더해진다.

![GIL 빌드와 free-threaded 빌드의 스레드 타임라인](/assets/img/posts/python-gil-free-threading/gil-timeline.webp)
_그림 1. GIL 빌드에서는 스레드가 switch interval마다 차례로 바이트코드를 실행한다. free-threaded 빌드에서는 네 스레드가 동시에 실행된다. (출처: 직접 작성, 개념도)_

차례를 기다리는 비용은 지연 시간(latency)으로 드러난다. CPU 작업 스레드 하나가 도는 동안, 다른 스레드가 1ms씩 자고 깨는 데 걸리는 시간을 쟀다(200회, 중앙값과 95백분위).

```python
# bench_latency.py (발췌)
def spin(stop):
    x = 0
    while not stop.is_set():
        x += 1

def measure(n_spin, samples=200):
    ...  # spin 스레드 n_spin개 시작
    for _ in range(samples):
        t0 = time.perf_counter()
        time.sleep(0.001)
        lat.append((time.perf_counter() - t0) * 1000)
```

```text
[3.14 switchinterval=0.005]
spin=0 1.52 1.62
spin=1 15.58 16.18
[3.14 switchinterval=0.0005]
spin=0 1.52 1.62
spin=1 1.52 1.60
[3.14t switchinterval=0.005]
spin=0 1.52 1.61
spin=1 1.52 1.62
...
```

(3.14t의 switchinterval=0.0005 결과도 1.52ms로 같아 `...`로 줄였다.)

혼자 돌 때는 1ms를 자고 깨는 데 1.52ms가 걸린다. CPU 스레드가 하나 끼면 일반 빌드에서는 15.58ms로 늘어난다. 깨어난 스레드가 GIL을 다시 얻어야 다음 바이트코드를 실행할 수 있기 때문이다. switch interval을 0.5ms로 줄이면 1.52ms로 돌아온다. free-threaded 빌드에서는 처음부터 차이가 없다.

15.58ms라는 결과는 5ms 간격만으로 설명되지 않는다. switch interval을 바꿔 가며 같은 실험을 반복했다(3.14, CPU 스레드 1개).

```text
## latency vs switchinterval (3.14, ms: median p95)
0.0005 spin=1 1.52 1.62
0.0009 spin=1 1.52 1.64
0.001 spin=1 15.60 16.18
0.002 spin=1 15.59 16.08
0.005 spin=1 15.59 16.11
0.01 spin=1 15.58 16.10
0.02 spin=1 31.09 31.82
```

| switch interval | 깨어남 지연 (중앙값) | 95백분위 |
|---:|---:|---:|
| 0.5 ms | **1.52 ms** | 1.62 ms |
| 0.9 ms | **1.52 ms** | 1.64 ms |
| 1 ms | 15.60 ms | 16.18 ms |
| 2 ms | 15.59 ms | 16.08 ms |
| 5 ms (기본) | 15.59 ms | 16.11 ms |
| 10 ms | 15.58 ms | 16.10 ms |
| 20 ms | 31.09 ms | 31.82 ms |

지연은 switch interval이 1ms 미만이면 사라지고, 1~10ms에서는 약 15.6ms, 20ms에서는 약 31ms로 계단처럼 움직인다. Windows의 `PyCOND_TIMEDWAIT`(`Python/condvar.h`)는 마이크로초를 `(DWORD)(us/1000)`으로 바꿔 밀리초 단위 `SleepConditionVariableSRW`에 넘긴다. 1ms 미만은 0ms가 되어 바로 시간 초과로 처리되고, 1ms 이상은 Windows 기본 타이머 주기(약 15.6ms)의 배수로 올림되는 것으로 보인다. 타이머 주기 부분은 측정값에서 거꾸로 추정한 해석이다. Linux는 `pthread_cond_timedwait`을 쓰므로 계단 폭이 다를 것이다. 어느 OS든 "CPU 작업 스레드가 하나라도 GIL을 쥐고 있으면 I/O 스레드의 응답이 switch interval 이상 늦어진다"는 구조는 같다.

### 2.3 GIL을 놓는 지점

GIL은 바이트코드를 실행할 때만 필요하다. 파이썬 객체를 건드리지 않는 C 코드는 GIL을 놓고 실행해도 된다. C API에는 이때 쓰는 매크로 한 쌍이 있다(`Include/ceval.h`의 주석).

```c
Py_BEGIN_ALLOW_THREADS
...blocking system call here...
Py_END_ALLOW_THREADS
```

`time.sleep`, 파일·소켓 I/O, `zlib` 압축, `hashlib` 해시 같은 표준 라이브러리 함수가 이 블록 안에서 일한다. PyTorch도 같다. 파이썬 바인딩 생성기 `tools/autograd/gen_python_functions.py`는 연산마다 다음 모양의 dispatch 람다를 만든다.

```cpp
auto dispatch_{name} = []({lambda_formals}) -> {lambda_return} {
  pybind11::gil_scoped_release no_gil;
  return {dispatch_callee}({dispatch_args});
};
```

`gil_scoped_release`가 살아 있는 동안 GIL이 풀린다. 인자 파싱이 끝난 뒤 실제 커널(행렬곱, 합성곱, CUDA 커널 실행 요청)은 GIL 없이 돈다. 그래서 GIL 빌드에서도 torch 연산은 스레드로 나누면 병렬로 실행된다. 3.12 venv(일반 빌드)에서 확인한다.

```python
# bench_torch_release.py (발췌)
torch.set_num_threads(1)  # intra-op 병렬을 끄고 스레드 효과만 본다
A = torch.randn(512, 512)

def torch_mm(k):
    for _ in range(k):
        A @ A

def py_loop(k):
    s = 0
    for i in range(k * 60_000):
        s += i * i % 7

def sleep_io(k):
    for _ in range(k):
        time.sleep(0.01)

def _init():
    torch.set_num_threads(1)  # OpenMP 스레드 수는 스레드마다 따로라 worker에서도 정한다

def run(fn, total, t):
    with ThreadPoolExecutor(t, initializer=_init) as ex:
        ...
```

```text
torch 2.11.0+cu128 intra-op threads 1
torch_mm  T=1:0.136s(x1.00)  T=2:0.080s(x1.71)  T=4:0.049s(x2.76)  T=8:0.029s(x4.67)
py_loop   T=1:0.249s(x1.00)  T=2:0.299s(x0.83)  T=4:0.270s(x0.92)  T=8:0.294s(x0.85)
sleep_io  T=1:0.654s(x1.00)  T=2:0.329s(x1.99)  T=4:0.164s(x3.99)  T=8:0.083s(x7.92)
```

| 작업 (3.12, GIL 빌드) | 1스레드 | 8스레드 | 속도 향상 |
|---|---:|---:|---:|
| 512×512 행렬곱 64회 | 0.136 s | 0.029 s | 4.67배 |
| 순수 파이썬 루프 | 0.249 s | 0.294 s | 0.85배 |
| `time.sleep(0.01)` 64회 | 0.654 s | 0.083 s | **7.92배** |

같은 GIL 빌드에서 `time.sleep`은 8스레드로 7.92배, torch 행렬곱은 4.67배 빨라진다. 순수 파이썬 루프는 오히려 느려진다(0.85배). 행렬곱이 8배에 못 미치는 것은 스레드마다 인자 파싱·결과 텐서 생성처럼 GIL을 잡는 구간이 남고, 8코어가 메모리 대역폭을 나눠 쓰기 때문으로 보인다.

이 실험에서 함정 하나를 만났다. 처음에는 `torch.set_num_threads(1)`을 메인 스레드에서만 불렀는데, 행렬곱이 스레드 수와 상관없이 빨랐다. worker 스레드 안에서 행렬곱 한 번에 걸리는 시간을 직접 쟀다.

```python
# omp_check.py (발췌)
torch.set_num_threads(1)
A = torch.randn(512, 512)
def in_thread(init):
    out = []
    def f():
        if init: torch.set_num_threads(1)
        out.append(mm64())  # 행렬곱 64회 평균(ms)
    t = threading.Thread(target=f); t.start(); t.join()
    return out[0]
```

```text
main thread             : 2.192 ms/matmul
new thread              : 0.631 ms/matmul
new thread + set_num(1) : 2.248 ms/matmul
```

메인 스레드에서 1스레드로 묶은 행렬곱은 2.2ms이다. 새로 만든 파이썬 스레드에서는 다시 여러 코어를 써서 0.63ms가 걸린다. 이 빌드(Windows, MSVC OpenMP)에서는 OpenMP 스레드 수 설정이 호출한 스레드에만 적용되는 것으로 보인다. 파이썬 스레드마다 torch 연산을 돌린다면 스레드 안에서 `torch.set_num_threads`를 다시 불러야 코어를 과하게 나눠 쓰지(oversubscription) 않는다.

## 3. PEP 703: GIL 없이 참조 카운트를 지키는 방법

PEP 703(Making the Global Interpreter Lock Optional in CPython)은 GIL을 빼되 단일 스레드 성능을 크게 잃지 않는 설계를 제안했다. 동기로 든 사례에는 PyTorch도 있다. PEP는 PyTorch에서 "Python is commonly used to orchestrate ~8 GPUs and ~64 CPU threads"라는 Zachary DeVito의 말을 인용한다. 핵심 장치는 다섯 가지이다.

### 3.1 biased reference counting

**biased reference counting**(BRC)은 객체를 만든 스레드를 그 객체의 소유자로 정하고, 소유 스레드의 카운트와 다른 스레드의 카운트를 따로 둔다. PEP 703에 따르면 2018년 Choi·Shull·Torrellas가 처음 제안한 기법이다. 대부분의 객체는 만든 스레드 안에서만 쓰인다는 관찰에 기댄다. 소유 스레드 id와 두 갈래 카운트 등을 담느라 3.14t의 `PyObject` 헤더는 32바이트로 커졌다.

```c
// Include/object.h, Py_GIL_DISABLED일 때
struct _object {
    uintptr_t ob_tid;           // 소유 스레드 id
    uint16_t ob_flags;
    PyMutex ob_mutex;           // per-object lock
    uint8_t ob_gc_bits;         // gc-related state
    uint32_t ob_ref_local;      // local reference count
    Py_ssize_t ob_ref_shared;   // shared (atomic) reference count
    PyTypeObject *ob_type;
};
```

![GIL 빌드와 free-threaded 빌드의 PyObject 헤더](/assets/img/posts/python-gil-free-threading/pyobject-header.webp)
_그림 2. free-threaded 빌드의 객체 헤더는 소유 스레드 id, 객체 락, 두 갈래 참조 카운트를 담아 16바이트에서 32바이트가 된다. (출처: CPython Include/object.h를 바탕으로 직접 작성)_

`Py_INCREF`도 두 갈래로 나뉜다(`Include/refcount.h`의 `Py_GIL_DISABLED` 경로).

```c
uint32_t local = _Py_atomic_load_uint32_relaxed(&op->ob_ref_local);
uint32_t new_local = local + 1;
if (new_local == 0) {
    // local is equal to _Py_IMMORTAL_REFCNT_LOCAL: do nothing
    return;
}
if (_Py_IsOwnedByCurrentThread(op)) {
    _Py_atomic_store_uint32_relaxed(&op->ob_ref_local, new_local);
}
else {
    _Py_atomic_add_ssize(&op->ob_ref_shared, (1 << _Py_REF_SHARED_SHIFT));
}
```

소유 스레드는 `ob_ref_local`에 평범하게 저장한다(relaxed store). 다른 스레드만 `ob_ref_shared`에 원자적으로 더한다(`lock xadd`). 객체 크기가 늘어난 것은 파이썬에서도 확인할 수 있다.

```python
# sizes.py
import sys
print(sys.version.split()[0], "gil" if sys._is_gil_enabled() else "nogil",
      "object()", sys.getsizeof(object()), "int 10**30", sys.getsizeof(10**30), "[]", sys.getsizeof([]))
```

```text
3.14.3 gil object() 16 int 10**30 40 [] 56
3.14.3 nogil object() 32 int 10**30 56 [] 56
```

`object()`는 16바이트에서 32바이트, 큰 정수는 40바이트에서 56바이트가 된다. 빈 리스트는 56바이트로 같다. 일반 빌드는 GC 대상 객체의 헤더 앞에 16바이트짜리 GC 연결 정보를 따로 붙이는데, free-threaded 빌드는 이 정보를 `ob_tid`·`ob_gc_bits` 자리에 넣기 때문으로 보인다(`ob_tid` 주석: "It is also used by the GC").

### 3.2 immortal 객체

`None`, `True`, 작은 정수, 정적 타입 객체는 모든 스레드가 끊임없이 참조한다. 이 객체들의 카운트를 원자적으로 올리면 모든 코어가 캐시 라인 하나를 두고 다툰다. PEP 683과 PEP 703은 이런 객체를 **immortal**로 표시하고 참조 카운트를 아예 바꾸지 않는다. free-threaded 빌드는 `ob_ref_local`을 `UINT32_MAX`로 두어 immortal임을 표시한다. 위 코드의 `new_local == 0` 분기가 이 경우이다.

```python
# envcheck.py (발췌)
print("_is_immortal(None) =", sys._is_immortal(None))
print("getrefcount(None) =", sys.getrefcount(None))
x = object()
print("getrefcount(object()) =", sys.getrefcount(x))
```

```text
_is_immortal(None) = True
getrefcount(None) = 3221225472
getrefcount(object()) = 2
```

두 빌드 모두 같은 값을 출력했다. `None`의 참조 카운트는 실제 참조 수가 아니라 immortal 표시값이다. 3.12 venv에서는 같은 코드가 `4294967295`를 출력했다. immortal 객체는 3.12에서 일반 빌드에도 들어왔고, 표시값은 버전마다 다르다.

### 3.3 deferred reference counting

함수·코드 객체·모듈처럼 수명이 길고 여러 스레드가 함께 쓰는 객체는 immortal로 만들 수 없다(모듈을 내릴 수 있어야 한다). PEP 703은 이런 객체에 **deferred reference counting**을 쓴다. 인터프리터 스택에 올릴 때는 카운트를 바꾸지 않고, 순환 GC가 돌 때 스택을 훑어 실제 참조를 센다.

### 3.4 객체별 락과 critical section

`list.append`나 `dict` 갱신처럼 객체 내부를 바꾸는 작업은 GIL 대신 객체마다 있는 1바이트 락 `ob_mutex`로 보호한다. C 코드에서는 `Py_BEGIN_CRITICAL_SECTION(op)` 매크로로 쓴다(`Include/cpython/critical_section.h`). 락 두 개를 잡다가 생기는 교착을 피하려고, 스레드가 critical section 안에서 블록되면 잡고 있던 락을 잠시 풀어 준다(PEP 703의 Python Critical Sections 절). 이 설계 덕분에 `list`·`dict`의 내부 구조는 깨지지 않는다. 다만 "여러 바이트코드에 걸친 연산이 원자적"이라는 보장은 없다(5.3절).

### 3.5 mimalloc과 QSBR

일반 빌드의 할당기 pymalloc은 GIL을 전제로 한다. free-threaded 빌드는 이를 스레드 안전한 범용 할당기 mimalloc으로 바꿨다. `list`·`dict`는 락 없이 읽는 경로(optimistic read)를 두기 때문에, 다른 스레드가 읽는 중일 수 있는 메모리를 바로 돌려줄 수 없다. 이런 메모리는 모든 스레드가 안전 지점을 지날 때까지 해제를 미룬다. 3.14 free-threading 문서는 이를 QSBR(quiescent state-based reclamation)이라 부르고, 메모리 사용이 늘어나는 원인 중 하나로 든다.

## 4. 같은 벤치마크를 3.14t에서

free-threaded 빌드인지는 두 단계로 확인한다. `sysconfig`의 `Py_GIL_DISABLED`는 "GIL 없이 빌드되었는가"이고, `sys._is_gil_enabled()`는 "지금 이 프로세스에서 GIL이 꺼져 있는가"이다. 빌드가 free-threaded여도 GIL은 실행 중에 다시 켜질 수 있다.

```python
# envcheck.py (발췌)
import sys, sysconfig
print(sys.version)
print("Py_GIL_DISABLED =", sysconfig.get_config_var("Py_GIL_DISABLED"))
print("_is_gil_enabled =", sys._is_gil_enabled())
print("switchinterval =", sys.getswitchinterval())
```

```text
3.14.3 (main, Mar 24 2026, 22:56:56) [MSC v.1944 64 bit (AMD64)]
Py_GIL_DISABLED = 0
_is_gil_enabled = True
switchinterval = 0.005

3.14.3 free-threading build (main, Mar 24 2026, 22:58:03) [MSC v.1944 64 bit (AMD64)]
Py_GIL_DISABLED = 1
_is_gil_enabled = False
switchinterval = 0.005

3.14.3 free-threading build (main, Mar 24 2026, 22:58:03) [MSC v.1944 64 bit (AMD64)]
Py_GIL_DISABLED = 1
_is_gil_enabled = True
switchinterval = 0.005
```

세 번째 실행은 같은 `python3.14t`를 `PYTHON_GIL=1` 환경 변수로 띄운 결과이다. `-X gil=1` 옵션도 같다. 반대로 free-threading을 지원한다고 표시하지 않은 C 확장 모듈을 import 하면 인터프리터가 GIL을 자동으로 다시 켜고 경고를 출력한다(3.14 free-threading HOWTO). 이 상태에서는 free-threaded 빌드를 쓰고 있어도 스레드가 병렬로 돌지 않는다. 운영 코드에서는 시작할 때 `sys._is_gil_enabled()`를 로그에 남겨 두는 편이 안전하다.

1장의 측정을 그래프로 그리면 그림 3과 같다.

![빌드별 스레드 수와 실행 시간](/assets/img/posts/python-gil-free-threading/thread-scaling.webp)
_그림 3. 총 작업량을 고정한 순수 파이썬 루프. free-threaded 빌드만 스레드 수에 따라 빨라진다. (출처: 직접 작성, 7회 중앙값)_

| 스레드 수 | 3.14 (GIL) | 3.14t | 3.14t 속도 향상 | 3.14t + `PYTHON_GIL=1` |
|---:|---:|---:|---:|---:|
| 1 | 0.579 s | 0.544 s | 1.00배 | 0.532 s |
| 2 | 0.552 s | 0.316 s | 1.72배 | 0.549 s |
| 4 | 0.537 s | 0.174 s | 3.13배 | 0.586 s |
| 8 | 0.541 s | 0.094 s | 5.79배 | 0.573 s |
| 16 | 0.549 s | **0.065 s** | **8.37배** | 0.572 s |

8스레드에서는 5.79배로, 물리 코어 8개의 이론상 최대(8배)에 못 미친다. 16스레드에서는 SMT(코어당 하드웨어 스레드 2개) 덕분에 8.37배까지 오른다. 이 실험은 스레드끼리 공유하는 객체가 거의 없는 경우이다. 공유가 생기면 결과가 달라진다(5.2절).

## 5. 무엇이 비싸지는가

### 5.1 단일 스레드 오버헤드

스레드를 하나만 쓰는 코드는 free-threaded 빌드에서 손해를 본다. 헤더가 커지고 참조 카운트에 소유 스레드 확인이 붙는다. `dict`·`list` 연산에는 락도 붙는다. 3.14 free-threading HOWTO는 pyperformance 평균 오버헤드를 macOS aarch64 약 1%, x86-64 Linux 약 8%로 적는다. PEP 779는 phase II 조건으로 단일 스레드 성능 저하 15% 이내, 메모리 증가 20% 이내를 두었다.

여기서는 작은 함수 6개를 각각 7회 돌려 중앙값을 비교했다(ms, 단일 스레드).

```python
# bench_single.py (발췌)
def attr_access(n=1_000_000):
    p = P()
    for i in range(n):
        p.x = p.x + 1
    return p.x

def list_alloc(n=300_000):
    return [[i, i + 1] for i in range(n)]
```

| 벤치마크 | 3.14 | 3.14t | 3.14t / 3.14 | 3.14t + GIL |
|---|---:|---:|---:|---:|
| 정수 루프 `loop_int` | 104.9 | 109.0 | 1.04 | 103.5 |
| 함수 호출 `call_func` | 46.3 | 49.9 | 1.08 | 48.4 |
| 속성 읽기·쓰기 `attr_access` | 25.2 | 31.6 | **1.25** | 32.0 |
| dict 삽입·조회 `dict_ops` | 53.9 | 58.6 | 1.09 | 55.9 |
| 작은 리스트 생성 `list_alloc` | 52.6 | 28.9 | 0.55 | 33.6 |
| 문자열 join `str_join` | 31.2 | 28.1 | 0.90 | 29.0 |

정수 루프와 함수 호출은 4~8% 느리다. 인스턴스 속성 읽기·쓰기는 25% 느리다. 반대로 작은 리스트를 대량으로 만드는 `list_alloc`은 free-threaded 빌드가 45% 빠르다. 할당기가 pymalloc에서 mimalloc으로 바뀌고 GC 대상 객체마다 붙던 16바이트 GC 연결 정보가 사라진 영향으로 보이지만, 이 실험만으로 어느 쪽 영향인지 가려내지는 못했다. 마이크로벤치마크 6개는 pyperformance 평균을 대신하지 못한다. "워크로드에 따라 -45%부터 +25%까지 갈린다" 정도로 읽어야 한다.

`PYTHON_GIL=1`로 GIL을 켠 3.14t는 단일 스레드에서 3.14t와 비슷하다. GIL을 켜도 객체 헤더와 할당기는 free-threaded 빌드의 것을 그대로 쓰기 때문이다. GIL을 켠다고 일반 빌드의 단일 스레드 성능이 돌아오지는 않는다.

### 5.2 같은 객체를 여러 스레드가 건드릴 때

BRC는 "객체는 대부분 만든 스레드에서만 쓰인다"는 가정에 기댄다. 가정이 깨지는 경우를 일부러 만들었다. 8스레드가 총 200만 번의 `append`나 `+= 1`을 하되, 각자 자기 객체를 쓰는 경우와 객체 하나를 함께 쓰는 경우를 비교한다(5회 중앙값, ms).

```python
# bench_contention.py (발췌)
class Box:
    def __init__(self): self.x = 0

shared_list, shared_box = [], Box()

def local_attr(n):
    b = Box()
    for i in range(n): b.x += 1

def shared_attr(n):
    b = shared_box
    for i in range(n): b.x += 1
```

```text
## contention (ms: T=1 T=8)
[3.14]
local_append 87.8 76.4
shared_append 80.8 81.1
local_attr 53.8 80.3
shared_attr 55.2 65.2
[3.14t]
local_append 72.9 25.8
shared_append 76.7 351.0
local_attr 72.7 17.4
shared_attr 81.7 950.3
```

![3.14t에서 공유 객체 경합](/assets/img/posts/python-gil-free-threading/shared-object-contention.webp)
_그림 4. 3.14t에서 8스레드가 같은 객체 하나를 갱신하면 1스레드보다 4.6~11.6배 느려진다. (출처: 직접 작성, 5회 중앙값)_

| 연산 (3.14t) | 1스레드 | 8스레드, 각자 객체 | 8스레드, 공유 객체 |
|---|---:|---:|---:|
| 리스트 `append` | 76.7 ms | **25.8 ms** | 351.0 ms |
| 속성 `+= 1` | 81.7 ms | **17.4 ms** | 950.3 ms |

각자 객체를 쓰면 8스레드에서 2.8~4.2배 빨라진다. 같은 객체 하나를 쓰면 1스레드보다 4.6배(`append`)에서 11.6배(속성 갱신) 느려진다. 일반 빌드는 `local_attr`이 느려진 것을 빼면 1스레드와 비슷하다. free-threaded 빌드에서 공유 객체가 느린 것은 캐시 라인 경합 때문으로 보인다. 소유하지 않은 스레드는 `ob_ref_shared`를 원자적으로 고치고, `list.append`는 그 리스트의 `ob_mutex`를 잡는다. 같은 캐시 라인을 8코어가 번갈아 독점하려 하므로 코어 사이에서 캐시 라인이 계속 오간다. 실제 병목이 참조 카운트와 락 중 어느 쪽인지는 이 실험으로 가려내지 못했다.

실전에서는 스레드마다 결과를 지역 리스트에 모은 뒤 마지막에 합치거나, `queue.Queue`처럼 경합을 전제로 만든 자료 구조를 쓴다. 이 습관은 GIL 빌드에서도 손해가 없다.

### 5.3 경쟁 조건은 그대로이다

GIL은 인터프리터 내부를 보호할 뿐, 사용자 코드의 연산을 원자적으로 만들어 주지 않는다. `c.x += 1`은 바이트코드 여러 개이다.

```python
# dis_inc.py
import dis
def inc(c):
    c.x += 1
dis.dis(inc)
```

```text
  2           RESUME                   0

  3           LOAD_FAST_BORROW         0 (c)
              COPY                     1
              LOAD_ATTR                0 (x)
              LOAD_SMALL_INT           1
              BINARY_OP               13 (+=)
              SWAP                     2
              STORE_ATTR               0 (x)
              LOAD_CONST               1 (None)
              RETURN_VALUE
```

`LOAD_ATTR`와 `STORE_ATTR` 사이에 다른 스레드가 끼어들면 갱신 하나가 사라진다. 8스레드가 100만 번씩 더해 보았다.

```python
# race.py (발췌)
N, T = 1_000_000, 8
def inc():
    for _ in range(N): c.x += 1
lock = threading.Lock()
def inc_lock():
    for _ in range(N):
        with lock: c.x += 1
```

```text
gil=True no lock: expected=8,000,000 got=8,000,000
gil=True lock   : expected=8,000,000 got=8,000,000
gil=False no lock: expected=8,000,000 got=1,852,313
gil=False lock   : expected=8,000,000 got=8,000,000
```

free-threaded 빌드에서는 800만 번 중 185만 번만 남았다. 일반 빌드는 이번 실행에서 정확한 값을 냈다. 그렇다고 GIL 빌드가 이 코드를 보호한다는 뜻은 아니다. CPython eval loop는 GIL 양보 요청을 함수 진입·루프 뒤로 점프 같은 지점에서만 확인하므로, `LOAD_ATTR`와 `STORE_ATTR` 사이에서 스레드가 바뀌는 일이 드물 뿐이다. 언제 양보하는지는 CPython의 구현 세부 사항이고 언어가 보장하지 않는다. GIL 빌드에서 우연히 맞던 코드가 free-threaded 빌드에서 바로 틀리기 시작한다. 공유 상태를 바꾸는 코드에는 두 빌드 모두 `threading.Lock`이 필요하다.

## 6. PyTorch와의 관계

### 6.1 학습 루프는 원래 GIL을 크게 타지 않는다

2.3절에서 본 대로 torch 연산은 커널을 실행하는 동안 GIL을 놓는다. GPU 학습 루프에서 파이썬 스레드가 하는 일은 커널을 큐에 넣고 다음 줄로 가는 것이다. 이때도 GIL은 필요하지만, 메인 스레드 하나만 돌면 다툴 상대가 없다. 그래서 단일 프로세스 학습 루프를 free-threaded 빌드로 옮겨도 빨라질 부분이 거의 없다. 오히려 5.1절의 단일 스레드 오버헤드만 생길 수 있다.

### 6.2 수혜가 큰 곳

GIL은 파이썬 코드를 여러 갈래로 동시에 돌려야 할 때 실제로 병목이 된다.

- **데이터 전처리**: 이미지 디코딩 후 파이썬으로 짠 증강·토크나이즈·샘플 조립. 지금은 `DataLoader(num_workers=N)`이 프로세스를 띄워 GIL을 피한다. 대신 데이터셋을 pickle로 넘기고 공유 메모리로 텐서를 돌려받는 비용이 든다([다음 글]({% post_url 2025-03-06-python-multiprocessing-start-methods %})). free-threaded 빌드라면 같은 일을 스레드로 하면서 메모리를 그대로 공유할 수 있다.
- **추론 서버**: 요청마다 파이썬 전·후처리를 하고 모델을 호출하는 서버. GIL 빌드에서는 전처리 스레드끼리 GIL을 두고 다퉈 2.2절의 꼬리 지연(tail latency)이 생긴다.
- **여러 GPU를 한 프로세스에서 다루는 코드**: PEP 703이 인용한 "~8 GPUs and ~64 CPU threads" 상황이다. GPU마다 파이썬 스레드를 두면 커널을 큐에 넣는 파이썬 코드가 GIL을 두고 다툰다.

### 6.3 free-threaded용 torch 휠 현황

PyTorch 쪽 지원은 아직 바뀌는 중이다. 공식 자료에서 확인한 내용만 적는다.

- PyTorch 2.10.0 릴리스 노트는 "Python 3.14t (freethreaded build) is experimentally supported"라고 적는다.
- PyTorch 2.13.0 릴리스 노트는 호환성이 깨지는 변경으로 3.13t 바이너리 빌드 중단을 알리고, free-threaded 인터프리터 사용자에게 3.14t로 옮기라고 안내한다.
- Python free-threading 호환성 추적 표(py-free-threading.github.io)는 PyTorch의 첫 지원 버전을 2.6.0으로 적는다.
- 설치된 PyTorch 2.11 `torch/__init__.py`의 `torch.compile`은 free-threaded 빌드에서 3.13.3 미만이면 `RuntimeError`를 낸다.

C 확장 쪽에서는 `torch/csrc/Module.cpp`가 free-threaded 빌드에서 `PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED)`를 호출한다. 이 표시가 있어야 4장에서 본 "GIL 자동 재활성화"가 일어나지 않는다. `torch._dynamo`의 C 모듈들도 같은 호출을 한다.

이 글의 torch 실험은 버전(2.11.0, Python 3.12)을 고정해 둔 공용 venv에서 했다. 그래서 3.14t에 torch를 설치해 학습·DataLoader를 스레드로 돌리는 실험은 하지 못했다. 위의 지원 현황은 측정하지 않고 공식 문서에서 인용했다.

## 7. 함정과 체크리스트

- **CPU 작업을 스레드로 나누기 전에 `sys._is_gil_enabled()`를 본다.** 일반 빌드나 GIL이 다시 켜진 3.14t에서는 순수 파이썬 CPU 작업이 빨라지지 않는다(1장).
- **free-threaded 빌드에서 GIL이 몰래 켜질 수 있다.** free-threading을 지원한다고 표시하지 않은 C 확장 하나를 import 하면 GIL이 켜지고 경고만 남는다. `PYTHON_GIL=0`이나 `-X gil=0`으로 강제할 수 있지만, 그 확장이 실제로 스레드 안전한지는 따로 확인해야 한다.
- **GIL은 사용자 코드의 원자성을 보장하지 않는다.** `+=`, `if key not in d: d[key] = ...` 같은 읽기-수정-쓰기에는 락을 건다. GIL 빌드에서 맞게 돌던 것은 우연이다(5.3절).
- **같은 객체 하나에 모든 스레드가 쓰지 않는다.** 공유 리스트·카운터는 free-threaded 빌드에서 1스레드보다 느려질 수 있다. 스레드별로 모은 뒤 합친다(5.2절).
- **단일 스레드 코드는 free-threaded 빌드에서 느려질 수 있다.** 이 환경의 마이크로벤치마크에서 속성 접근이 25% 느렸다. 스레드를 쓰지 않는 학습 스크립트를 굳이 3.14t로 옮길 이유는 적다.
- **I/O와 torch 연산은 GIL 빌드에서도 스레드로 병렬화된다.** 이 경우에는 free-threaded 빌드가 필요 없다. 지연이 문제라면 switch interval 효과(2.2절)를 먼저 확인한다.
- **torch를 스레드에서 쓸 때는 intra-op 스레드 수를 스레드마다 정한다.** 메인 스레드의 `torch.set_num_threads(1)`이 새 스레드에는 적용되지 않았다(2.3절).

## 8. 정리

- GIL은 참조 카운트와 인터프리터 내부 상태를 지키려고 "한 순간에 바이트코드를 실행하는 스레드는 하나"를 강제한다. 순수 파이썬 CPU 작업은 스레드를 16개로 늘려도 0.54~0.58초로 그대로였다.
- GIL은 switch interval(기본 5ms)마다 다른 스레드로 넘어간다. I/O·`time.sleep`·torch 커널처럼 `Py_BEGIN_ALLOW_THREADS`나 `gil_scoped_release` 안의 C 코드는 GIL 없이 돈다.
- PEP 703의 free-threaded 빌드는 biased reference counting, immortal 객체, deferred reference counting, 객체별 락, mimalloc으로 GIL을 대신한다. 같은 루프가 8스레드 5.79배, 16스레드 8.37배 빨라졌다.
- 대가는 단일 스레드 오버헤드(이 환경의 마이크로벤치마크 기준 -45%~+25%), 객체 크기 증가(`object()` 16 → 32바이트), 공유 객체 경합(최대 11.6배 느려짐)이다. 경쟁 조건은 오히려 더 쉽게 드러난다.
- PyTorch 학습 루프는 커널이 원래 GIL을 놓기 때문에 영향이 작다. 이득을 보는 쪽은 전처리·추론 서버·다중 GPU 제어처럼 파이썬 코드가 여러 갈래로 도는 곳이다.

GIL을 피하는 기존 방법은 프로세스를 여러 개 띄우는 것이다. 다음 글 [multiprocessing의 fork·spawn·forkserver]({% post_url 2025-03-06-python-multiprocessing-start-methods %})에서 프로세스를 만드는 세 가지 방식과 DataLoader worker가 멈추는 이유를 다룬다.

## 참고 자료

- [PEP 703 – Making the Global Interpreter Lock Optional in CPython](https://peps.python.org/pep-0703/)
- [PEP 779 – Criteria for supported status for free-threaded Python](https://peps.python.org/pep-0779/)
- [PEP 683 – Immortal Objects, Using a Fixed Refcount](https://peps.python.org/pep-0683/)
- [Python 3.14 문서: Python support for free threading (HOWTO)](https://docs.python.org/3.14/howto/free-threading-python.html)
- [Python 3.14 문서: sys.setswitchinterval, sys._is_gil_enabled](https://docs.python.org/3.14/library/sys.html)
- [CPython 소스: Include/object.h](https://github.com/python/cpython/blob/3.14/Include/object.h)
- [CPython 소스: Include/refcount.h](https://github.com/python/cpython/blob/3.14/Include/refcount.h)
- [CPython 소스: Python/ceval_gil.c](https://github.com/python/cpython/blob/3.14/Python/ceval_gil.c)
- [CPython 소스: Python/condvar.h](https://github.com/python/cpython/blob/3.14/Python/condvar.h)
- [CPython 소스: Include/cpython/critical_section.h](https://github.com/python/cpython/blob/3.14/Include/cpython/critical_section.h)
- [PyTorch 소스: tools/autograd/gen_python_functions.py](https://github.com/pytorch/pytorch/blob/main/tools/autograd/gen_python_functions.py)
- [PyTorch 소스: torch/csrc/Module.cpp](https://github.com/pytorch/pytorch/blob/main/torch/csrc/Module.cpp)
- [PyTorch 2.10.0 릴리스 노트](https://github.com/pytorch/pytorch/releases/tag/v2.10.0)
- [PyTorch 2.13.0 릴리스 노트](https://github.com/pytorch/pytorch/releases/tag/v2.13.0)
- [Python free-threading 호환성 추적 표](https://py-free-threading.github.io/tracking/)
