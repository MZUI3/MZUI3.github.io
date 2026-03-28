---
title: "[Python] multiprocessing의 fork·spawn·forkserver: DataLoader worker가 멈추는 이유"
date: 2025-03-06 21:48:00 +0900
last_modified_at: 2026-03-28 16:24:00 +0900
categories: [Python, Internals]
tags: [python, multiprocessing, fork, spawn, forkserver, dataloader, pytorch, pickle]
description: "fork·spawn·forkserver가 자식 프로세스에 무엇을 넘기는지 정리하고, DataLoader worker가 Windows에서 메인 가드 오류·pickle 오류·느린 시작·메모리 중복을 일으키는 원리를 소스와 실측으로 확인한다."
mermaid: true
---

> - **먼저 읽을 글**: [GIL과 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %})
> - **다루는 API**: `multiprocessing.get_context`, `set_start_method`, `DataLoader(num_workers, persistent_workers, timeout, multiprocessing_context)`
{: .prompt-tip }

> Linux 서버에서 잘 돌던 학습 스크립트를 Windows 노트북에 옮기자마자 `An attempt has been made to start a new process before the current process has finished its bootstrapping phase`라는 긴 오류가 여러 번 찍힌다. 가드를 넣고 나니 이번에는 `collate_fn`으로 넘긴 lambda가 pickle되지 않는다는 오류가 난다. 그것까지 고치면 epoch마다 첫 배치가 5초씩 늦게 나온다. 셋 다 원인은 같다. 자식 프로세스를 만드는 방식, 곧 시작 방식(start method)이 다르다.

파이썬 `multiprocessing`은 자식 프로세스를 만드는 방법을 세 가지 제공한다. `fork`, `spawn`, `forkserver`이다. PyTorch `DataLoader`의 `num_workers > 0`은 이 모듈로 worker 프로세스를 띄운다. 그래서 같은 학습 코드라도 운영체제와 파이썬 버전에 따라 worker가 받는 상태, 지켜야 할 규칙, 시작 비용이 달라진다.

이 글은 Windows에서 실험했다. Windows는 `spawn`만 지원하므로 `fork`와 `forkserver`의 동작은 CPython·PyTorch 소스와 공식 문서로 설명하고, 해당 부분에 "Linux에서만 재현된다"고 적는다.

## 1. 문제 재현: 같은 코드가 Windows에서 죽는다

### 1.1 메인 가드가 없는 DataLoader

Linux에서 흔히 보는 짧은 스크립트이다. 모듈 최상위에서 바로 `DataLoader`를 돈다.

```python
# no_guard.py: 메인 가드 없이 DataLoader worker를 띄운다
import torch
from torch.utils.data import DataLoader, TensorDataset

ds = TensorDataset(torch.arange(8))
loader = DataLoader(ds, batch_size=4, num_workers=2)
for (x,) in loader:
    print("batch", x.tolist())
```

Windows에서 실행하면 146줄짜리 출력이 나오고 종료 코드 1로 끝난다. 같은 traceback이 worker 수만큼(2번) 찍히고, 마지막에 메인 프로세스의 오류가 붙는다. 아래는 첫 traceback의 앞뒤와 마지막 오류만 남기고 `...`로 줄인 것이다.

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\Lib\multiprocessing\spawn.py", line 122, in spawn_main
    exitcode = _main(fd, parent_sentinel)
  ...
  File "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\Lib\multiprocessing\spawn.py", line 297, in _fixup_main_from_path
    main_content = runpy.run_path(main_path,
  ...
  File "D:\pytorch-blog-lab\02-python-multiprocessing-start-methods\no_guard.py", line 7, in <module>
    for (x,) in loader:
  ...
  File "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\Lib\multiprocessing\spawn.py", line 140, in _check_not_importing_main
    raise RuntimeError('''
RuntimeError: 
        An attempt has been made to start a new process before the
        current process has finished its bootstrapping phase.

        This probably means that you are not using fork to start your
        child processes and you have forgotten to use the proper idiom
        in the main module:

            if __name__ == '__main__':
                freeze_support()
                ...
  ...
RuntimeError: DataLoader worker (pid(s) 42628, 44904) exited unexpectedly
```

traceback을 아래에서 위로 읽으면 순서가 보인다. worker 프로세스가 `spawn_main` → `_fixup_main_from_path` → `runpy.run_path`로 `no_guard.py`를 처음부터 다시 실행했다. 그러다 7번째 줄 `for (x,) in loader`에 도달해 worker 안에서 또 worker를 만들려 했다. `_check_not_importing_main()`이 이를 막고 `RuntimeError`를 던졌다. worker 둘이 이렇게 죽자 메인 프로세스는 데이터를 기다리다 `exited unexpectedly`를 냈다.

### 1.2 메인 모듈은 worker마다 다시 실행된다

가드를 넣고 모듈 최상위에 `print`를 하나 둔다.

```python
# reimport.py: 메인 모듈이 worker마다 다시 import되는지 확인
import os
print(f"[top-level] pid={os.getpid()} __name__={__name__}", flush=True)

import torch
from torch.utils.data import DataLoader, TensorDataset

if __name__ == "__main__":
    ds = TensorDataset(torch.arange(8))
    loader = DataLoader(ds, batch_size=4, num_workers=2)
    for (x,) in loader:
        print("batch", x.tolist(), flush=True)
```

```text
[top-level] pid=8976 __name__=__main__
[top-level] pid=41856 __name__=__mp_main__
[top-level] pid=33532 __name__=__mp_main__
batch [0, 1, 2, 3]
batch [4, 5, 6, 7]
```

최상위 `print`가 세 번 찍혔다. 메인 프로세스에서 한 번, worker 둘에서 한 번씩이다. worker에서는 `__name__`이 `"__main__"`이 아니라 `"__mp_main__"`이다. 그래서 `if __name__ == "__main__":` 안쪽은 worker에서 실행되지 않는다. 가드는 관용구가 아니고 spawn이 동작하는 데 필요한 조건이다.

### 1.3 lambda collate_fn

```python
# lambda_collate.py: spawn에서 lambda collate_fn은 pickle되지 않는다
import functools
import torch
from torch.utils.data import DataLoader, TensorDataset, default_collate

def scale_collate(batch, k):
    return default_collate(batch)[0] * k

if __name__ == "__main__":
    ds = TensorDataset(torch.arange(8))
    try:
        bad = DataLoader(ds, batch_size=4, num_workers=2,
                         collate_fn=lambda b: default_collate(b)[0] * 10)
        next(iter(bad))
    except Exception as e:
        print(type(e).__name__, ":", e)

    good = DataLoader(ds, batch_size=4, num_workers=2,
                      collate_fn=functools.partial(scale_collate, k=10))
    print(next(iter(good)).tolist())
```

```text
D:\pytorch-blog-lab\.venv\Lib\site-packages\torch\utils\data\dataloader.py:433: UserWarning: Got pickle error when attempting to start a worker Process. This might be because the worker Process arguments are not picklable. Python 3.14+ changed the multiprocessing start method in non-Mac POSIX platforms to 'forkserver', which requires the worker Process arguments to be picklable. You can also try multiprocessing.set_start_method('fork').
  return _MultiProcessingDataLoaderIter(self)
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\Lib\multiprocessing\spawn.py", line 122, in spawn_main
    exitcode = _main(fd, parent_sentinel)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\qesdf\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\Lib\multiprocessing\spawn.py", line 130, in _main
    preparation_data = reduction.pickle.load(from_parent)
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
OSError: [Errno 9] Bad file descriptor
PicklingError : Can't pickle <function <lambda> at 0x00000253FC9AB4C0>: attribute lookup <lambda> on __main__ failed
[0, 10, 20, 30]
```

출력에는 세 가지가 섞여 있다. 첫째, PyTorch 2.11의 `DataLoader`가 pickle 오류를 잡아 경고를 하나 띄운다. 경고 문구가 Python 3.14의 forkserver 기본값 변경을 직접 언급한다(5장). 둘째, 이미 생성된 자식 프로세스는 부모가 인자를 보내지 못하고 실패하자 파이프가 닫혀 `OSError: [Errno 9] Bad file descriptor`로 죽는다. 셋째, 메인 프로세스가 잡은 실제 원인은 `PicklingError`이다. pickle은 함수를 "모듈 이름 + 속성 이름"으로 저장하는데, lambda는 `__main__`에서 `<lambda>`라는 이름으로 찾을 수 없다. 모듈 최상위 함수를 `functools.partial`로 감싸면 인자를 묶어도 pickle이 된다.

세 증상을 정리하면 다음과 같다.

| 증상 | 직접 원인 | spawn과의 관계 |
|---|---|---|
| bootstrapping phase `RuntimeError` | worker가 메인 모듈 최상위의 `DataLoader` 반복을 다시 실행 | 메인 모듈을 다시 import한다 |
| `PicklingError: Can't pickle <lambda>` | `collate_fn`, `worker_init_fn`, 데이터셋이 pickle 불가 | 인자를 pickle로 보낸다 |
| epoch마다 첫 배치가 수 초 늦음 | worker가 `import torch`부터 다시 함 | 새 인터프리터에서 시작한다 |

## 2. 세 가지 시작 방식

![fork·forkserver·spawn 비교](/assets/img/posts/python-multiprocessing-start-methods/start-methods.webp)
_그림 1. 세 시작 방식은 자식이 무엇을 물려받는지가 다르다. fork는 부모 상태를 통째로, forkserver와 spawn은 pickle로 보낸 인자만 받는다. (출처: Python 문서를 바탕으로 직접 작성)_

### 2.1 무엇이 복사되는가

파이썬 문서의 "Contexts and start methods" 절은 세 방식을 다음처럼 설명한다.

- **fork**: `os.fork()`로 부모 프로세스를 복제한다. 자식은 부모의 메모리, 열린 파일 디스크립터, 락의 현재 상태를 그대로 가진다. 단, 스레드는 `fork()`를 호출한 스레드 하나만 자식에 존재한다. POSIX 전용이다.
- **spawn**: 새 파이썬 인터프리터를 실행한다. 자식은 `Process` 객체의 `run()`에 필요한 것만 pickle로 받는다. 메인 모듈은 `__mp_main__`이라는 이름으로 다시 import된다.
- **forkserver**: 처음 필요할 때 단일 스레드 서버 프로세스를 하나 띄운다. 이후 자식이 필요하면 서버가 자신을 fork해 만든다. 서버는 단일 스레드이므로 fork해도 안전하다. 인자는 spawn처럼 pickle로 보낸다. POSIX 중 Unix 소켓으로 파일 디스크립터를 넘길 수 있는 플랫폼에서만 쓸 수 있다.

기본값은 플랫폼과 버전에 따라 다르다.

| 플랫폼 | Python ~3.7 | 3.8 ~ 3.13 | 3.14 ~ |
|---|---|---|---|
| Linux 등 POSIX | fork | fork | **forkserver** |
| macOS | fork | spawn | spawn |
| Windows | spawn | spawn | spawn |

macOS는 3.8에서 spawn으로 바뀌었다. 시스템 라이브러리 일부가 fork 이후 안전하지 않다는 이유였다. Linux 등 나머지 POSIX는 3.14에서 forkserver로 바뀌었다. CPython 3.14의 `Lib/multiprocessing/context.py`에서 이 분기를 볼 수 있다.

```python
# CPython 3.14 Lib/multiprocessing/context.py (발췌)
if sys.platform != 'win32':
    ...
    # bpo-33725: running arbitrary code after fork() is no longer reliable
    # on macOS since macOS 10.14 (Mojave). Use spawn by default instead.
    # gh-84559: We changed everyones default to a thread safeish one in 3.14.
    if reduction.HAVE_SEND_HANDLE and sys.platform != 'darwin':
        _default_context = DefaultContext(_concrete_contexts['forkserver'])
    else:
        _default_context = DefaultContext(_concrete_contexts['spawn'])
else:  # Windows
    ...
    _default_context = DefaultContext(_concrete_contexts['spawn'])
```

이 환경에서 확인한 값이다. Windows에서는 `fork` 컨텍스트를 아예 얻을 수 없다(아래 3.2절 `refcount.py` 출력 마지막 줄).

```text
3.12.13 (main, Mar 24 2026, 22:57:53) [MSC v.1944 64 bit (AMD64)]
2.11.0+cu128 Windows-11-10.0.26300-SP0
all: ['spawn'] default: spawn
```

위 출력은 `multiprocessing.get_all_start_methods()`와 `get_start_method()`를 찍은 것이다.

### 2.2 copy-on-write와 참조 카운트

fork가 빠른 이유는 copy-on-write(COW)이다. `fork()` 직후 자식은 부모와 같은 물리 페이지를 공유한다. 운영체제는 어느 쪽이든 페이지에 쓰기를 하는 순간에만 그 페이지를 복사한다. 그래서 10GB 데이터셋을 메모리에 올린 부모가 worker 8개를 fork해도, 읽기만 한다면 물리 메모리는 거의 늘지 않아야 한다.

CPython 객체에서는 이 가정이 깨진다. 모든 객체의 머리에 참조 카운트 `ob_refcnt`가 있고, 객체를 이름에 묶거나 함수 인자로 넘기면 이 값이 바뀐다. 객체를 읽기만 해도 그 객체가 있는 페이지에 쓰기가 일어난다.

```python
# refcount.py: 읽기만 해도 객체 머리(ob_refcnt)에 쓰기가 일어난다
import sys, multiprocessing as mp
import numpy as np
data = [10**6 + i for i in range(3)]          # 작은 정수 캐시(-5~256) 밖의 int
x = data[0]
print("리스트 원소 refcount:", sys.getrefcount(data[0]))
for _ in range(3):
    y = data[0]                                # 읽기 = 참조 하나 더
print("읽은 뒤 refcount:", sys.getrefcount(data[0]))
print("작은 정수 7의 refcount:", sys.getrefcount(7), "(immortal, 3.12+)")
arr = np.arange(3, dtype=np.int64)
print("배열 원소는 매번 새 객체:", arr[0] is arr[0], type(arr[0]).__name__)
try:
    mp.get_context("fork")
except ValueError as e:
    print("fork 컨텍스트:", e)
```

```text
리스트 원소 refcount: 3
읽은 뒤 refcount: 4
작은 정수 7의 refcount: 4294967295 (immortal, 3.12+)
배열 원소는 매번 새 객체: False int64
fork 컨텍스트: cannot find context for 'fork'
```

`y = data[0]`로 값을 꺼내기만 했는데 원소 객체의 refcount가 3에서 4로 바뀌었다. 임시로 꺼냈다 버리는 경우에도 증가와 감소가 한 번씩 일어나 머리에 두 번 쓴다. 파이썬 리스트로 된 데이터셋을 fork된 worker가 순회하면, 접근한 원소가 있는 페이지가 하나씩 복사된다. epoch가 진행될수록 각 worker의 메모리가 부모의 데이터셋 크기만큼 자라는 현상이 이것이다. PyTorch 이슈 [#13246](https://github.com/pytorch/pytorch/issues/13246)이 이 문제를 다루고, `DataLoader` 문서도 이 이슈를 가리키며 파이썬 객체 리스트 대신 numpy 배열 같은 비객체 저장소를 쓰라고 권한다.

Python 3.12의 immortal 객체(PEP 683)는 refcount를 고정값으로 두어 쓰기를 없앤다. 출력의 `4294967295`가 그 고정값이다. 다만 immortal 대상은 작은 정수, `None`, 인터프리터 내장 객체 등이다. 사용자가 만든 리스트 원소는 해당하지 않는다.

numpy 배열은 원소가 파이썬 객체가 아니라 연속 버퍼의 바이트이다. `arr[0]`은 꺼낼 때마다 새 `int64` 스칼라 객체를 만들고, 원래 버퍼에는 쓰지 않는다. 그래서 fork 후에도 버퍼 페이지가 공유된 채로 남는다. 이 COW 붕괴는 fork에서만 생기므로 Linux에서만 재현된다. spawn에서는 처음부터 데이터셋 전체를 pickle로 복사하므로 다른 형태로 비용을 치른다(6.2절).

## 3. fork가 위험한 이유: 스레드, 락, CUDA

이 장의 내용은 모두 fork에서만 생기며 Linux에서만 재현된다. 이 환경에서는 실행하지 못했으므로 문서와 소스로 설명한다.

### 3.1 스레드는 복사되지 않고 락은 복사된다

fork는 호출한 스레드 하나만 자식에 남긴다. 그런데 메모리는 통째로 복사되므로, 다른 스레드가 잡고 있던 락은 "잠긴 상태"로 자식에 들어간다. 자식에는 그 락을 풀어 줄 스레드가 없다. 자식이 같은 락을 잡으려 하면 영원히 기다린다.

PyTorch 프로세스에는 이런 스레드가 기본으로 있다. 이 환경의 `torch.__config__.parallel_info()` 앞부분이다.

```text
threads: 8 ['ATen/Parallel:', '\tat::get_num_threads() : 8', '\tat::get_num_interop_threads() : 8', 'OpenMP 2019', '\tomp_get_max_threads() : 8', 'Intel(R) oneAPI Math Kernel Library Version 2025.3-Product Build 20251007 for Intel(R) 64 architecture applications']
```

intra-op 스레드 풀(OpenMP), inter-op 스레드 풀, MKL이 각자 스레드와 락을 가진다. 부모에서 한 번이라도 큰 CPU 텐서 연산을 해서 이 풀이 깨어난 뒤 fork하면, 자식이 같은 풀을 쓰는 순간 멈출 수 있다. C 확장 라이브러리가 내부에 둔 락과 스레드 풀(예: OpenCV)도 같은 위험을 가진다.

CPython도 이 위험을 경고한다. 파이썬 문서 `os.fork()` 항목에 따르면 3.12부터 여러 스레드가 있는 프로세스에서 `os.fork()`를 호출하면 `DeprecationWarning`을 낸다. 3.14에서 POSIX 기본값을 forkserver로 바꾼 이유도 같다.

PyTorch `DataLoader` worker는 시작하자마자 `torch.set_num_threads(1)`을 호출한다(`torch/utils/data/_utils/worker.py`의 `_worker_loop`). worker 여러 개가 각자 CPU 전체 스레드를 쓰면 과다 구독(oversubscription)이 되기 때문이다. 이 설정은 worker 안의 새 연산에만 적용되고 fork로 물려받은 락 상태는 고치지 못한다.

### 3.2 CUDA를 초기화한 뒤에는 fork할 수 없다

CUDA 드라이버 상태는 fork 후 자식에서 쓸 수 없다. PyTorch는 fork 직후 자식에 "bad fork" 표시를 하고, 자식이 CUDA를 초기화하려 하면 즉시 오류를 낸다. `torch/cuda/__init__.py`의 `_lazy_init()`이다.

```python
# torch/cuda/__init__.py, _lazy_init() (PyTorch 2.11, 발췌)
if _is_in_bad_fork():
    raise RuntimeError(
        "Cannot re-initialize CUDA in forked subprocess. To use CUDA with "
        "multiprocessing, you must use the 'spawn' start method"
    )
```

`_is_in_bad_fork`는 C++ 쪽 `torch._C._cuda_isInBadFork`이다. PyTorch는 CUDA를 초기화할 때 fork 후 자식에서 실행될 핸들러를 등록해 둔다. 그 뒤 fork가 일어나면 이 핸들러가 자식에 표시를 남긴다. 그래서 Linux에서 `Dataset.__getitem__` 안에서 `.cuda()`를 부르거나, worker가 GPU 텐서를 담은 데이터셋을 건드리면 이 오류가 난다. 해결은 둘 중 하나이다. worker에서는 CPU 텐서만 만들고 GPU 전송은 메인 프로세스의 학습 루프에서 한다. 정말 worker에서 CUDA가 필요하면 `DataLoader(multiprocessing_context="spawn")`을 쓴다.

```mermaid
sequenceDiagram
    participant P as 부모 (CUDA 초기화됨)
    participant C as fork된 자식
    P->>P: torch.cuda 사용, OpenMP 풀 가동
    P->>C: fork() — 메모리·락 상태 복사, 스레드는 1개만
    Note over C: _cuda_isInBadFork() = True
    C->>C: x.cuda() 호출
    C-xC: RuntimeError: Cannot re-initialize CUDA in forked subprocess
    C->>C: 큰 CPU 텐서 연산(OpenMP 락 대기)
    Note over C: 락을 쥔 스레드가 없어 멈출 수 있다
```
_그림 2. fork는 부모의 CUDA 상태와 잠긴 락을 자식에 넘기지만 그 락을 쥔 스레드는 넘기지 않는다. (출처: CPython·PyTorch 문서와 소스를 바탕으로 직접 작성)_

## 4. spawn이 요구하는 것

spawn은 3장의 위험이 없다. 자식은 깨끗한 새 인터프리터에서 시작하기 때문이다. 대신 1장에서 본 세 가지 조건이 생긴다.

### 4.1 인자는 pickle 가능해야 한다

`DataLoader`는 worker마다 `multiprocessing_context.Process(target=_utils.worker._worker_loop, args=(...))`를 만든다(`torch/utils/data/dataloader.py`의 `_MultiProcessingDataLoaderIter.__init__`). `args`에는 데이터셋, `collate_fn`, `worker_init_fn`, 큐, 이벤트, 시드가 들어간다. spawn과 forkserver에서는 `Process.start()`가 이 전부를 pickle해 자식에 보낸다. 다음은 pickle되지 않는다.

- lambda, 함수 안에서 정의한 함수(클로저), 함수 안에서 정의한 클래스
- 열린 파일 핸들, DB 커넥션, `threading.Lock`, 생성기
- 일부 C 확장 객체(예: 열려 있는 `h5py.File`, LMDB 환경)

lambda는 모듈 최상위 함수와 `functools.partial`로 바꾼다. 파일 핸들이나 커넥션은 `__init__`에서 열지 않는다. worker 안에서 처음 `__getitem__`이 불릴 때 열거나 `worker_init_fn`에서 연다. 이렇게 하면 데이터셋에는 경로 문자열만 남아 pickle된다.

### 4.2 메인 모듈은 다시 실행된다

spawn 자식은 `multiprocessing.spawn.prepare()` → `_fixup_main_from_path()` → `runpy.run_path()`로 부모의 메인 스크립트를 `__mp_main__`이라는 이름으로 실행한다. 1.1절 traceback에 이 경로가 그대로 찍혀 있다. 가드 밖에 있는 코드는 worker 수만큼 다시 실행된다. 학습 루프뿐 아니라 무거운 전역 초기화(모델 로드, 큰 파일 읽기, 로깅 설정)도 마찬가지이다.

Jupyter 노트북에서는 메인 모듈이 파일이 아니다. 그래서 노트북 셀에서 정의한 `Dataset` 클래스는 worker가 찾지 못해 `AttributeError: Can't get attribute 'MyDataset' on <module '__main__'>`류의 오류가 난다. 데이터셋 클래스를 `.py` 파일로 옮겨 import하면 해결된다.

### 4.3 시작 비용: import torch를 worker마다 다시 한다

새 인터프리터가 `import torch`를 끝내는 데 걸리는 시간을 쟀다.

```python
# import_cost.py: 새 인터프리터가 torch를 import하는 데 걸리는 시간
import subprocess, sys, statistics, time
def run(code):
    t = time.perf_counter(); subprocess.run([sys.executable, "-c", code], check=True); return time.perf_counter() - t
if __name__ == "__main__":
    for name, code in [("빈 인터프리터", "pass"), ("import numpy", "import numpy"), ("import torch", "import torch")]:
        run(code)
        ts = [run(code) for _ in range(5)]
        print(f"{name:14} 중앙값 {statistics.median(ts)*1000:7.0f} ms  (5회: {', '.join(f'{x*1000:.0f}' for x in ts)})")
```

```text
빈 인터프리터        중앙값      75 ms  (5회: 78, 92, 75, 75, 75)
import numpy   중앙값     537 ms  (5회: 454, 933, 537, 567, 514)
import torch   중앙값    4513 ms  (5회: 4201, 4865, 5549, 4513, 4029)
```

빈 인터프리터는 75 ms에 뜨지만 `import torch`까지 하면 4.5초이다. worker는 `_worker_loop`를 실행하려면 `torch`를 import해야 하고, 메인 모듈을 다시 실행하면서도 import한다. 그래서 spawn worker 하나는 최소 4초대의 준비 시간을 가진다. 이 수치는 이 컴퓨터(Windows, SSD) 기준이다. 디스크·운영체제·설치된 확장에 따라 달라지며, Linux에서의 값은 측정하지 못했다.

## 5. DataLoader worker의 구조

![DataLoader worker 구조](/assets/img/posts/python-multiprocessing-start-methods/dataloader-workers.webp)
_그림 3. 메인 프로세스는 worker마다 index_queue를 하나씩 두고, 결과는 공유 worker_result_queue 하나로 받는다. (출처: PyTorch 2.11 dataloader.py를 바탕으로 직접 작성)_

`num_workers > 0`이면 `DataLoader.__iter__`가 `_MultiProcessingDataLoaderIter`를 만든다. PyTorch 2.11의 `torch/utils/data/dataloader.py`를 따라가면 구조는 다음과 같다.

**생성자.** `_worker_result_queue = multiprocessing_context.Queue()`를 하나 만들고, worker마다 `index_queue`를 하나씩 만든다. 각 worker는 `daemon=True` 프로세스이다. `w.start()`에서 `TypeError`, `AttributeError`, `PicklingError`가 나면 1.3절의 경고를 띄우고 다시 던진다. `pin_memory=True`이면 메인 프로세스 안에 `_pin_memory_loop`를 도는 스레드를 하나 더 띄운다. 이 스레드가 `worker_result_queue`에서 배치를 꺼내 고정 메모리(pinned memory)로 옮긴 뒤 `data_queue`에 넣는다. `pin_memory=False`이면 `data_queue`가 `worker_result_queue` 자체이다.

**작업 분배.** `_reset()`이 `prefetch_factor * num_workers`개(기본 `2 × N`)의 작업을 미리 보낸다. `_try_put_index()`는 `itertools.cycle`로 worker를 번갈아 고르고, `(send_idx, indices)`를 그 worker의 `index_queue`에 넣는다. 보낸 작업은 `_task_info[send_idx] = (worker_id,)`로 기록한다.

**worker 쪽.** `torch/utils/data/_utils/worker.py`의 `_worker_loop`는 시그널 핸들러를 설치하고, `torch.set_num_threads(1)`을 호출하고, `base_seed + worker_id`로 `random`과 `torch` 시드를 정한다. 그다음 `while watchdog.is_alive():` 루프에서 `index_queue.get(timeout=MP_STATUS_CHECK_INTERVAL)`로 작업을 받아 `dataset[i]`를 모으고 `collate_fn`을 적용해 `worker_result_queue`에 넣는다. `ManagerWatchdog`는 부모가 살아 있는지 본다. Windows에서는 `OpenProcess`로 얻은 부모 핸들에 `WaitForSingleObject`를 호출하고, POSIX에서는 `os.getppid()`가 바뀌었는지 본다. 부모가 죽으면 worker도 루프를 빠져나온다.

**순서 맞추기.** worker들이 끝내는 순서는 제각각이다. `_next_data()`는 `_rcvd_idx`(다음에 돌려줄 번호)의 결과가 오기 전에 다른 번호가 오면 `_task_info`에 `(worker_id, data)`로 보관해 둔다. 그래서 `DataLoader`는 `in_order=True`(기본)일 때 sampler 순서대로 배치를 돌려준다. 한 worker가 느리면 다른 worker의 결과가 쌓이기만 하고 학습 루프는 기다린다.

**worker 실패 감지.** `_get_data()`는 `timeout` 인자가 0이면 `_try_get_data(timeout=MP_STATUS_CHECK_INTERVAL)`을 반복한다. 이 값은 `torch/utils/data/_utils/__init__.py`에 `MP_STATUS_CHECK_INTERVAL = 5.0`으로 정의되어 있다. 큐가 5초 동안 비면 `w.is_alive()`로 worker를 하나씩 확인하고, 죽은 worker가 있으면 `DataLoader worker (pid(s) ...) exited unexpectedly`를 던진다. 소스 주석은 POSIX에서는 `SIGCHLD` 핸들러(`_utils/signal_handling.py`)도 쓰지만 Windows에서는 이 수동 확인이 유일한 감지 수단이라고 적고 있다. `timeout > 0`이면 그 시간 동안 한 번만 기다리고, 못 받으면 `DataLoader timed out after N seconds`를 던진다.

**persistent_workers.** `DataLoader.__iter__`는 `persistent_workers=True`이고 `num_workers > 0`이면 반복자를 한 번만 만든다. 다음 epoch부터는 `self._iterator._reset(self)`만 호출한다. `_reset`은 각 worker의 `index_queue`에 `_ResumeIteration`을 넣고, worker는 이를 받으면 fetcher만 새로 만들고 루프를 계속한다. 프로세스를 다시 띄우지 않으므로 4.3절의 import 비용을 epoch마다 내지 않는다.

## 6. 측정: 시작 비용과 메모리

### 6.1 worker 수별 첫 배치까지 시간

데이터셋은 4096개의 길이 16 텐서를 즉석에서 만드는 아주 가벼운 것이다. 데이터 로딩 비용을 없애고 프로세스 시작 비용만 보기 위해서이다. 배치 크기 32로 epoch 하나를 끝까지 돌고 두 번째 epoch의 첫 배치 시간도 잰다. 조건마다 5번 반복해 중앙값을 적었다. 실험실 잠금을 잡고 다른 측정이 없는 상태에서 돌렸다.

```python
# startup.py (발췌): worker 수별 첫 배치까지 시간과 persistent_workers의 2번째 epoch 시작 시간
class Tiny(Dataset):
    def __len__(self): return 4096
    def __getitem__(self, i): return torch.full((16,), float(i))

def first_batch(nw, persistent=False):
    loader = DataLoader(Tiny(), batch_size=32, num_workers=nw, persistent_workers=persistent)
    t0 = time.perf_counter(); it = iter(loader); next(it); t1 = time.perf_counter()
    for _ in it: pass                      # epoch 1 끝까지
    t2 = time.perf_counter(); it = iter(loader); next(it); t3 = time.perf_counter()
    for _ in it: pass
    del it, loader
    return t1 - t0, t3 - t2
```

```text
workers=0 persistent=False  epoch1 첫 배치     0.2 ms   epoch2 첫 배치     0.2 ms
workers=1 persistent=False  epoch1 첫 배치  5368.6 ms   epoch2 첫 배치  4676.6 ms
workers=1 persistent=True   epoch1 첫 배치  4520.9 ms   epoch2 첫 배치     1.0 ms
workers=2 persistent=False  epoch1 첫 배치  4961.2 ms   epoch2 첫 배치  5019.3 ms
workers=2 persistent=True   epoch1 첫 배치  4959.9 ms   epoch2 첫 배치     0.8 ms
workers=4 persistent=False  epoch1 첫 배치  5196.2 ms   epoch2 첫 배치  5210.3 ms
workers=4 persistent=True   epoch1 첫 배치  5160.5 ms   epoch2 첫 배치     0.9 ms
workers=8 persistent=False  epoch1 첫 배치  5867.9 ms   epoch2 첫 배치  5968.3 ms
workers=8 persistent=True   epoch1 첫 배치  5897.1 ms   epoch2 첫 배치     1.9 ms
```

![worker 수별 첫 배치 지연](/assets/img/posts/python-multiprocessing-start-methods/startup.webp)
_그림 4. spawn에서는 worker를 띄울 때마다 약 5초가 든다. persistent_workers=True이면 두 번째 epoch부터 1~2 ms로 줄어든다. (출처: 직접 작성)_

| num_workers | epoch 1 첫 배치 (s) | epoch 2 첫 배치, persistent=False (s) | epoch 2 첫 배치, persistent=True (ms) |
|---|---|---|---|
| 0 | 0.0002 | 0.0002 | - |
| 1 | 5.37 | 4.68 | 1.0 |
| 2 | 4.96 | 5.02 | **0.8** |
| 4 | 5.20 | 5.21 | 0.9 |
| 8 | 5.87 | 5.97 | 1.9 |

세 가지가 보인다.

1. worker를 쓰면 첫 배치까지 약 5~6초가 걸린다. 4.3절의 `import torch` 4.5초와 거의 같다. 첫 배치 지연의 대부분은 worker 인터프리터가 torch를 import하는 시간이다.
2. worker 수를 1에서 8로 늘려도 지연은 5초에서 6초로만 늘었다. `w.start()`는 프로세스를 만들고 인자를 보내면 곧 반환하므로 worker들의 import는 병렬로 진행된다. 8개일 때 1초 정도 늘어난 것은 여러 프로세스가 같은 DLL과 `.pyc`를 동시에 읽는 경합으로 보인다.
3. `persistent_workers=False`이면 epoch 2에서도 같은 5초를 다시 낸다. epoch이 끝나면 `_shutdown_workers()`가 worker를 모두 종료하기 때문이다. `persistent_workers=True`이면 epoch 2의 첫 배치는 1~2 ms이다.

epoch 하나가 수십 분인 학습에서 5초는 작다. 그러나 epoch이 짧거나 검증 `DataLoader`를 epoch마다 새로 돌리면 이 비용이 반복된다. 검증 세트가 작아 1분 안에 끝나는 경우라면 매 검증마다 5초 이상이 추가된다. spawn 환경에서 `persistent_workers=True`를 기본으로 두는 이유이다.

### 6.2 리스트 vs numpy 데이터셋: worker당 메모리

정수 500만 개를 담은 데이터셋 두 가지를 비교한다. 하나는 파이썬 `list`, 다른 하나는 `np.int64` 배열이다. worker 2개로 200배치를 읽게 한 뒤 각 프로세스의 USS(unique set size, 그 프로세스만 쓰는 물리 메모리)를 `psutil`로 쟀다. 비교 기준으로 `torch`만 import한 빈 프로세스의 USS도 쟀다. 순서 효과를 보기 위해 두 데이터셋을 번갈아 두 번씩 돌렸다.

```python
# memory.py (발췌): 리스트 vs numpy 배열 데이터셋, spawn worker의 USS와 pickle 크기
N = 5_000_000

class ListDS(Dataset):
    def __init__(self): self.data = list(range(N))          # 파이썬 int 객체 500만 개
    def __len__(self): return N
    def __getitem__(self, i): return self.data[i]

class ArrayDS(Dataset):
    def __init__(self): self.data = np.arange(N, dtype=np.int64)  # 연속 버퍼 하나
    def __len__(self): return N
    def __getitem__(self, i): return int(self.data[i])

def uss_mb(p): return p.memory_full_info().uss / 2**20

def measure(cls, nw=2):
    ds = cls()
    size = len(pickle.dumps(ds)) / 2**20
    me = psutil.Process()
    parent = uss_mb(me)
    loader = DataLoader(ds, batch_size=256, num_workers=nw, shuffle=True)
    t0 = time.perf_counter(); it = iter(loader); next(it); t_first = time.perf_counter() - t0
    for _ in range(200): next(it)                            # worker가 데이터를 실제로 읽게 한다
    kids = [uss_mb(c) for c in me.children() if c.name().startswith("python")]
    del it, loader
    return size, parent, kids, t_first
```

```text
기준선(torch만 import한 프로세스) USS: 350 MB
ListDS   pickle   23.7 MB | 메인 USS    542 MB | worker USS 540, 541 MB | 첫 배치 9903 ms
ArrayDS  pickle   38.1 MB | 메인 USS    433 MB | worker USS 387, 386 MB | 첫 배치 8594 ms
ListDS   pickle   23.7 MB | 메인 USS    583 MB | worker USS 539, 540 MB | 첫 배치 8700 ms
ArrayDS  pickle   38.1 MB | 메인 USS    435 MB | worker USS 385, 386 MB | 첫 배치 8272 ms
```

worker USS에서 기준선 350 MB를 빼면 데이터셋이 worker 하나에 더한 메모리가 나온다.

| 데이터셋 | pickle 크기 | worker당 추가 USS | worker 2개 합 | 첫 배치 |
|---|---|---|---|---|
| `list` (int 500만 개) | 23.7 MB | 약 190 MB | 약 380 MB | 8.7~9.9 s |
| `np.int64` 배열 | 38.1 MB | **약 36 MB** | **약 72 MB** | 8.3~8.6 s |

리스트 데이터셋은 worker마다 약 190 MB를 더 쓴다. 파이썬 `int` 객체 하나가 28바이트이고 리스트 슬롯이 8바이트이므로, 500만 개면 이론상 약 172 MB(= 500만 × 36 B)이다. 측정값은 여기에 메모리 할당기의 여유분이 붙은 크기이다. numpy 배열은 500만 × 8 B = 38 MB가 그대로 늘었다. 같은 데이터인데 worker당 메모리가 5배 차이 난다.

pickle 크기는 반대로 리스트가 더 작다. pickle은 작은 정수를 가변 길이로 줄여 쓰기 때문이다. 전송 크기만 보고 메모리를 추정하면 틀린다. 받는 쪽은 바이트를 다시 파이썬 객체 500만 개로 되살린다.

이 결과는 spawn의 동작이다. spawn은 데이터셋 전체를 worker마다 pickle로 복사하므로 처음부터 worker 수만큼 메모리를 더 쓴다. 2.2절의 COW 붕괴와는 증상이 다르다. fork에서는 처음에는 공유되다가 리스트를 읽는 동안 점점 복사되고, spawn에서는 시작할 때 한꺼번에 복사된다. 어느 쪽이든 파이썬 객체 리스트는 numpy 배열보다 몇 배 무겁다. 첫 배치 시간이 6.1절보다 3~4초 긴 것은 메인 프로세스가 데이터셋을 pickle하고 worker가 이를 되살리는 시간이 더해졌기 때문으로 보인다.

데이터셋이 수 GB를 넘으면 spawn에서 worker마다 복사하는 방식 자체가 맞지 않는다. 이럴 때는 데이터셋에 파일 경로만 두고 worker가 `np.load(path, mmap_mode="r")`로 열게 한다. 메모리 맵은 운영체제 페이지 캐시를 프로세스끼리 공유하므로 시작 방식과 관계없이 데이터가 한 번만 메모리에 올라간다.

## 7. 멈춤과 갑작스러운 종료 진단

### 7.1 멈춘 worker와 죽은 worker

worker가 멈추는 경우(무한 대기)와 죽는 경우(OOM killer, segfault)를 일부러 만들었다.

```python
# failures.py (발췌): worker가 멈출 때와 죽을 때 메인 프로세스가 알아채기까지 걸리는 시간
class Hang(Dataset):
    def __len__(self): return 64
    def __getitem__(self, i):
        if i == 0: time.sleep(3600)          # 첫 샘플에서 영원히 멈춘다
        return i

class Crash(Dataset):
    def __len__(self): return 64
    def __getitem__(self, i):
        if i == 0: os._exit(1)               # 예외 없이 프로세스가 죽는다(OOM killer·segfault 흉내)
        return i

if __name__ == "__main__":
    for name, ds, kw in [("Hang, timeout=10", Hang(), dict(timeout=10)), ("Crash", Crash(), {})]:
        t0 = time.perf_counter()
        try:
            loader = DataLoader(ds, batch_size=8, num_workers=1, **kw)
            next(iter(loader))
        except RuntimeError as e:
            print(f"[{name}] {time.perf_counter()-t0:.1f} s 뒤 RuntimeError: {str(e).splitlines()[0]}", flush=True)
```

```text
[Hang, timeout=10] 10.0 s 뒤 RuntimeError: DataLoader timed out after 10 seconds
[Crash] 5.0 s 뒤 RuntimeError: DataLoader worker (pid(s) 1140) exited unexpectedly
```

멈춘 worker는 `timeout=10`이 없으면 영원히 기다린다. worker는 살아 있으므로 `is_alive()` 확인에 걸리지 않기 때문이다. `timeout`을 주면 정확히 10초 뒤에 오류가 난다. 이 10초에는 worker의 시작 시간(약 4.5초)도 포함된다. `_get_data()`의 대기는 `next()`를 부른 순간부터 재기 때문이다. 따라서 spawn 환경에서 `timeout`을 worker 시작 시간보다 짧게 잡으면 정상 상황에서도 첫 배치에서 오류가 난다.

죽은 worker는 `timeout` 없이도 감지된다. 5.0초는 5장의 `MP_STATUS_CHECK_INTERVAL = 5.0`과 맞는다. 큐를 5초 기다린 뒤 `is_alive()`로 확인하는 첫 시점에 잡혔다. worker가 import를 끝내고 첫 샘플에서 죽기까지 약 4.5초가 걸렸으므로 첫 확인에 걸린 것이다. Windows는 이 주기 확인만 쓰므로 worker가 죽은 뒤 알아채기까지 최대 5초가 걸린다.

### 7.2 멈춤 원인 체크리스트

| 증상 | 확인할 것 | 해결 |
|---|---|---|
| Windows·macOS에서 시작하자마자 bootstrapping `RuntimeError` | 메인 가드 | 학습 코드를 `if __name__ == "__main__":` 안으로 |
| `PicklingError`, `Can't get attribute ... on __main__` | lambda, 클로저, 노트북에서 정의한 클래스 | 최상위 함수 + `functools.partial`, 클래스는 `.py`로 |
| epoch마다 첫 배치가 수 초 늦음 | spawn·forkserver worker의 import 시간 | `persistent_workers=True` |
| Docker 안에서 worker가 bus error로 죽거나 공유 메모리 부족 오류 | `/dev/shm` 크기 | `--shm-size` 증가 또는 `--ipc=host` |
| Linux에서 `Cannot re-initialize CUDA in forked subprocess` | `__getitem__`·`collate_fn`의 CUDA 사용 | CPU 텐서만 반환, GPU 전송은 학습 루프에서 |
| Linux에서 worker가 조용히 멈춤 | fork 전에 부모가 스레드를 쓴 라이브러리(OpenMP, MKL, OpenCV 등) | `multiprocessing_context="forkserver"` 또는 `"spawn"` |
| worker 메모리가 epoch 동안 계속 증가 (Linux) | 파이썬 리스트·dict로 된 데이터셋의 COW 붕괴 | numpy 배열, `mmap`, Arrow 등 객체가 아닌 저장소 |
| 오류 없이 영원히 멈춤 | worker 안 무한 대기(네트워크 I/O, 락) | `timeout=` 지정. 시작 시간보다 길게 |

공유 메모리 항목은 Linux와 Docker에서만 해당한다. worker는 배치 텐서를 큐로 보낼 때 텐서 저장소를 공유 메모리로 옮기고 핸들만 보낸다. `torch/multiprocessing/__init__.py`를 보면 Linux의 기본 공유 전략은 `file_descriptor`이고, macOS와 Windows는 `file_system`만 지원한다. Linux의 공유 메모리는 `/dev/shm`(tmpfs)에 만들어진다. Docker 컨테이너의 `/dev/shm` 기본 크기는 64 MB이다. 큰 배치를 여러 worker가 동시에 보내면 이를 넘는다. PyTorch README는 이 경우 `--ipc=host`나 `--shm-size`로 공유 메모리를 늘리라고 안내한다. 이 환경(Windows)에서는 재현하지 못했다.

### 7.3 시작 방식을 직접 고르는 법

세 가지 수준에서 고를 수 있다.

```python
import multiprocessing as mp
import torch.multiprocessing as tmp

# 1) 프로그램 전체: 메인 가드 안에서 한 번만
if __name__ == "__main__":
    mp.set_start_method("forkserver")   # 두 번 호출하면 RuntimeError(force=True로 덮어쓰기)

# 2) DataLoader 하나만
loader = DataLoader(ds, num_workers=4, multiprocessing_context="spawn")

# 3) 컨텍스트 객체: 전역 설정을 건드리지 않는다
ctx = mp.get_context("forkserver")
ctx.set_forkserver_preload(["torch", "numpy"])   # 서버가 미리 import해 두고 fork한다
```

세 번째 방법의 `set_forkserver_preload`가 forkserver의 장점을 살린다. 서버가 `torch`를 한 번 import해 둔 뒤 fork하므로, 자식은 import 비용 없이 시작하고 부모의 스레드·락·CUDA 상태도 물려받지 않는다. Linux에서 Python 3.14로 옮기며 worker 시작이 느려졌다면 이 설정을 먼저 볼 만하다. 이 동작은 POSIX 전용이라 이 환경에서는 측정하지 못했다.

PyTorch 2.11에서 `DataLoader`의 `multiprocessing_context`를 주지 않으면 파이썬 기본값을 따른다. 그래서 같은 PyTorch 버전이라도 Python 3.13의 Linux에서는 fork, 3.14에서는 forkserver로 worker가 뜬다. 3.13까지 문제없던 lambda `collate_fn`이 3.14에서 1.3절의 경고와 함께 실패하는 이유이다. PyTorch의 경고 문구가 제안하듯 `set_start_method("fork")`로 되돌릴 수도 있지만, 3장의 위험도 함께 되돌아온다.

## 8. 정리

- 시작 방식은 자식이 무엇을 받는지 정한다. fork는 부모 메모리·fd·락 상태를 그대로, spawn과 forkserver는 pickle된 인자만 받는다.
- fork는 빠르지만 스레드는 하나만 복사되고 잠긴 락은 그대로 복사된다. CUDA를 초기화한 부모를 fork한 자식은 CUDA를 쓸 수 없다. 파이썬 리스트 데이터셋은 참조 카운트 쓰기 때문에 COW 공유가 깨진다.
- spawn은 안전하지만 메인 가드, pickle 가능한 인자, worker마다 다시 하는 `import torch`(이 환경에서 4.5초)를 요구한다.
- 기본값은 Windows·macOS가 spawn, Linux는 Python 3.13까지 fork, 3.14부터 forkserver이다. 같은 코드가 OS와 Python 버전에 따라 다르게 동작하는 이유이다.
- `DataLoader`는 worker마다 `index_queue`, 공용 `worker_result_queue`, 선택적 pin_memory 스레드로 이루어진다. Windows에서는 5초 주기 `is_alive()` 확인이 worker 사망의 유일한 감지 수단이다.
- 실측(Windows, spawn): worker 첫 배치 약 5초, `persistent_workers=True`로 epoch 2부터 1~2 ms. 정수 500만 개 데이터셋은 리스트가 worker당 약 190 MB, numpy 배열이 약 36 MB를 더 썼다.

이전 글 [GIL과 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %})는 스레드로 병렬화하는 길을 다뤘다. 이 글은 프로세스로 병렬화할 때의 비용을 다뤘다. `DataLoader`의 처리량을 `prefetch_factor`, `pin_memory`, WebDataset 같은 포맷으로 끌어올리는 방법은 [DataLoader 병목 해결]({% post_url 2026-02-23-pytorch-dataloader-bottleneck %})에서 이어서 다룬다.

## 참고 자료

- Python 문서, [multiprocessing: Contexts and start methods](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods)
- Python 문서, [multiprocessing: Programming guidelines (Safe importing of main module)](https://docs.python.org/3/library/multiprocessing.html#multiprocessing-programming)
- Python 문서, [os.fork()](https://docs.python.org/3/library/os.html#os.fork) (3.12의 다중 스레드 fork `DeprecationWarning`)
- Python 문서, [What's New In Python 3.14: multiprocessing](https://docs.python.org/3/whatsnew/3.14.html#multiprocessing)
- CPython 소스, [Lib/multiprocessing/context.py](https://github.com/python/cpython/blob/main/Lib/multiprocessing/context.py), [Lib/multiprocessing/spawn.py](https://github.com/python/cpython/blob/main/Lib/multiprocessing/spawn.py)
- PEP 683, [Immortal Objects, Using a Fixed Refcount](https://peps.python.org/pep-0683/)
- PyTorch 문서, [torch.utils.data: Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#multi-process-data-loading)
- PyTorch 문서, [Multiprocessing best practices](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)
- PyTorch 소스, [torch/utils/data/dataloader.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/dataloader.py), [torch/utils/data/_utils/worker.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/_utils/worker.py), [torch/cuda/\_\_init\_\_.py](https://github.com/pytorch/pytorch/blob/main/torch/cuda/__init__.py), [torch/multiprocessing/\_\_init\_\_.py](https://github.com/pytorch/pytorch/blob/main/torch/multiprocessing/__init__.py)
- PyTorch 이슈, [DataLoader num_workers > 0 causes CPU memory from parent process to be replicated in all worker processes (#13246)](https://github.com/pytorch/pytorch/issues/13246)
- PyTorch README, [Docker image: shared memory](https://github.com/pytorch/pytorch#docker-image)
