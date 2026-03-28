---
title: "[Python] 파이썬 메모리 관리: 참조 카운트, 순환 GC, __del__의 함정"
date: 2025-03-09 10:38:00 +0900
last_modified_at: 2026-03-28 16:24:00 +0900
categories: [Python, Internals]
tags: [python, memory-management, garbage-collection, reference-counting, weakref, pytorch, cuda-memory, debugging]
description: "del model을 해도 GPU 메모리가 줄지 않는 이유를 참조 카운트, 순환 GC, __del__, weakref 순서로 실험해 확인한다. 텐서를 붙잡는 숨은 참조를 gc.get_referrers로 찾는 방법과 del·gc.collect()·empty_cache()의 역할도 정리한다."
---

> - **다루는 API**: `sys.getrefcount`, `gc.collect`, `gc.get_threshold`, `gc.get_referrers`, `weakref.ref`, `weakref.finalize`, `torch.cuda.memory_allocated`, `torch.cuda.empty_cache`
{: .prompt-tip }

> 학습이 끝난 모델을 `del model`로 지우고 다음 실험을 시작했는데 `nvidia-smi`의 사용량이 그대로이다. `torch.cuda.memory_allocated()`도 줄지 않는다. 모델을 가리키는 이름은 분명 지웠다. 파이썬은 객체를 언제 해제하고, 무엇이 텐서를 붙잡고 있는가.

## 1. 문제 재현: del을 해도 메모리가 그대로이다

흔한 학습 코드 구조를 줄여서 만든다. `Trainer`가 모델과 optimizer를 들고 있고, 콜백 목록에 자기 메서드를 넣는다. 자동 GC가 중간에 끼어들지 않게 `gc.disable()`로 끄고 단계마다 메모리를 출력한다.

```python
# e8_cleanup_order.py (출력 함수 show()와 기준값 계산은 줄였다)
class Trainer:
    def __init__(self, model):
        self.model = model
        self.opt = torch.optim.Adam(model.parameters())
        self.callbacks = [self.on_step]          # bound method가 self를 잡는다 -> 순환
    def on_step(self): pass
    def step(self, x):
        loss = self.model(x).square().mean()
        loss.backward(); self.opt.step(); self.opt.zero_grad(set_to_none=False)

model = nn.Sequential(*[nn.Linear(4096, 4096) for _ in range(8)]).cuda()   # 파라미터 약 512 MiB
trainer = Trainer(model)
trainer.step(torch.randn(512, 4096, device="cuda"))
show("학습 1스텝 뒤")
gc.disable()                                   # 자동 GC가 끼어들지 않게
del model
show("del model")
del trainer
show("del trainer")
print("gc.collect() =", gc.collect())
show("gc.collect()")
torch.cuda.empty_cache()
show("empty_cache()")
```

```text
학습 1스텝 뒤                 | allocated    2066 | reserved    2702 | 드라이버 기준 사용    2736 MiB
del model                | allocated    2066 | reserved    2702 | 드라이버 기준 사용    2736 MiB
del trainer              | allocated    2066 | reserved    2702 | 드라이버 기준 사용    2736 MiB
gc.collect() = 1126
gc.collect()             | allocated      17 | reserved    2702 | 드라이버 기준 사용    2736 MiB
empty_cache()            | allocated      17 | reserved      42 | 드라이버 기준 사용      76 MiB
```

세 열은 모두 시작 시점 대비 증가량이다. allocated는 `torch.cuda.memory_allocated()`, reserved는 `torch.cuda.memory_reserved()`, 드라이버 기준 사용량은 `torch.cuda.mem_get_info()`의 free 값이 줄어든 양이다. 2066 MiB는 파라미터 512 MiB, gradient 512 MiB, Adam의 `exp_avg`·`exp_avg_sq` 1024 MiB와 입력 등을 더한 값이다.

출력에서 세 가지를 읽을 수 있다.

- `del model`과 `del trainer`는 메모리를 하나도 줄이지 못했다. 이름만 지웠을 뿐 객체는 살아 있다.
- `gc.collect()`가 객체 1126개를 수거하자 allocated가 17 MiB로 떨어졌다. 객체를 해제한 주체는 순환 GC이다.
- reserved와 드라이버 기준 사용량은 `torch.cuda.empty_cache()`를 부른 뒤에야 줄었다. 텐서가 해제되어도 PyTorch 캐싱 할당기가 블록을 들고 있기 때문이다.

남은 17 MiB의 정체는 이 글에서 추적하지 않았다. 이 글은 앞의 두 단계, 즉 파이썬 객체가 언제 해제되는지를 다룬다. 세 번째 단계는 [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %}) 글에서 다룬다.

## 2. 참조 카운트: 대부분의 객체는 즉시 해제된다

CPython의 모든 객체는 헤더에 참조 카운트(reference count, `ob_refcnt`)를 가진다. 이름에 묶이거나, 리스트에 들어가거나, 다른 객체의 속성이 되면 1 늘고, 그 참조가 사라지면 1 준다. 0이 되는 순간 그 자리에서 해제 함수(`tp_dealloc`)가 불린다. 해제되는 객체가 다른 객체를 참조하고 있었다면 그 객체들의 카운트도 연쇄적으로 줄어든다.

```python
# e1_refcount.py
import sys

class Box:
    pass

b = Box()
print("만든 직후      :", sys.getrefcount(b))   # 인자로 넘기며 +1
alias = b
print("별칭 하나 추가 :", sys.getrefcount(b))
lst = [b, b]
print("리스트에 두 번 :", sys.getrefcount(b))
del alias, lst
print("둘 다 지운 뒤  :", sys.getrefcount(b))

# 3.12+ immortal 객체: 참조 카운트가 고정값
print("None           :", sys.getrefcount(None))
print("True           :", sys.getrefcount(True))
print("작은 정수 7    :", sys.getrefcount(7))
x = [None] * 1000
print("None x1000 뒤  :", sys.getrefcount(None))
print("큰 정수 10**30 :", sys.getrefcount(10**30))
```

```text
만든 직후      : 2
별칭 하나 추가 : 3
리스트에 두 번 : 5
둘 다 지운 뒤  : 2
None           : 4294967295
True           : 4294967295
작은 정수 7    : 4294967295
None x1000 뒤  : 4294967295
큰 정수 10**30 : 3
```

`sys.getrefcount()`는 인자로 넘기는 동안 생기는 임시 참조까지 세므로 실제보다 1 크게 나온다. 리스트에 같은 객체를 두 번 넣으면 2 늘어난다. 리스트는 원소마다 참조를 하나씩 들고 있기 때문이다.

`None`, `True`, 작은 정수는 4294967295(32비트 부호 없는 정수의 최댓값)로 고정되어 있고, `None`을 1000번 참조해도 바뀌지 않는다. 이것이 Python 3.12의 [PEP 683](https://peps.python.org/pep-0683/)이 도입한 **immortal 객체**이다. 인터프리터 수명 동안 사라지지 않는 객체는 카운트 증감을 건너뛴다. 덕분에 여러 스레드나 인터프리터가 같은 객체를 공유해도 캐시 라인에 쓰기가 일어나지 않는다. 같은 스크립트를 3.14.3으로 돌리면 immortal 값이 3221225472로 나오고 `sys._is_immortal(None)`이 `True`를 돌려준다. 값 자체는 구현 세부이다. 파이썬 문서도 `sys.getrefcount()`의 반환값을 0이나 1인지 판별하는 용도 외에는 믿지 말라고 적는다.

PyTorch 입장에서 중요한 점은 해제 시점이다. `torch.Tensor`도 파이썬 객체이고, 카운트가 0이 되는 순간 C++ 쪽 `TensorImpl`의 참조도 하나 줄어든다. storage를 아무도 참조하지 않게 되면 CUDA 메모리 블록이 캐싱 할당기로 돌아간다. 1장의 `del model`이 아무 효과가 없었던 이유는 카운트가 0이 되지 않았기 때문이다.

## 3. 순환 참조와 세대별 GC

### 3.1 참조 카운트로는 순환을 못 지운다

두 객체가 서로를 참조하면 바깥 이름을 모두 지워도 각자 카운트가 1로 남는다. 아무도 닿을 수 없는 객체인데 카운트는 0이 되지 않는다. 이런 쓰레기를 치우는 것이 순환 가비지 컬렉터(cyclic garbage collector, 이하 순환 GC)이다.

```python
# e2_cycle_gc.py
class Node:
    def __init__(self, name):
        self.name = name
        self.other = None

gc.collect()  # import 등에서 생긴 쓰레기를 먼저 치운다
gc.disable()  # 자동 수집을 끄고 직접 관찰
print("threshold:", gc.get_threshold(), "count:", gc.get_count())

a, b = Node("a"), Node("b")
a.other, b.other = b, a          # a <-> b 순환
wa = weakref.ref(a)
del a, b
print("del 직후 살아 있나:", wa() is not None)
print("gc.collect() 반환값:", gc.collect())   # 수거한 객체 수
print("collect 뒤 살아 있나:", wa() is not None)

# 순환 안에 CUDA 텐서가 있으면 GPU 메모리도 같이 묶인다
MB = 2**20
torch.cuda.init(); torch.empty(1, device="cuda")  # 지연 초기화를 미리 끝낸다
base = torch.cuda.memory_allocated()
class Holder:
    def __init__(self):
        self.t = torch.empty(256 * MB, dtype=torch.uint8, device="cuda")  # 256 MiB
        self.me = self                                                     # 자기 참조
gc.collect()
h = Holder()
wh = weakref.ref(h)
print(f"할당 뒤  : {(torch.cuda.memory_allocated()-base)/MB:.0f} MiB")
del h
print(f"del 뒤   : {(torch.cuda.memory_allocated()-base)/MB:.0f} MiB")
gc.collect()
print(f"collect 뒤: {(torch.cuda.memory_allocated()-base)/MB:.0f} MiB (Holder 생존: {wh() is not None})")
```

```text
threshold: (700, 10, 10) count: (1, 0, 0)
del 직후 살아 있나: True
gc.collect() 반환값: 2
collect 뒤 살아 있나: False
할당 뒤  : 256 MiB
del 뒤   : 256 MiB
collect 뒤: 0 MiB (Holder 생존: False)
```

`gc.collect()`는 찾아낸 도달 불가능(unreachable) 객체 수를 돌려준다. `Node` 두 개가 순환을 이루었으므로 2가 나왔다. 3.12에서는 인스턴스의 `__dict__`가 객체에 붙어 관리되므로 dict가 별도 객체로 세어지지 않는다. `self.me = self` 한 줄짜리 자기 참조만으로도 256 MiB 텐서가 `del` 뒤에 그대로 남았다. GPU 메모리는 순환 GC가 돌 때까지 묶여 있다.

![참조 카운트로 해제되는 사슬과 순환 GC가 필요한 고리](/assets/img/posts/python-memory-management-gc/refcount-vs-cycle.webp)
_그림 1. (a) 사슬 구조는 첫 이름을 지우는 순간 연쇄적으로 해제된다. (b) 1장의 Trainer는 callbacks 리스트와 bound method를 거쳐 자기 자신으로 돌아오는 고리를 만든다. 고리에 매달린 모델과 optimizer 상태도 순환 GC가 돌 때까지 남는다. (출처: 직접 작성)_

1장의 `Trainer`가 이 구조이다. `self.on_step`을 꺼내면 bound method 객체가 만들어지고, 이 객체는 `__self__` 속성으로 `trainer`를 참조한다. 그 bound method를 `self.callbacks`에 넣는 순간 `Trainer → list → method → Trainer` 고리가 생긴다. 실무 코드에서 같은 고리를 만드는 패턴은 다음과 같다.

- 콜백·이벤트 핸들러로 `self.method`를 등록한다.
- 부모가 자식 목록을, 자식이 `self.parent`를 들고 있다(트리·그래프 자료구조).
- 클로저가 자신을 정의한 객체를 캡처한다(`lambda: self.x`).
- 예외 객체를 지역 변수에 담는다(6.2절).

### 3.2 세대별 수집과 threshold

순환 GC는 컨테이너 객체(리스트, dict, 사용자 클래스 인스턴스처럼 다른 객체를 담을 수 있는 객체)만 추적한다. 수집 알고리즘은 대략 다음과 같다. 추적 대상마다 카운트를 복사해 두고, 추적 대상끼리의 내부 참조만큼 그 복사본을 뺀다. 그래도 0보다 큰 객체는 바깥에서 참조되는 것이므로 살아 있다. 그 객체에서 닿는 객체도 살아 있다. 나머지가 쓰레기이다(CPython `Python/gc.c`의 `update_refs`, `subtract_refs`, `move_unreachable`).

모든 객체를 매번 훑으면 비싸므로 CPython은 객체를 세대(generation)로 나눈다. 새 객체는 0세대에 들어가고, 수집에서 살아남을 때마다 윗세대로 옮겨진다. `gc.get_threshold()`의 첫 값은 "0세대 수집을 시작하는 할당 수 - 해제 수", 둘째·셋째 값은 "아래 세대 수집이 몇 번 일어나면 윗세대를 수집할지"이다. 오래 살아남은 객체는 계속 살아남을 가능성이 높다는 세대 가설(generational hypothesis)에 기댄 설계이다.

버전마다 기본값과 동작이 다르다. 순환 쓰레기 10만 쌍을 만들면서 `gc.callbacks`로 자동 수집이 몇 번, 어느 세대로 일어나는지 셌다.

```python
# e10_gc_versions.py (torch 없이 세 버전에서 같은 스크립트를 돌렸다)
print(sys.version.split()[0], "| threshold", gc.get_threshold(), "| 세대 수", len(gc.get_stats()))
gc.collect()
gc.callbacks.append(lambda phase, info: phase == "stop" and events.append(info["generation"]))
events = []
class N:
    __slots__ = ("o",)
for _ in range(100_000):
    a, b = N(), N(); a.o, b.o = b, a
gc.callbacks.clear()
print("자동 수집 횟수:", len(events), "| 세대별:", dict(sorted(Counter(events).items())))
print("수집 뒤 남은 count:", gc.get_count())
```

```text
3.12.13 | threshold (700, 10, 10) | 세대 수 3
자동 수집 횟수: 285 | 세대별: {0: 262, 1: 23}
수집 뒤 남은 count: (24, 11, 23)
3.13.12 | threshold (2000, 10, 10) | 세대 수 3
자동 수집 횟수: 99 | 세대별: {0: 91, 1: 8}
수집 뒤 남은 count: (1053, 4, 8)
3.14.3 | threshold (2000, 10, 0) | 세대 수 3
자동 수집 횟수: 99 | 세대별: {1: 99}
수집 뒤 남은 count: (901, 0, 0)
```

| Python | `gc.get_threshold()` | 자동 수집 횟수 | 세대별 횟수 |
|---|---|---|---|
| 3.12.13 | (700, 10, 10) | 285 | 0세대 262, 1세대 23 |
| 3.13.12 | (2000, 10, 10) | 99 | 0세대 91, 1세대 8 |
| 3.14.3 | (2000, 10, 0) | 99 | 1세대 99 |

3.13.12에서는 첫 threshold가 2000으로 나와서 3.12보다 자동 수집이 3분의 1로 줄었다. 3.14.3은 셋째 값이 0이고 모든 수집이 1세대로 보고되었다. 3.14.0~3.14.4는 증분 GC(incremental GC)를 썼기 때문이다. 3.14 What's New에 따르면 이 GC는 young과 old 두 세대만 두고, 한 번 돌 때 young 세대 전체와 old 세대의 일부(increment)를 수집한다. 큰 힙에서 최대 정지 시간을 크게 줄이려는 설계였고, `gc.collect(1)`도 "1세대 수집" 대신 "한 increment 수집"을 뜻했다.

같은 문서는 3.14.5부터 이 GC를 되돌렸다고 적는다. 운영 환경에서 메모리 사용량이 크게 늘었다는 보고가 이어졌기 때문이다([cpython#142516](https://github.com/python/cpython/issues/142516)). 3.14.5 이상은 3.13의 세대별 GC를 다시 쓰고, `threshold2`와 1세대도 3.13 동작으로 돌아왔다. 이 글에서는 3.14.3만 돌려 봤고 3.14.5 이상은 확인하지 못했다. 버전 번호의 마지막 자리까지 확인해야 하는 드문 경우이다.

학습 코드에서 이 차이가 의미하는 바는 하나이다. 자동 GC가 언제 돌지는 할당 횟수에 달려 있어서 예측할 수 없다. GPU 텐서는 파이썬 쪽 객체로는 수백 바이트짜리 작은 객체라서 GC를 앞당기지 못한다. 256 MiB 텐서를 순환에 넣어도 파이썬이 보기에는 객체 몇 개가 늘었을 뿐이다. 그래서 GPU 메모리를 확실히 돌려받아야 하는 지점에서는 `gc.collect()`를 직접 부른다.

## 4. `__del__`의 함정

정리 코드를 `__del__`에 넣고 싶어지는 경우가 많다. 파일 핸들을 닫거나 공유 메모리를 해제하는 일이다. `__del__`에는 세 가지 함정이 있다.

```python
# e3_del_pitfalls.py
import gc, sys
sys.stdout.reconfigure(line_buffering=True)  # stderr와 순서를 맞춘다

print("== 1. __del__ 안의 예외는 전파되지 않는다")
class Bad:
    def __del__(self):
        raise RuntimeError("정리 실패")
try:
    b = Bad()
    del b                     # 여기서 예외가 나지만 except로 오지 않는다
    print("del 다음 줄 실행됨")
except RuntimeError:
    print("잡혔다")           # 출력되지 않는다
sys.stderr.flush()

print("== 2. 순환 안의 __del__: 참조 카운트로는 안 불리고 GC 때 불린다")
gc.collect(); gc.disable()
class Res:
    def __init__(self, name):
        self.name, self.peer = name, None
    def __del__(self):
        print(f"  __del__({self.name})")
x, y = Res("x"), Res("y")
x.peer, y.peer = y, x
del x, y
print("del 끝")
print("collect 시작")
n = gc.collect()
print("collect 끝, 수거", n, "gc.garbage =", gc.garbage)
gc.enable()

print("== 3. 부활(resurrection): __del__이 self를 다시 붙잡는다")
graveyard = []
class Phoenix:
    calls = 0
    def __del__(self):
        Phoenix.calls += 1
        print(f"  __del__ 호출 {Phoenix.calls}번째")
        graveyard.append(self)      # 다시 살아난다
p = Phoenix()
del p
print("부활한 객체 수:", len(graveyard))
graveyard.clear()                   # 두 번째로 죽는다
print("다시 지운 뒤 __del__ 총 호출:", Phoenix.calls)
```

```text
== 1. __del__ 안의 예외는 전파되지 않는다
Exception ignored in: <function Bad.__del__ at 0x000002784E4FA8E0>
Traceback (most recent call last):
  File "D:\pytorch-blog-lab\03-python-memory-management-gc\e3_del_pitfalls.py", line 8, in __del__
    raise RuntimeError("정리 실패")
RuntimeError: 정리 실패
del 다음 줄 실행됨
== 2. 순환 안의 __del__: 참조 카운트로는 안 불리고 GC 때 불린다
del 끝
collect 시작
  __del__(x)
  __del__(y)
collect 끝, 수거 2 gc.garbage = []
== 3. 부활(resurrection): __del__이 self를 다시 붙잡는다
  __del__ 호출 1번째
부활한 객체 수: 1
다시 지운 뒤 __del__ 총 호출: 1
```

**예외가 사라진다.** `__del__`에서 난 예외는 호출한 쪽으로 전파되지 않는다. 인터프리터는 stderr에 `Exception ignored in`을 찍고 진행한다(정확히는 `sys.unraisablehook`이 불린다). 정리가 실패해도 프로그램은 성공한 것처럼 계속 돈다. 로그를 stderr로 받지 않는 환경에서는 실패를 알 방법이 없다.

**호출 시점을 모른다.** 순환에 속한 객체의 `__del__`은 `del x, y` 시점이 아니라 순환 GC가 돌 때 불렸다. 자동 GC가 켜져 있으면 그 시점은 3.2절처럼 할당 횟수가 정한다. 인터프리터 종료 시점에 살아 있는 객체의 `__del__`이 불린다는 보장도 없다. 파이썬 언어 레퍼런스(`object.__del__`)가 이 점을 명시한다.

**부활(resurrection).** `__del__`이 `self`를 전역 리스트 같은 곳에 다시 넣으면 객체가 되살아난다. 실험에서 리스트를 비워 객체가 두 번째로 죽었지만 `__del__`은 다시 불리지 않았다. CPython은 객체마다 finalizer를 한 번만 부른다. 부활한 객체는 정리 코드가 이미 돈 상태로 계속 쓰이는 셈이다.

순환 안의 `__del__`이 문제없이 불리고 `gc.garbage`가 빈 리스트로 남은 것은 Python 3.4의 [PEP 442](https://peps.python.org/pep-0442/) 덕분이다. 그 전에는 `__del__`을 가진 객체가 순환에 끼면 GC가 어떤 순서로 finalizer를 불러야 할지 몰라 수거를 포기했다. 그 객체들은 `gc.garbage`에 쌓였고 메모리는 영원히 해제되지 않았다. PEP 442는 순서를 정하지 않고 다음 순서로 수거한다.

1. 도달 불가능한 객체 집합의 finalizer를 모두 먼저 부른다.
2. finalizer가 끝난 뒤 그 집합이 여전히 도달 불가능한지 다시 확인한다(부활 검사).
3. 여전히 도달 불가능하면 참조를 끊고 해제한다. 부활한 객체가 있으면 집합 전체를 이번에는 해제하지 않는다.

지금도 남는 문제는 순서이다. `x.__del__`이 불릴 때 `x.peer`가 이미 finalize된 상태일 수 있다. 정리 코드가 다른 객체에 기대면 깨진다.

## 5. `weakref`와 `weakref.finalize`로 대체하기

약한 참조(weak reference)는 객체를 가리키되 참조 카운트를 올리지 않는다. 객체가 죽으면 `weakref.ref`를 호출했을 때 `None`이 나온다. 이 성질로 `__del__`의 함정 대부분을 피할 수 있다.

```python
# e4_weakref_finalize.py (1·2번 예시는 줄였다)
def release(name, log):
    log.append(name)
    print(f"  release({name})")
log = []
class Res:
    def __init__(self, name):
        self.name, self.peer = name, None
        self._fin = weakref.finalize(self, release, name, log)  # self를 넘기지 않는다
    def close(self):
        self._fin()          # 명시적으로 부르면 한 번만 실행
gc.collect(); gc.disable()
x, y = Res("x"), Res("y"); x.peer, y.peer = y, x
del x, y
print("del 뒤 log:", log)
gc.collect()
print("collect 뒤 log:", log)
gc.enable()
z = Res("z"); z.close(); z.close()
print("close 두 번 뒤 log:", log, "alive:", z._fin.alive)

print("== 4. 콜백이 self를 잡으면 영원히 안 죽는다")
class Leaky:
    def __init__(self):
        self._fin = weakref.finalize(self, print, "  leaky released", self)  # self 캡처!
w = weakref.ref(lk := Leaky()); del lk; gc.collect()
print("Leaky 살아 있나:", w() is not None)
```

```text
== 1. weakref는 참조 카운트를 올리지 않는다
getrefcount: 2 | r() is m: True
del 뒤 r(): None
== 2. WeakValueDictionary 캐시는 객체 수명을 늘리지 않는다
캐시 키: ['vit']
del 뒤 캐시 키: []
== 3. finalize: 콜백이 self를 잡지 않으므로 순환에서도 안전
del 뒤 log: []
  release(x)
  release(y)
collect 뒤 log: ['x', 'y']
  release(z)
close 두 번 뒤 log: ['x', 'y', 'z'] alive: False
== 4. 콜백이 self를 잡으면 영원히 안 죽는다
Leaky 살아 있나: True
  leaky released <__main__.Leaky object at 0x000002994CDCD1C0>
```

`weakref.finalize(obj, func, *args)`는 `obj`가 죽을 때 `func(*args)`를 부르는 객체를 등록한다. `__del__`과 비교하면 장점이 네 가지이다.

- 콜백이 `self`를 받지 않으므로 부활이 일어날 수 없다.
- 순환 안에 있어도 일반 객체처럼 수거된다(3번).
- `close()`처럼 명시적으로 불러도 콜백은 한 번만 실행되고, `alive`가 `False`로 바뀐다.
- 기본값 `atexit=True`이므로 인터프리터 종료 때 아직 살아 있는 객체의 콜백도 부른다.

4번이 유일한 함정이다. 콜백 인자에 `self`를 넣으면 finalize 레지스트리가 `self`를 강한 참조로 잡는다. 객체는 영원히 죽지 않는다. 실험에서 `gc.collect()` 뒤에도 살아 있었고, 출력 맨 끝의 `leaky released`는 인터프리터 종료 때 `atexit`이 부른 것이다. 같은 이유로 bound method(`self.cleanup`)나 `self`를 캡처한 람다를 콜백으로 넘기면 안 된다. [weakref 문서](https://docs.python.org/3/library/weakref.html#weakref.finalize)도 같은 주의를 적는다. 정리에 필요한 값(파일 핸들, 경로, 이름)만 인자로 넘긴다.

캐시에는 `weakref.WeakValueDictionary`를 쓴다(2번). 이미 로드한 모델을 이름으로 찾는 레지스트리를 일반 dict로 만들면 레지스트리가 모델의 수명을 무한히 늘린다. 다만 텐서 자체는 약한 참조로 오래 들고 있기에 적합하지 않다. 텐서는 보통 다른 곳에서 금방 놓이므로 캐시가 거의 항상 비어 있게 된다.

## 6. PyTorch에서 텐서를 붙잡는 숨은 참조

`del`로 지웠는데 GPU 메모리가 남는다면 어딘가에 참조가 남아 있다. 실무에서 자주 만나는 경로 네 가지를 재현했다.

### 6.1 loss를 텐서째 리스트에 쌓기

loss를 기록하려고 `losses.append(loss)`를 쓰는 코드는 흔하다. loss는 `grad_fn`을 가진 텐서이다. 이 텐서를 보관하면 `grad_fn`에서 시작하는 계산 그래프 전체와 그래프가 저장한 activation도 같이 살아남는다. 계산 그래프 구조는 [계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %}) 글에서 다룬다.

```python
# e5_loss_list.py (모델 정의와 결과 저장은 줄였다)
model = nn.Sequential(*[nn.Sequential(nn.Linear(2048, 2048), nn.GELU()) for _ in range(4)],
                      nn.Linear(2048, 1)).to(dev)
x = torch.randn(1024, 2048, device=dev)

def run(loop, keep, steps=20):
    losses = []
    gc.collect(); torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    rec = []
    for _ in range(steps):
        loss = model(x).pow(2).mean()
        if keep == "tensor":
            losses.append(loss)               # grad_fn까지 같이 잡는다
        elif keep == "detach":
            losses.append(loss.detach())      # 값만 남긴 GPU 텐서
        else:
            losses.append(loss.item())        # 파이썬 float (동기화 발생)
        if loop == "train":
            opt.zero_grad(set_to_none=True)
            loss.backward()                   # 저장된 activation을 해제한다
            opt.step()
        del loss
        rec.append((torch.cuda.memory_allocated() - base) / MB)
    del losses
    gc.collect()
    after = (torch.cuda.memory_allocated() - base) / MB
    return rec, after

# 학습 루프 한 번으로 grad·optimizer 상태를 먼저 만든다(이후 비교에서 빼기 위해)
run("train", "item", steps=2)
for loop in ["train", "eval"]:
    for keep in ["item", "detach", "tensor"]:
        rec, after = run(loop, keep)
        print(f"{loop:5s} {keep:6s} | step1 {rec[0]:7.1f} | step10 {rec[9]:7.1f} | step20 {rec[-1]:7.1f} | 리스트 삭제 뒤 {after:5.1f} MiB")
```

```text
train item   | step1     0.0 | step10     0.0 | step20     0.0 | 리스트 삭제 뒤   0.0 MiB
train detach | step1     0.0 | step10     0.0 | step20     0.0 | 리스트 삭제 뒤   0.0 MiB
train tensor | step1     0.0 | step10     0.0 | step20     0.0 | 리스트 삭제 뒤   0.0 MiB
eval  item   | step1     0.0 | step10     0.0 | step20     0.0 | 리스트 삭제 뒤   0.0 MiB
eval  detach | step1     0.0 | step10     0.0 | step20     0.0 | 리스트 삭제 뒤   0.0 MiB
eval  tensor | step1    64.0 | step10   640.0 | step20  1280.1 | 리스트 삭제 뒤   0.0 MiB
```

측정 조건은 배치 1024, 은닉 2048, FP32, 단계마다 `memory_allocated()`를 읽은 값이다. "eval"은 `torch.no_grad()`를 빠뜨린 평가 루프, 즉 forward만 하고 backward를 하지 않는 루프이다.

| 루프 | `.item()` | `.detach()` | 텐서 그대로 |
|---|---|---|---|
| 학습 (backward 있음), 20스텝 뒤 | 0.0 MiB | 0.0 MiB | 0.0 MiB |
| 평가 (`no_grad` 없음), 20스텝 뒤 | 0.0 MiB | 0.0 MiB | **1280.1 MiB** |

![loss 보관 방식별 GPU 메모리 증가](/assets/img/posts/python-memory-management-gc/loss-list-memory.webp)
_그림 2. no_grad 없는 평가 루프에서 loss를 텐서째 쌓으면 스텝마다 activation 64 MiB가 남는다. 나머지 다섯 조합은 0 MiB에서 움직이지 않는다. (출처: 직접 작성)_

결과는 예상과 달랐다. 학습 루프에서는 loss를 텐서째 쌓아도 `memory_allocated()`가 늘지 않았다. `loss.backward()`가 `retain_graph=False`일 때 그래프가 저장한 activation(saved tensor)을 해제하기 때문이다. 리스트는 `grad_fn` 노드 객체만 붙잡고, 큰 텐서는 붙잡지 않는다. 20스텝 동안 0.0 MiB로 출력된 것은 스칼라 텐서 20개(각 4바이트, 할당 단위 512바이트)가 소수점 첫째 자리 아래로 묻혔기 때문이다.

backward가 없는 평가 루프에서는 결과가 다르다. 그래프가 activation을 쥔 채 남아 스텝마다 64 MiB씩 늘었다. 각 `Linear` 출력과 `GELU`가 backward용으로 저장한 텐서(1024 × 2048 × 4바이트 = 8 MiB)가 쌓인 양이다. 20스텝에 1.28 GiB가 되었고 검증 데이터셋을 다 돌면 OOM이 난다. `.detach()`나 `.item()`으로 보관하면 0 MiB였다. [PyTorch FAQ](https://docs.pytorch.org/docs/stable/notes/faq.html)는 `total_loss += loss`처럼 루프 바깥으로 그래프를 넘기는 패턴을 대표적인 메모리 누수로 든다. 학습 루프에서는 누수 폭이 작아서 눈에 띄지 않을 뿐 객체 수는 계속 늘어난다.

`.item()`은 GPU→CPU 복사와 동기화를 일으킨다. 매 스텝 부르면 비동기 실행이 끊긴다([CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})). 스텝마다 `.detach()`로 GPU에 모아 두고 로그를 찍을 때만 한 번에 `.item()`이나 `.cpu()`를 부르면 두 문제를 모두 피한다. 평가 루프에는 처음부터 `torch.no_grad()`나 `torch.inference_mode()`를 씌운다.

### 6.2 예외 traceback이 frame을 붙잡는다

예외 객체는 `__traceback__`을 가지고, traceback은 예외가 지나온 frame을 가리킨다. frame은 그 함수의 지역 변수를 모두 들고 있다. 예외를 보관하는 동안 예외가 난 함수의 지역 텐서도 살아 있다는 뜻이다.

```python
# e6_traceback.py
def step():
    big = torch.empty(512 * MB, dtype=torch.uint8, device="cuda")  # 지역 변수 512 MiB
    raise RuntimeError("CUDA out of memory (흉내)")

print("== 1. 예외 객체를 변수에 남겨 두면")
saved = None
try:
    step()
except RuntimeError as e:
    saved = e                        # 로그용으로 보관
print(f"except 뒤      : {used():.0f} MiB")
f = saved.__traceback__.tb_next.tb_frame
print("frame 이름:", f.f_code.co_name, "| 지역 변수:", list(f.f_locals))
del f
saved = None
print(f"saved=None 뒤  : {used():.0f} MiB")

print("== 2. sys.last_* / traceback 문자열만 남기면")
try:
    step()
except RuntimeError as e:
    msg = "".join(traceback.format_exception(e))   # 문자열은 frame을 잡지 않는다
print(f"문자열만 보관  : {used():.0f} MiB")

print("== 3. 예외 처리 안에서 재시도하면 이전 frame이 살아 있다")
def retry_inside():
    try:
        step()
    except RuntimeError:
        print(f"  except 안     : {used():.0f} MiB")   # 아직 traceback 보유
        x = torch.empty(512 * MB, dtype=torch.uint8, device="cuda")
        print(f"  재시도 할당   : {used():.0f} MiB")
        del x
retry_inside()
print(f"함수 끝난 뒤   : {used():.0f} MiB")

def retry_outside():
    failed = False
    try:
        step()
    except RuntimeError:
        failed = True                                # 플래그만 세운다
    if failed:
        x = torch.empty(512 * MB, dtype=torch.uint8, device="cuda")
        print(f"  except 밖 재시도: {used():.0f} MiB")
        del x
retry_outside()
```

```text
== 1. 예외 객체를 변수에 남겨 두면
except 뒤      : 512 MiB
frame 이름: step | 지역 변수: ['big']
saved=None 뒤  : 0 MiB
== 2. sys.last_* / traceback 문자열만 남기면
문자열만 보관  : 0 MiB
== 3. 예외 처리 안에서 재시도하면 이전 frame이 살아 있다
  except 안     : 512 MiB
  재시도 할당   : 1024 MiB
함수 끝난 뒤   : 0 MiB
  except 밖 재시도: 512 MiB
```

1번에서 `step()`은 이미 끝났지만 예외를 `saved`에 담아 둔 동안 512 MiB가 남았다. traceback에서 꺼낸 frame의 지역 변수 목록에 `big`이 그대로 있다. 파이썬은 `except ... as e:` 블록이 끝날 때 `e`를 자동으로 지운다. 언어 레퍼런스의 try 문 절이 이유를 밝힌다. 예외가 traceback을 거쳐 현재 frame과 순환 참조를 만들기 때문이다. 그런데 `saved = e`처럼 다른 이름에 옮기면 이 장치를 우회하게 된다. 로그에는 2번처럼 `traceback.format_exception()`으로 만든 문자열만 남긴다.

3번이 OOM 복구 코드에서 실제로 일어나는 일이다. `except` 블록 안에서는 처리 중인 예외가 살아 있고, 실패한 함수의 지역 텐서도 살아 있다. 그 상태에서 배치를 줄여 다시 할당하면 1024 MiB가 필요하다. 메모리가 부족해서 실패했는데 복구 코드가 더 많은 메모리를 요구하는 셈이다. PyTorch FAQ도 OOM 복구 코드를 `except` 절 밖으로 옮기라고 권한다. `retry_outside()`처럼 플래그만 세우고 블록을 빠져나온 뒤 재시도하면 512 MiB만 쓴다.

Jupyter와 디버거에도 같은 문제가 있다. 처리되지 않은 예외가 나면 인터프리터가 마지막 예외를 `sys.last_exc`(3.12 이상, 이전에는 `sys.last_value`·`sys.last_traceback`)에 남긴다. `%debug`나 `pdb.pm()`을 쓰는 동안에는 이 참조 덕분에 frame을 볼 수 있지만, 그 대가로 frame의 텐서도 잡혀 있다. 노트북에서 OOM이 난 셀을 고쳐 다시 돌려도 메모리가 부족하다면 이 참조를 의심한다.

### 6.3 노트북의 `_`, `Out`

IPython은 셀의 마지막 식 값을 출력 캐시에 남긴다. 직전 결과는 `_`, 그 전은 `__`·`___`에 담고, `Out[n]` dict에는 모든 결과를 실행 번호별로 담는다([IPython 문서: Output caching system](https://ipython.readthedocs.io/en/stable/interactive/reference.html#output-caching-system)). 셀 끝에 `model(x)`를 써서 출력을 확인했다면 그 텐서는 `Out`에 계속 남는다. 변수 이름을 `del`해도 메모리가 줄지 않는다. 공용 venv에 IPython이 없어서 이 경로는 직접 재현하지 않았다.

대처는 다음 중 하나이다.

- 셀 끝에 `;`를 붙여 출력을 막는다. 출력하지 않은 값은 캐시에 들어가지 않는다.
- `%reset -f out`으로 출력 캐시를 비운다.
- `%xdel 변수`로 이름과 IPython 내부 참조를 함께 지운다.
- 큰 텐서는 `x.shape`처럼 필요한 정보만 출력한다.

### 6.4 hook 클로저와 `gc.get_referrers`로 범인 찾기

참조가 어디서 오는지 모를 때는 `gc.get_referrers(obj)`로 `obj`를 참조하는 객체를 거슬러 올라간다. 예시는 forward hook으로 중간 출력을 모으다가 지우는 것을 잊은 경우이다. hook은 [Hook으로 activation·gradient 뽑기]({% post_url 2025-04-28-pytorch-hooks-grad-cam %}) 글에서 자세히 다룬다.

```python
# e7_referrers.py
model = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 10)).cuda()
param_mb = used()

def make_hook():
    feats = []                                   # 클로저가 이 리스트를 잡는다
    def hook(mod, inp, out):
        feats.append(out)                        # detach도 안 하고 쌓는다
    return hook
model[1].register_forward_hook(make_hook())

with torch.no_grad():
    for _ in range(8):
        model(torch.randn(8192, 4096, device="cuda"))
print(f"파라미터 {param_mb:.0f} MiB, 추론 8번 뒤 {used():.0f} MiB")

# 범인 추적: 가장 큰 CUDA 텐서를 고르고 referrer를 거슬러 올라간다
gc.collect()
tensors = [o for o in gc.get_objects() if torch.is_tensor(o) and o.is_cuda and not isinstance(o, nn.Parameter)]
t = max(tensors, key=lambda o: o.numel())
print("살아 있는 CUDA 텐서:", len(tensors), "개, 가장 큰 것", tuple(t.shape))

def describe(o):
    if isinstance(o, types.FunctionType): return f"function {o.__qualname__}"
    if isinstance(o, types.CellType):     return "cell (클로저 변수)"
    if isinstance(o, dict):               return f"dict keys={list(o)[:3]}"
    if isinstance(o, nn.Module):          return f"Module {type(o).__name__}"
    return type(o).__name__

skip = {id(tensors), id(globals())}
obj = t
for depth in range(6):
    refs = [r for r in gc.get_referrers(obj) if id(r) not in skip and not isinstance(r, types.FrameType)]
    if not refs: break
    obj = refs[0]
    skip.add(id(refs))
    print("  " * depth + "<- " + describe(obj))
```

```text
파라미터 64 MiB, 추론 8번 뒤 1097 MiB
살아 있는 CUDA 텐서: 8 개, 가장 큰 것 (8192, 4096)
<- list
  <- cell (클로저 변수)
    <- tuple
      <- function make_hook.<locals>.hook
        <- dict keys=[0]
          <- dict keys=['training', '_parameters', '_buffers']
```

(stderr에 찍힌 `torch.distributed.reduce_op` FutureWarning 한 줄은 생략했다. `gc.get_objects()`가 돌려준 객체마다 `torch.is_tensor()`를 부르다가 나온 경고이다.)

`torch.no_grad()` 안에서 돌렸으므로 그래프는 없다. 그런데도 ReLU 출력 8개(각 8192 × 4096 × 4바이트 = 128 MiB)가 남아 1 GiB를 넘겼다. 사슬을 읽으면 다음과 같다.

- 텐서는 `feats` 리스트가 들고 있다.
- 리스트는 클로저의 cell이, cell은 `hook.__closure__` 튜플이 들고 있다.
- 함수 `hook`은 `{0: hook}` dict가 들고 있다. 이 dict는 `Module._forward_hooks`이다(`torch/nn/modules/module.py`의 `register_forward_hook`이 `self._forward_hooks[handle.id] = hook`으로 등록한다).
- 그 dict는 `model[1]`의 `__dict__`가 들고 있다.

![gc.get_referrers로 거슬러 올라간 참조 사슬](/assets/img/posts/python-memory-management-gc/referrer-chain.webp)
_그림 3. hook 클로저가 activation을 붙잡는 사슬. 그림에서는 함수와 __closure__ 튜플을 한 칸으로 묶었다. (출처: 직접 작성)_

`model`이 살아 있는 한 이 텐서들은 해제되지 않는다. 해결책은 두 가지이다. `register_forward_hook`이 돌려준 `RemovableHandle`을 받아 두었다가 `handle.remove()`를 부른다. 또는 hook 안에서 `out.detach()`를 하고, 필요한 통계만 저장하고 버린다.

`gc.get_referrers`를 쓸 때 주의할 점이 있다. 결과에는 탐색 코드 자신이 만든 리스트(`tensors`, `refs`)와 현재 frame, 모듈 전역 dict가 섞인다. 위 코드처럼 걸러 내지 않으면 사슬이 자기 자신을 가리킨다. 또 `gc.get_objects()`는 GC가 추적하는 컨테이너만 돌려주므로 클래스 인스턴스·리스트·dict에 담긴 텐서는 찾지만 C++ 쪽에만 있는 참조는 보지 못한다. 그래프의 saved tensor가 그 예이다. 이 방법은 무겁고 느리다. 디버깅에만 쓰고 학습 루프에 넣지 않는다.

### 6.5 `del` → `gc.collect()` → `torch.cuda.empty_cache()`의 의미

1장의 결과를 단계별로 다시 그리면 다음과 같다.

![정리 단계별 allocated, reserved, 드라이버 기준 사용량](/assets/img/posts/python-memory-management-gc/cleanup-order.webp)
_그림 4. 1장 실험의 단계별 메모리. del은 순환 때문에 효과가 없고, gc.collect()가 텐서를 해제해 allocated를 줄이며, empty_cache()가 캐싱 할당기의 블록을 드라이버에 돌려준다. (출처: 직접 작성)_

세 단계는 서로 다른 층을 정리한다.

| 단계 | 정리하는 것 | 1장 실험에서 줄어든 값 |
|---|---|---|
| `del name` | 이름 하나의 참조. 카운트가 0이 되면 즉시 해제 | 없음 (순환 때문) |
| `gc.collect()` | 순환 쓰레기. 그 안의 텐서 storage가 캐싱 할당기로 돌아감 | allocated 2066 → 17 MiB |
| `torch.cuda.empty_cache()` | 캐싱 할당기가 들고 있던 빈 블록을 `cudaFree` | reserved 2702 → 42 MiB |

순서가 중요하다. `empty_cache()`는 아무 텐서도 쓰지 않는 블록만 돌려준다. `gc.collect()` 전에 부르면 순환에 묶인 텐서의 블록은 아직 사용 중이므로 그대로 남는다. `torch/cuda/memory.py`의 `empty_cache` docstring도 이 함수가 PyTorch가 쓸 수 있는 메모리를 늘리지 않는다고 적는다. 같은 프로세스 안에서 다음 텐서를 만들 때는 캐싱 할당기가 빈 블록을 재사용하므로 `empty_cache()`가 필요 없다. 다른 프로세스와 GPU를 나눠 쓰거나 `nvidia-smi`의 숫자를 맞춰야 할 때만 의미가 있다.

드라이버 기준 사용량은 `torch.cuda.mem_get_info()`로 읽은 GPU 전체 free 메모리의 변화이다. 실험은 실험실 잠금을 잡고 돌렸지만 화면 출력 등 다른 프로세스의 변화가 섞일 수 있다. allocated·reserved와 34 MiB 차이가 나는 이유는 이 글에서 따로 확인하지 않았다.

## 7. pymalloc arena: 객체를 지워도 RSS가 줄지 않는 이유

GPU가 아니라 CPU 메모리(RSS)가 안 줄어드는 경우도 있다. 원인은 CPython의 소형 객체 할당기 pymalloc에 있다. [파이썬 메모리 관리 문서](https://docs.python.org/3/c-api/memory.html#the-pymalloc-allocator)에 따르면 pymalloc은 512바이트 이하의 작은 객체를 맡는다. 운영체제에서 64비트 기준 1 MiB 크기의 arena를 받아 pool과 block으로 쪼개 쓴다. 512바이트를 넘는 할당은 일반 `malloc`으로 넘긴다. arena는 그 안의 블록이 모두 비어야 운영체제에 돌아간다.

```python
# e9_pymalloc_rss.py
proc = psutil.Process(os.getpid())
def rss(): return proc.memory_info().rss / 2**20

print(f"시작              : {rss():7.1f} MiB")
objs = [{"id": i} for i in range(2_000_000)]      # 작은 dict 200만 개
print(f"200만 개 생성     : {rss():7.1f} MiB")
keep = objs[::1000]                               # 1000개 중 1개만 남긴다
del objs; gc.collect()
print(f"0.1%만 남기고 삭제 : {rss():7.1f} MiB  (남은 객체 {len(keep)}개)")
del keep; gc.collect()
print(f"전부 삭제         : {rss():7.1f} MiB")

big = bytearray(400 * 2**20)                      # 큰 버퍼는 pymalloc을 거치지 않는다
print(f"400 MiB bytearray : {rss():7.1f} MiB")
del big
print(f"bytearray 삭제    : {rss():7.1f} MiB")
```

```text
시작              :    19.4 MiB
200만 개 생성     :   464.8 MiB
0.1%만 남기고 삭제 :   449.6 MiB  (남은 객체 2000개)
전부 삭제         :    21.4 MiB
400 MiB bytearray :   421.4 MiB
bytearray 삭제    :    20.4 MiB
```

dict 200만 개 중 1000개마다 하나만 남겼더니 객체의 99.9%를 지웠는데도 RSS는 464.8 MiB에서 449.6 MiB로 3%만 줄었다. 살아남은 2000개가 여러 arena에 고르게 흩어져 있어서 거의 모든 arena에 살아 있는 블록이 하나 이상 남았기 때문이다. 빈 블록은 파이썬이 다음 작은 객체에 재사용하지만 운영체제에는 돌려주지 않는다. 나머지를 모두 지우자 21.4 MiB로 돌아왔다. 400 MiB `bytearray`는 pymalloc을 거치지 않으므로 지우자마자 RSS가 내려갔다.

DataLoader worker나 전처리 단계에서 작은 객체(파일 경로 문자열, 라벨 dict)를 대량으로 만들고 일부만 남기면 같은 현상이 생긴다. 메모리 누수처럼 보이지만 파이썬 안에서는 재사용되는 공간이다. 정말 운영체제에 돌려줘야 한다면 그 작업을 별도 프로세스에서 하고 프로세스를 끝낸다.

## 8. 함정과 체크리스트

GPU 메모리가 `del` 뒤에도 남을 때 확인할 순서이다.

- 같은 객체를 가리키는 다른 이름이 있는가. optimizer, trainer, EMA 모델, lr scheduler, 콜백이 모델이나 파라미터를 들고 있다.
- 순환 참조가 있는가. `self.method` 콜백 등록, 부모-자식 상호 참조, `self`를 캡처한 클로저가 그 예이다. `gc.collect()`를 부른 뒤 다시 잰다.
- loss나 출력을 텐서째 보관하는가. 기록용은 `.detach()`, 출력은 `.item()`이나 `.cpu()`로 바꾼다. 평가 루프에 `torch.no_grad()`가 있는지 본다.
- 예외 객체를 변수에 담아 두었는가. OOM 복구 코드가 `except` 블록 안에 있는가. 블록 밖으로 옮긴다.
- 노트북이라면 `Out`/`_` 캐시와 `sys.last_exc`가 남아 있는가.
- hook이 activation을 클로저에 쌓는가. `handle.remove()`를 불렀는가.
- 위를 다 봐도 모르겠으면 `gc.get_objects()`로 살아 있는 CUDA 텐서를 모으고 `gc.get_referrers()`로 거슬러 올라간다.
- `nvidia-smi` 숫자를 줄여야 하면 참조를 모두 끊고 `gc.collect()`를 부른 뒤 `torch.cuda.empty_cache()`를 부른다.

정리 코드를 쓸 때는 다음을 지킨다.

- `__del__` 대신 명시적인 `close()`나 컨텍스트 매니저(`with`)를 1순위로 둔다. 안전망으로는 `weakref.finalize`를 쓴다.
- finalize 콜백에는 `self`, bound method, `self`를 캡처한 람다를 넘기지 않는다.
- `__del__`을 꼭 써야 한다면 예외가 조용히 사라진다는 것, 순환 안에서 호출 순서가 정해지지 않는다는 것을 전제로 짠다.
- `gc.disable()`로 GC를 끄는 최적화를 했다면 순환이 생기는 지점에서 `gc.collect()`를 직접 부른다.
- 자동 GC 정책은 Python 버전에 따라 다르다(3.12의 700, 3.13의 2000, 3.14.0~3.14.4의 증분 GC). GC 동작에 기대는 코드라면 버전을 고정하고 확인한다.

## 9. 정리

- CPython은 참조 카운트가 0이 되는 순간 객체를 해제한다. 텐서도 같다. `del`은 이름 하나를 지울 뿐이다.
- 순환 참조는 순환 GC만 치울 수 있다. 자동 수집 시점은 할당 횟수로 정해지고 GPU 메모리 크기와 무관하므로, 확실히 돌려받아야 하는 지점에서는 `gc.collect()`를 직접 부른다.
- `__del__`은 예외를 삼키고, 호출 시점이 불확실하며, 부활을 허용한다. PEP 442 이후 순환에서도 불리지만 순서는 보장되지 않는다. 정리 코드는 `close()`와 `weakref.finalize`로 옮긴다.
- loss를 텐서째 쌓기, 예외 보관, 노트북 출력 캐시, hook 클로저가 텐서를 붙잡는 대표 경로이다. 범인은 `gc.get_referrers`로 찾는다.
- `gc.collect()`로 텐서가 해제되어도 그 메모리는 PyTorch 캐싱 할당기에 남는다. 할당기 내부와 `memory_allocated`·`memory_reserved`의 차이는 [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %}) 글에서 이어서 다룬다.

## 참고 자료

- Python 문서, [gc — Garbage Collector interface](https://docs.python.org/3/library/gc.html)
- Python 문서, [What's New In Python 3.14: Garbage collection](https://docs.python.org/3/whatsnew/3.14.html)
- Python 문서, [sys.getrefcount](https://docs.python.org/3/library/sys.html#sys.getrefcount)
- Python 문서, [Data model: object.\_\_del\_\_](https://docs.python.org/3/reference/datamodel.html#object.__del__)
- Python 문서, [The try statement](https://docs.python.org/3/reference/compound_stmts.html#the-try-statement)
- Python 문서, [weakref — Weak references](https://docs.python.org/3/library/weakref.html)
- Python 문서, [Memory Management: The pymalloc allocator](https://docs.python.org/3/c-api/memory.html#the-pymalloc-allocator)
- [PEP 683 – Immortal Objects, Using a Fixed Refcount](https://peps.python.org/pep-0683/)
- [PEP 442 – Safe object finalization](https://peps.python.org/pep-0442/)
- CPython 소스, [Python/gc.c](https://github.com/python/cpython/blob/main/Python/gc.c)
- CPython 이슈, [gh-142516](https://github.com/python/cpython/issues/142516)
- PyTorch 문서, [Frequently Asked Questions](https://docs.pytorch.org/docs/stable/notes/faq.html)
- PyTorch 문서, [CUDA semantics: Memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)
- PyTorch 소스, [torch/cuda/memory.py](https://github.com/pytorch/pytorch/blob/main/torch/cuda/memory.py)
- PyTorch 소스, [torch/nn/modules/module.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/module.py)
- IPython 문서, [Output caching system](https://ipython.readthedocs.io/en/stable/interactive/reference.html#output-caching-system)
