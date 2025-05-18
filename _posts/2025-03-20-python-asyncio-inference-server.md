---
title: "[Python] asyncio 이벤트 루프 구조와 추론 서버: 동적 배칭까지"
date: 2025-03-20 21:23:00 +0900
last_modified_at: 2025-04-12 16:57:00 +0900
categories: [Python, Internals]
tags: [python, asyncio, event-loop, inference-server, dynamic-batching, pytorch, gil, windows]
description: "async def 안에서 model(x)를 부르면 이벤트 루프 전체가 멈추는 이유를 _run_once 소스로 설명하고, to_thread와 asyncio.Queue 기반 동적 배칭으로 ResNet-18 추론 서버의 처리량과 지연을 측정한다."
---

> - **먼저 읽을 글**: [GIL의 구조와 free-threaded 빌드]({% post_url 2025-03-04-python-gil-free-threading %})
> - **다루는 API**: `asyncio.run`, `asyncio.create_task`, `asyncio.to_thread`, `loop.run_in_executor`, `asyncio.Queue`, `loop.create_future`, `torch.inference_mode`
{: .prompt-tip }

> 학습한 ResNet을 서비스로 띄우려고 `async def predict(x): return model(x)`를 쓴다. 요청 하나는 3 ms 만에 끝난다. 그런데 클라이언트 32개가 동시에 요청을 보내면 한 클라이언트만 4초 동안 천 건 넘게 응답을 받고 나머지 31개는 한 건도 받지 못한다. GPU는 배치 1로만 돌고 처리량은 초당 300건에서 멈춘다. `async`를 붙였는데 왜 동시에 처리되지 않는가.

이 글은 asyncio 이벤트 루프가 어떻게 도는지 CPython 소스로 따라가고, 그 구조에서 PyTorch 추론을 어디에 두어야 하는지 정리한다. 마지막에는 표준 라이브러리만으로 동적 배칭(dynamic batching) 서버를 만들어 단건 처리와 비교한다. HTTP 프레임워크는 쓰지 않는다. 요청은 같은 프로세스의 코루틴이 함수 호출로 보낸다. 이렇게 하면 네트워크 비용 없이 루프와 GPU 사이의 문제만 남는다.

## 1. 문제 재현: 루프를 막는 호출

루프가 멈추는지 확인하는 가장 쉬운 방법은 하트비트(heartbeat) 코루틴을 띄우는 것이다. 5 ms마다 깨어나도록 `asyncio.sleep`을 걸고, 실제로 얼마나 늦게 깨어났는지 기록한다. 그 옆에서 여러 작업을 `await`로 실행한다.

```python
# e2_blocking.py (import, 모델 준비 일부 생략)
async def heartbeat(period, lags, stop):
    # period마다 깨어나야 하는데 실제로 얼마나 늦게 깨어났는지 기록
    while not stop.is_set():
        t0 = time.perf_counter()
        await asyncio.sleep(period)
        lags.append((time.perf_counter() - t0 - period) * 1e3)

def gpu_infer(model, x, n=20):
    with torch.inference_mode():
        for _ in range(n):
            y = model(x)
        torch.cuda.synchronize()
    return y

def py_loop(n=3_000_000):
    s = 0
    for i in range(n):
        s += i * i
    return s

async def main():
    model = load_model(); warmup(model)          # ResNet-18, GPU
    x = torch.randn(64, 3, 224, 224, device="cuda")

    async def a_sleep(): await asyncio.sleep(0.3)
    async def t_sleep(): time.sleep(0.3)
    async def gpu_direct(): gpu_infer(model, x)
    async def gpu_thread(): await asyncio.to_thread(gpu_infer, model, x)
    async def py_direct(): py_loop()
    async def py_thread(): await asyncio.to_thread(py_loop)
    ...  # 각 작업을 하트비트(주기 5 ms)와 함께 실행하고 결과를 출력
```

```text
루프 모드: fine
asyncio.sleep(0.3)                 작업    301 ms | 하트비트 최대 지연    0.9 ms, 횟수 68
time.sleep(0.3)                    작업    300 ms | 하트비트 최대 지연  298.6 ms, 횟수 10
model(x) 직접 호출                     작업    714 ms | 하트비트 최대 지연  711.6 ms, 횟수 10
to_thread(model, x)                작업    708 ms | 하트비트 최대 지연    1.0 ms, 횟수 145
순수 파이썬 루프 직접 호출                    작업    127 ms | 하트비트 최대 지연  125.1 ms, 횟수 10
to_thread(순수 파이썬 루프)               작업    136 ms | 하트비트 최대 지연    6.2 ms, 횟수 24
```

`asyncio.sleep(0.3)` 동안 하트비트는 제 주기대로 돈다. `time.sleep(0.3)`은 같은 0.3초인데 하트비트가 그동안 한 번도 깨어나지 못한다. 최대 지연이 작업 시간과 거의 같다. `model(x)`를 코루틴 안에서 바로 부르면 같은 일이 일어난다. GPU 연산이 0.7초 걸리면 루프도 0.7초 멈춘다. 같은 호출을 `asyncio.to_thread`로 넘기면 하트비트가 정상으로 돌아온다.

출력 첫 줄의 `루프 모드: fine`은 타이머 해상도를 1 ms로 올린 루프라는 뜻이다. Windows의 기본 루프는 타이머가 15.6 ms 단위로 움직여서 5 ms 하트비트를 잴 수 없었다. 자세한 내용은 7.1에서 다룬다.

서버 형태로 바꾸어도 결과는 같다. 아래 `DirectServer`는 코루틴 안에서 모델을 부르고, 클라이언트 코루틴 32개가 응답을 받자마자 다음 요청을 보낸다(5장의 부하 생성기). 4초 동안 클라이언트별로 몇 건을 처리받았는지 세었다.

```python
# server.py 일부
class DirectServer:
    """async def 안에서 model(x)를 바로 부른다: 루프를 막는다."""
    name = "직접 호출"
    def __init__(self, model): self.model = model
    async def start(self): pass
    async def stop(self): pass
    async def infer(self, x):
        with torch.inference_mode():
            y = self.model(x.unsqueeze(0).cuda(non_blocking=True))
            return y.argmax(1).item()          # .item()이 GPU 완료를 기다린다
```

```text
루프 모드: fine
동시  1 | 직접 호출                      |     304 req/s | p50   3.08 ms | p99   5.45 ms | 클라이언트별 건수 1215~1215
동시 32 | 직접 호출                      |     298 req/s | p50   3.20 ms | p99   5.19 ms | 클라이언트별 건수 0~1191
```

처리량은 동시 1개일 때와 같고, 클라이언트별 건수가 0건에서 1191건까지 갈린다. `infer` 안에 `await`가 하나도 없으므로 첫 클라이언트 코루틴은 루프에 제어를 돌려줄 기회가 없다. 그 클라이언트의 `while` 루프가 끝날 때까지 나머지 31개는 `_ready` 큐에서 기다린다. 지연 p50이 3 ms로 짧게 찍힌 것도 착시이다. 측정한 요청은 사실상 한 클라이언트의 것뿐이다.

## 2. 이벤트 루프 구조

asyncio는 스레드 하나에서 도는 협력형(cooperative) 스케줄러이다. 구성 요소는 다섯 개이다.

- **코루틴(coroutine)**: `async def` 함수를 부르면 나오는 객체이다. `await`에서 실행을 멈추고 제어를 돌려줄 수 있는 제너레이터이다. 혼자서는 실행되지 않는다.
- **Future**: 아직 없는 결과를 담는 자리이다. `set_result()`가 불리면 등록된 콜백을 루프에 예약한다.
- **Task**: 코루틴을 감싸 루프에서 실행하는 `Future`의 하위 클래스이다. `Task.__step()`이 `coro.send(None)`으로 코루틴을 다음 `await`까지 진행한다. 코루틴이 아직 완료되지 않은 `Future`를 `await`하면, Task는 그 Future에 `__wakeup` 콜백을 걸고 물러난다.
- **Handle**: 루프가 실행할 콜백 하나이다. `call_soon(cb)`은 `Handle`을 만들어 `_ready` 덱(deque)에 넣고, `call_later(delay, cb)`는 `TimerHandle`을 `_scheduled` 힙에 넣는다.
- **I/O 다중화기**: 소켓·파이프 완료를 기다리는 객체이다. Linux·macOS의 기본 루프는 `selectors` 모듈(epoll·kqueue)을 쓰고, Windows의 기본 루프는 Python 3.8부터 IOCP 기반 `ProactorEventLoop`이다. 두 경우 모두 루프 객체의 `_selector` 속성에 들어 있다(`proactor_events.py`의 주석이 이를 "convenient alias"라고 부른다).

루프의 한 바퀴는 `asyncio/base_events.py`의 `BaseEventLoop._run_once()`이다. Python 3.12 소스에서 핵심 부분만 옮긴다.

```python
# CPython 3.12 Lib/asyncio/base_events.py, BaseEventLoop._run_once() 발췌
timeout = None
if self._ready or self._stopping:
    timeout = 0
elif self._scheduled:
    # Compute the desired timeout.
    when = self._scheduled[0]._when
    timeout = min(max(0, when - self.time()), MAXIMUM_SELECT_TIMEOUT)

event_list = self._selector.select(timeout)
self._process_events(event_list)
...
# Handle 'later' callbacks that are ready.
end_time = self.time() + self._clock_resolution
while self._scheduled:
    handle = self._scheduled[0]
    if handle._when >= end_time:
        break
    handle = heapq.heappop(self._scheduled)
    handle._scheduled = False
    self._ready.append(handle)

# This is the only place where callbacks are actually *called*.
ntodo = len(self._ready)
for i in range(ntodo):
    handle = self._ready.popleft()
    if handle._cancelled:
        continue
    ...
    handle._run()
```

순서는 세 단계이다. 먼저 실행할 콜백이 없으면 가장 이른 타이머까지 남은 시간만큼 I/O를 기다린다. 다음으로 완료된 I/O와 만기된 타이머의 콜백을 `_ready`에 옮긴다. 마지막으로 이번 바퀴 시작 시점에 `_ready`에 있던 `ntodo`개를 차례로 실행한다. 소스 주석대로 콜백이 실제로 호출되는 곳은 이 루프 하나뿐이다.

![이벤트 루프 한 바퀴](/assets/img/posts/python-asyncio-inference-server/event-loop.webp)
_그림 1. `_run_once()` 한 바퀴. 타이머 힙으로 대기 시간을 정하고, I/O 완료와 만기 타이머를 `_ready`로 옮긴 뒤 콜백을 실행한다. (출처: CPython 3.12 소스를 바탕으로 직접 작성)_

1장의 현상은 이 구조에서 바로 나온다. `handle._run()`은 Task의 코루틴을 다음 `await`까지 진행시킨다. 그 사이에 `model(x)`가 1초 걸리면 `for` 루프가 1초 동안 다음 콜백으로 넘어가지 못한다. 타이머를 확인하는 코드와 I/O를 기다리는 코드도 그동안 돌지 못한다. 루프 입장에서는 `await` 없는 1초짜리 호출과 무한 루프는 구분되지 않는다.

`asyncio.sleep(0.3)`이 다른 이유도 같은 소스로 설명된다. `sleep`은 `call_later`로 타이머를 걸고 `Future`를 `await`한다. Task는 그 자리에서 물러나고, 루프는 다른 콜백을 실행하다가 타이머가 만기되면 `Future.set_result()` → `Task.__wakeup` → `call_soon(__step)` 순서로 Task를 다시 `_ready`에 넣는다.

## 3. 내부 들여다보기

2장의 설명을 루프 객체의 내부 속성으로 직접 확인한다. `_ready`, `_scheduled`, `_selector`는 비공개 속성이므로 디버깅 용도로만 읽는다.

```python
# e1_loop_internals.py
import asyncio

order = []

async def worker(name, delay):
    order.append(f"{name}:시작")
    await asyncio.sleep(delay)          # 여기서 루프에 제어를 돌려준다
    order.append(f"{name}:끝")
    return name

async def main():
    loop = asyncio.get_running_loop()
    print("루프 클래스:", type(loop).__name__)
    print("I/O 대기 객체(_selector):", type(loop._selector).__name__)

    t1 = asyncio.create_task(worker("A", 0.02))
    t2 = asyncio.create_task(worker("B", 0.01))
    # create_task는 Task.__step을 _ready 큐에 넣기만 한다
    print("create_task 직후 _ready:", [repr(h) for h in loop._ready])
    print("t1 상태:", t1._state, "| Task는 Future인가:", isinstance(t1, asyncio.Future))

    loop.call_soon(order.append, "call_soon 콜백")
    await asyncio.sleep(0)              # 한 바퀴 양보
    print("한 바퀴 뒤 _scheduled(타이머 힙):", len(loop._scheduled), "개")
    print("실행 순서:", order)

    # 직접 만든 Future: 누군가 set_result를 부를 때까지 await가 멈춘다
    fut = loop.create_future()
    loop.call_later(0.005, fut.set_result, "결과 도착")
    print("Future 대기 전:", fut._state)
    print("await fut ->", await fut, "| 상태:", fut._state)

    print("gather ->", await asyncio.gather(t1, t2))
    print("최종 순서:", order)

asyncio.run(main())
```

```text
루프 클래스: ProactorEventLoop
I/O 대기 객체(_selector): IocpProactor
create_task 직후 _ready: ['<Handle BaseProactorEventLoop._loop_self_reading()>', '<Handle <_asyncio.TaskStepMethWrapper object at 0x000001CFDAC36530>()>', '<Handle <_asyncio.TaskStepMethWrapper object at 0x000001CFDB1A9240>()>']
t1 상태: PENDING | Task는 Future인가: True
한 바퀴 뒤 _scheduled(타이머 힙): 2 개
실행 순서: ['A:시작', 'B:시작', 'call_soon 콜백']
Future 대기 전: PENDING
await fut -> 결과 도착 | 상태: FINISHED
gather -> ['A', 'B']
최종 순서: ['A:시작', 'B:시작', 'call_soon 콜백', 'B:끝', 'A:끝']
```

출력에서 네 가지를 읽을 수 있다.

1. Windows의 기본 루프는 `ProactorEventLoop`이고 `_selector` 자리에 `IocpProactor`가 있다. `_ready` 맨 앞의 `_loop_self_reading`은 다른 스레드가 루프를 깨울 때 쓰는 자기 파이프(self-pipe) 읽기 콜백이다.
2. `create_task()` 직후 Task는 `PENDING`이고, `_ready`에 `TaskStepMethWrapper` 핸들 두 개가 들어 있을 뿐이다. 코루틴 본문은 아직 한 줄도 실행되지 않았다. Python 3.12의 Task는 C 구현(`_asyncio` 모듈)이라 핸들 이름이 C 객체로 보인다.
3. `await asyncio.sleep(0)`으로 한 바퀴 양보하자 A, B가 순서대로 시작하고, 그 뒤에 `call_soon` 콜백이 실행되었다. 모두 같은 `_ready` FIFO를 거친다. A, B는 `sleep`에서 멈추며 타이머 두 개를 `_scheduled`에 남겼다.
4. 끝나는 순서는 B(10 ms)가 A(20 ms)보다 먼저이다. 시작 순서가 아니라 타이머 만기 순서를 따른다.

## 4. 블로킹 작업을 루프 밖으로 보내기

루프를 막지 않으려면 오래 걸리는 동기 호출을 다른 스레드나 프로세스에서 실행하고, 루프는 그 결과를 `Future`로 기다리면 된다. 표준 라이브러리에는 두 경로가 있다.

- `loop.run_in_executor(executor, func, *args)`: `concurrent.futures` 실행기에 `func`를 제출하고, 그 `concurrent.futures.Future`를 `asyncio.wrap_future`로 감싸 돌려준다. `executor=None`이면 루프의 기본 `ThreadPoolExecutor`를 쓴다.
- `asyncio.to_thread(func, *args)`: Python 3.9에 추가된 편의 함수이다. 소스(`Lib/asyncio/threads.py`)는 현재 `contextvars` 컨텍스트를 복사한 뒤 `loop.run_in_executor(None, ...)`를 부르는 몇 줄이 전부이다.

기본 실행기의 스레드 수는 `ThreadPoolExecutor`의 기본값 `min(32, os.cpu_count() + 4)`이다. 16스레드 CPU에서는 20개이다.

스레드로 넘긴 작업이 루프를 막지 않으려면 그 작업이 GIL을 오래 잡지 않아야 한다. 1장 출력에서 `to_thread`로 넘긴 두 줄이 이 차이를 보여 준다. ResNet-18 추론을 스레드로 넘기면 하트비트 지연이 `asyncio.sleep`과 같은 수준으로 돌아온다. 순수 파이썬 루프를 넘기면 최대 지연이 6.2 ms 남는다. 순수 파이썬 루프는 바이트코드를 실행하는 동안 GIL을 잡고 있고, 루프 스레드는 switch interval(기본 5 ms)마다 GIL을 넘겨받을 기회를 기다려야 하기 때문이다. GIL 전환 방식은 [GIL 글]({% post_url 2025-03-04-python-gil-free-threading %})에서 다룬다.

PyTorch 연산이 GIL을 놓는 지점은 소스에서 확인할 수 있다. 파이썬 바인딩을 생성하는 `tools/autograd/gen_python_functions.py`는 각 연산의 디스패치 람다에 `pybind11::gil_scoped_release no_gil;`을 넣고 나서 C++ 연산을 부른다. CUDA 커널은 비동기로 큐에 들어가므로 GIL을 놓은 동안 CPU가 하는 일도 많지 않다. 다만 `nn.Module.__call__`, 훅 처리, `forward` 안의 파이썬 코드는 GIL을 잡고 실행된다. ResNet-18 정도의 모델에서는 그 비중이 작아 스레드로 충분했다.

프로세스 풀(`ProcessPoolExecutor`)은 GIL 문제를 피하지만 다른 비용이 생긴다. 프로세스마다 모델 가중치를 다시 올리고 CUDA 컨텍스트를 따로 만든다. Windows는 `spawn`만 지원하므로 프로세스마다 모듈 import부터 다시 한다. 입력 텐서는 pickle로 직렬화되어 프로세스 경계를 넘는다. 이 글에서는 프로세스 풀 서버를 측정하지 않았다. 시작 방식별 비용은 [multiprocessing 글]({% post_url 2025-03-06-python-multiprocessing-start-methods %})에 있다.

## 5. 동적 배칭 서버 만들기

스레드로 넘기면 루프는 살아나지만 GPU는 여전히 요청 하나씩 처리한다. ResNet-18 배치 1은 RTX 3060의 연산 자원을 거의 쓰지 못한다. 동적 배칭은 짧은 시간 동안 들어온 요청을 모아 한 번의 forward로 처리하고 결과를 다시 요청별로 나누어 돌려준다. NVIDIA Triton Inference Server의 dynamic batcher와 TorchServe의 `batch_size`·`max_batch_delay` 설정도 같은 아이디어를 쓴다.

asyncio로 만들면 구성이 단순하다. 요청 코루틴은 `(입력, Future)` 쌍을 `asyncio.Queue`에 넣고 그 `Future`를 `await`한다. 배칭 Task 하나가 큐에서 요청을 꺼내 모으고, GPU 전용 스레드에 배치를 넘긴 뒤, 결과를 각 `Future`에 `set_result`로 채운다. 배칭 정책은 두 값으로 정한다.

- `max_batch`: 한 배치의 최대 요청 수이다.
- `max_wait`: 첫 요청이 들어온 뒤 더 모으려고 기다리는 최대 시간이다.

![동적 배칭 구조](/assets/img/posts/python-asyncio-inference-server/dynamic-batching.webp)
_그림 2. 요청 코루틴은 큐에 `(x, fut)`를 넣고 기다린다. 배칭 Task가 모아서 GPU 스레드에 넘기고, 결과를 각 Future에 채운다. (출처: 직접 작성)_

```python
# server.py 일부
class BatchServer:
    """asyncio.Queue로 요청을 모아 한 번에 추론하고 Future로 결과를 돌려준다."""
    def __init__(self, model, max_batch=32, max_wait_ms=5.0):
        self.model, self.max_batch, self.max_wait = model, max_batch, max_wait_ms / 1e3
        self.name = f"동적 배칭(최대 {max_batch}, {max_wait_ms:g} ms)"
        self.pool = ThreadPoolExecutor(1)      # GPU 작업 전용 스레드 1개
        self.batch_sizes = []

    async def start(self):
        self.queue = asyncio.Queue()
        self.task = asyncio.create_task(self._batch_loop())
        # 배칭 Task가 예외로 죽으면 바로 드러나게 한다
        self.task.add_done_callback(self._on_done)

    def _on_done(self, t):
        if not t.cancelled() and t.exception() is not None:
            print("배칭 Task가 죽었다:", repr(t.exception()))

    async def infer(self, x):
        fut = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((x, fut))
        return await fut

    async def _collect(self):
        # 첫 요청이 올 때까지 기다린 뒤, max_wait 동안 또는 max_batch가 찰 때까지 모은다
        items = [await self.queue.get()]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_wait
        while len(items) < self.max_batch:
            if not self.queue.empty():         # 이미 와 있는 요청은 기다리지 않고 꺼낸다
                items.append(self.queue.get_nowait()); continue
            timeout = deadline - loop.time()
            if timeout <= 0: break
            try:
                items.append(await asyncio.wait_for(self.queue.get(), timeout))
            except TimeoutError:
                break
        return items

    def _run(self, batch):
        with torch.inference_mode():
            return self.model(batch.cuda(non_blocking=True)).argmax(1).cpu()

    async def _batch_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            items = await self._collect()
            batch = torch.stack([x for x, _ in items])
            self.batch_sizes.append(len(items))
            try:
                out = await loop.run_in_executor(self.pool, self._run, batch)
            except Exception as e:             # 추론 실패는 요청마다 예외로 돌려준다
                for _, f in items:
                    if not f.done(): f.set_exception(e)
                continue
            for (_, f), y in zip(items, out.tolist()):
                if not f.done(): f.set_result(y)   # 클라이언트가 취소했으면 건너뛴다
```

설계에서 정한 것은 다섯 가지이다.

1. **GPU 스레드는 1개**이다. 배치를 키워 GPU를 채우는 것이 목적이므로 forward를 동시에 여러 개 돌릴 이유가 없다. 스레드를 하나로 두면 모델 호출이 한 스레드에서만 일어나 스레드 안전성 문제도 줄어든다.
2. `torch.inference_mode()`는 GPU 스레드의 `_run` 안에서 켠다. 이 컨텍스트는 스레드 로컬이다(7장).
3. 배칭 Task가 GPU 결과를 `await`하는 동안에도 새 요청은 큐에 계속 쌓인다. 다음 `_collect`는 쌓인 요청을 기다리지 않고 바로 꺼내므로, 부하가 높을수록 배치가 저절로 커진다.
4. 추론이 실패하면 그 배치의 모든 `Future`에 예외를 넣는다. 배칭 Task가 죽으면 요청이 영원히 기다리게 되기 때문이다(7장).
5. 클라이언트가 `wait_for`로 타임아웃을 걸고 취소하면 그 `Future`는 이미 `cancelled` 상태이다. 취소된 Future에 `set_result`를 부르면 `InvalidStateError`가 나므로 `f.done()`을 먼저 확인한다.

비교 대상은 1장의 `DirectServer`, 요청마다 스레드 풀에 forward를 넘기는 `ThreadServer`(스레드 1개, 8개), `BatchServer`까지 세 가지이다.

```python
# server.py 일부
class ThreadServer:
    """요청마다 스레드 풀에 model(x)를 넘긴다: 루프는 막지 않지만 배치는 1이다."""
    def __init__(self, model, workers):
        self.model, self.pool = model, ThreadPoolExecutor(workers)
        self.name = f"to_thread, 스레드 {workers}개"
    async def start(self): pass
    async def stop(self): self.pool.shutdown()
    def _run(self, x):
        with torch.inference_mode():          # 스레드 안에서 켠다(스레드 로컬)
            return self.model(x.unsqueeze(0).cuda(non_blocking=True)).argmax(1).item()
    async def infer(self, x):
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._run, x)
```

### 부하 생성기

부하 생성기도 같은 루프의 코루틴이다. 두 종류를 만들었다.

- **닫힌 부하(closed loop)**: 클라이언트 N개가 응답을 받자마자 다음 요청을 보낸다. 동시 요청 수가 N으로 고정되어 최대 처리량을 재기 좋다.
- **열린 부하(open loop)**: 포아송 과정으로 정한 시각에 요청을 보낸다. 서버가 느려져도 도착률은 줄지 않는다. 실제 서비스의 트래픽에 가깝다.

열린 부하에서 지연은 요청을 실제로 보낸 시각이 아니라 **예정 도착 시각**부터 잰다. 서버가 루프를 막아 생성기가 요청을 늦게 보냈다면 그 지연도 사용자가 겪는 지연이다. 보낸 시각부터 재면 이 지연이 빠지는데, 이를 coordinated omission이라고 부른다.

```python
# server.py 일부
async def open_loop(server, inputs, rate, duration, seed=0):
    """포아송 도착: 정해진 시각에 요청을 보낸다. 지연은 '예정 도착 시각'부터 잰다."""
    import random
    rng = random.Random(seed)
    lat, tasks = [], []
    async def one(sched, x):
        await server.infer(x)
        lat.append(time.perf_counter() - sched)
    start = time.perf_counter(); t = start; k = 0
    while t < start + duration:
        t += rng.expovariate(rate)
        delay = t - time.perf_counter()
        if delay > 0: await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(t, inputs[k % len(inputs)]))); k += 1
    await asyncio.gather(*tasks)
    return lat, time.perf_counter() - start
```

입력은 미리 만든 `3×224×224` FP32 CPU 텐서 256개(pinned memory)를 돌려 쓴다. 모델은 torchvision ResNet-18(무작위 초기화, FP32, `eval()`)이고, 응답은 top-1 클래스 번호이다.

## 6. 측정

측정 조건은 다음과 같다. 모든 실행은 GPU를 혼자 쓰는 상태에서 했다. 배치 크기 1~64로 각 3회 워밍업한 뒤, 서버마다 0.5초 워밍업 부하를 주고 본 측정을 했다. 닫힌 부하는 4초, 열린 부하는 3초이다. 지연은 요청 단위 p50·p99이다. 이 장의 결과는 모두 7장의 1 ms 타이머 루프(`FINE=1`)로 측정했다.

### 6.1 닫힌 부하: 최대 처리량

```bash
FINE=1 /d/pytorch-blog-lab/labpy e3_closed.py
```

```text
루프 모드: fine
동시  1 | 직접 호출                      |     304 req/s | p50   3.08 ms | p99   5.45 ms | 클라이언트별 건수 1215~1215
동시  1 | to_thread, 스레드 1개          |     297 req/s | p50   3.13 ms | p99   8.26 ms | 클라이언트별 건수 1187~1187
동시  1 | to_thread, 스레드 8개          |     280 req/s | p50   3.29 ms | p99   8.98 ms | 클라이언트별 건수 1120~1120
동시  1 | 동적 배칭(최대 32, 5 ms)         |     114 req/s | p50   8.63 ms | p99  10.92 ms | 평균 배치 1.0 | 클라이언트별 건수 458~458
동시 32 | 직접 호출                      |     298 req/s | p50   3.20 ms | p99   5.19 ms | 클라이언트별 건수 0~1191
동시 32 | to_thread, 스레드 1개          |     299 req/s | p50 104.41 ms | p99 133.07 ms | 클라이언트별 건수 38~39
동시 32 | to_thread, 스레드 8개          |     444 req/s | p50  70.94 ms | p99 101.13 ms | 클라이언트별 건수 56~57
동시 32 | 동적 배칭(최대 32, 5 ms)         |    1097 req/s | p50  28.66 ms | p99  41.55 ms | 평균 배치 32.0 | 클라이언트별 건수 138~138
```

| 동시 요청 | 서버 | 처리량 (req/s) | p50 (ms) | p99 (ms) | 평균 배치 |
|---:|---|---:|---:|---:|---:|
| 1 | 직접 호출 | **304** | **3.08** | **5.45** | - |
| 1 | to_thread, 스레드 1개 | 297 | 3.13 | 8.26 | - |
| 1 | to_thread, 스레드 8개 | 280 | 3.29 | 8.98 | - |
| 1 | 동적 배칭(최대 32, 5 ms) | 114 | 8.63 | 10.92 | 1.0 |
| 32 | 직접 호출 | 298 | 3.20\* | 5.19\* | - |
| 32 | to_thread, 스레드 1개 | 299 | 104.41 | 133.07 | - |
| 32 | to_thread, 스레드 8개 | 444 | 70.94 | 101.13 | - |
| 32 | 동적 배칭(최대 32, 5 ms) | **1097** | **28.66** | **41.55** | 32.0 |

\* 클라이언트 1개만 처리받았으므로 지연 값은 의미가 없다(1장).

동시 요청 32개에서 동적 배칭은 초당 1097건을 처리했다. 같은 GPU에서 단건 처리(스레드 1개)의 299건보다 약 3.7배 많다. p50 지연도 104 ms에서 29 ms로 줄었다. 단건 서버는 요청 32개가 줄을 서서 하나씩 처리되므로 대기 시간이 길다. 배칭 서버는 32개를 한 번의 forward로 처리하고, 이 forward 한 번이 약 29 ms 걸린다.

스레드를 8개로 늘리자 단건 처리량이 444 req/s까지 올랐다. 스레드가 여러 개이면 한 스레드가 GPU를 기다리는 동안 다른 스레드가 다음 입력의 복사와 커널 실행 요청을 준비할 수 있다. 이 글에서 스레드별 시간을 따로 재지는 않았다. GPU 연산 자체는 같은 기본 스트림에 쌓이므로(7.2) 배치를 키운 효과에는 미치지 못했다.

동시 요청이 1개이면 동적 배칭이 오히려 손해이다. 요청이 하나뿐인데도 배칭 Task가 `max_wait` 5 ms를 매번 다 기다리므로 p50이 8.6 ms가 되고 처리량은 114 req/s로 떨어진다. 동적 배칭은 기다리는 만큼 지연이 늘어나는 대신 배치를 키우는 방식이다. 모을 요청이 없으면 비용만 남는다.

### 6.2 열린 부하: 도착률별 지연

```bash
FINE=1 /d/pytorch-blog-lab/labpy e4_open.py rate 100,200,280,400,800,1000
```

```text
루프 모드: fine
도착률   100/s | to_thread, 스레드 1개          | 처리     97 req/s | p50     4.36 ms | p99    25.83 ms
도착률   100/s | 동적 배칭(최대 32, 5 ms)         | 처리     96 req/s | p50     9.97 ms | p99    19.71 ms | 평균 배치 1.5
도착률   200/s | to_thread, 스레드 1개          | 처리    195 req/s | p50     5.95 ms | p99    25.27 ms
도착률   200/s | 동적 배칭(최대 32, 5 ms)         | 처리    195 req/s | p50    10.65 ms | p99    29.37 ms | 평균 배치 2.3
도착률   280/s | to_thread, 스레드 1개          | 처리    277 req/s | p50    16.51 ms | p99    61.11 ms
도착률   280/s | 동적 배칭(최대 32, 5 ms)         | 처리    277 req/s | p50    12.32 ms | p99    27.89 ms | 평균 배치 3.1
도착률   400/s | to_thread, 스레드 1개          | 처리    309 req/s | p50   438.39 ms | p99   845.72 ms
도착률   400/s | 동적 배칭(최대 32, 5 ms)         | 처리    395 req/s | p50    12.99 ms | p99    34.67 ms | 평균 배치 4.4
도착률   800/s | to_thread, 스레드 1개          | 처리    299 req/s | p50  2560.22 ms | p99  4923.81 ms
도착률   800/s | 동적 배칭(최대 32, 5 ms)         | 처리    787 req/s | p50    33.02 ms | p99    59.08 ms | 평균 배치 18.6
도착률  1000/s | to_thread, 스레드 1개          | 처리    301 req/s | p50  3523.57 ms | p99  6865.72 ms
도착률  1000/s | 동적 배칭(최대 32, 5 ms)         | 처리    980 req/s | p50    50.14 ms | p99    77.59 ms | 평균 배치 29.6
```

| 도착률 (req/s) | 단건 p50 (ms) | 단건 p99 (ms) | 배칭 p50 (ms) | 배칭 p99 (ms) | 배칭 평균 배치 |
|---:|---:|---:|---:|---:|---:|
| 100 | **4.36** | 25.83 | 9.97 | **19.71** | 1.5 |
| 200 | **5.95** | **25.27** | 10.65 | 29.37 | 2.3 |
| 280 | 16.51 | 61.11 | **12.32** | **27.89** | 3.1 |
| 400 | 438.39 | 845.72 | **12.99** | **34.67** | 4.4 |
| 800 | 2560.22 | 4923.81 | **33.02** | **59.08** | 18.6 |
| 1000 | 3523.57 | 6865.72 | **50.14** | **77.59** | 29.6 |

도착률이 낮을 때(100~200 req/s)는 단건 처리의 p50이 더 짧다. 동시 1개 실험과 같은 이유로 배칭 서버는 `max_wait`만큼 손해를 본다. 단건 처리는 280 req/s에서 p99가 61 ms로 커지고, 400 req/s부터 처리량이 약 300 req/s에서 멈춘다. 처리하지 못한 요청이 큐에 쌓이므로 지연은 측정 시간에 비례해 수 초까지 늘어난다. 큐가 계속 커지는 불안정 상태이므로 측정 시간을 늘리면 값이 더 커진다.

동적 배칭은 1000 req/s까지 도착률을 따라갔다. 평균 배치가 도착률과 함께 1.5에서 29.6으로 커졌다. 1000 req/s에서 평균 배치가 최대치 32에 가까워졌으므로, 이 설정의 한계는 6.1의 닫힌 부하 처리량인 약 1100 req/s 근처로 보인다.

![도착률별 지연](/assets/img/posts/python-asyncio-inference-server/latency-vs-rate.webp)
_그림 3. 도착률을 올리며 단건 처리(스레드 1개)와 동적 배칭의 p50·p99 지연을 비교했다. 세로축은 로그 눈금이다. (출처: 직접 작성)_

### 6.3 max_wait를 바꾸면

도착률 200 req/s와 800 req/s에서 `max_wait`를 0~20 ms로 바꾸었다. 두 실행의 출력을 이어 붙였다(두 번째 실행의 `루프 모드` 줄은 뺐다).

```bash
FINE=1 /d/pytorch-blog-lab/labpy e4_open.py wait 200
FINE=1 /d/pytorch-blog-lab/labpy e4_open.py wait 800
```

```text
루프 모드: fine
도착률   200/s | 동적 배칭(최대 32, 0 ms)         | 처리    195 req/s | p50     5.82 ms | p99    15.78 ms | 평균 배치 1.3
도착률   200/s | 동적 배칭(최대 32, 1 ms)         | 처리    196 req/s | p50     6.02 ms | p99    15.19 ms | 평균 배치 1.3
도착률   200/s | 동적 배칭(최대 32, 2 ms)         | 처리    195 req/s | p50     7.05 ms | p99    14.34 ms | 평균 배치 1.6
도착률   200/s | 동적 배칭(최대 32, 5 ms)         | 처리    195 req/s | p50    10.72 ms | p99    24.33 ms | 평균 배치 2.2
도착률   200/s | 동적 배칭(최대 32, 10 ms)        | 처리    195 req/s | p50    15.54 ms | p99    49.91 ms | 평균 배치 3.3
도착률   200/s | 동적 배칭(최대 32, 20 ms)        | 처리    194 req/s | p50    25.04 ms | p99    52.03 ms | 평균 배치 5.7
도착률   800/s | 동적 배칭(최대 32, 0 ms)         | 처리    789 req/s | p50    15.01 ms | p99    48.20 ms | 평균 배치 6.1
도착률   800/s | 동적 배칭(최대 32, 1 ms)         | 처리    787 req/s | p50    13.71 ms | p99    40.90 ms | 평균 배치 6.1
도착률   800/s | 동적 배칭(최대 32, 2 ms)         | 처리    789 req/s | p50    22.05 ms | p99    58.09 ms | 평균 배치 10.5
도착률   800/s | 동적 배칭(최대 32, 5 ms)         | 처리    785 req/s | p50    33.74 ms | p99    64.32 ms | 평균 배치 19.0
도착률   800/s | 동적 배칭(최대 32, 10 ms)        | 처리    781 req/s | p50    43.65 ms | p99    70.51 ms | 평균 배치 26.4
도착률   800/s | 동적 배칭(최대 32, 20 ms)        | 처리    785 req/s | p50    49.76 ms | p99    82.53 ms | 평균 배치 31.3
```

| max_wait (ms) | 200 req/s p50 | 200 req/s p99 | 200 req/s 배치 | 800 req/s p50 | 800 req/s p99 | 800 req/s 배치 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | **5.82** | 15.78 | 1.3 | 15.01 | 48.20 | 6.1 |
| 1 | 6.02 | 15.19 | 1.3 | **13.71** | **40.90** | 6.1 |
| 2 | 7.05 | **14.34** | 1.6 | 22.05 | 58.09 | 10.5 |
| 5 | 10.72 | 24.33 | 2.2 | 33.74 | 64.32 | 19.0 |
| 10 | 15.54 | 49.91 | 3.3 | 43.65 | 70.51 | 26.4 |
| 20 | 25.04 | 52.03 | 5.7 | 49.76 | 82.53 | 31.3 |

두 도착률 모두 처리량은 `max_wait`와 관계없이 도착률과 같았다. GPU가 이미 따라잡는 부하에서는 더 기다려도 처리량이 늘지 않고 지연만 늘어난다. 200 req/s에서는 `max_wait`가 거의 그대로 p50에 더해졌다.

800 req/s에서 `max_wait=0`인데도 평균 배치가 6.1이다. 배칭 Task가 GPU 결과를 기다리는 동안 새 요청이 큐에 쌓이고, 다음 `_collect`가 이를 한꺼번에 꺼내기 때문이다. 부하가 높으면 기다리지 않아도 배치가 저절로 생긴다. 이 측정 범위에서 가장 좋은 값은 0~1 ms였다. `max_wait`를 늘리는 쪽이 유리한 경우는 GPU가 작은 배치로는 도착률을 따라가지 못할 때이다. 이 실험에서는 그 구간(1000 req/s 이상)의 `max_wait`를 따로 바꾸어 보지 않았다. 이 결과는 ResNet-18처럼 배치 1의 forward가 3 ms로 짧은 모델에서 얻었다. forward가 길거나 배치 효율이 더 큰 모델에서는 최적값이 달라질 수 있다.

![대기시간별 지연과 배치 크기](/assets/img/posts/python-asyncio-inference-server/max-wait-sweep.webp)
_그림 4. 도착률 200 req/s와 800 req/s에서 `max_wait`를 바꾸었을 때의 p50·p99 지연과 평균 배치 크기이다. (출처: 직접 작성)_

## 7. 함정과 체크리스트

### 7.1 Windows의 asyncio 타이머는 15.6 ms 단위로 움직인다

처음 측정에서는 동시 클라이언트가 1개일 때 동적 배칭 서버의 p50이 15.6 ms로 나왔다. 추론은 3 ms이고 `max_wait`는 5 ms인데 지연이 그보다 컸다. 원인을 찾으려고 `asyncio.sleep`의 실제 대기 시간을 쟀다.

```python
# e6_timer.py (모드 처리 일부 생략)
async def main():
    loop = asyncio.get_running_loop()
    print(sys.version.split()[0], "|", type(loop).__name__, "| monotonic 해상도 =",
          time.get_clock_info("monotonic").resolution, "| loop._clock_resolution =", loop._clock_resolution)
    for req in (0.0, 0.001, 0.002, 0.005, 0.010, 0.020):
        got = []
        for _ in range(50):
            t0 = time.perf_counter(); await asyncio.sleep(req); got.append((time.perf_counter() - t0) * 1e3)
        print(f"asyncio.sleep({req*1e3:4.0f} ms) -> 중앙값 {statistics.median(got):6.2f} ms, 최대 {max(got):6.2f} ms")
```

Python 3.12(공용 venv)에서 기본 모드와 `fine` 모드, Python 3.13에서 기본 모드와 `period` 모드(`timeBeginPeriod(1)`만 호출)로 네 번 실행하고 출력을 이어 붙였다.

```bash
/d/pytorch-blog-lab/labpy --nolock e6_timer.py default
/d/pytorch-blog-lab/labpy --nolock e6_timer.py fine
"$(uv python find 3.13)" e6_timer.py default
"$(uv python find 3.13)" e6_timer.py period
```

```text
모드: default
3.12.13 | ProactorEventLoop | monotonic 해상도 = 0.015625 | loop._clock_resolution = 0.015625
asyncio.sleep(   0 ms) -> 중앙값   0.00 ms, 최대   0.04 ms
asyncio.sleep(   1 ms) -> 중앙값  15.59 ms, 최대  16.05 ms
asyncio.sleep(   2 ms) -> 중앙값  15.54 ms, 최대  16.28 ms
asyncio.sleep(   5 ms) -> 중앙값  15.51 ms, 최대  16.13 ms
asyncio.sleep(  10 ms) -> 중앙값  15.52 ms, 최대  16.23 ms
asyncio.sleep(  20 ms) -> 중앙값  31.05 ms, 최대  32.42 ms
모드: fine
3.12.13 | FineProactorEventLoop | monotonic 해상도 = 0.015625 | loop._clock_resolution = 0.001
asyncio.sleep(   0 ms) -> 중앙값   0.00 ms, 최대   0.05 ms
asyncio.sleep(   1 ms) -> 중앙값   1.01 ms, 최대   1.51 ms
asyncio.sleep(   2 ms) -> 중앙값   2.02 ms, 최대   2.82 ms
asyncio.sleep(   5 ms) -> 중앙값   5.12 ms, 최대   6.38 ms
asyncio.sleep(  10 ms) -> 중앙값  10.50 ms, 최대  11.37 ms
asyncio.sleep(  20 ms) -> 중앙값  20.35 ms, 최대  21.04 ms
모드: default
3.13.12 | ProactorEventLoop | monotonic 해상도 = 1e-07 | loop._clock_resolution = 1e-07
asyncio.sleep(   0 ms) -> 중앙값   0.00 ms, 최대   0.05 ms
asyncio.sleep(   1 ms) -> 중앙값  15.61 ms, 최대  16.25 ms
asyncio.sleep(   2 ms) -> 중앙값  15.61 ms, 최대  16.58 ms
asyncio.sleep(   5 ms) -> 중앙값  15.57 ms, 최대  16.55 ms
asyncio.sleep(  10 ms) -> 중앙값  15.55 ms, 최대  16.12 ms
asyncio.sleep(  20 ms) -> 중앙값  31.25 ms, 최대  32.56 ms
모드: period
3.13.12 | ProactorEventLoop | monotonic 해상도 = 1e-07 | loop._clock_resolution = 1e-07
asyncio.sleep(   0 ms) -> 중앙값   0.00 ms, 최대   0.05 ms
asyncio.sleep(   1 ms) -> 중앙값   2.00 ms, 최대   2.51 ms
asyncio.sleep(   2 ms) -> 중앙값   3.00 ms, 최대   4.00 ms
asyncio.sleep(   5 ms) -> 중앙값   5.51 ms, 최대   6.51 ms
asyncio.sleep(  10 ms) -> 중앙값  10.51 ms, 최대  11.49 ms
asyncio.sleep(  20 ms) -> 중앙값  20.60 ms, 최대  21.20 ms
```

1 ms부터 10 ms까지 모든 요청이 15.5 ms 근처에서 깨어난다. 20 ms는 두 칸인 31 ms가 된다. 원인은 두 곳에 있다.

- `IocpProactor._poll()`은 timeout을 밀리초로 올림해 `GetQueuedCompletionStatus()`에 넘긴다. 이 Win32 대기 함수는 시스템 타이머 틱 단위로 깨어나고, Windows의 기본 틱은 15.625 ms이다.
- Python 3.12의 Windows `time.monotonic()`은 해상도가 15.625 ms이다(출력의 `monotonic 해상도`). 루프의 `self.time()`이 이 시계를 쓰고, `_clock_resolution`도 이 값이다. `_run_once()`는 `end_time = self.time() + self._clock_resolution`보다 이른 타이머를 모두 만기로 본다. Python 3.13은 `time.monotonic()`을 `QueryPerformanceCounter` 기반으로 바꾸었다(출력의 `1e-07`).

3.13 기본 모드도 15.6 ms인 것을 보면 첫 번째 원인이 주된 원인이다. `winmm.dll`의 `timeBeginPeriod(1)`로 프로세스의 타이머 해상도를 1 ms로 올리면 두 버전 모두 요청한 시간에 가깝게 깨어난다. 3.12에서는 루프 시계까지 `perf_counter`로 바꾼 루프를 만들어 측정에 썼다.

```python
# winloop.py
class FineProactorEventLoop(asyncio.ProactorEventLoop):
    def __init__(self):
        super().__init__()
        self._clock_resolution = 1e-3           # 기본값은 time.monotonic 해상도(15.6 ms)

    def time(self):
        return time.perf_counter()              # QueryPerformanceCounter 기반

def enable_fine_timer():
    if sys.platform == "win32":
        import ctypes
        ctypes.WinDLL("winmm").timeBeginPeriod(1)   # GetQueuedCompletionStatus 대기 해상도를 1 ms로

def run(main, fine=False):
    if not fine:
        return asyncio.run(main)
    enable_fine_timer()
    with asyncio.Runner(loop_factory=FineProactorEventLoop) as r:
        return r.run(main)
```

Microsoft 문서에 따르면 Windows 10 2004부터 `timeBeginPeriod`는 호출한 프로세스에만 영향을 준다. 대신 타이머 인터럽트가 잦아져 전력 소모가 늘어난다. Linux의 기본 루프도 `epoll_wait`에 밀리초 단위 timeout을 넘기지만, 커널 타이머가 15.6 ms보다 세밀하므로 이 정도로 뭉개지지는 않을 것으로 보인다. 이 환경에서는 Linux를 측정하지 못했다.

이 현상 때문에 측정 결과도 달라진다. 기본 루프로 잰 결과와 1 ms 루프로 잰 결과를 나란히 놓았다.

| 조건 | 기본 루프 (15.6 ms) | 1 ms 루프 |
|---|---:|---:|
| 닫힌 부하, 동시 1, 동적 배칭(5 ms): 처리량 / p50 | 64 req/s / 15.56 ms | 114 req/s / 8.63 ms |
| 닫힌 부하, 동시 32, 동적 배칭(5 ms): 처리량 / p50 | 1035 req/s / 29.98 ms | 1097 req/s / 28.66 ms |
| 열린 부하 100 req/s, 단건 스레드 1개: p50 | 13.35 ms | 4.36 ms |
| 열린 부하 200 req/s, 배칭 max_wait 0 ms: p50 / 배치 | 9.92 ms / 2.8 | 5.82 ms / 1.3 |
| 열린 부하 200 req/s, 배칭 max_wait 5 ms: p50 / 배치 | 8.21 ms / 2.8 | 10.72 ms / 2.2 |
| 열린 부하 200 req/s, 배칭 max_wait 10 ms: p50 / 배치 | 8.45 ms / 3.0 | 15.54 ms / 3.3 |

기본 루프에서는 `max_wait`를 0, 5, 10 ms로 바꾸어도 지연과 배치 크기가 거의 같았다. 부하 생성기의 `asyncio.sleep`도 15.6 ms 틱에 맞추어 깨어나므로, 요청이 틱마다 3개 정도씩 몰려 들어갔기 때문이다. 200 req/s × 15.6 ms ≈ 3.1개이다. 서버 설정이 아니라 타이머가 배치 크기를 정한 것이다. 기본 루프 결과만 보고 `max_wait`를 고르면 잘못된 결론에 이른다. 단건 서버의 p50이 13 ms로 나온 것도 서버 탓이 아니라 생성기가 요청을 늦게 보낸 탓이다.

### 7.2 `inference_mode`와 `no_grad`는 스레드 로컬이다

`torch.no_grad`, `torch.inference_mode`의 docstring(`torch/autograd/grad_mode.py`)은 "thread local"이라고 명시한다. 루프 스레드에서 켠 컨텍스트 안에서 `to_thread`를 불러도 작업 스레드에는 적용되지 않는다.

```python
# e5_pitfalls.py 일부
def run_in_thread(model, x):
    y = model(x)
    return torch.is_inference_mode_enabled(), torch.is_grad_enabled(), y.requires_grad

async def pitfall_thread_local():
    model = torch.nn.Linear(4, 2)
    x = torch.randn(1, 4)
    with torch.inference_mode():
        here = (torch.is_inference_mode_enabled(), torch.is_grad_enabled())
        there = await asyncio.to_thread(run_in_thread, model, x)
    print("루프 스레드  : inference_mode =", here[0], "| grad =", here[1])
    print("작업 스레드  : inference_mode = %s | grad = %s | 출력 requires_grad = %s" % there)
```

```text
루프 스레드  : inference_mode = True | grad = False
작업 스레드  : inference_mode = False | grad = True | 출력 requires_grad = True
```

작업 스레드에서는 autograd 그래프가 만들어진다. 추론 결과가 그래프를 붙잡고 있으므로 메모리와 시간이 더 든다. `to_thread`는 `contextvars`를 복사하지만 PyTorch의 grad 모드는 C++ `thread_local` 상태이므로 복사되지 않는다. 컨텍스트 매니저는 스레드에서 실행되는 함수 안에 둔다.

CUDA 스트림도 비슷하다. `c10/cuda/CUDAStream.h`의 주석은 "current stream"이 스레드 로컬이고 스트림 풀은 스레드끼리 공유한다고 설명한다. 스레드 여러 개가 각자 forward를 불러도 기본 스트림 하나에 커널이 쌓인다. 6.1에서 스레드 8개 서버의 처리량이 스레드 1개의 약 1.5배에 그친 것도 이 설명과 맞는다. 다만 이 글에서 스트림별 실행을 직접 추적하지는 않았다. 스레드마다 `torch.cuda.Stream`을 만들어 겹치게 할 수도 있지만, 작은 배치 여러 개를 겹치는 것보다 배치를 키우는 쪽이 단순하다.

### 7.3 Task 안의 예외는 조용히 묻힌다

배칭 Task가 예외로 끝나도 아무도 그 Task를 `await`하지 않으면 예외가 드러나지 않는다. 요청 코루틴은 채워지지 않을 `Future`를 계속 기다린다.

```python
# e5_pitfalls.py 일부
async def broken_batcher(q):
    x = await q.get()
    raise RuntimeError("배치 stack 실패: 크기가 다른 입력")

async def pitfall_lost_exception():
    q = asyncio.Queue()
    task = asyncio.create_task(broken_batcher(q))   # 결과를 아무도 await 하지 않는다
    fut = asyncio.get_running_loop().create_future()
    await q.put(("요청", fut))
    try:
        await asyncio.wait_for(fut, timeout=1.0)    # 응답이 오지 않는다
    except TimeoutError:
        print("클라이언트: 1초 동안 응답 없음(TimeoutError)")
    print("배칭 Task 상태: done =", task.done(), "| 예외 =", repr(task.exception()))

async def pitfall_never_retrieved():
    q = asyncio.Queue(); await q.put(1)
    t = asyncio.create_task(broken_batcher(q))
    await asyncio.sleep(0.01)
    print("Task done:", t.done(), "-> 참조를 버리고 GC 한다", flush=True)
    del t; gc.collect()                             # 이때 처음으로 로그가 찍힌다
    print("GC 이후", flush=True)
```

```text
클라이언트: 1초 동안 응답 없음(TimeoutError)
배칭 Task 상태: done = True | 예외 = RuntimeError('배치 stack 실패: 크기가 다른 입력')
---
Task done: True -> 참조를 버리고 GC 한다
Task exception was never retrieved
future: <Task finished name='Task-9' coro=<broken_batcher() done, defined at D:\pytorch-blog-lab\06-python-asyncio-inference-server\e5_pitfalls.py:18> exception=RuntimeError('배치 stack 실패: 크기가 다른 입력')>
Traceback (most recent call last):
  File "D:\pytorch-blog-lab\06-python-asyncio-inference-server\e5_pitfalls.py", line 20, in broken_batcher
    raise RuntimeError("배치 stack 실패: 크기가 다른 입력")
RuntimeError: 배치 stack 실패: 크기가 다른 입력
GC 이후
```

`Task exception was never retrieved` 로그는 예외가 난 시점이 아니라 Task 객체가 GC될 때 찍힌다. 서버처럼 Task 참조를 계속 들고 있으면 이 로그조차 나오지 않는다. 5장의 `BatchServer`는 두 가지로 대응한다. 추론 예외는 잡아서 해당 배치의 `Future`에 넣고, 배칭 Task에는 `add_done_callback`을 걸어 Task가 죽으면 바로 알린다. 반대로 `create_task`의 결과를 변수에 담지 않으면 Task가 실행 중에 GC될 수 있다. Python 문서는 Task 참조를 직접 보관하라고 경고한다.

### 7.4 체크리스트

- `async def` 안에서 `model(x)`, `time.sleep`, 동기 HTTP·DB 호출, 큰 `torch.load`를 직접 부르지 않는다. `to_thread`나 전용 실행기로 넘긴다.
- 넘길 작업이 순수 파이썬 연산이면 스레드로는 루프가 덜 막힐 뿐이다. 프로세스나 C 확장을 고려한다.
- `inference_mode`·`no_grad`·`autocast`는 실제로 forward를 부르는 스레드에서 켠다.
- GPU forward는 스레드 하나로 모으고 배치로 키운다. `max_batch`는 GPU 메모리와 p99 목표로, `max_wait`는 저부하 지연 목표로 정한다.
- 배칭 Task가 죽는 경로를 막는다. 예외는 Future로 돌려주고, Task에는 done 콜백을 건다. 클라이언트에는 `wait_for` 타임아웃을 둔다.
- 개발 중에는 `PYTHONASYNCIODEBUG=1`이나 `asyncio.run(..., debug=True)`를 켠다. 디버그 모드에서는 `_run_once()`가 콜백 실행 시간을 재고 `slow_callback_duration`(기본 0.1초)을 넘으면 경고를 남긴다.
- Windows에서 밀리초 단위 타이머가 필요하면 `timeBeginPeriod(1)`을 고려한다. 측정할 때는 루프 타이머 해상도부터 확인한다.
- 부하 테스트는 열린 부하로 하고, 지연은 예정 도착 시각부터 잰다.

FastAPI 같은 프레임워크를 쓰면 엔드포인트를 `async def` 대신 일반 `def`로 선언하는 방법도 있다. FastAPI 문서는 일반 `def` 경로 함수를 외부 스레드 풀에서 실행한다고 설명한다. 이 방식은 5장의 `ThreadServer`에 해당한다. 루프는 막지 않지만 배치는 1이다. 이 환경에는 FastAPI를 설치하지 않았고 측정도 하지 않았다.

## 8. 정리

- asyncio 루프는 스레드 하나에서 `_ready` 큐의 콜백을 차례로 실행한다. `await` 없이 오래 걸리는 호출은 그동안 다른 Task, 타이머, I/O를 모두 멈춘다.
- PyTorch 연산은 GIL을 놓으므로 `asyncio.to_thread`로 넘기면 루프가 다시 돈다. 그러나 요청마다 스레드로 넘기면 GPU는 배치 1로만 돈다.
- `asyncio.Queue`와 `Future`로 만든 동적 배칭은 같은 GPU에서 처리량을 크게 늘린다. 이 글의 ResNet-18 측정에서는 동시 요청이 32개일 때 처리량이 299 req/s에서 1097 req/s로 약 3.7배가 되었고 p50 지연은 104 ms에서 29 ms로 줄었다. 반면 부하가 낮을 때는 `max_wait`만큼 지연이 늘어나므로 0~1 ms 정도로 작게 두는 편이 나았다.
- `inference_mode`는 스레드 로컬이고 Task 예외는 조용히 묻힌다. Windows의 asyncio 타이머는 기본 설정에서 15.6 ms 단위로 움직인다.

다음 글 [C 확장, Cython, pybind11 비교]({% post_url 2025-03-22-python-c-extension-cython-pybind11 %})는 GIL을 잡는 순수 파이썬 hot loop를 C++로 옮겨 GIL을 놓는 방법을 다룬다. GPU 시간을 정확히 재는 방법은 [CUDA 비동기 실행과 synchronize]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %})에서 다룬다.

## 참고 자료

- Python 문서, [Event Loop](https://docs.python.org/3/library/asyncio-eventloop.html)
- Python 문서, [Coroutines and Tasks](https://docs.python.org/3/library/asyncio-task.html) (`create_task` 참조 보관 경고, `to_thread`)
- Python 문서, [Developing with asyncio](https://docs.python.org/3/library/asyncio-dev.html) (디버그 모드, 블로킹 코드 실행)
- Python 문서, [Platform Support](https://docs.python.org/3/library/asyncio-platforms.html) (Windows `ProactorEventLoop`)
- Python 문서, [What's New In Python 3.13](https://docs.python.org/3/whatsnew/3.13.html) (Windows `time.monotonic()` 해상도 변경)
- CPython 소스, [Lib/asyncio/base_events.py](https://github.com/python/cpython/blob/3.12/Lib/asyncio/base_events.py) (`_run_once`, `call_soon`, `run_in_executor`)
- CPython 소스, [Lib/asyncio/windows_events.py](https://github.com/python/cpython/blob/3.12/Lib/asyncio/windows_events.py) (`IocpProactor._poll`)
- CPython 소스, [Lib/asyncio/threads.py](https://github.com/python/cpython/blob/3.12/Lib/asyncio/threads.py) (`to_thread`)
- PyTorch 소스, [tools/autograd/gen_python_functions.py](https://github.com/pytorch/pytorch/blob/main/tools/autograd/gen_python_functions.py) (바인딩의 `gil_scoped_release`)
- PyTorch 소스, [torch/autograd/grad_mode.py](https://github.com/pytorch/pytorch/blob/main/torch/autograd/grad_mode.py) (`no_grad`, `inference_mode`의 스레드 로컬 설명)
- PyTorch 소스, [c10/cuda/CUDAStream.h](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDAStream.h) (스레드별 current stream)
- Microsoft 문서, [timeBeginPeriod function](https://learn.microsoft.com/en-us/windows/win32/api/timeapi/nf-timeapi-timebeginperiod)
- NVIDIA Triton Inference Server 문서, [Dynamic Batcher](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html#dynamic-batcher)
- TorchServe 문서, [Batch Inference with TorchServe](https://pytorch.org/serve/batch_inference_with_ts.html)
- FastAPI 문서, [Concurrency and async / await](https://fastapi.tiangolo.com/async/)
