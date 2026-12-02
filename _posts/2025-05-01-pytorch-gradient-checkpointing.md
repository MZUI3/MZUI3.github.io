---
title: "[PyTorch] Gradient Checkpointing: 원리와 메모리-연산 트레이드오프"
date: 2025-05-01 23:14:00 +0900
last_modified_at: 2026-04-12 16:42:00 +0900
categories: [PyTorch, Autograd]
tags: [pytorch, gradient-checkpointing, activation-checkpointing, autograd, gpu-memory, selective-checkpointing, transformer]
description: "학습 메모리에서 activation이 차지하는 몫을 재고, torch.utils.checkpoint가 구간 경계만 저장했다가 backward에서 다시 계산하는 구조를 소스와 실험으로 확인한다. 구간 크기별 peak memory와 step 시간, use_reentrant·RNG 보존·selective checkpointing의 차이를 RTX 3060에서 측정한다."
math: true
---

> - **먼저 읽을 글**: [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %}), [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})
> - **다루는 API**: `torch.utils.checkpoint.checkpoint`, `checkpoint_sequential`, `create_selective_checkpoint_contexts`, `CheckpointPolicy`
{: .prompt-tip }

> 24층 Transformer를 batch 8로 학습하는데 GPU 메모리가 4 GiB를 넘는다. 파라미터는 300 MiB 남짓이고 AdamW state를 더해도 1.2 GiB가 안 된다. 나머지 3 GiB는 forward가 backward에서 쓰려고 붙잡아 둔 중간 결과이다. 이것을 버리고 backward 때 다시 계산하면 메모리는 줄어든다. 그 대가로 연산이 얼마나 늘어나는지가 이 글의 질문이다.

먼저 학습 메모리를 파라미터·gradient·optimizer state·activation으로 나눠 잰다. 이어서 gradient checkpointing(activation checkpointing이라고도 한다)이 무엇을 저장하고 무엇을 다시 계산하는지를 `torch/utils/checkpoint.py` 소스로 확인한다. `use_reentrant`의 두 구현 차이, dropout과 RNG 상태, selective activation checkpointing을 실험으로 비교하고, 마지막으로 구간 크기별 peak memory와 step 시간을 표로 정리한다.

## 1. 학습 메모리는 어디에 쓰이는가

실험 모델로는 GPT 스타일 pre-LN Transformer 블록을 N층 쌓아 쓴다. 블록 하나는 LayerNorm → QKV 행렬곱 → `scaled_dot_product_attention` → 출력 행렬곱 → dropout·residual, 그리고 LayerNorm → FFN(4배 확장, GELU) → dropout·residual로 이루어진다. 2~5장의 모든 실험이 이 파일을 쓴다.

```python
# model.py
class Block(nn.Module):
    def __init__(self, d=512, h=8, p=0.1):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).transpose(1, 3).unbind(2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class Net(nn.Module):
    """seg=0: 체크포인트 없음, seg=k: 연속한 k개 블록을 한 구간으로 묶어 checkpoint"""

    def __init__(self, n_layer=24, d=512, h=8, p=0.1, seg=0, context_fn=None):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, h, p) for _ in range(n_layer))
        self.seg = seg
        self.context_fn = context_fn

    def _run(self, x, i, j):
        for b in self.blocks[i:j]:
            x = b(x)
        return x

    def forward(self, x):
        n = len(self.blocks)
        if self.seg == 0:
            return self._run(x, 0, n)
        kw = {} if self.context_fn is None else {"context_fn": self.context_fn}
        for i in range(0, n, self.seg):
            x = checkpoint(self._run, x, i, min(i + self.seg, n), use_reentrant=False, **kw)
        return x
```

층 수를 6·12·24로 바꾸며 메모리를 항목별로 잰다. activation은 forward 직전과 직후의 `torch.cuda.memory_allocated()` 차이이다. 이 값에는 backward용으로 저장된 텐서와 모델 출력이 함께 들어 있다. optimizer state가 할당된 뒤의 상태를 보려고 두 번째 step에서 잰다. 할당기 숫자를 읽는 법은 [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %}) 글에서 다뤘다.

```python
# e1_memory_budget.py (import 생략)
B, T, D = 8, 512, 512
for n_layer in (6, 12, 24):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m0 = torch.cuda.memory_allocated()
    net = Net(n_layer, D).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    x = torch.randn(B, T, D, device=dev)
    m_param = torch.cuda.memory_allocated() - m0
    for step in range(2):  # 2번째 step에서 optimizer state까지 다 잡힌 상태를 본다
        base = torch.cuda.memory_allocated()
        y = net(x)
        act = torch.cuda.memory_allocated() - base  # forward가 남긴 텐서(=저장된 activation + 출력)
        y.float().pow(2).mean().backward()
        opt.step(); opt.zero_grad(set_to_none=False)
    grad = sum(p.grad.numel() * p.grad.element_size() for p in net.parameters())
    state = sum(t.numel() * t.element_size() for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
    print(f"layers={n_layer:2d}  params={m_param/MB:7.1f} MiB  grads={grad/MB:7.1f} MiB  "
          f"adam={state/MB:7.1f} MiB  activation={act/MB:7.1f} MiB  ({act/MB/n_layer:5.1f} MiB/layer)")
```

```text
layers= 6  params=   82.2 MiB  grads=   72.2 MiB  adam=  144.3 MiB  activation=  785.1 MiB  (130.9 MiB/layer)
layers=12  params=  156.1 MiB  grads=  144.3 MiB  adam=  288.6 MiB  activation= 1578.2 MiB  (131.5 MiB/layer)
layers=24  params=  302.4 MiB  grads=  288.6 MiB  adam=  577.2 MiB  activation= 3164.5 MiB  (131.9 MiB/layer)
```

`params` 값에는 입력 `x`(8 × 512 × 512 × 4 B = 8 MiB)가 같이 잡혔다. 이것을 빼면 파라미터와 gradient는 크기가 같고, AdamW state(`exp_avg`, `exp_avg_sq`)는 그 두 배이다. 이 세 항목은 파라미터 수에만 비례한다. activation은 층마다 약 131 MiB씩 늘어나고 batch와 시퀀스 길이에도 비례한다. 24층에서는 activation이 전체의 약 73%를 차지한다.

![학습 메모리 구성](/assets/img/posts/pytorch-gradient-checkpointing/memory-breakdown.webp)
_그림 1. 층 수를 늘리면 네 항목이 모두 늘지만, activation이 가장 크고 batch·시퀀스 길이에도 비례한다. (출처: 직접 작성)_

블록 하나가 131 MiB를 저장하는 이유는 블록 입력(8 MiB)의 몇 배에 이르는 중간값을 여러 개 남기기 때문이다. GELU 입력(`fc1` 출력)과 GELU 출력은 4배 폭이라 각각 32 MiB이고, LayerNorm 출력, QKV(24 MiB), attention 출력, dropout mask가 더해진다. 어떤 노드가 어떤 텐서를 저장하는지는 [Autograd 계산 그래프 따라가기]({% post_url 2025-04-22-pytorch-autograd-graph-internals %})의 `saved_tensors_hooks` 실험에서 직접 꺼내 봤다. 이 글에서 중요한 숫자는 두 개이다. 블록 경계(블록 입력)는 8 MiB이고, 블록 내부에 저장되는 값은 그 16배 정도이다.

## 2. checkpointing의 원리: 경계만 남기고 다시 계산한다

backward는 출력 쪽 층부터 gradient를 계산한다. 층 $$i$$의 gradient를 계산하려면 그 층의 forward 중간값이 필요하다. 일반적인 학습은 forward에서 모든 층의 중간값을 저장해 두고 backward가 그 층을 지나간 뒤에 해제한다. 그래서 forward가 끝난 순간 메모리가 가장 크고 그 크기는 층 수 $$n$$에 비례한다.

gradient checkpointing은 네트워크를 구간(segment)으로 나누고 forward에서 구간의 입력만 저장한다. 구간 안의 중간값은 forward가 지나가면 버린다. backward가 어떤 구간에 도착하면 저장해 둔 구간 입력으로 그 구간의 forward를 한 번 더 실행해 중간값을 되살리고 곧바로 그 구간의 backward를 진행한다.

![checkpointing 원리](/assets/img/posts/pytorch-gradient-checkpointing/checkpoint-principle.webp)
_그림 2. 구간 4개로 나눈 checkpointing. forward는 구간 입력(●)만 남기고, backward는 필요한 구간 하나만 다시 계산한다. (출처: 직접 작성)_

층마다 저장하는 activation 크기가 $$a$$로 같은 체인을 $$k$$개 구간으로 나누면, 메모리는 구간 경계 $$k$$개와 재계산 중인 구간 하나의 중간값 $$n/k$$개로 이루어진다.

$$
M(k) \approx a\left(k + \frac{n}{k}\right), \qquad \min_k M(k) = 2a\sqrt{n} \;\; (k = \sqrt{n})
$$

Chen et al.(2016)은 이 분할로 $$n$$층 네트워크의 학습 메모리를 $$O(\sqrt{n})$$으로 줄이고, 그 대가는 mini-batch마다 forward를 한 번 더 하는 정도임을 보였다. 같은 논문은 구간 안을 다시 재귀적으로 나누면 메모리를 $$O(\log n)$$까지 줄일 수 있지만 forward 연산이 $$O(n \log n)$$으로 늘어난다고 적었다.

연산 비용은 구간 크기와 거의 무관하다. 어떻게 나누든 마지막 구간을 뺀 모든 층의 forward를 한 번씩 더 실행하기 때문이다. backward의 연산량은 행렬곱 기준으로 forward의 약 2배이므로, forward 한 번을 더 하면 step 시간이 이론상 약 1/3(33%) 늘어난다. 5장에서 이 값을 잰다.

Transformer에는 위 식을 그대로 적용하지 않는다. 식은 경계와 내부 중간값의 크기가 같다고 가정한다. 1장에서 본 것처럼 Transformer 블록은 경계(8 MiB)가 내부(약 131 MiB)보다 훨씬 작다. 그래서 블록 경계마다 checkpoint를 둘 때 메모리가 가장 작다. 경계를 하나 더 저장하는 비용이 내부 중간값을 버려 얻는 이득보다 훨씬 작기 때문이다. 블록 $$N$$개, 경계 $$b$$, 블록 내부 $$c$$, 구간당 블록 $$k$$개이면 대략 다음과 같다.

$$
M(k) \approx \frac{N}{k}\,b + k\,c
$$

$$b \ll c$$이면 최솟값은 $$k=1$$ 근처에 있다. 5장의 측정이 이것을 확인한다.

## 3. torch.utils.checkpoint의 두 구현

`torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=..., ...)`는 `function(*args)`를 실행하되 그 안에서 만들어지는 중간값을 backward까지 들고 있지 않는다. PyTorch 2.11의 구현은 `use_reentrant` 값에 따라 완전히 다른 두 경로로 갈린다.

### 3.1 reentrant 구현: no_grad로 실행하고 backward 안에서 다시 backward

`use_reentrant=True`는 `CheckpointFunction`이라는 `torch.autograd.Function`이다(`torch/utils/checkpoint.py`). forward는 입력 텐서를 `save_for_backward`로 저장하고 `function`을 `torch.no_grad()` 아래에서 실행한다. 그래서 구간 안의 그래프가 아예 만들어지지 않는다. backward는 저장해 둔 입력을 `detach`하고 `torch.enable_grad()` 아래에서 `function`을 다시 실행해 그래프를 새로 만든 뒤, 그 그래프에 `torch.autograd.backward`를 호출한다. backward 실행 도중에 또 다른 backward를 부르기 때문에 reentrant(재진입)라는 이름이 붙었다.

```python
# torch/utils/checkpoint.py, CheckpointFunction (2.11, 발췌)
    def forward(ctx, run_function, preserve_rng_state, *args):
        ...
        ctx.save_for_backward(*tensor_inputs)
        with torch.no_grad():
            outputs = run_function(*args)
        return outputs

    def backward(ctx, *args):
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError(
                "When use_reentrant=True, torch.utils.checkpoint is incompatible"
                ...
            detached_inputs = detach_variable(tuple(inputs))
            ...
            with torch.enable_grad(), device_autocast_ctx, torch.amp.autocast("cpu", **ctx.cpu_autocast_kwargs):
                outputs = ctx.run_function(*detached_inputs)
        ...
        torch.autograd.backward(outputs_with_grad, args_with_grad)
```

이 구조 때문에 제약이 세 가지 생긴다. 출력의 `requires_grad`는 `autograd.Function`의 규칙을 따르므로 텐서 입력 중 하나라도 grad가 필요해야 출력도 grad가 필요해진다. 또 바깥 backward가 `torch.autograd.grad`나 `backward(inputs=...)`처럼 대상을 지정하면 안쪽 `torch.autograd.backward`가 그 지정을 모른다. 그리고 구간 전체를 항상 처음부터 끝까지 다시 실행한다.

### 3.2 non-reentrant 구현: saved_tensors_hooks로 저장을 가로챈다

`use_reentrant=False`는 `_checkpoint_without_reentrant_generator`가 맡는다. 이 구현은 `function`을 grad 모드 그대로 실행해 정상적인 그래프를 만든다. 다만 `_checkpoint_hook`이라는 `torch.autograd.graph.saved_tensors_hooks`를 걸어 두고, 노드가 텐서를 저장하려 할 때마다 텐서 대신 빈 `_Holder` 객체를 저장하게 한다.

```python
# torch/utils/checkpoint.py, _checkpoint_hook (2.11, 발췌)
class _checkpoint_hook(torch.autograd.graph.saved_tensors_hooks):
    def __init__(self, frame) -> None:
        def pack_hook(x):
            holder = _Holder()
            frame.weak_holders.append(weakref.ref(holder))
            # Save metadata to detect non-determinism
            if frame.metadata_fn is not None:
                with torch.no_grad():
                    frame.x_metadatas.append(frame.metadata_fn(x))
            return holder

        def unpack_hook(holder):
            ...
            if not frame.is_recomputed[gid]:
                ctx = frame.input_saver.grad_fn
                args = ctx.get_args(ctx.saved_tensors)
                try:
                    with _recomputation_hook(
                        weakref.ref(frame), gid
                    ), torch.autograd.enable_grad():
                        _run_fn_with_dynamo_disabled(frame.recompute_fn, *args)
                except _StopRecomputationError:
                    pass
                frame.is_recomputed[gid] = True
                frame.check_recomputed_tensors_match(gid)
            ...
            ret = frame.recomputed[gid][holder.handles[gid]]
            holder.handles[gid] = None
            return ret
```

구간 입력은 `_NoopSaveInputs`라는 빈 `autograd.Function`이 저장한다. backward가 구간 안의 노드에 도착해 저장 텐서를 꺼내려 하면 `unpack_hook`이 불린다. 그 구간이 아직 재계산되지 않았으면 저장된 입력으로 `recompute_fn`을 실행한다. 재계산 중에는 `_recomputation_hook`이 걸려서, 새로 저장되는 텐서를 순서대로 원래 `_Holder` 자리에 채운다. 저장 텐서 개수가 forward 때와 같아지면 `_StopRecomputationError`를 던져 재계산을 중간에 멈춘다. 소스 주석은 이것을 "Rule 5. Stop recomputation as soon as we've recomputed the saved tensors we need"로 설명한다. `early_stop=True`(기본값)가 이 동작이다.

`check_recomputed_tensors_match`는 `determinism_check="default"`일 때 재계산한 텐서의 shape·dtype·device가 forward 때와 같은지 비교한다. 값까지 비교하지는 않는다.

### 3.3 실험: 두 구현의 차이

기본값부터 확인한다. 블록 하나(d=256, 4 head)와 `requires_grad=False`인 데이터 입력을 쓴다.

```python
# e2_api.py (import·준비 생략)
blk = Block(256, 4, p=0.0).to(dev)
x = torch.randn(4, 128, 256, device=dev)  # 데이터 입력: requires_grad=False

print("== [A] use_reentrant를 안 넘기면 ==")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    y = checkpoint(blk, x.requires_grad_())
print("경고:", w[0].message.args[0][:120], "...")
print("grad_fn:", type(y.grad_fn).__name__)
y2 = checkpoint(blk, x, use_reentrant=False)
print("use_reentrant=False grad_fn:", type(y2.grad_fn).__name__)
```

```text
== [A] use_reentrant를 안 넘기면 ==
경고: torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly. Starting in PyTorch 2.9, calling checkp ...
grad_fn: CheckpointFunctionBackward
use_reentrant=False grad_fn: AddBackward0
```

경고 문구는 "PyTorch 2.9부터 `use_reentrant`를 안 넘기면 예외를 낸다"고 하지만, 2.11에서도 경고만 내고 `use_reentrant=True`로 동작했다. 소스도 `if use_reentrant is None:` 분기에서 경고 뒤 `use_reentrant = True`로 둔다. 문서와 경고는 `use_reentrant=False`를 권장한다. 출력의 `grad_fn`도 다르다. reentrant 쪽은 구간 전체가 `CheckpointFunctionBackward` 노드 하나로 접히고, non-reentrant 쪽은 블록의 마지막 연산인 덧셈 노드가 그대로 보인다.

다음은 입력에 `requires_grad`가 없을 때이다. 첫 블록에 데이터 텐서를 그대로 넣는 경우가 여기에 해당한다.

```python
print("\n== [B] 입력에 requires_grad가 없을 때 ==")
for flag in (True, False):
    blk.zero_grad(set_to_none=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = checkpoint(blk, x, use_reentrant=flag)
        print(f"use_reentrant={flag}: out.requires_grad={out.requires_grad}", end="")
        if out.requires_grad:
            out.sum().backward()
        n_none = sum(p.grad is None for p in blk.parameters())
        print(f", grad가 None인 파라미터 {n_none}/{len(list(blk.parameters()))}")
        for m in w:
            print("   경고:", str(m.message)[:90])
```

```text
== [B] 입력에 requires_grad가 없을 때 ==
use_reentrant=True: out.requires_grad=False, grad가 None인 파라미터 12/12
   경고: None of the inputs have requires_grad=True. Gradients will be None
use_reentrant=False: out.requires_grad=True, grad가 None인 파라미터 0/12
```

reentrant 구현에서는 블록의 파라미터 12개가 모두 gradient를 받지 못했다. 파라미터는 `function`이 클로저로 쓰는 값이라 `CheckpointFunction`의 입력이 아니고, 텐서 입력은 grad가 필요 없으니 출력도 grad가 필요 없다고 판단한 것이다. 경고 한 줄만 나오고 학습은 계속 돌기 때문에 첫 층이 학습되지 않는 버그로 이어진다. 예전에는 입력에 `requires_grad_()`를 억지로 붙여 피했다. non-reentrant 구현은 일반 그래프를 만들기 때문에 이 문제가 없다.

`torch.autograd.grad`로 gradient를 구하면 이렇다. gradient penalty나 [고차 미분]({% post_url 2025-05-04-pytorch-higher-order-gradients %})을 쓰는 코드가 이 경로를 탄다.

```python
print("\n== [C] torch.autograd.grad와 함께 쓰기 ==")
xi = x.clone().requires_grad_()
for flag in (True, False):
    try:
        out = checkpoint(blk, xi, use_reentrant=flag)
        g, = torch.autograd.grad(out.sum(), xi)
        print(f"use_reentrant={flag}: OK, grad norm={g.norm():.4f}")
    except RuntimeError as e:
        print(f"use_reentrant={flag}: RuntimeError: {str(e)[:100]}...")
```

```text
== [C] torch.autograd.grad와 함께 쓰기 ==
use_reentrant=True: RuntimeError: When use_reentrant=True, torch.utils.checkpoint is incompatible with .grad() or passing an `inputs` ...
use_reentrant=False: OK, grad norm=408.2875
```

마지막으로 backward 중에 forward 연산이 몇 번 다시 실행되는지 센다. `TorchDispatchMode`로 aten 연산 호출을 가로채 행렬곱(`addmm`), attention forward, GELU만 센다. 블록에는 `addmm`이 4번(qkv, proj, fc1, fc2), attention과 GELU가 1번씩 있다.

```python
class OpCounter(TorchDispatchMode):
    """backward 동안 실행된 forward 연산(addmm, attention forward, gelu)을 센다"""
    def __init__(self):
        super().__init__(); self.n = {}
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.__name__
        if name.startswith(("addmm", "_scaled_dot_product", "gelu.")) and "backward" not in name:
            self.n[name] = self.n.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


print("\n== [D] backward 중에 다시 실행된 forward 연산 수 ==")
for mode in ("none", "reentrant", "non-reentrant", "non-reentrant(early_stop=False)"):
    xi = x.clone().requires_grad_()
    if mode == "none":
        out = blk(xi)
    elif mode == "reentrant":
        out = checkpoint(blk, xi, use_reentrant=True)
    elif mode == "non-reentrant":
        out = checkpoint(blk, xi, use_reentrant=False)
    else:
        out = checkpoint(blk, xi, use_reentrant=False, early_stop=False)
    with OpCounter() as c:
        out.sum().backward()
    print(f"{mode:32s} {dict(sorted(c.n.items()))}")
```

```text
== [D] backward 중에 다시 실행된 forward 연산 수 ==
none                             {}
reentrant                        {'_scaled_dot_product_efficient_attention.default': 1, 'addmm.default': 4, 'gelu.default': 1}
non-reentrant                    {'_scaled_dot_product_efficient_attention.default': 1, 'addmm.default': 3, 'gelu.default': 1}
non-reentrant(early_stop=False)  {'_scaled_dot_product_efficient_attention.default': 1, 'addmm.default': 4, 'gelu.default': 1}
```

reentrant와 `early_stop=False`는 블록 전체를 다시 실행했다. 기본 non-reentrant는 `addmm`을 3번만 실행했다. 블록의 마지막 행렬곱 `fc2`의 backward에 필요한 값은 입력(GELU 출력)과 가중치뿐이다. 출력으로 보면 그 입력이 저장되는 시점에 필요한 텐서가 모두 모였고, 재계산이 그 자리에서 멈춰 `fc2` 행렬곱 자체는 실행되지 않았다. 이 실험은 `p=0.0`이라 dropout은 아무것도 저장하지 않는다. 구간 끝에 출력을 저장하지 않는 연산이 많을수록 early stop이 아끼는 양이 커진다. attention은 FP32 입력이라 `_scaled_dot_product_efficient_attention`(memory-efficient 커널)이 선택됐다.

## 4. RNG 상태 보존: dropout을 같은 mask로 다시 계산하기

재계산은 forward와 똑같은 값을 만들어야 한다. dropout처럼 난수를 쓰는 연산이 구간 안에 있으면, 재계산할 때 RNG 상태가 forward 때와 달라 다른 mask가 나온다. 그러면 forward에서 쓴 mask와 backward에서 쓴 mask가 어긋난다.

`checkpoint`는 기본값 `preserve_rng_state=True`일 때 구간에 들어가기 직전의 CPU RNG 상태(`torch.get_rng_state()`)와, CUDA가 초기화돼 있으면 입력 텐서가 놓인 장치의 RNG 상태(`get_device_states`)를 저장한다. 재계산 때는 `torch.random.fork_rng`로 현재 상태를 보관해 두고, 저장한 상태로 되돌린 뒤 구간을 실행한다. 재계산이 끝나면 보관해 둔 상태로 돌아가므로 바깥의 난수 흐름은 바뀌지 않는다. 두 구현이 이 부분을 같은 방식으로 처리한다.

dropout p=0.1 블록으로 checkpoint 없는 결과와 비교한다. 세 실행 모두 같은 시드에서 시작한다.

```python
# e3_rng.py (import 생략)
torch.manual_seed(0)
blk = Block(256, 4, p=0.1).to(dev).train()
x0 = torch.randn(4, 128, 256, device=dev)


def run(mode):
    torch.manual_seed(123)
    x = x0.clone().requires_grad_()
    blk.zero_grad(set_to_none=True)
    if mode == "none":
        y = blk(x)
    else:
        y = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=(mode == "ckpt"))
    y.pow(2).mean().backward()
    return y.detach(), x.grad.clone(), blk.fc1.weight.grad.clone()


y_ref, gx_ref, gw_ref = run("none")
for mode in ("ckpt", "ckpt(preserve_rng_state=False)"):
    y, gx, gw = run(mode)
    print(f"{mode:32s} 출력 차이={ (y - y_ref).abs().max().item():.3e}  "
          f"입력 grad 차이={(gx - gx_ref).abs().max().item():.3e}  "
          f"fc1.weight grad 상대오차={((gw - gw_ref).norm() / gw_ref.norm()).item():.3e}")
```

```text
ckpt                             출력 차이=0.000e+00  입력 grad 차이=0.000e+00  fc1.weight grad 상대오차=0.000e+00
ckpt(preserve_rng_state=False)   출력 차이=0.000e+00  입력 grad 차이=1.107e-05  fc1.weight grad 상대오차=2.954e-01
```

기본 설정에서는 출력과 gradient가 비트 단위로 같았다. `preserve_rng_state=False`에서는 출력은 같은데 gradient가 달라졌다. forward는 그대로이고, backward에서만 다른 dropout mask로 재계산한 값을 썼기 때문이다. `fc1.weight` gradient는 상대오차가 약 30%로, 다른 mask에서 나온 전혀 다른 값이다. 오류나 경고는 없었다. 출력 shape·dtype이 같으니 `determinism_check`도 잡지 못한다.

`preserve_rng_state=False`는 RNG 상태를 저장·복원하는 비용을 아끼는 옵션이다. 구간 안에 난수 연산이 없을 때만 끈다. 같은 이유로, 구간 함수가 전역 변수나 `self.training` 같은 바깥 상태에 따라 다르게 동작하고 그 상태가 forward와 backward 사이에 바뀌면 재계산 결과가 달라진다. `checkpoint` 문서도 이 경우 오류가 나거나 조용히 틀린 gradient가 나올 수 있다고 경고한다.

## 5. 측정: 구간 크기별 peak memory와 step 시간

### 5.1 측정 방법

학습 1 step(forward, backward, `AdamW.step`, `zero_grad(set_to_none=True)`)을 워밍업 3회 뒤 10회 반복한다. 시간은 `torch.cuda.Event`로 재서 중앙값과 표준편차를 적는다. 메모리는 측정 직전의 `memory_allocated()`(파라미터 + AdamW state, gradient는 `None`)를 상주 메모리로 두고, 10회 동안의 `max_memory_allocated()`에서 그 값을 뺀 것을 "추가 메모리"로 적는다. 추가 메모리에는 activation, backward 중에 생기는 gradient, 임시 버퍼가 모두 들어간다. 모두 FP32이고, GPU에서 다른 작업을 돌리지 않고 쟀다.

```python
# bench.py
def measure(net, x, iters=10, warm=3, loss_fn=lambda y: y.float().pow(2).mean()):
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    def step():
        loss_fn(net(x)).backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()  # 파라미터 + optimizer state (grad는 None)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); step(); e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    peak = torch.cuda.max_memory_allocated()
    return dict(base=base / MB, peak=peak / MB, extra=(peak - base) / MB,
                ms=statistics.median(times), sd=statistics.stdev(times))
```

### 5.2 같은 크기 층의 체인: $$\sqrt{n}$$ 분할

2장의 식이 가정하는 상황을 먼저 만든다. `Linear(1024, 1024)`와 `Tanh`를 64번 이어 붙이고 입력은 8192 × 1024이다. `Linear`는 입력을, `Tanh`는 출력을 저장하는데 `Tanh` 출력이 곧 다음 `Linear`의 입력이므로 층마다 32 MiB짜리 텐서 하나를 저장한다. `checkpoint_sequential`로 구간 수를 바꾼다.

```python
# e4a_chain_sqrt.py (import·Wrap 클래스 일부 생략)
n, d, tokens = 64, 1024, 8192
layers = []
for _ in range(n):
    layers += [nn.Linear(d, d), nn.Tanh()]
seq = nn.Sequential(*layers).to(dev)
x = torch.randn(tokens, d, device=dev, requires_grad=True)
print(f"층 {n}개, 층 출력 하나 = {tokens*d*4/2**20:.0f} MiB (fp32)")


class Wrap(nn.Module):
    ...
    def forward(self, x):
        if self.segments == 0:
            return self.seq(x)
        # 2*n개 모듈을 segments개 구간으로 나눈다(마지막 구간은 checkpoint하지 않는다)
        return checkpoint_sequential(self.seq, self.segments, x, use_reentrant=False)


for segments in (0, 2, 4, 8, 16, 32, 64):
    r = measure(Wrap(seq, segments), x)
    print(f"segments={segments:2d}  peak={r['peak']:7.0f} MiB  (base 대비 +{r['extra']:6.0f} MiB)  "
          f"step={r['ms']:6.1f} ± {r['sd']:.1f} ms")
```

```text
층 64개, 층 출력 하나 = 32 MiB (fp32)
segments= 0  peak=   3026 MiB  (base 대비 +  2176 MiB)  step= 467.2 ± 2.4 ms
segments= 2  peak=   2067 MiB  (base 대비 +  1216 MiB)  step= 549.8 ± 2.7 ms
segments= 4  peak=   1619 MiB  (base 대비 +   768 MiB)  step= 589.6 ± 1.8 ms
segments= 8  peak=   1459 MiB  (base 대비 +   608 MiB)  step= 612.7 ± 1.0 ms
segments=16  peak=   1587 MiB  (base 대비 +   736 MiB)  step= 623.7 ± 1.5 ms
segments=32  peak=   2035 MiB  (base 대비 +  1184 MiB)  step= 630.1 ± 1.9 ms
segments=64  peak=   3027 MiB  (base 대비 +  2176 MiB)  step= 635.1 ± 1.8 ms
```

![체인의 구간 수별 메모리와 시간](/assets/img/posts/pytorch-gradient-checkpointing/chain-sqrt-n.webp)
_그림 3. 같은 크기 층 64개의 체인. 추가 메모리는 구간 8개(√64)에서 가장 작고, 시간은 구간 수와 함께 조금씩 늘어난다. (출처: 직접 작성)_

추가 메모리는 구간 8개에서 608 MiB로 가장 작았다. checkpoint 없음(2176 MiB)의 약 28%이다. 곡선은 $$k$$와 $$n/k$$에 대해 거의 대칭이다. 구간 2개(1216 MiB)와 32개(1184 MiB), 4개(768 MiB)와 16개(736 MiB)가 비슷하다. 구간 64개는 checkpoint 없음과 같은 2176 MiB이다. `checkpoint_sequential`은 모듈 128개를 64구간으로 나누므로 구간 하나가 `Linear`+`Tanh` 한 쌍이고, 구간 입력이 곧 그 층의 activation이라 버릴 것이 없다. 메모리 절약 없이 재계산 비용만 낸다.

추가 메모리에는 gradient(64층 × 4 MiB = 256 MiB)와 임시 버퍼도 들어 있어서 절댓값이 식의 $$2a\sqrt{n} = 512$$ MiB와 그대로 맞지는 않는다. 식이 말하는 것은 곡선의 모양과 최솟값 위치이다.

시간은 checkpoint 없음보다 구간 8개에서 31%, 구간 64개에서 36% 늘었다. 이론값 33%와 비슷하다. 구간 수가 늘수록 조금씩 느려지는 것은 구간마다 RNG 상태 저장, hook 설치, 커널 호출 같은 고정 비용이 붙기 때문으로 보인다.

`checkpoint_sequential`의 마지막 구간은 checkpoint하지 않는다. 소스는 `for start in range(0, segment_size * (segments - 1), segment_size)`로 앞 구간들만 `checkpoint`로 감싸고 마지막 구간은 그냥 실행한다(주석: "the last chunk has to be non-volatile"). 마지막 구간은 forward가 끝나자마자 backward가 시작되므로 다시 계산해도 얻는 것이 없다.

### 5.3 Transformer 24층: 구간 크기 스윕

1장의 Transformer(24층, d=512, batch 8 × 512 토큰, dropout 0.1)로 $$k$$개 블록마다 checkpoint를 둔다. `Net(seg=k)`는 마지막 구간까지 checkpoint한다.

```python
# e4b_transformer_sweep.py (import 생략)
B, T, D, N = 8, 512, 512, 24
x = torch.randn(B, T, D, device=dev)
for seg in (0, 1, 2, 3, 4, 6, 8, 12, 24):
    net = Net(N, D, seg=seg).to(dev).train()
    r = measure(net, x)
    print(f"seg={seg:2d}  peak={r['peak']:7.0f} MiB  (base 대비 +{r['extra']:6.0f} MiB)  "
          f"step={r['ms']:6.1f} ± {r['sd']:.1f} ms")
    del net; torch.cuda.empty_cache()
```

```text
seg= 0  peak=   4149 MiB  (base 대비 +  3232 MiB)  step= 398.0 ± 1.0 ms
seg= 1  peak=   1508 MiB  (base 대비 +   600 MiB)  step= 517.0 ± 1.2 ms
seg= 2  peak=   1504 MiB  (base 대비 +   597 MiB)  step= 518.6 ± 1.4 ms
seg= 3  peak=   1602 MiB  (base 대비 +   700 MiB)  step= 520.8 ± 1.7 ms
seg= 4  peak=   1720 MiB  (base 대비 +   821 MiB)  step= 522.6 ± 2.1 ms
seg= 6  peak=   1964 MiB  (base 대비 +  1063 MiB)  step= 524.4 ± 1.5 ms
seg= 8  peak=   2214 MiB  (base 대비 +  1306 MiB)  step= 525.3 ± 0.4 ms
seg=12  peak=   2692 MiB  (base 대비 +  1780 MiB)  step= 526.0 ± 1.5 ms
seg=24  peak=   4114 MiB  (base 대비 +  3215 MiB)  step= 526.2 ± 1.8 ms
```

| 구간당 블록 수 $$k$$ | peak (MiB) | 추가 메모리 (MiB) | checkpoint 없음 대비 | step (ms) | 시간 증가 |
|---|---:|---:|---:|---:|---:|
| 없음 | 4149 | 3232 | 100% | **398.0 ± 1.0** | - |
| 1 | 1508 | 600 | 19% | 517.0 ± 1.2 | +30% |
| 2 | **1504** | **597** | **18%** | 518.6 ± 1.4 | +30% |
| 3 | 1602 | 700 | 22% | 520.8 ± 1.7 | +31% |
| 4 | 1720 | 821 | 25% | 522.6 ± 2.1 | +31% |
| 6 | 1964 | 1063 | 33% | 524.4 ± 1.5 | +32% |
| 8 | 2214 | 1306 | 40% | 525.3 ± 0.4 | +32% |
| 12 | 2692 | 1780 | 55% | 526.0 ± 1.5 | +32% |
| 24 | 4114 | 3215 | 99% | 526.2 ± 1.8 | +32% |

$$k=1$$과 $$k=2$$가 약 600 MiB로 가장 작았고 그 뒤로는 $$k$$에 비례해 늘었다. $$k=3$$부터는 $$k$$가 하나 늘 때 추가 메모리가 약 120 MiB씩 늘었다. 1장에서 잰 블록당 activation 131 MiB와 비슷하다. 재계산 중인 구간의 중간값 $$k\,c$$ 항이 늘어난 몫이다. 반대로 $$k$$를 줄여 경계를 더 저장하는 비용은 경계 하나에 8 MiB라 거의 보이지 않는다. 2장에서 $$b \ll c$$일 때 예상한 결과이다. 24층에 $$\sqrt{24} \approx 5$$를 기계적으로 적용하면 $$k=4$$~$$6$$ 근처를 고르게 되는데, 이 모델에서는 블록마다 두는 것보다 추가 메모리를 37~77% 더 쓴다.

$$k=1$$의 600 MiB를 어림으로 나누면 gradient 289 MiB, 경계 24개 × 8 MiB = 192 MiB, 재계산 중인 블록 하나 약 131 MiB가 된다. 합은 612 MiB로 측정값과 비슷하다.

$$k=24$$는 모델 전체를 한 구간으로 묶은 경우이다. backward가 시작되자마자 24층 전체를 다시 계산하므로 메모리는 checkpoint 없음과 같고 시간만 32% 늘었다. 시간 증가는 $$k$$와 상관없이 30~32%로 거의 일정했다. 어떻게 나누든 forward를 한 번 더 하기 때문이다.

### 5.4 selective activation checkpointing

블록마다 checkpoint를 두면 메모리는 크게 줄지만 시간이 30% 늘어난다. 재계산하는 연산 중에는 비싼 것(행렬곱, attention)과 싼 것(LayerNorm, GELU, dropout, 덧셈)이 섞여 있다. 싼 연산만 다시 계산하고 비싼 연산의 출력은 저장해 두면 시간 증가를 줄일 수 있다. 이 아이디어는 Korthikanti et al.(2022)이 selective activation recomputation이라는 이름으로 제안했다. 이들은 attention의 softmax·dropout처럼 메모리는 크고 연산은 싼 부분만 재계산했다. 이것을 sequence parallelism과 함께 써서 activation 메모리를 5배 줄이고, 재계산 때문에 늘어나는 실행 시간을 90% 넘게 줄였다고 보고했다.

PyTorch 2.x에는 이것을 연산 단위로 고르는 API가 있다. `create_selective_checkpoint_contexts(policy_fn)`이 돌려주는 컨텍스트 두 개를 `checkpoint`의 `context_fn`으로 넘긴다. `policy_fn(ctx, op, *args, **kwargs)`는 aten 연산마다 불리고 `CheckpointPolicy`를 돌려준다. `MUST_SAVE`·`PREFER_SAVE`는 그 연산의 출력을 forward에서 저장하고, `MUST_RECOMPUTE`·`PREFER_RECOMPUTE`는 재계산한다. `MUST_*`는 `torch.compile` 같은 다른 시스템이 덮어쓰지 못하게 하는 표시이다. 이 기능은 `use_reentrant=False`에서만 쓸 수 있다(`context_fn`을 reentrant 구현에 넘기면 `ValueError`).

```python
# e5_sac.py (import 생략)
aten = torch.ops.aten
ATTN = {aten._scaled_dot_product_efficient_attention.default,
        aten._scaled_dot_product_flash_attention.default}
MATMUL = {aten.addmm.default, aten.mm.default, aten.bmm.default}


def policy(save_ops, ctx, op, *args, **kwargs):
    return CheckpointPolicy.MUST_SAVE if op in save_ops else CheckpointPolicy.PREFER_RECOMPUTE


def ctx_fn(save_ops):
    return functools.partial(create_selective_checkpoint_contexts, functools.partial(policy, save_ops))


cfgs = [("체크포인트 없음", 0, None),
        ("블록마다 전체 재계산", 1, None),
        ("SAC: attention 출력 저장", 1, ctx_fn(ATTN)),
        ("SAC: attention+matmul 출력 저장", 1, ctx_fn(ATTN | MATMUL))]
for name, seg, cf in cfgs:
    net = Net(N, D, seg=seg, context_fn=cf).to(dev).train()
    r = measure(net, x)
    print(f"{name:32s} peak={r['peak']:7.0f} MiB  (+{r['extra']:6.0f} MiB)  step={r['ms']:6.1f} ± {r['sd']:.1f} ms")
    del net; torch.cuda.empty_cache()
```

```text
체크포인트 없음                         peak=   4149 MiB  (+  3232 MiB)  step= 399.5 ± 1.1 ms
블록마다 전체 재계산                      peak=   1508 MiB  (+   600 MiB)  step= 518.6 ± 1.4 ms
SAC: attention 출력 저장             peak=   1498 MiB  (+   592 MiB)  step= 502.0 ± 1.1 ms
SAC: attention+matmul 출력 저장      peak=   3102 MiB  (+  2202 MiB)  step= 415.4 ± 1.0 ms
```

| 설정 | 추가 메모리 (MiB) | step (ms) | checkpoint 없음 대비 시간 |
|---|---:|---:|---:|
| checkpoint 없음 | 3232 | **399.5 ± 1.1** | - |
| 블록마다 전체 재계산 | 600 | 518.6 ± 1.4 | +30% |
| SAC: attention 출력 저장 | **592** | 502.0 ± 1.1 | +26% |
| SAC: attention+matmul 출력 저장 | 2202 | 415.4 ± 1.0 | +4% |

attention 출력만 저장했을 때 메모리는 전체 재계산과 같은 수준이고 step은 16.6 ms 빨라졌다. attention 출력은 블록 입력과 같은 8 MiB이고, memory-efficient attention은 $$T \times T$$ 행렬을 만들지 않으므로 저장 비용이 작다. 메모리가 오히려 8 MiB 적게 나온 것은 재계산 때 attention 커널이 쓰던 임시 버퍼가 사라진 차이로 보이지만, 이 글에서는 확인하지 않았다.

행렬곱 출력까지 저장하자 시간 증가가 4%로 줄었고 메모리는 checkpoint 없음보다 1030 MiB(32%) 적었다. 이때 저장하는 것은 행렬곱 출력 4개(qkv 24 MiB, proj 8 MiB, fc1 32 MiB, fc2 8 MiB)와 attention 출력이고, LayerNorm·GELU·dropout의 결과는 다시 계산한다. 추가 메모리에서 gradient 289 MiB를 빼고 24층으로 나누면 블록당 약 80 MiB로, 저장하는 값의 합과 비슷하다.

![Transformer 메모리-시간 트레이드오프](/assets/img/posts/pytorch-gradient-checkpointing/transformer-tradeoff.webp)
_그림 4. Transformer 24층의 설정별 추가 메모리와 step 시간. 파란 선은 구간 크기 k를 바꾼 결과이고, SAC로는 그 사이의 점을 고를 수 있다. (출처: 직접 작성)_

그림 4에서 구간 크기를 바꾸는 방법(파란 선)은 시간을 거의 바꾸지 못하고 메모리만 바꾼다. 시간을 줄이려면 무엇을 재계산할지를 바꿔야 하는데, SAC로 이것을 조절할 수 있다. 실제 모델에서는 블록마다 checkpoint를 두고, 메모리 여유에 맞춰 저장할 연산을 늘리는 순서가 자연스럽다. `torch.compile`에는 이 선택을 자동화하는 옵션 `torch._functorch.config.activation_memory_budget`(기본값 1.0)이 있다. 소스 주석은 메모리 예산 아래에서 재계산을 최소화하는 0-1 knapsack 문제로 푼다고 설명한다. 이 글에서는 측정하지 않았다.

## 6. 함정과 체크리스트

- **`use_reentrant`를 명시한다.** PyTorch 2.11에서도 생략하면 경고만 내고 reentrant 구현으로 동작한다. 새 코드는 `use_reentrant=False`를 쓴다.
- **reentrant 구현에서 첫 구간의 입력이 데이터 텐서이면** 그 구간의 파라미터가 gradient를 받지 못한다(3.3절 [B]). 경고 한 줄만 나온다.
- **`torch.autograd.grad`, `backward(inputs=...)`** 는 reentrant 구현과 함께 쓸 수 없다.
- **구간 안에 dropout이 있으면 `preserve_rng_state=True`(기본값)를 유지한다.** 끄면 오류 없이 gradient가 틀린다(4장).
- **구간 함수는 forward와 재계산에서 같게 동작해야 한다.** 바깥 상태(전역 플래그, `self.training`, 캐시)에 의존하지 않게 한다. `determinism_check`는 shape·dtype·device만 본다.
- **구간 크기는 모델 구조로 정한다.** 같은 크기 층의 체인이면 $$\sqrt{n}$$ 분할이 맞지만, Transformer처럼 블록 경계가 내부보다 작으면 블록마다 둘 때 메모리가 가장 작다(5.3절).
- **모델 전체를 하나로 감싸지 않는다.** $$k=N$$은 메모리를 거의 줄이지 못하고 시간만 늘린다. 마지막 구간도 마찬가지라서 `checkpoint_sequential`은 마지막 구간을 감싸지 않는다.
- **시간은 약 30% 늘어난다고 잡는다.** 구간 크기로는 거의 줄지 않는다. 줄이려면 SAC로 비싼 연산의 출력을 저장한다.
- **BatchNorm 같은 상태 갱신 연산**은 재계산 때 running statistics를 한 번 더 갱신할 수 있다. checkpoint 구간에 넣을 때 확인한다. 이 글의 모델에는 BatchNorm이 없어 측정하지 않았다.
- **분산 학습과 함께 쓸 때**는 모듈 단위로 감싸는 `torch.distributed.algorithms._checkpoint.checkpoint_wrapper`의 `apply_activation_checkpointing`을 쓸 수 있다. FSDP와 조합하는 방법은 [FSDP2]({% post_url 2025-11-19-pytorch-fsdp2 %}) 글에서 다룬다.

## 7. 정리

학습 메모리에서 파라미터·gradient·optimizer state는 파라미터 수에 비례하고, activation은 층 수·batch·시퀀스 길이에 비례한다. 이 글의 24층 Transformer에서는 activation이 전체의 약 73%였다. gradient checkpointing은 구간 경계만 저장하고 backward에서 구간을 다시 계산해 이 몫을 줄인다. RTX 3060에서 블록마다 checkpoint를 두자 추가 메모리가 3232 MiB에서 600 MiB로 줄었고, step 시간은 30% 늘었다. 같은 크기 층의 체인에서는 $$\sqrt{n}$$ 분할일 때 메모리가 가장 작았지만, 경계가 작은 Transformer 블록에서는 블록 단위로 나눌 때 가장 작았다.

PyTorch 2.11의 `checkpoint`는 `use_reentrant=False`일 때 `saved_tensors_hooks`로 저장 텐서를 가로채는 구현을 쓴다. 이 구현은 데이터 입력, `torch.autograd.grad`, early stop, selective checkpointing을 지원한다. SAC로 attention과 행렬곱 출력을 저장하자 시간 증가가 4%로 줄었고, 메모리는 checkpoint 없음보다 32% 적었다.

다음 글 [고차 미분과 create_graph=True]({% post_url 2025-05-04-pytorch-higher-order-gradients %})는 backward 그래프를 다시 미분하는 경우를 다룬다. 3.3절 [C]처럼 `torch.autograd.grad`를 쓰는 코드에서 checkpoint를 함께 쓸 때도 non-reentrant 구현이 필요하다.

## 참고 자료

- PyTorch 문서, [torch.utils.checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html)
- PyTorch 소스, [torch/utils/checkpoint.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/checkpoint.py) (`CheckpointFunction`, `_checkpoint_hook`, `_recomputation_hook`, `checkpoint_sequential`, `create_selective_checkpoint_contexts`, NOTE [ Nestable Checkpoint ])
- PyTorch 소스, [torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py](https://github.com/pytorch/pytorch/blob/main/torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py)
- PyTorch 소스, [torch/_functorch/config.py](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/config.py) (`activation_memory_budget`)
- PyTorch 문서, [Autograd mechanics: Saved tensors hooks](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- Tianqi Chen, Bing Xu, Chiyuan Zhang, Carlos Guestrin, [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174), arXiv 2016
- Vijay Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198), MLSys 2023
