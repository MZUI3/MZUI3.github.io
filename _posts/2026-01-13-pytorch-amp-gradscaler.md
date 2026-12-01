---
title: "[PyTorch] AMP 내부 동작: autocast 정책과 GradScaler가 loss를 키우는 이유"
date: 2026-01-13 22:58:00 +0900
last_modified_at: 2026-09-25 23:26:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, amp, autocast, gradscaler, mixed-precision, fp16, bf16, cuda]
description: "autocast가 연산마다 dtype을 고르는 정책과 dispatcher 키, 캐스트 캐시를 소스로 확인한다. FP16 gradient underflow를 실측하고 GradScaler의 scale·skip·update 과정을 따라간 뒤 RTX 3060에서 FP32·FP16·BF16을 비교한다."
math: true
mermaid: true
---

> - **먼저 읽을 글**: [CUDA 비동기 실행과 torch.cuda.synchronize()]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}), [contiguous()와 channels_last]({% post_url 2025-04-01-pytorch-contiguous-channels-last %})
> - **다루는 API**: `torch.autocast`, `torch.amp.GradScaler`, `GradScaler.unscale_`, `torch.get_autocast_dtype`, `torch._amp_foreach_non_finite_check_and_unscale_`, `torch._amp_update_scale_`
{: .prompt-tip }

> AMP 예제 코드는 네 줄이면 된다. `with torch.autocast(...)`로 forward를 감싸고 `scaler.scale(loss).backward()`, `scaler.step(opt)`, `scaler.update()`를 부른다. 그런데 학습 후반에 FP16 학습만 loss가 더 내려가지 않거나, gradient clipping을 넣었더니 학습이 거의 멈추거나, 로그에서 scale이 2^40에서 2^18까지 떨어질 때가 있다. 이럴 때 원인을 찾으려면 이 네 줄이 무엇을 하는지 알아야 한다. 이 글은 autocast가 연산마다 dtype을 고르는 규칙과 GradScaler가 loss에 큰 수를 곱했다 나누는 이유를 PyTorch 소스와 실측으로 따라간다. 실험은 Windows 11, PyTorch 2.11.0(CUDA 12.8), RTX 3060 12GB에서 했다. 코드는 실험 폴더의 `exp1_policy.py`~`exp8_check.py`이다.

## 1. AMP가 푸는 문제

혼합 정밀도 학습(mixed precision training)은 계산 대부분을 16비트로 하고 정밀도가 필요한 부분만 32비트로 남기는 방법이다. Micikevicius et al.(2018)의 원 논문은 세 가지 기법을 묶었다. FP32 가중치 사본(master weights)을 두고, loss scaling으로 작은 gradient를 살리고, 누적 연산은 FP32로 한다. PyTorch의 AMP(Automatic Mixed Precision)는 이것을 두 부품으로 나눈다.

- **autocast**: forward 구간에서 연산별로 입력 dtype을 바꾼다. 파라미터는 FP32로 두고 행렬곱 직전에 FP16 사본을 만들어 쓴다. 이 때문에 master weights를 따로 둘 필요가 없다.
- **GradScaler**: loss에 scale $$S$$를 곱해 backward를 하고, optimizer step 전에 gradient를 $$S$$로 나눈다. inf·nan이 나오면 그 step을 건너뛰고 $$S$$를 줄인다.

FP16·BF16·FP32의 표현 범위는 이렇다(`torch.finfo`로 출력했다, `exp7_misc.py`).

```python
for dt in (torch.float16, torch.bfloat16, torch.float32):
    fi = torch.finfo(dt)
    print(f"{str(dt):<15} max {fi.max:.4e}  min normal {fi.tiny:.4e}  min subnormal {fi.smallest_normal * fi.eps:.4e}  eps {fi.eps:.4e}")
x = torch.tensor([1e-8, 70000.0], device=dev)
print("FP32 [1e-8, 70000] → fp16:", x.half().tolist(), "→ bf16:", x.bfloat16().tolist())
```

```text
torch.float16   max 6.5504e+04  min normal 6.1035e-05  min subnormal 5.9605e-08  eps 9.7656e-04
torch.bfloat16  max 3.3895e+38  min normal 1.1755e-38  min subnormal 9.1835e-41  eps 7.8125e-03
torch.float32   max 3.4028e+38  min normal 1.1755e-38  min subnormal 1.4013e-45  eps 1.1921e-07
FP32 [1e-8, 70000] → fp16: [0.0, inf] → bf16: [1.0011717677116394e-08, 70144.0]
```

FP16은 65504보다 크면 inf가 되고, $$2^{-24} \approx 5.96 \times 10^{-8}$$보다 작으면 0이 된다. $$2^{-14}$$에서 $$2^{-24}$$ 사이는 subnormal이라 유효 숫자가 줄어든다. BF16은 FP32와 같은 지수 비트 8개를 쓰므로 범위는 FP32와 거의 같다. 대신 가수가 7비트라 eps가 FP16보다 8배 크다. BF16에 scaler가 필요 없는 것은 이렇게 FP16보다 범위가 훨씬 넓기 때문이다(6장). 형식 자체의 비교는 [FP16 vs BF16 vs FP8]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})에서 따로 다룬다.

## 2. autocast 정책: 연산마다 dtype을 고르는 규칙

### 2.1 실제 출력 dtype

autocast 구간 안팎에서 같은 연산을 돌려 출력 dtype을 비교했다. `a`, `b`는 FP32 텐서이고 `h`는 이미 FP16인 텐서이다.

```python
# exp1_policy.py (텐서 준비 부분 생략)
cases = {
    "torch.mm(a, b)": lambda: torch.mm(a, b),
    "F.conv2d(img, w)": lambda: F.conv2d(img, w),
    "torch.softmax(a)": lambda: torch.softmax(a, dim=-1),
    "torch.exp(h)": lambda: torch.exp(h),
    "F.cross_entropy(h, t)": lambda: F.cross_entropy(h, tgt),
    "torch.cat([h, a])": lambda: torch.cat([h, a]),
    "torch.relu(a)": lambda: torch.relu(a),
    "h + a": lambda: h + a,
    # ... 18개
}
for name, fn in cases.items():
    out_off = fn()
    with torch.autocast("cuda", dtype=torch.float16):
        out_on = fn()
    print(f"{name:<24}{str(out_off.dtype):>16}{str(out_on.dtype):>16}")
```

```text
연산                            autocast 밖      autocast 안
torch.mm(a, b)             torch.float32   torch.float16
F.linear(a, b)             torch.float32   torch.float16
F.conv2d(img, w)           torch.float32   torch.float16
torch.bmm                  torch.float32   torch.float16
torch.softmax(a)           torch.float32   torch.float32
torch.log_softmax(a)       torch.float32   torch.float32
torch.exp(h)               torch.float16   torch.float32
torch.sum(h)               torch.float16   torch.float32
F.layer_norm(h)            torch.float16   torch.float32
F.cross_entropy(h, t)      torch.float16   torch.float32
F.mse_loss(h, h)           torch.float16   torch.float32
torch.cat([h, a])          torch.float32   torch.float32
torch.stack([h, a])        torch.float32   torch.float32
torch.addcmul(a, h, h)     torch.float32   torch.float32
torch.relu(a)              torch.float32   torch.float32
torch.relu(h)              torch.float16   torch.float16
h + a                      torch.float32   torch.float32
torch.mm(a, b).relu()      torch.float32   torch.float16
```

결과는 네 무리로 나뉜다.

1. `mm`·`linear`·`conv2d`·`bmm`은 FP32 입력을 받아도 FP16을 낸다. 텐서 코어를 쓰는 연산이다.
2. `exp`·`sum`·`layer_norm`·`cross_entropy`·`mse_loss`는 FP16 입력을 받아도 FP32를 낸다. 범위를 넘기 쉽거나 많은 값을 더하는 연산이다.
3. `cat`·`stack`·`addcmul`은 입력 가운데 가장 넓은 dtype(여기서는 FP32)으로 맞춘다.
4. `relu`·`+`는 목록에 없다. autocast가 손대지 않으므로 입력 dtype과 일반 type promotion 규칙을 따른다. 마지막 줄의 `mm(...).relu()`가 FP16인 것은 `mm`이 이미 FP16을 냈기 때문이다.

목록에 없는 연산이 입력을 따른다는 점은 실전에서 중요하다. FP16 활성값에 직접 쓴 element-wise 연산(커스텀 activation, 마스킹 등)은 FP16으로 계산된다.

### 2.2 소스의 정책 목록

이 분류는 `aten/src/ATen/autocast_mode.h`의 `CastPolicy` 열거형에 그대로 있다(PyTorch v2.11.0 기준).

```cpp
enum class CastPolicy : uint8_t {
  lower_precision_fp = 0, // Cast all inputs to lower_precision_fp before running the op.
  fp32,                   // Cast all inputs to at::kFloat before running the op.
  fp32_set_opt_dtype,     // softmax처럼 출력 dtype 인자가 있는 연산: 비어 있으면 kFloat로 채운다
  fp32_append_dtype,      // norm처럼 dtype 인자 있는 오버로드로 바꿔 부른다
  promote,                // Run in the widest dtype among several args.
};
```

주석은 원문을 줄이고 일부를 한국어로 옮겼다. 각 정책에 속하는 연산은 같은 헤더의 매크로 `AT_FORALL_LOWER_PRECISION_FP`, `AT_FORALL_FP32`, `AT_FORALL_FP32_SET_OPT_DTYPE`, `AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE`, `AT_FORALL_PROMOTE`에 있다. `autocast_mode.cpp`의 `TORCH_LIBRARY_IMPL(aten, Autocast, m)` 블록이 이 매크로로 CUDA용 커널을 등록한다. v2.11.0 헤더에서 뽑은 목록은 다음과 같다.

| 정책 | 대표 연산 (v2.11.0 `autocast_mode.h`) |
|---|---|
| `lower_precision_fp` | `conv1d/2d/3d`, `conv_transpose*`, `addmm`, `matmul`, `einsum`, `mm`, `mv`, `linear`, `bmm`, `baddbmm`, `lstm_cell`, `gru_cell`, `prelu`, `scaled_dot_product_attention` |
| `fp32` | `exp`, `log`, `log1p`, `pow`, `rsqrt`, `reciprocal`, `layer_norm`, `group_norm`, `softplus`, `nll_loss`, `mse_loss`, `l1_loss`, `kl_div`, `binary_cross_entropy_with_logits`, `cdist`, `logsumexp`, `upsample_*` |
| `fp32_set_opt_dtype` | `softmax`, `log_softmax`, `cumsum`, `cumprod`, `prod`, `sum`, `linalg_vector_norm` |
| `promote` | `addcdiv`, `addcmul`, `atan2`, `bilinear`, `cross`, `dot`, `grid_sampler`, `index_put`, `tensordot`, `scatter_add`, `cat`, `stack` |

`cat`·`stack`은 매크로가 아니라 `ADD_NS`로 따로 등록되어 있다. 공식 문서 AMP 페이지에도 같은 분류의 연산 목록이 있다. 다만 `binary_cross_entropy`는 예외로, 정책 대신 오류를 내는 커널(`binary_cross_entropy_banned`)이 등록되어 있다.

```python
# exp7_misc.py
with torch.autocast("cuda", dtype=torch.float16):
    try:
        F.binary_cross_entropy(torch.sigmoid(p), t)
    except RuntimeError as e:
        print("RuntimeError:", str(e).splitlines()[0][:160])
    print("binary_cross_entropy_with_logits dtype:", F.binary_cross_entropy_with_logits(p, t).dtype)
```

```text
RuntimeError: torch.nn.functional.binary_cross_entropy and torch.nn.BCELoss are unsafe to autocast.
binary_cross_entropy_with_logits dtype: torch.float32
```

FP16 sigmoid 출력은 1에 가까운 값에서 $$\log(1-p)$$를 정확히 계산하지 못한다. 그래서 오류로 막아 두고, sigmoid와 log를 합친 `binary_cross_entropy_with_logits`를 FP32 정책으로 쓰게 했다.

## 3. autocast의 내부: dispatcher 키와 캐스트 캐시

### 3.1 `__enter__`가 하는 일

`torch/amp/autocast_mode.py`의 `autocast.__enter__`는 텐서를 하나도 바꾸지 않는다. 스레드 지역(TLS) 상태만 바꾼다.

```python
# torch/amp/autocast_mode.py, autocast.__enter__ (PyTorch 2.11, 발췌)
self.prev_cache_enabled = torch.is_autocast_cache_enabled()
self.prev = torch.is_autocast_enabled(self.device)
self.prev_fastdtype = torch.get_autocast_dtype(self.device)
torch.set_autocast_enabled(self.device, self._enabled)
torch.set_autocast_dtype(self.device, self.fast_dtype)
torch.autocast_increment_nesting()
torch.set_autocast_cache_enabled(self._cache_enabled)
```

`set_autocast_enabled`는 C++에서 TLS의 dispatch key exclude 집합을 고친다. 실제로 구간 안팎의 TLS 집합을 출력하면 `AutocastCUDA`가 빠지는 것이 보인다.

```python
# exp2_dispatch.py
def tls_autocast():
    inc = torch._C._dispatch_tls_local_include_set()
    exc = torch._C._dispatch_tls_local_exclude_set()
    return f"include={inc}  exclude={exc}"

print("밖 :", tls_autocast())
with torch.autocast("cuda", dtype=torch.float16):
    print("안 :", tls_autocast())
    print("is_autocast_enabled('cuda') =", torch.is_autocast_enabled("cuda"),
          " dtype =", torch.get_autocast_dtype("cuda"))
```

```text
밖 : include=DispatchKeySet(BackendSelect, ADInplaceOrView)  exclude=DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastCUDA, AutocastPrivateUse1)
안 : include=DispatchKeySet(BackendSelect, ADInplaceOrView)  exclude=DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastPrivateUse1)
is_autocast_enabled('cuda') = True  dtype = torch.float16
```

CUDA 텐서에는 원래 `AutocastCUDA` 키가 있다. 평소에는 TLS exclude 집합이 이 키를 가려서 dispatcher가 건너뛴다. autocast 구간에 들어가면 가림이 풀리고, dispatcher는 Autograd 키보다 앞에 있는 `AutocastCUDA` 커널을 먼저 부른다. 연산마다 등록된 커널은 `_dispatch_dump_table`로 볼 수 있다.

```python
for line in torch._C._dispatch_dump_table("aten::mm").splitlines():
    if "Autocast" in line:
        print(line.strip())
```

```text
[aten::mm 에 등록된 autocast 커널]
AutocastCPU: registered at C:\actions-runner\...\aten\src\ATen\autocast_mode.cpp:341 [kernel]
...
AutocastCUDA: registered at C:\actions-runner\...\aten\src\ATen\autocast_mode.cpp:181 [kernel]

[aten::relu 에 등록된 autocast 커널]
AutocastCPU: fallthrough registered at C:\actions-runner\...\aten\src\ATen\autocast_mode.cpp:336 [backend fallback]
...
AutocastCUDA: fallthrough registered at C:\actions-runner\...\aten\src\ATen\autocast_mode.cpp:177 [backend fallback]
```

`aten::relu`도 같은 반복문으로 출력했다. 빌드 경로와 다른 장치(MTIA·MAIA·XPU·MPS) 줄은 `...`로 줄였다. `aten::mm`에는 `AutocastCUDA` 전용 커널이 있고, `aten::relu`에는 `fallthrough`만 있다. 177행의 `TORCH_LIBRARY_IMPL(_, Autocast, m) { m.fallback(makeFallthrough()); }`가 목록에 없는 모든 연산을 그냥 통과시키는 기본값이다. 2.1절에서 `relu`가 입력 dtype을 따른 이유가 이것이다. Dispatcher 키의 우선순위와 fallthrough는 [PyTorch Dispatcher 구조]({% post_url 2026-06-17-pytorch-dispatcher %})에서 자세히 다룬다.

![autocast 처리 경로](/assets/img/posts/pytorch-amp-gradscaler/autocast-dispatch.webp)
_그림 1. autocast 구간에서 연산 하나가 거치는 경로이다. 목록에 있는 연산은 AutocastCUDA 커널이 정책에 따라 입력을 캐스트하고 다음 키로 넘긴다. 목록에 없는 연산은 fallthrough로 바로 지나간다. (출처: PyTorch 소스를 바탕으로 직접 작성)_

Autocast 커널은 입력을 캐스트한 뒤 `ExcludeDispatchKeyGuard`로 자기 키를 끄고 같은 연산을 다시 부른다(redispatch). 소스에서는 `WrapFunction_`의 `c10::impl::ExcludeDispatchKeyGuard no_autocast(...)`가 이 역할을 한다. 캐스트 자체는 일반 `to()` 연산이라 autograd 그래프에 노드로 남는다.

```python
# exp8_check.py
with torch.autocast("cuda", dtype=torch.float16):
    y = lin(x)
print("출력 dtype:", y.dtype, " grad_fn:", y.grad_fn.name(), " 다음 노드:", [f[0].name() for f in y.grad_fn.next_functions if f[0]])
y.float().sum().backward()
print("weight.grad dtype:", lin.weight.grad.dtype)
```

```text
출력 dtype: torch.float16  grad_fn: AddmmBackward0  다음 노드: ['ToCopyBackward0', 'TBackward0']
weight.grad dtype: torch.float32
```

backward에서 FP16 gradient가 `ToCopyBackward0`을 지나며 FP32로 돌아오므로 파라미터의 `.grad`는 FP32이다.

### 3.2 캐스트 캐시

같은 `nn.Linear`를 한 구간에서 여러 번 부르면 가중치를 매번 FP16으로 바꿀 필요가 없다. `autocast_mode.cpp`의 `cached_cast`는 조건을 만족하는 텐서의 캐스트 결과를 저장한다.

```cpp
// aten/src/ATen/autocast_mode.cpp, cached_cast (v2.11.0)
bool can_try_cache = (to_type == get_lower_precision_fp_from_device_type(device_type) &&
                     arg.scalar_type() == at::kFloat && arg.requires_grad() &&
                     arg.is_leaf() && !arg.is_view() && cache_enabled &&
                     !at::caching::is_cached_tensor(arg) &&
                     !c10::InferenceMode::is_enabled());
```

캐시 대상은 FP32이고, `requires_grad=True`이고, leaf이고, view가 아닌 텐서이다. 사실상 모델 파라미터만 해당한다. 캐시 키는 `TensorImpl*`이다. 캐시는 가장 바깥 autocast를 나갈 때 `__exit__`의 `autocast_decrement_nesting() == 0` 분기에서 `clear_autocast_cache()`로 비운다. Profiler로 `aten::_to_copy` 호출 수를 세면 캐시가 동작하는 것을 확인할 수 있다.

```python
lin = nn.Linear(1024, 1024, device="cuda")
x = torch.randn(64, 1024, device="cuda")

def count_casts(cache_enabled, requires_grad=True):
    for p in lin.parameters():
        p.requires_grad_(requires_grad)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=cache_enabled):
            for _ in range(4):
                y = lin(x)
    return sum(e.count for e in prof.key_averages() if e.key == "aten::_to_copy")
```

```text
[Linear 4번 호출 중 aten::_to_copy 횟수]
cache_enabled=True , weight requires_grad=True : 6
cache_enabled=False, weight requires_grad=True : 12
cache_enabled=True , weight requires_grad=False: 12
```

캐시가 켜져 있으면 weight·bias는 한 번씩(2회), 입력 `x`는 매번(4회) 캐스트되어 6회이다. 캐시를 끄거나 파라미터가 `requires_grad=False`이면 세 텐서 모두 4번씩 12회이다. 여기서 두 가지를 알 수 있다.

- forward 전체를 autocast 하나로 감싸야 캐시가 구간 끝까지 유지된다. 레이어마다 autocast를 열고 닫으면 가장 바깥 구간이 매번 끝나므로 캐시가 비워진다.
- 얼린(frozen) 파라미터와 `torch.inference_mode()` 안의 추론은 캐시 대상이 아니다. 추론이라면 모델을 미리 `.half()`로 바꿔 캐스트 비용을 없애는 편이 낫다.

중첩 구간은 바깥 상태를 저장했다가 되돌린다. 손실 계산처럼 FP32가 꼭 필요한 부분은 `enabled=False`로 감싼다.

```python
with torch.autocast("cuda", dtype=torch.float16):
    with torch.autocast("cuda", enabled=False):
        print("안쪽 enabled=False에서 mm dtype:", torch.mm(a, a).dtype)
    print("바깥 구간 mm dtype:", torch.mm(a, a).dtype)
```

```text
안쪽 enabled=False에서 mm dtype: torch.float32
바깥 구간 mm dtype: torch.float16
```

안쪽에서는 autocast가 꺼질 뿐 FP16 텐서가 FP32로 바뀌지는 않는다. 바깥에서 만든 FP16 활성값을 넣는다면 `.float()`를 직접 붙여야 한다.

## 4. FP16 gradient underflow와 loss scaling

### 4.1 작은 gradient가 0이 되는 것을 재기

autocast는 forward만 바꾸지만 backward도 FP16으로 돈다. `mm`의 backward는 FP16 입력으로 FP16 gradient를 만들기 때문이다. 이 gradient가 $$2^{-24}$$보다 작으면 0이 된다. 학습 후반처럼 loss가 작아진 상황을 만들어 직접 쟀다. LayerNorm·GELU가 있는 512폭 8층 MLP를 고정 배치 하나에 FP32로 300 step 맞춰 loss를 $$10^{-4}$$ 수준으로 낮춘 뒤, 같은 가중치에서 세 가지 방식으로 gradient를 구했다. TF32는 끄고 FP32 gradient를 기준으로 삼았다.

```python
# exp3_underflow.py (모델·사전 학습 부분 생략)
def grads(mode, scale=1.0):
    model.zero_grad(set_to_none=True)
    if mode == "fp32":
        loss = crit(model(x), y)
    else:
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(model(x), y)
    (loss * scale).backward()
    return torch.cat([p.grad.flatten() / scale for p in model.parameters()])

g32 = grads("fp32")
g16 = grads("fp16")
g16s = grads("fp16", 2.0**16)
```

```text
fp32 사전 학습 300 step 후 loss 1.404e-04
파라미터 수 2,114,570, fp32 기준 0 아닌 gradient 2,114,570
|g| 중앙값 2.111e-08, 최솟값 9.770e-15
fp32 |g| < 2^-24 (fp16로 표현 불가) 비율: 80.79%
fp32 |g| < 2^-14 (fp16 subnormal 영역) 비율: 100.00%
AMP, scaler 없음     0이 된 비율  88.99%   fp32 대비 상대오차 5.010e-01
AMP, scale=2^16    0이 된 비율   0.00%   fp32 대비 상대오차 7.139e-04
```

gradient 중앙값이 $$2.1 \times 10^{-8}$$로 FP16 최소 subnormal $$5.96 \times 10^{-8}$$보다 작다. scaler 없이 FP16 AMP로 backward를 하면 파라미터 gradient의 89.0%가 정확히 0이 된다. 0이 된 비율은 FP32 값이 $$2^{-24}$$보다 작은 비율(80.8%)보다 크다. backward 중간의 활성값 gradient도 FP16이라 앞 층에서 이미 정보가 사라지기 때문으로 보인다. loss에 $$2^{16}$$을 곱하면 0이 된 원소가 사라지고 FP32와의 상대 오차가 0.50에서 $$7.1 \times 10^{-4}$$로 줄어든다.

![gradient 분포와 FP16 범위](/assets/img/posts/pytorch-amp-gradscaler/grad-underflow-hist.webp)
_그림 2. 학습 후반 MLP의 파라미터 gradient 분포이다. 파란 분포 대부분이 FP16 최소 subnormal 왼쪽에 있고, 빨간 원소는 scaler 없이 0이 되었다. 2^16을 곱하면 분포가 초록색 위치로 옮겨 FP16 normal 범위에 들어온다. (출처: 직접 작성)_

### 4.2 scale은 클수록 좋은가

scale을 $$2^0$$에서 $$2^{32}$$까지 바꿔 보았다.

```python
for e in [0, 4, 8, 12, 16, 20, 24, 28, 32]:
    g = grads("fp16", 2.0**e)
    bad = (~torch.isfinite(g)).sum().item()
    zero = (g[nz] == 0).float().mean().item() * 100
    rel = ((g - g32).norm() / g32.norm()).item() if bad == 0 else float("nan")
    print(f"{'2^'+str(e):>8} {zero:9.2f}% {bad:12d} {rel:10.3e}")
```

```text
[scale 값별 결과]
   scale    0이 된 비율   inf/nan 개수       상대오차
     2^0     88.99%            0  5.010e-01
     2^4      5.63%            0  4.074e-02
     2^8      0.37%            0  2.772e-03
    2^12      0.03%            0  7.322e-04
    2^16      0.00%            0  7.139e-04
    2^20      0.00%            0  7.139e-04
    2^24      0.00%      2114570        nan
    2^28      0.00%      2114570        nan
    2^32      0.00%      2114570        nan
```

$$2^{12}$$부터 오차가 FP16 계산 자체의 오차 수준($$7 \times 10^{-4}$$)에 닿고, $$2^{20}$$까지 그대로이다. $$2^{24}$$에서는 2,114,570개 원소가 모두 inf·nan이 된다. backward 어딘가에서 값이 65504를 넘어 inf가 생기면 그 뒤 연산(inf × 0 = nan, inf − inf = nan)을 타고 전부 퍼지기 때문이다. 쓸 수 있는 scale의 구간은 넓지만 상한이 있고, 그 상한은 모델과 학습 단계에 따라 바뀐다. 그래서 고정 값 대신 학습 중에 자동으로 고르는 방식(dynamic loss scaling)을 쓴다.

수식으로 쓰면 이렇다. backward는 선형이므로

$$
\nabla_\theta (S \cdot L) = S \cdot \nabla_\theta L
$$

이고, optimizer 직전에 $$1/S$$를 곱하면 원래 gradient가 나온다. $$S = 2^k$$를 곱하면 결과가 overflow나 subnormal 범위로 가지 않는 한 FP 지수만 바뀌므로 반올림 오차가 더해지지 않는다. GradScaler의 기본 scale이 2의 거듭제곱(`init_scale=2.0**16`, `growth_factor=2.0`, `backoff_factor=0.5`)인 것은 이 때문이다.

## 5. GradScaler: scale → unscale → 검사 → step → update

### 5.1 한 step의 흐름

`torch/amp/grad_scaler.py`(PyTorch 2.11)의 메서드를 순서대로 따라가면 다음과 같다.

```mermaid
flowchart TD
    A["autocast 구간에서 forward<br/>loss (FP32)"] --> B["scaler.scale(loss)<br/>loss × S"]
    B --> C["backward<br/>FP16 gradient도 S배 큰 값"]
    C --> D["scaler.unscale_(opt)<br/>grad × 1/S, inf·nan 검사<br/>_amp_foreach_non_finite_check_and_unscale_"]
    D --> E["(선택) clip_grad_norm_"]
    E --> F{"found_inf?"}
    F -- "0" --> G["optimizer.step() 실행"]
    F -- "1 이상" --> H["step 건너뜀<br/>파라미터 그대로"]
    G --> I["scaler.update()<br/>성공 횟수 +1<br/>growth_interval 연속이면 S × growth_factor"]
    H --> J["scaler.update()<br/>S × backoff_factor<br/>성공 횟수 0으로"]
```
_그림 3. GradScaler 한 step의 흐름이다. `step()`은 `unscale_`가 아직 안 불렸으면 직접 부른다. (출처: PyTorch 소스를 바탕으로 직접 작성)_

- `scale(outputs)`: 처음 부를 때 `_scale`(FP32 스칼라 텐서, 값 `init_scale`)과 `_growth_tracker`(int32 스칼라 텐서)를 loss와 같은 장치에 만든다(`_lazy_init_scale_growth_tracker`). 그리고 `outputs * self._scale`을 돌려준다.
- `unscale_(optimizer)`: `inv_scale`을 `self._scale.double().reciprocal().float()`로 계산하고(FP64로 역수를 구한 뒤 FP32로 바꾼다) `_unscale_grads_`를 부른다. 이 함수는 gradient를 장치·dtype별로 묶어 `torch._amp_foreach_non_finite_check_and_unscale_`에 넘긴다. 결과는 `optimizer_state["found_inf_per_device"]`에 저장되고 단계가 `OptState.UNSCALED`가 된다. `update()` 전에 같은 optimizer에 두 번 부르면 `unscale_() has already been called on this optimizer since the last update().` 오류를 낸다.
- `step(optimizer)`: 단계가 `READY`이면 `unscale_`를 먼저 부르고, `_maybe_opt_step`에서 `found_inf` 합이 0일 때만 `optimizer.step()`을 실행한다.
- `update()`: 모든 optimizer의 `found_inf`를 더해 `torch._amp_update_scale_`에 넘기고, optimizer별 상태를 초기화한다.

`unscale_`가 쓰는 fused 커널을 직접 불러 보면 동작이 분명하다.

```python
g = [torch.tensor([65536., 131072.], device=dev), torch.tensor([3.0, float("inf")], device=dev)]
found_inf = torch.zeros((), device=dev)
inv_scale = torch.full((), 1 / 65536, device=dev)
torch._amp_foreach_non_finite_check_and_unscale_(g, found_inf, inv_scale)
print("[a] unscale 후:", [t.tolist() for t in g], " found_inf =", found_inf.item())
```

```text
[a] unscale 후: [[1.0, 2.0], [4.57763671875e-05, inf]]  found_inf = 1.0
```

모든 gradient에 제자리(in-place)로 `inv_scale`을 곱하고, 하나라도 inf·nan이면 `found_inf`를 1로 만든다. `found_inf`와 scale은 GPU 텐서로 남으므로 검사 자체는 CPU 동기화를 일으키지 않는다. 동기화는 `_maybe_opt_step`의 `v.item()`에서 한 번 일어난다(동기화 비용은 [CUDA 비동기 실행 글]({% post_url 2025-04-12-pytorch-cuda-async-synchronize %}) 참고).

scale 갱신은 `aten/src/ATen/native/cuda/AmpKernels.cu`의 `amp_update_scale_cuda_kernel`이 GPU에서 한다.

```cpp
// aten/src/ATen/native/cuda/AmpKernels.cu (v2.11.0, 발췌)
if (*found_inf) {
  *current_scale = (*current_scale)*backoff_factor;
  *growth_tracker = 0;
} else {
  auto successful = (*growth_tracker) + 1;
  if (successful == growth_interval) {
    auto new_scale = static_cast<float>((*current_scale)*growth_factor);
    // Do not grow the scale past fp32 bounds to inf.
    if (isfinite_ensure_cuda_math(new_scale)) {
        *current_scale = new_scale;
    }
    *growth_tracker = 0;
  } else {
    *growth_tracker = successful;
  }
}
```

### 5.2 scale 변화를 추적하기

`growth_interval=3`으로 줄이고, 4·5번째 step에서 gradient 하나에 inf를 넣었다. `stepped`는 step 전후 가중치가 바뀌었는지로 판정했다.

```python
# exp4_scaler.py (모델 준비 생략)
scaler = torch.amp.GradScaler("cuda", init_scale=2.0**10, growth_interval=3)
for step in range(1, 11):
    before = model[0].weight.detach().clone()
    s0 = scaler.get_scale()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = nn.functional.mse_loss(model(x), y)
    scaler.scale(loss).backward()
    inject = step in (4, 5)
    if inject:
        model[0].weight.grad[0, 0] = float("inf")
    scaler.step(opt)
    scaler.update()
    stepped = not torch.equal(before, model[0].weight)
    print(f"    {step:>4}  {s0:>8.0f}  {str(inject):>6}  {str(stepped):>7}  {scaler.get_scale():>8.0f}  {scaler._growth_tracker.item():>6}")
```

```text
[b] step  scale(전)  inject  stepped  scale(후)  growth_tracker
       1      1024   False     True      1024       1
       2      1024   False     True      1024       2
       3      1024   False     True      2048       0
       4      2048    True    False      1024       0
       5      1024    True    False       512       0
       6       512   False     True       512       1
       7       512   False     True       512       2
       8       512   False     True      1024       0
       9      1024   False     True      1024       1
      10      1024   False     True      1024       2
```

성공 3번이 이어진 3번째 step에서 scale이 2배가 되고 tracker가 0으로 돌아간다. inf가 있는 4·5번째 step은 가중치가 바뀌지 않았고(`stepped=False`) scale이 매번 절반이 된다. 기본값 `growth_interval=2000`에서는 2000 step 동안 overflow가 없을 때만 scale을 키운다.

초기 scale을 지나치게 크게 잡으면 어떻게 되는지도 보았다. 6층 MLP를 `init_scale=2.0**40`으로 40 step 학습했다(`x`는 그 step을 건너뛴 것).

```text
[c] init_scale=2^40, 40 step 중 건너뛴 step 22개 (x = 건너뜀)
    step별 scale(log2): 40x 39x 38x 37x 36x 35x 34x 33x 32x 31x 30x 29x 28x 27x 26x 25x 24x 23x 22x 21x 20 20 20 20 20 20 20 20 20 20 20 20x 19 19x 18 18 18 18 18 18
```

처음 20 step은 모두 건너뛰고 scale이 $$2^{20}$$까지 한 단계씩 내려온다. 그 뒤 32번째와 34번째 step에서 두 번 더 overflow가 나서 $$2^{18}$$에 자리 잡았다. 학습 초반 gradient 크기가 step마다 바뀌기 때문으로 보인다. 건너뛴 step은 파라미터를 바꾸지 않으므로 학습 시작 몇 step을 잃는 정도이다. 다만 learning rate scheduler가 step 수를 세고 있다면 건너뛴 step만큼 어긋난다. 첫 step을 건너뛰면 다음 경고가 나온다(`exp8_check.py`, `init_scale=2.0**40`으로 재현).

```text
경고: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.s
```

출력은 150자에서 잘랐다. 순서를 지켜도 GradScaler가 `optimizer.step()`을 건너뛰면 나오는 경고이므로, 처음 몇 step에서만 나온다면 무시해도 된다.

### 5.3 gradient clipping은 `unscale_` 뒤에

`clip_grad_norm_`은 `.grad`의 norm을 잰다. `unscale_` 전에 부르면 $$S$$배 큰 norm을 잰다.

```python
def clip_norm(do_unscale):
    torch.manual_seed(0)
    m = nn.Linear(64, 1).to(dev)
    o = torch.optim.SGD(m.parameters(), lr=1e-2)
    sc = torch.amp.GradScaler("cuda", init_scale=2.0**8)
    with torch.autocast("cuda", dtype=torch.float16):
        l = nn.functional.mse_loss(m(x), y)
    sc.scale(l).backward()
    if do_unscale:
        sc.unscale_(o)
    n = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
    sc.step(o); sc.update()
    return n.item()
```

```text
[d] init_scale=2^8, max_norm=1.0
    unscale_ 없이 clip: 잰 norm 980.3
    unscale_ 후 clip   : 잰 norm 3.8295
```

$$980.3 / 2^8 = 3.829$$이다. `unscale_` 없이 자르면 gradient를 $$1/980.3$$배로 줄이고, 이어서 `step()`이 다시 $$1/256$$을 곱한다. 최종 norm은 $$1/256 \approx 0.0039$$가 되어 의도한 1.0보다 256배 작은 update가 된다. scale은 학습 중에 바뀌므로 이 배율도 계속 바뀐다. 처음에는 기본값 `init_scale=2.0**16`으로 같은 실험을 했는데, 이 작은 모델에서도 첫 step의 gradient가 FP16 범위를 넘어 두 경우 모두 norm이 inf로 나왔다. 그 step은 GradScaler가 건너뛰고 scale을 절반으로 줄인다. 그래서 위 실험은 `init_scale=2.0**8`로 다시 돌렸다.

올바른 순서는 공식 예제와 같다.

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)                      # 여기서 .grad가 실제 값이 된다
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
scaler.step(optimizer)                          # 이미 unscale 됐으므로 다시 나누지 않는다
scaler.update()
```

gradient accumulation을 한다면 `unscale_`는 누적이 끝난 step에서 한 번만 부른다. 여러 optimizer를 쓰면 optimizer마다 `unscale_`·`step`을 부르고 `update()`는 iteration 끝에 한 번 부른다.

## 6. BF16에서는 GradScaler가 필요 없는 이유

BF16은 지수 비트가 FP32와 같은 8개이므로 최소 normal 값이 $$1.18 \times 10^{-38}$$이다. 4장에서 FP16을 0으로 만든 $$10^{-8}$$~$$10^{-15}$$ 범위의 gradient가 BF16에서는 그대로 표현된다. 1장 출력에서 $$10^{-8}$$이 BF16으로 $$1.0012 \times 10^{-8}$$이 된 것이 그 예이다. 그래서 `torch.autocast("cuda", dtype=torch.bfloat16)`만 쓰고 GradScaler를 쓰지 않는다. `GradScaler` docstring도 scale이 필요한 이유를 `float16` 값의 underflow·overflow로 설명한다. GradScaler를 BF16에 켜 두어도 동작은 하지만 지수만 바꾸는 곱셈과 매 step의 inf 검사·`.item()` 동기화 비용만 더 든다.

대신 BF16은 가수가 7비트라 같은 범위 안의 값 차이를 덜 구분한다. 아래 7장의 정확도 비교에서 이 차이가 학습 결과에 어떻게 나타나는지 본다. 정밀도와 범위의 교환, FP8 형식은 [FP16 vs BF16 vs FP8]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})에서 자세히 다룬다.

## 7. 측정: RTX 3060에서 FP32 vs FP16 AMP vs BF16 AMP

### 7.1 속도와 메모리

두 모델로 학습 step 시간과 최대 할당 메모리를 쟀다.

- ResNet-50(torchvision, 무작위 초기화), 배치 32, 3×224×224, NCHW 그대로. channels_last는 이 환경의 학습 모드 BatchNorm에서 오히려 느려지므로 쓰지 않았다([contiguous()와 channels_last]({% post_url 2025-04-01-pytorch-contiguous-channels-last %}) 참고).
- Transformer encoder(pre-norm, d_model 768, head 12, FFN 3072, 6층) + Linear(768→1000), 배치 8, 길이 512, 토큰마다 cross entropy.
- AdamW, `cudnn.benchmark=True`, 워밍업 10 step 뒤 30 step을 CUDA Event로 잰 중앙값(±표준편차). 최대 메모리는 `torch.cuda.max_memory_allocated()`이다. 코드는 같고, GradScaler를 FP16에서는 켜고 BF16에서는 껐다.
- FP32 기준은 PyTorch 2.11 기본값 그대로이다(`matmul.allow_tf32=False`, `cudnn.allow_tf32=True`). 즉 FP32 행의 conv는 TF32 텐서 코어를 쓰고 matmul은 쓰지 않는다.
- 측정하는 동안 같은 GPU를 쓰는 다른 실험 프로세스는 돌지 않았다. 세 방식은 한 실행 안에서 FP32 → FP16 → BF16 순서로 이어서 쟀다.

```python
# exp5_bench.py 핵심 부분
dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mode)
scaler = torch.amp.GradScaler("cuda", enabled=(mode == "fp16"))
def step():
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
        loss = f()
    scaler.scale(loss).backward()
    scaler.step(opt); scaler.update()
```

```text
TF32 기본값: matmul False / cudnn True
resnet50    fp32   step    184.0 ms (±2.4)  최대 할당     2982 MB
resnet50    fp16   step    106.5 ms (±3.5)  최대 할당     1755 MB
resnet50    bf16   step    115.3 ms (±1.5)  최대 할당     1758 MB
```

```text
TF32 기본값: matmul False / cudnn True
transformer fp32   step    274.4 ms (±6.0)  최대 할당     1573 MB
transformer fp16   step    114.4 ms (±5.4)  최대 할당     1214 MB
transformer bf16   step    112.6 ms (±2.5)  최대 할당     1217 MB
```

Transformer는 ResNet-50보다 한 시간쯤 뒤에 측정했다. 두 결과를 표로 모으면 다음과 같다.

| 모델 | 방식 | step 시간 (ms) | FP32 대비 | 최대 할당 (MB) | FP32 대비 |
|---|---|---|---|---|---|
| ResNet-50 | FP32 | 184.0 ± 2.4 | 1.00× | 2982 | - |
| ResNet-50 | FP16 AMP + GradScaler | **106.5 ± 3.5** | **1.73×** | **1755** | −41.1% |
| ResNet-50 | BF16 AMP | 115.3 ± 1.5 | 1.60× | 1758 | −41.0% |
| Transformer | FP32 | 274.4 ± 6.0 | 1.00× | 1573 | - |
| Transformer | FP16 AMP + GradScaler | 114.4 ± 5.4 | 2.40× | **1214** | −22.8% |
| Transformer | BF16 AMP | **112.6 ± 2.5** | **2.44×** | 1217 | −22.6% |

![AMP 측정 결과](/assets/img/posts/pytorch-amp-gradscaler/amp-bench.webp)
_그림 4. RTX 3060에서 FP32·FP16 AMP·BF16 AMP의 학습 step 시간과 최대 할당 메모리이다. 막대 위 오차 막대는 30 step의 표준편차이다. (출처: 직접 작성)_

- 속도: Transformer의 이득(2.4배)이 ResNet-50(1.6~1.7배)보다 크다. FP32 기준에서 Transformer의 행렬곱은 TF32를 쓰지 않는 순수 FP32 경로였고, ResNet-50의 conv는 이미 cuDNN TF32를 쓰고 있었으니 기준선부터 다르다. ResNet-50은 BatchNorm·ReLU 같은 메모리 대역폭 위주 연산 비중도 커서 텐서 코어 이득이 덜 드러난 것으로 보인다.
- FP16과 BF16: Ampere(sm_86)는 두 형식 모두 텐서 코어를 지원한다. Transformer에서는 차이가 표준편차 안이다. ResNet-50에서는 BF16이 8% 느렸는데, conv·BN 커널의 BF16 경로 차이로 보인다. 이 글에서는 원인을 더 파지 않았다.
- 메모리: autocast는 파라미터·gradient·optimizer 상태를 FP32로 둔다. 줄어드는 것은 주로 backward에 쓰려고 저장하는 활성값이다. Transformer는 파라미터가 43,296,232개라 FP32 파라미터·gradient·AdamW 상태 2개만 해도 661 MB를 고정으로 차지한다(`count_params.py`). 그래서 줄어든 비율이 22.8%에 그친다. 활성값 비중이 큰 ResNet-50(파라미터 등 390 MB)은 41% 줄었다. 캐스트 캐시의 FP16 가중치 사본도 forward 동안 메모리를 쓴다.

### 7.2 짧은 학습의 정확도

속도만 보면 정확도를 잃지 않았는지 알 수 없다. 데이터셋을 내려받지 않고 확인하려고 합성 과제를 썼다. 길이 32, 어휘 64개의 무작위 수열을 받아 정렬된 수열을 위치마다 맞히는 과제이다. 모델은 pre-norm Transformer encoder 4층(d_model 256)이고, 배치 128로 1500 step을 AdamW(lr 3e-4)로 학습했다. 세 방식 모두 같은 초기화 seed와 같은 데이터 순서를 쓰고, `unscale_` 뒤 `clip_grad_norm_(1.0)`을 넣었다. 정확도 비교이므로 TF32는 껐다. 평가는 별도 seed로 만든 20배치(81,920토큰)의 토큰 정확도이다.

```python
# exp6_accuracy.py 학습 루프 (모델·데이터 생성 부분 생략)
for step in range(1, STEPS + 1):
    x, y = batch(g)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
        loss = nn.functional.cross_entropy(m(x).flatten(0, 1), y.flatten())
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    s0 = scaler.get_scale()
    scaler.step(opt); scaler.update()
    if mode == "fp16" and scaler.get_scale() < s0:
        skipped += 1
```

```text
[labpy] 잠금 대기 2022s
fp32  마지막 200 step 평균 loss 0.1939  토큰 정확도 94.55%  건너뛴 step 0  최종 scale None
fp16  마지막 200 step 평균 loss 0.1908  토큰 정확도 95.45%  건너뛴 step 0  최종 scale 65536.0
bf16  마지막 200 step 평균 loss 0.1834  토큰 정확도 95.96%  건너뛴 step 0  최종 scale None
```

![AMP 학습 곡선](/assets/img/posts/pytorch-amp-gradscaler/amp-loss-curve.webp)
_그림 5. 수열 정렬 과제에서 세 방식의 학습 loss이다. 1500 step 동안 세 곡선이 겹쳐 있다. (출처: 직접 작성)_

| 방식 | 마지막 200 step loss (8개 기록 평균) | 토큰 정확도 | 건너뛴 step |
|---|---|---|---|
| FP32 | 0.1939 | 94.55% | - |
| FP16 AMP + GradScaler | 0.1908 | 95.45% | 0 |
| BF16 AMP | **0.1834** | **95.96%** | - |

loss는 25 step마다 기록했으므로 "마지막 200 step 평균"은 마지막 기록 8개의 평균이다. 세 방식의 정확도 차이는 1.4%p 이내이고, loss 곡선은 처음부터 끝까지 겹친다. seed 하나로 한 번씩만 돌렸고 반복 실행 사이의 편차를 재지 않았으므로 이 차이를 방식의 우열로 읽으면 안 된다. 이 실험에서 말할 수 있는 것은 "이 과제와 길이에서는 AMP가 정확도를 눈에 띄게 잃지 않았다"까지이다. FP16 실행은 기본 `init_scale=2^16`에서 한 번도 건너뛰지 않았고 `growth_interval=2000`보다 짧게 학습해서 scale도 그대로였다. 학습 초반의 gradient가 4장의 학습 후반 MLP보다 훨씬 커서 underflow도 overflow도 일어나지 않은 경우이다.

## 8. 함정과 체크리스트

| 증상 | 원인 | 확인·해결 |
|---|---|---|
| 학습 후반 FP16만 loss가 안 내려간다 | GradScaler 없이 autocast만 써서 작은 gradient가 0이 된다(4.1절에서 89%) | `GradScaler`를 쓰거나 BF16으로 바꾼다 |
| clipping을 넣자 학습이 거의 멈춘다 | `unscale_` 전에 `clip_grad_norm_`을 불러 scale된 norm을 잘랐다 | `scaler.unscale_(opt)` 뒤에 clip한다 |
| 처음 수십 step 동안 loss가 그대로이다 | `init_scale`이 커서 step이 건너뛰어진다 | `scaler.get_scale()`을 로그로 남긴다. 몇 step 뒤 자리 잡으면 정상이다 |
| scale이 계속 줄어 1 아래로 내려간다 | scale과 무관하게 forward나 loss에서 이미 inf·nan이 났을 가능성이 크다 | [NaN loss 추적 글]({% post_url 2026-09-25-pytorch-nan-loss-debugging %})의 방법으로 첫 nan 위치를 찾는다 |
| `BCELoss`에서 `unsafe to autocast` 오류 | `binary_cross_entropy`는 autocast에서 금지 | sigmoid를 빼고 `BCEWithLogitsLoss`를 쓴다 |
| 커스텀 연산에서 FP16·FP32가 섞여 오류 | 목록에 없는 연산은 입력 dtype을 따른다 | `torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)`나 안쪽 `autocast(enabled=False)` + `.float()` |
| `torch.cuda.amp.GradScaler` 경고 | 2.11에서 옛 API는 폐기 예정 | `torch.amp.GradScaler("cuda")`, `torch.autocast("cuda")` |

`exp7_misc.py`에서 옛 API를 부르면 다음 경고가 나온다.

```text
경고: `torch.cuda.amp.GradScaler(args...)` is deprecated. Please use `torch.amp.GradScaler('cuda', args...)` instead.
경고: `torch.cuda.amp.autocast(args...)` is deprecated. Please use `torch.amp.autocast('cuda', args...)` instead.
```

그 밖에 확인할 것을 모으면 다음과 같다.

- autocast는 forward와 loss 계산만 감싼다. `backward()`는 구간 밖에서 부른다. backward 연산은 forward에서 정한 dtype을 그대로 따른다.
- 모델이나 입력에 직접 `.half()`를 부르지 않는다. autocast는 FP32 파라미터를 전제로 하고, 캐스트 캐시도 FP32 leaf 텐서만 대상으로 한다.
- 레이어마다 autocast를 따로 열지 않는다. 가장 바깥 구간이 끝날 때마다 캐스트 캐시가 비워진다.
- 체크포인트에는 `scaler.state_dict()`도 저장한다. scale과 growth tracker가 들어 있어서, 빼면 재개 직후 다시 큰 scale부터 맞춰 간다.
- 건너뛴 step 비율을 로그로 남긴다. 처음 몇 step 뒤에도 자주 건너뛴다면 scale 문제보다 수치 불안정을 먼저 의심한다.

## 9. 정리

- autocast는 TLS의 dispatcher 키 하나를 켜는 장치이다. `AutocastCUDA` 커널이 연산별 정책(`lower_precision_fp`·`fp32`·`fp32_set_opt_dtype`·`fp32_append_dtype`·`promote`)대로 입력을 캐스트하고, 목록에 없는 연산은 fallthrough로 통과시킨다.
- 캐스트 캐시는 FP32 leaf 파라미터의 FP16 사본을 가장 바깥 autocast 구간 동안 보관한다. 실험에서 Linear 4번 호출의 캐스트가 12회에서 6회로 줄었다.
- FP16 backward는 $$2^{-24}$$보다 작은 gradient를 0으로 만든다. 학습 후반 MLP에서 89%가 0이 되었고, loss에 $$2^{16}$$을 곱하자 0이 사라졌다. $$2^{24}$$부터는 전부 inf·nan이 되었다.
- GradScaler는 scale을 GPU 텐서로 둔다. overflow가 나면 step을 건너뛰고 scale을 절반으로 줄이며, `growth_interval` 동안 문제가 없으면 2배로 키운다. clipping은 `unscale_` 뒤에 한다.
- BF16은 지수 범위가 FP32와 같아 GradScaler가 필요 없다. RTX 3060에서 BF16은 Transformer에서 FP16과 같은 속도(2.4배)였고 ResNet-50에서는 FP16보다 8% 느렸다. 메모리 절감은 두 형식이 같았다.

다음 글 [FP16 vs BF16 vs FP8]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})은 형식 자체의 비트 배치와 정밀도·범위의 교환을 다룬다. AMP 학습에서 nan이 났을 때 첫 발생 위치를 찾는 방법은 [Loss가 NaN이 되는 원인 추적]({% post_url 2026-09-25-pytorch-nan-loss-debugging %})에서 이어진다.

## 참고 자료

- PyTorch 문서, Automatic Mixed Precision package - torch.amp: <https://docs.pytorch.org/docs/stable/amp.html>
- PyTorch 문서, CUDA Automatic Mixed Precision examples: <https://docs.pytorch.org/docs/stable/notes/amp_examples.html>
- PyTorch 소스, `torch/amp/grad_scaler.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/amp/grad_scaler.py>
- PyTorch 소스, `torch/amp/autocast_mode.py`: <https://github.com/pytorch/pytorch/blob/v2.11.0/torch/amp/autocast_mode.py>
- PyTorch 소스, `aten/src/ATen/autocast_mode.h`: <https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/autocast_mode.h>
- PyTorch 소스, `aten/src/ATen/autocast_mode.cpp`: <https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/autocast_mode.cpp>
- PyTorch 소스, `aten/src/ATen/native/cuda/AmpKernels.cu`: <https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/AmpKernels.cu>
- Micikevicius et al., Mixed Precision Training, ICLR 2018: <https://arxiv.org/abs/1710.03740>
- Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training, 2019: <https://arxiv.org/abs/1905.12322>
