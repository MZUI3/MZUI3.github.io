---
title: "[PyTorch] FP16, BF16, FP8 비교: 수치 범위와 학습 안정성"
date: 2026-01-19 23:25:00 +0900
last_modified_at: 2026-11-12 23:59:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, mixed-precision, fp16, bfloat16, fp8, tf32, numerical-stability, torchao]
description: "FP16·BF16·FP8의 비트 구성이 범위와 정밀도를 어떻게 나누는지 torch.finfo와 수치 실험으로 확인한다. TF32·FP16·BF16 행렬곱의 속도와 오차를 RTX 3060에서 재고, FP8 스케일링과 BF16 가중치 업데이트가 사라지는 문제를 실험으로 보인다."
math: true
---

> - **먼저 읽을 글**: [AMP 내부 동작: autocast와 GradScaler]({% post_url 2026-01-13-pytorch-amp-gradscaler %})
> - **다루는 API**: `torch.finfo`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch.backends.cuda.matmul.allow_tf32`, `torch.set_float32_matmul_precision`, `torch._scaled_mm`, `torch.autocast`
{: .prompt-tip }

> 메모리를 아끼려고 모델을 `model.half()`로 바꾸고 Adam으로 학습을 돌렸더니 첫 스텝부터 loss가 `nan`이다. `model.bfloat16()`으로 바꾸니 NaN은 사라졌지만, 같은 학습률의 FP32 학습은 loss가 계속 내려가는데 BF16 학습은 일찍부터 거의 내려가지 않는다. 두 형식 모두 16비트인데 실패하는 방식이 다르다.

FP16과 BF16은 둘 다 16비트이다. 차이는 16비트를 지수(exponent)와 가수(mantissa)에 어떻게 나눴느냐에 있다. FP16은 가수에 더 주고 BF16은 지수에 더 준다. 그래서 FP16은 범위가 좁아 넘치거나(overflow) 0으로 사라지고(underflow), BF16은 범위가 FP32만큼 넓지만 정밀도가 거칠어 작은 덧셈이 사라진다. FP8은 8비트를 다시 두 방식(E4M3, E5M2)으로 나누고, 모자란 범위를 텐서별 스케일로 메운다.

이 글은 비트 구성부터 시작해 `torch.finfo`로 각 형식의 범위와 정밀도를 확인한다. 이어서 overflow·underflow·누적 합·softmax를 직접 재현하고, RTX 3060에서 TF32·FP16·BF16 행렬곱의 속도와 오차를 잰다. 이 GPU에는 FP8 텐서 코어가 없어서 FP8은 dtype 변환과 스케일링의 정밀도만 실험하고 속도는 공식 수치를 인용한다. 마지막으로 BF16 가중치에서 작은 업데이트가 사라지는 문제와 FP32 master weight를 학습 실험으로 보인다. autocast와 GradScaler의 구현은 [AMP 글]({% post_url 2026-01-13-pytorch-amp-gradscaler %})에서 다루고, 여기서는 그 밑에 있는 수치 형식을 다룬다.

## 1. 비트 구성: 지수는 범위, 가수는 정밀도

IEEE 754 방식의 부동소수점 수는 부호 비트 $$s$$, 지수 비트 $$e$$개, 가수 비트 $$m$$개로 이루어진다. normal 수의 값은 다음과 같다.

$$
x = (-1)^s \cdot 2^{E - \text{bias}} \cdot \left(1 + \frac{M}{2^m}\right), \quad \text{bias} = 2^{e-1} - 1
$$

지수 비트 수는 표현할 수 있는 크기의 범위(dynamic range)를 정한다. 가수 비트 수는 같은 지수 구간 안에서 얼마나 촘촘히 수를 나눌지, 즉 정밀도를 정한다. 1 바로 다음 수와 1의 간격이 machine epsilon이고 $$\epsilon = 2^{-m}$$이다. 상대 반올림 오차는 최대 $$\epsilon/2$$이다.

![부동소수점 형식별 비트 구성](/assets/img/posts/fp16-bf16-fp8-precision/bit-layout.webp)
_그림 1. 형식별 부호·지수·가수 비트 수이다. BF16은 FP32의 지수 8비트를 그대로 두고 가수를 7비트로 줄였고, FP16은 지수를 5비트로 줄인 대신 가수 10비트를 남겼다. (출처: 직접 작성)_

그림 1에서 읽을 수 있는 관계는 세 가지이다.

- **BF16**(bfloat16)은 FP32의 위쪽 16비트와 같다. 지수가 같으므로 범위가 FP32와 거의 같고, FP32에서 BF16으로 바꾸는 것은 가수 아래 16비트를 반올림해 버리는 일이다.
- **TF32**(TensorFloat-32)는 메모리에 저장하는 형식이 아니다. Ampere 이후 텐서 코어가 FP32 행렬곱 입력을 지수 8비트·가수 10비트로 줄여 곱하는 내부 형식이다. 텐서의 dtype은 여전히 `torch.float32`이다.
- FP8 E5M2는 FP16과 지수 비트가 같다. FP8 논문은 E5M2를 "가수 비트가 적은 IEEE half precision"으로 볼 수 있다고 적는다. E4M3는 지수를 하나 줄이고 가수를 하나 늘린 형식이다.

## 2. torch.finfo로 본 범위와 정밀도

`torch.finfo(dtype)`는 부동소수점 dtype의 `max`, `tiny`(가장 작은 normal 수, `smallest_normal`과 같다), `eps`, `bits`를 돌려준다. 가장 작은 subnormal 수는 `smallest_normal * eps`로 계산했다. 같은 값이 dtype마다 어떤 비트로 저장되는지도 `Tensor.view`를 써서 정수로 바꿔 출력했다.

```python
dtypes = [torch.float32, torch.float16, torch.bfloat16,
          torch.float8_e4m3fn, torch.float8_e5m2]
for dt in dtypes:
    fi = torch.finfo(dt)
    print(f"{str(dt):<22}{fi.bits:>5}{fi.max:>14.6g}{fi.tiny:>15.6g}"
          f"{fi.smallest_normal * fi.eps:>15.6g}{fi.eps:>12.6g}")

def bits(x, dt):  # dt로 바꾼 값의 비트 패턴과, 다시 fp32로 읽은 값
    t = torch.tensor([x], dtype=torch.float32).to(dt)
    ib = {32: torch.int32, 16: torch.int16, 8: torch.uint8}[torch.finfo(dt).bits]
    n = torch.finfo(dt).bits
    v = t.view(ib).item() & ((1 << n) - 1)
    return format(v, f"0{n}b"), t.float().item()
# (출력 머리글·반복문 일부 생략)
```

```text
dtype                  bits           max   tiny(normal)   smallest_sub         eps
torch.float32            32   3.40282e+38    1.17549e-38     1.4013e-45 1.19209e-07
torch.float16            16         65504    6.10352e-05    5.96046e-08 0.000976562
torch.bfloat16           16   3.38953e+38    1.17549e-38    9.18355e-41   0.0078125
torch.float8_e4m3fn       8           448       0.015625     0.00195312       0.125
torch.float8_e5m2         8         57344    6.10352e-05    1.52588e-05        0.25

3.14159     torch.float32           01000000010010010000111111011011  -> 3.1415927
3.14159     torch.float16                           0100001001001000  -> 3.140625
3.14159     torch.bfloat16                          0100000001001001  -> 3.140625
3.14159     torch.float8_e4m3fn                             01000101  -> 3.25
3.14159     torch.float8_e5m2                               01000010  -> 3
1000        torch.float32           01000100011110100000000000000000  -> 1000
1000        torch.float16                           0110001111010000  -> 1000
1000        torch.bfloat16                          0100010001111010  -> 1000
1000        torch.float8_e4m3fn                             01111111  -> nan
1000        torch.float8_e5m2                               01100100  -> 1024
```

FP32의 π 비트열 앞 16비트 `0100000001001001`이 BF16 비트열과 같다. BF16이 FP32의 위쪽 절반이라는 그림 1의 설명이 비트 수준에서 맞다. 1000을 E4M3로 바꾸면 NaN이 된다. E4M3의 최대값이 448이고 이 형식에는 inf가 없기 때문이다(5장에서 다시 본다).

| 형식 | 지수/가수 | max | 가장 작은 normal | eps | 10진 유효 숫자(약) |
|---|---|---|---|---|---|
| FP32 | 8/23 | 3.4e38 | 1.2e-38 | 1.2e-7 | 7자리 |
| TF32 | 8/10 | (FP32와 같음) | (FP32와 같음) | 9.8e-4 | 3자리 |
| FP16 | 5/10 | **65504** | 6.1e-5 | 9.8e-4 | 3자리 |
| BF16 | 8/7 | 3.4e38 | 1.2e-38 | **7.8e-3** | 2자리 |
| FP8 E4M3 | 4/3 | 448 | 1.6e-2 | 0.125 | 1자리 |
| FP8 E5M2 | 5/2 | 57344 | 6.1e-5 | 0.25 | 1자리 미만 |

_표 1. `torch.finfo` 출력을 정리했다. TF32 행은 dtype이 없어서 지수·가수 비트 수로 계산했다._

![형식별 표현 범위](/assets/img/posts/fp16-bf16-fp8-precision/dynamic-range.webp)
_그림 2. 형식별로 표현할 수 있는 크기를 log10 축에 그렸다. 회색은 subnormal, 파랑은 normal 구간이다. 노란 띠는 작은 기울기가 놓일 수 있는 영역의 예시이다. (출처: 직접 작성)_

그림 2에서 FP16 막대는 1e-8 근처에서 끝난다. 그보다 작은 기울기는 FP16에서 0이 된다. AMP가 FP16에 loss scaling을 붙이는 이유가 여기에 있다. loss에 큰 수를 곱해 기울기 분포 전체를 오른쪽으로 옮기면, 위쪽 65504 아래에 여유가 있는 한 아래쪽이 잘리지 않는다. BF16 막대는 FP32와 거의 같은 길이라서 옮길 필요가 없다. 대신 BF16의 eps는 FP16의 8배이다.

## 3. 직접 확인: overflow, underflow, 누적 오차, softmax

같은 연산을 FP32·FP16·BF16 GPU 텐서로 실행했다. 실험 파일은 `exp2_numerics.py`이다.

### 3.1 overflow와 underflow

```python
x = torch.tensor([300.0, 70000.0, 1e5], device=dev)
for dt in [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]:
    print(f"{name[dt]:>5}", x.to(dt).float().tolist())
a = torch.tensor([200.0], device=dev)
for dt in [torch.float16, torch.bfloat16]:
    print(f"{name[dt]:>5} 200*200*2 =", (a.to(dt) * a.to(dt) * 2).item())

y = torch.tensor([1e-4, 1e-6, 1e-8, 1e-30], device=dev)
for dt in [torch.float16, torch.bfloat16]:
    print(f"{name[dt]:>5}", [f"{v:.4g}" for v in y.to(dt).float().tolist()])
```

```text
== (a) overflow: 큰 값 ==
 fp16 [300.0, inf, inf]
 bf16 [300.0, 70144.0, 99840.0]
 e4m3 [288.0, nan, nan]
 e5m2 [320.0, inf, inf]
 fp16 200*200*2 = inf
 bf16 200*200*2 = 79872.0

== (b) underflow: 작은 값 ==
 fp16 ['0.0001', '1.013e-06', '0', '0']
 bf16 ['0.0001001', '9.984e-07', '1.001e-08', '9.984e-31']
```

FP16은 200×200×2 = 80000에서 이미 inf이다. 활성값 200은 흔하지 않지만 내적이나 분산 계산처럼 제곱이 들어가는 중간값은 쉽게 65504를 넘는다. BF16은 80000을 79872로 저장한다. 넘치지는 않지만 65536~131072 구간의 간격이 512라서 값이 512 단위로 반올림된다. 70000이 70144가 된 것도 같은 이유이다.

아래쪽에서는 FP16이 1e-6을 1.013e-6으로 저장한다. 이 값은 subnormal 구간이라 유효 비트가 줄어 상대 오차가 1.3%이다. 1e-8은 FP16의 가장 작은 subnormal 5.96e-8보다 작아서 0이 된다. BF16은 1e-30까지 유효 숫자 2~3자리로 남긴다.

### 3.2 누적 합: 0.01을 1만 번 더하기

정답이 100인 합을 두 방식으로 계산했다. 하나는 Python 반복문에서 `acc = acc + step`으로 한 번씩 더해 매번 해당 dtype으로 반올림하는 방식이다. 다른 하나는 `torch.sum` 한 번이다.

```python
for dt in [torch.float32, torch.float16, torch.bfloat16]:
    acc = torch.zeros((), dtype=dt, device=dev)
    step = torch.tensor(0.01, dtype=dt, device=dev)
    for _ in range(10_000):
        acc = acc + step  # 매번 dt로 반올림되는 순차 누적
    vec = torch.full((10_000,), 0.01, dtype=dt, device=dev)
    print(f"{name[dt]:>5} 순차 누적={acc.item():<10.6g} torch.sum={vec.sum().item():<10.6g}"
          f" sum(dtype=fp32)={vec.sum(dtype=torch.float32).item():.6g}")
```

```text
== (c) 누적 합: 0.01을 1e4번 더하기 (정답 100) ==
 fp32 순차 누적=100.003    torch.sum=100        sum(dtype=fp32)=100
 fp16 순차 누적=32         torch.sum=100        sum(dtype=fp32)=100.021
 bf16 순차 누적=4          torch.sum=100        sum(dtype=fp32)=100.098
```

FP16 순차 누적은 32에서, BF16은 4에서 멈췄다. 이유는 같다. 값 $$a$$ 근처의 수 간격은 $$a \cdot \epsilon$$ 정도이다. 더하는 값이 간격의 절반보다 작으면 반올림 결과가 원래 값으로 돌아간다. FP16에서 32 근처 간격은 $$32 \times 2^{-10} = 0.03125$$이고, 절반 0.0156이 0.01보다 크다. BF16에서는 4 근처 간격이 $$4 \times 2^{-7} = 0.03125$$로 같은 상황이 4에서 생긴다. BF16은 FP16보다 3비트 적으므로 8배 작은 값에서 멈춘다.

`torch.sum`은 FP16·BF16 입력에서도 100을 냈다. PyTorch의 CUDA reduction은 누적을 accumulate type으로 하기 때문이다. `aten/src/ATen/AccumulateType.h`에 `CUDA_ACC_TYPE(Half, float)`, `CUDA_ACC_TYPE(BFloat16, float)`가 정의되어 있어 Half·BFloat16의 누적 타입은 float이다. 결과만 마지막에 원래 dtype으로 반올림한다. `sum(dtype=torch.float32)`가 100.021, 100.098을 낸 것은 누적 오차가 아니라 입력 반올림 오차 때문이다. 입력 0.01 자체가 FP16에서 0.0100021, BF16에서 0.0100098로 저장된다.

이 결과는 학습 코드에도 그대로 적용된다. 행렬곱·합 커널은 내부에서 FP32로 누적하지만, Python 쪽에서 저정밀도 텐서에 값을 계속 더하는 코드(running loss 합계, EMA 가중치, 기울기 누적 버퍼)는 이 보호를 받지 못한다. 6장의 가중치 업데이트도 같은 구조이다.

### 3.3 1에 작은 값 더하기

```text
== (d) 1 + 작은 값: eps 아래는 사라진다 ==
 fp32 [1.0099999904632568, 1.0010000467300415, 1.000100016593933]
 fp16 [1.009765625, 1.0009765625, 1.0]
 bf16 [1.0078125, 1.0, 1.0]
```

BF16에서 1 + 0.001은 1이다. BF16의 eps가 0.0078이므로 1 근처에서 0.0039보다 작은 증가는 사라진다. 크기가 1 정도인 가중치에 학습률 1e-3 크기의 업데이트를 BF16으로 더하면 이렇게 된다.

### 3.4 softmax와 큰 logit

```python
logits = torch.tensor([10.0, 11.0, 12.0], device=dev)
def naive_softmax(z):
    e = torch.exp(z)
    return e / e.sum()
for dt in [torch.float32, torch.float16, torch.bfloat16]:
    z = logits.to(dt)
    print(f"{name[dt]:>5} exp={torch.exp(z).tolist()}")
    print(f"      naive={naive_softmax(z).tolist()}")
    print(f"      torch.softmax={torch.softmax(z, dim=0).tolist()}")
```

```text
== (e) softmax: 큰 logit ==
 fp32 exp=[22026.466796875, 59874.14453125, 162754.796875]
      naive=[0.09003057330846786, 0.2447284758090973, 0.6652409434318542]
      torch.softmax=[0.09003056585788727, 0.2447284758090973, 0.6652408838272095]
 fp16 exp=[22032.0, 59872.0, inf]
      naive=[0.0, 0.0, nan]
      torch.softmax=[0.09002685546875, 0.2447509765625, 0.6650390625]
 bf16 exp=[22016.0, 59904.0, 162816.0]
      naive=[0.08984375, 0.2451171875, 0.6640625]
      torch.softmax=[0.08984375, 0.2451171875, 0.6640625]
```

$$e^{12} \approx 162755$$는 FP16 최대값을 넘는다. 직접 짠 softmax는 FP16에서 분모가 inf가 되어 `[0, 0, nan]`을 낸다. `torch.softmax`는 최대값을 빼고 지수를 계산하므로($$\text{softmax}(z) = \text{softmax}(z - \max z)$$) 같은 입력에서 정상 값을 낸다. logit 12는 작은 값이다. attention score를 직접 계산하는 코드에서 scale을 빠뜨리거나 마스크를 -1e9 같은 FP16 밖의 값으로 채우면 같은 문제가 난다. BF16은 넘치지 않지만 확률이 유효 숫자 2~3자리로만 맞는다(0.6652 대신 0.6641).

## 4. TF32: FP32 텐서를 그대로 두고 행렬곱만 빠르게

Ampere 이후 GPU의 텐서 코어는 FP32 입력을 TF32로 줄여 곱하고 FP32로 누적할 수 있다. PyTorch에서 이를 켜는 설정은 두 가지이다.

- `torch.backends.cuda.matmul.allow_tf32 = True`: cuBLAS 행렬곱에 TF32를 허용한다. PyTorch 2.11 기본값은 `False`이다.
- `torch.set_float32_matmul_precision("high")`: `"highest"`(기본), `"high"`, `"medium"` 세 단계로 FP32 행렬곱의 내부 정밀도를 정한다. `torch/__init__.py`의 docstring은 `"high"`를 "TF32 또는 FP32를 bfloat16 두 개의 합으로 나타내는 알고리즘", `"medium"`을 "bfloat16 내부 계산"으로 설명한다.

cuDNN 합성곱은 따로 `torch.backends.cudnn.allow_tf32`로 정하고 기본값이 `True`이다. 이 환경에서 기본값을 출력하면 다음과 같다.

```text
False True highest
```

(`torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`, `torch.get_float32_matmul_precision()` 순서이다.)

4096×4096 행렬곱을 네 가지 설정으로 재고, FP64로 계산한 값 대비 상대 오차(Frobenius norm 기준)를 구했다. 시간은 다른 GPU 작업이 없는 상태에서 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=2.0)`으로 재고 중앙값을 썼다. 입력은 표준정규분포이다.

```python
N = 4096
a32 = torch.randn(N, N, device=dev)
b32 = torch.randn(N, N, device=dev)
ref = (a32.double() @ b32.double())  # FP64 기준값

def rel_err(c):
    return ((c.double() - ref).norm() / ref.norm()).item()

def bench(fn):
    t = Timer("fn()", globals={"fn": fn}).blocked_autorange(min_run_time=2.0)
    return t.median

torch.backends.cuda.matmul.allow_tf32 = False      # fp32 (tf32 off)
# ... 측정 ...
torch.set_float32_matmul_precision("high")         # fp32 (tf32 on)
print("allow_tf32 after set_float32_matmul_precision('high'):",
      torch.backends.cuda.matmul.allow_tf32)
# ... 측정 후 "highest"로 되돌리고 fp16, bf16 입력으로 측정 ...

# 입력 반올림 오차만 따로: fp16/bf16로 바꾼 입력을 fp64로 곱한 값
for dt, nm in [(torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
    c = a32.to(dt).double() @ b32.to(dt).double()
    print(f"{nm} 입력 반올림만의 rel_err: {rel_err(c):.3e}")
```

```text
allow_tf32 after set_float32_matmul_precision('high'): True
case                     ms   TFLOPS   rel_err vs fp64
fp32 (tf32 off)       19.18     7.16         5.744e-07
fp32 (tf32 on)        11.15    12.33         2.941e-04
fp16                   5.57    24.68         3.598e-04
bf16                   5.62    24.47         2.879e-03
fp16 입력 반올림만의 rel_err: 2.938e-04
bf16 입력 반올림만의 rel_err: 2.350e-03
```

| 설정 | 시간(ms) | TFLOPS | FP32 대비 속도 | FP64 대비 상대 오차 |
|---|---|---|---|---|
| FP32 (TF32 끔) | 19.18 | 7.16 | 1.00× | **5.7e-7** |
| FP32 (TF32 켬) | 11.15 | 12.33 | 1.72× | 2.9e-4 |
| FP16 | **5.57** | **24.68** | **3.44×** | 3.6e-4 |
| BF16 | 5.62 | 24.47 | 3.41× | 2.9e-3 |

_표 2. RTX 3060, 4096×4096 행렬곱, `blocked_autorange` 중앙값. 오차는 FP64 결과 대비 상대 Frobenius 오차이다._

세 가지를 읽을 수 있다.

1. `set_float32_matmul_precision("high")`를 부르면 `allow_tf32`가 `True`로 바뀐다. 두 설정은 같은 cuBLAS 플래그를 본다.
2. TF32는 텐서 dtype을 바꾸지 않고 1.72배 빨라졌다. 오차 2.9e-4는 FP16 입력 반올림만의 오차 2.94e-4와 거의 같다. TF32와 FP16의 가수가 모두 10비트이기 때문이다. 이 GPU에서 TF32는 FP16·BF16 텐서 코어 속도의 절반 정도이다.
3. FP16과 BF16은 속도가 같고, 오차는 BF16이 8배 크다. 오차 대부분은 입력을 16비트로 바꿀 때 생긴다(FP16 3.6e-4 중 2.9e-4, BF16 2.9e-3 중 2.35e-3). 곱셈·누적은 FP32로 하므로 더해지는 오차가 작다. 가수 3비트 차이가 오차 8배($$2^3$$)로 그대로 나타난다.

TF32는 FP32 학습 코드를 한 줄로 빠르게 하지만, 행렬곱 결과가 FP32와 소수점 넷째 자리에서 달라진다. 수치 검증 테스트나 두 구현의 결과 비교에서는 끄고 비교한다. cuDNN은 TF32가 기본으로 켜져 있으므로 합성곱 결과 비교에서 오차가 1e-3 수준으로 보이면 TF32를 먼저 의심한다.

## 5. FP8: 8비트에 두 형식과 스케일

### 5.1 두 형식과 특수값

FP8 형식은 Micikevicius et al. (2022)의 "FP8 Formats for Deep Learning"이 정리했다. 논문 표 1에 따르면 E4M3의 최대 normal 값은 $$1.75 \times 2^8 = 448$$, E5M2는 $$1.75 \times 2^{15} = 57344$$이다. E4M3는 inf를 표현하지 않고 NaN 비트 패턴도 하나만 남겨, 그 자리를 256~448의 normal 값 7개로 쓴다. 논문은 이 변경이 없었다면 최대값이 240이었을 것이라고 적는다. PyTorch dtype 이름의 `fn`이 이 "finite, NaN 하나" 변형을 뜻한다. E5M2는 IEEE 754 규칙대로 inf가 있다.

논문은 E4M3를 가중치와 활성값에, E5M2를 기울기에 쓰도록 권한다. 기울기는 값의 범위가 넓어 지수 비트가 더 필요하고, forward 텐서는 범위가 좁은 대신 정밀도가 더 필요하다는 판단이다. 논문은 두 형식이 모두 필요한 네트워크도 있다고 적는다.

overflow 동작은 다음과 같다.

```python
print(torch.tensor([447.0, 449.0, 480.0, 1000.0], device=dev).to(E4).float().tolist())
print(torch.tensor([57344.0, 61000.0, 1e5], device=dev).to(E5).float().tolist())
```

```text
== (d) 포화 없이 넘치면: e4m3fn은 inf가 없어 NaN ==
[448.0, 448.0, nan, nan]
[57344.0, 57344.0, inf]
```

449는 가장 가까운 448로 반올림된다. 480은 448과 그다음 자리(480)의 중간값 464보다 커서 범위 밖으로 반올림되고 NaN이 된다. PyTorch 2.11의 `.to(torch.float8_e4m3fn)`은 포화(saturation)하지 않는다. FP8 논문은 스케일을 정한 뒤 넘치는 값은 최대값으로 포화시키는 방식을 설명하므로, FP8 변환 코드는 변환 전에 `clamp`를 넣어 포화를 직접 구현한다.

### 5.2 스케일 없이 바꾸면 기울기가 사라진다

활성값을 흉내 낸 표준편차 1인 텐서와, 표준편차 1e-4에 드문 이상치(4096개마다 하나, 100배)를 넣어 기울기를 흉내 낸 텐서를 만들었다. 둘을 FP8로 바꾼 뒤 상대 오차와 0이 된 원소 비율을 쟀다. 원소는 각각 $$2^{20}$$개이다.

```python
act = torch.randn(1 << 20, device=dev)
grad = torch.randn(1 << 20, device=dev) * 1e-4
grad[::4096] *= 100  # 드문 이상치

def quant(x, dt):  # 텐서별 스케일(current scaling)
    amax = x.abs().max()
    scale = torch.finfo(dt).max / amax
    xq = (x * scale).to(dt)          # 저장되는 fp8 값
    return xq, scale
# (a) x.to(dt) 그대로, (b) quant 후 xq.float() / scale 로 복원해 비교
```

```text
== (a) 스케일 없이 그대로 캐스팅 ==
 act torch.float8_e4m3fn  rel_err=2.648e-02 zero=0.001
 act torch.float8_e5m2    rel_err=5.278e-02 zero=0.000
grad torch.float8_e4m3fn  rel_err=5.369e-01 zero=1.000
grad torch.float8_e5m2    rel_err=5.617e-02 zero=0.061

== (b) 텐서별 스케일(current scaling): scale = fp8_max / amax ==
 act torch.float8_e4m3fn  scale=93.57      rel_err=2.645e-02 zero=0.000
 act torch.float8_e5m2    scale=1.198e+04  rel_err=5.264e-02 zero=0.000
grad torch.float8_e4m3fn  scale=1.608e+04  rel_err=2.624e-02 zero=0.000
grad torch.float8_e5m2    scale=2.058e+06  rel_err=5.400e-02 zero=0.000
```

스케일 없이 E4M3로 바꾼 기울기는 거의 모든 원소가 0이 되었다(출력의 `zero=1.000`은 이상치 256개만 남은 값을 반올림한 것이다). E4M3의 가장 작은 subnormal이 0.00195이므로 1e-4 크기 값은 남지 않는다. 범위가 넓은 E5M2는 6.1%만 0이 되었다.

텐서별로 `scale = fp8_max / amax`를 곱해 최대값을 형식의 최대값에 맞추면 두 형식 모두 0이 되는 원소가 없고, 오차는 형식의 가수 비트 수로만 정해진다. E4M3는 2.6e-2, E5M2는 5.3e-2로 가수 1비트 차이만큼 약 2배이다. 스케일을 쓰면 기울기에도 E4M3의 정밀도가 더 낫다는 결과이다. 실제 기울기는 텐서 하나 안에서도 범위가 이 실험보다 넓을 수 있으므로, 논문이 기울기에 E5M2를 권하는 판단과 충돌하지는 않는다. torchao의 float8 학습 레시피에 `rowwise_with_gw_hp`처럼 기울기 일부를 높은 정밀도로 두는 선택지가 있는 것도 같은 이유로 보인다.

스케일은 FP16의 loss scaling과 같은 일을 한다. 차이는 범위이다. FP16은 범위가 넓어 loss 하나에 곱하는 전역 스케일로 충분했다. FP8은 범위가 좁아 텐서마다(또는 행마다) 스케일을 따로 둔다. FP8 논문도 FP8의 범위가 모든 텐서의 중요한 값을 한꺼번에 담기에는 부족해 일부 네트워크는 텐서별 스케일이 필요하다고 적는다.

### 5.3 delayed scaling과 current scaling

위의 `quant`는 현재 텐서의 amax를 구한 뒤 스케일을 정한다. 이 방식을 current(dynamic) scaling이라 한다. amax를 구하려면 텐서 전체를 한 번 더 읽어야 한다. delayed scaling은 지난 몇 스텝의 amax 기록(amax history)으로 이번 스텝의 스케일을 미리 정하고 이번 amax는 기록에만 추가한다. Transformer Engine README는 라이브러리가 스케일 계수와 amax 기록을 관리한다고 적는다. 읽기 한 번을 아끼는 대신, amax가 갑자기 커진 스텝에서는 일부 값이 넘친다.

amax가 매 스텝 커지는 텐서로 이를 흉내 냈다. 기록 길이는 16, 스케일은 기록의 최대값으로 정하고 넘친 값은 포화시켰다.

```python
hist, H, fmax = [], 16, torch.finfo(E4).max
for step in range(8):
    x = torch.randn(1 << 16, device=dev) * (1.0 + 0.5 * step)
    if step == 6:
        x[0] = 40.0  # 갑자기 튀는 값
    amax_now = x.abs().max().item()
    amax_used = max(hist[-H:]) if hist else amax_now
    scale = fmax / amax_used
    y = (x * scale)
    sat = (y.abs() > fmax).float().mean().item()
    xq = y.clamp(-fmax, fmax).to(E4).float() / scale  # 넘치면 포화(saturate)
    print(f"step {step}: amax_now={amax_now:6.2f} amax_used={amax_used:6.2f} "
          f"saturated={sat:.2e} rel_err={rel_err(x, xq):.3e}")
    hist.append(amax_now)
```

```text
== (c) delayed scaling: 지난 amax 기록으로 scale을 정할 때 ==
step 0: amax_now=  4.39 amax_used=  4.39 saturated=0.00e+00 rel_err=2.654e-02
step 1: amax_now=  7.39 amax_used=  4.39 saturated=3.54e-03 rel_err=3.530e-02
step 2: amax_now=  8.46 amax_used=  7.39 saturated=1.22e-04 rel_err=2.695e-02
step 3: amax_now= 11.85 amax_used=  8.46 saturated=9.00e-04 rel_err=2.838e-02
step 4: amax_now= 14.71 amax_used= 11.85 saturated=1.07e-04 rel_err=2.681e-02
step 5: amax_now= 14.78 amax_used= 14.71 saturated=4.58e-05 rel_err=2.643e-02
step 6: amax_now= 40.00 amax_used= 14.78 saturated=1.98e-04 rel_err=3.624e-02
step 7: amax_now= 21.02 amax_used= 40.00 saturated=0.00e+00 rel_err=2.657e-02
```

amax가 기록보다 크게 뛴 스텝(1, 3, 6)에서 원소의 0.02~0.35%가 포화되고 오차가 2.65e-2에서 최대 3.6e-2로 커졌다. 스텝 7은 지난 스텝의 튀는 값 40을 기록의 최대로 쓰므로 포화는 없지만, 실제 amax 21보다 큰 값으로 스케일을 정해 FP8 범위의 위쪽 절반을 쓰지 못한다. 이 실험에서는 오차 증가가 작다. 다만 학습 초기나 loss spike처럼 분포가 크게 바뀌는 구간에서는 차이가 커질 수 있다.

### 5.4 이 GPU에서 FP8 행렬곱

FP8 행렬곱은 `torch._scaled_mm`이 담당한다. 이름 앞의 밑줄대로 공개 API가 아닌 내부 연산이다. RTX 3060에서 부르면 다음과 같다.

```python
a = torch.randn(64, 64, device=dev).to(E4)
b = torch.randn(64, 64, device=dev).to(E4).t()
one = torch.tensor(1.0, device=dev)
out = torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
```

```text
device capability: (8, 6)
RuntimeError torch._scaled_mm is only supported on CUDA devices with compute capability >= 9.0 or 8.9, or ROCm MI300+
```

FP8 텐서 코어는 Ada(sm_89)와 Hopper(sm_90) 이후에 있다. 이 환경에서는 FP8 속도를 측정하지 못했다. 대신 정밀도만 흉내 냈다. 1024×1024 행렬을 텐서별 스케일로 FP8에 담았다가 FP32로 되돌려 곱하고, FP64 결과와 비교했다. 실제 FP8 커널도 입력은 FP8이고 누적은 더 높은 정밀도로 하므로, 오차의 대부분인 입력 반올림은 이 방법으로도 확인할 수 있다.

```text
== (f) FP8 흉내 matmul 정확도 (입력만 fp8로 반올림, 곱은 fp32) ==
bf16 x bf16  rel_err=2.347e-03
e4m3 x e4m3  rel_err=3.738e-02
e5m2 x e5m2  rel_err=7.429e-02
e4m3 x e5m2  rel_err=5.885e-02
```

E4M3 행렬곱의 오차 3.7e-2는 BF16의 16배이다. 가수가 4비트 적으므로 $$2^4 = 16$$배라는 계산과 맞는다. 오차가 이만큼 커도 FP8 학습이 되는 이유는 두 가지이다. 첫째, FP8로 하는 것은 Linear 층의 행렬곱뿐이고 가중치 원본·optimizer 상태·정규화·softmax는 높은 정밀도로 남긴다. 둘째, 행렬곱 결과는 FP32 누적 후 BF16으로 내보낸다. FP8 논문은 이런 구성으로 1750억 파라미터 언어 모델까지 16비트 학습과 같은 품질을 하이퍼파라미터 변경 없이 얻었다고 보고한다.

### 5.5 PyTorch에서 FP8 학습: torchao와 Transformer Engine

FP8 학습을 직접 짜려면 Linear forward·backward의 세 행렬곱(출력, 입력 기울기, 가중치 기울기)마다 스케일 계산·변환·`_scaled_mm`을 넣어야 한다. 이를 대신하는 라이브러리가 둘이다.

- **torchao**: `torchao.float8.convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name("tensorwise"))`가 `nn.Linear`를 FP8 Linear로 바꾼다. 레시피는 `tensorwise`(가장 빠름), `rowwise`, `rowwise_with_gw_hp`(가장 정확함) 세 가지이다. `torch.compile`, FSDP2와 함께 쓰도록 만들어졌다.
- **Transformer Engine**(NVIDIA): 자체 Linear·Transformer 층 모듈과 autocast 형태의 문맥, 정밀도 레시피 설정을 제공한다. README는 FP8 학습 대상 GPU로 Hopper·Ada·Blackwell·Rubin을 든다.

이 환경에는 둘 다 설치하지 않았다. FP8 커널이 없는 GPU에서는 속도 이득을 확인할 수 없기 때문이다. 공식 수치는 다음과 같다.

| 출처 | 조건 | BF16 대비 처리량 |
|---|---|---|
| torchao 학습 문서 | 8×H100, Llama3-8B, seq 8192, FSDP2, `torch.compile`, `tensorwise` + float8 all-gather | +25.0% |
| torchao 학습 문서 | 같은 조건, `rowwise` + bf16 all-gather | +10.1% |
| PyTorch 블로그(float8 + FSDP2) | H100 128~512장, seq 8K, 70B | +50% |
| PyTorch 블로그(float8 + FSDP2) | 같은 조건, 405B (TP4) | +52% |

_표 3. FP8 학습의 공식 처리량 수치이다. 이 환경에서 측정한 값이 아니다._

NVIDIA H100 SXM 제품 사양에는 텐서 코어 성능이 TF32 989, BF16 1,979, FP8 3,958 TFLOPS로 적혀 있다. 모두 sparsity를 쓴 값이다. 행렬곱만 보면 FP8이 BF16의 2배인데 모델 전체 처리량은 1.1~1.5배에 그친다. 스케일 계산·변환 비용과 FP8로 바꾸지 않는 연산(attention, 정규화, 통신)이 남기 때문이다. 블로그 표에서도 1.8B 18%, 8B 28%, 70B 50%로 모델이 클수록 이득이 커진다.

## 6. 학습 안정성: 작은 업데이트가 사라진다

### 6.1 같은 업데이트 1000번

3.3절의 1 + 0.001 = 1이 학습에서 어떻게 나타나는지 먼저 본다. 가중치 1.0에서 1e-4를 1000번 뺐다.

```python
for dt in (torch.float32, torch.bfloat16, torch.float16):
    w = torch.ones((), dtype=dt, device=dev)
    for _ in range(1000):
        w -= 1e-4
    print(f"{str(dt):<16} w={w.item():.6f} (정답 0.9)")
```

```text
torch.float32    w=0.899983 (정답 0.9)
torch.bfloat16   w=1.000000 (정답 0.9)
torch.float16    w=1.000000 (정답 0.9)
```

BF16과 FP16 모두 1.0에서 한 번도 움직이지 않았다. 1e-4는 1 근처 간격의 절반(FP16 0.00049, BF16 0.0039)보다 작기 때문이다. 업데이트 크기 자체는 FP16·BF16 범위 안의 평범한 수이다. 문제는 업데이트가 가중치에 비해 작다는 데 있다. loss scaling은 기울기를 크게 만들지만 `step` 전에 GradScaler가 스케일로 다시 나누어 업데이트 크기는 같으므로 이 문제를 풀지 못한다.

### 6.2 작은 MLP 학습: 네 가지 정밀도 설정

256 → 512 → 1 GELU MLP를 같은 구조의 teacher 출력에 회귀시키는 학습을 네 가지로 돌렸다. Adam으로 학습률 1e-4, 배치 512에서 3000 스텝을 학습했고 초기값과 배치 순서는 모두 같게 고정했다. 평가 loss는 25 스텝마다 고정된 2048개 샘플로 쟀다. 50 스텝마다 첫 층 가중치 중 `opt.step()` 전후로 값이 전혀 바뀌지 않은 원소의 비율도 쟀다.

- `fp32`: 모든 것을 FP32로
- `autocast_bf16`: 파라미터와 optimizer 상태는 FP32, forward 계산만 `torch.autocast(dtype=torch.bfloat16)`
- `pure_bf16`: `model.bfloat16()` 후 Adam. 파라미터·기울기·Adam 상태가 모두 BF16
- `pure_fp16`: `model.half()` 후 Adam, loss scaling 없음

```python
def run(mode, steps=3000, lr=1e-4, bs=512):
    m = make()  # 같은 seed로 만든 MLP
    if mode == "pure_bf16":
        m = m.to(torch.bfloat16)
    if mode == "pure_fp16":
        m = m.to(torch.float16)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for step in range(steps):
        x, y = ...  # 고정 seed로 뽑은 배치
        if mode == "autocast_bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(x)
            loss = ((out.float() - y) ** 2).mean()
        elif mode in ("pure_bf16", "pure_fp16"):
            loss = ((m(x.to(dt)).float() - y) ** 2).mean()
        else:
            loss = ((m(x) - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        w0 = m[0].weight.detach().clone()
        opt.step()
        if step % 50 == 0:  # 한 번도 안 바뀐 가중치 비율
            unchanged.append((m[0].weight.detach() == w0).float().mean().item())
        # 25 스텝마다 평가 loss 기록 (생략)
```

```text
fp32           loss@0=7.234e-02 loss@1000=7.361e-04 loss@end=2.563e-07  weight 그대로인 비율(평균)=0.000
autocast_bf16  loss@0=7.234e-02 loss@1000=7.364e-04 loss@end=8.265e-07  weight 그대로인 비율(평균)=0.000
pure_bf16      loss@0=7.373e-02 loss@1000=7.844e-03 loss@end=5.068e-03  weight 그대로인 비율(평균)=0.926
pure_fp16      loss@0=nan loss@1000=nan loss@end=nan  weight 그대로인 비율(평균)=0.000
```

`loss@0`은 첫 `opt.step()` 직후의 평가 loss이다. 결과를 표로 옮기면 다음과 같다.

| 설정 | 1000 스텝 loss | 3000 스텝 loss | 업데이트가 사라진 가중치 비율(평균) |
|---|---|---|---|
| FP32 | 7.4e-4 | **2.6e-7** | 0.000 |
| autocast BF16 | 7.4e-4 | 8.3e-7 | 0.000 |
| pure BF16 | 7.8e-3 | 5.1e-3 | 0.926 |
| pure FP16 | nan | nan | - |

_표 4. 256→512→1 MLP 회귀, Adam lr 1e-4, 배치 512, 3000 스텝, 같은 초기값·배치 순서. loss는 고정 2048개 샘플의 MSE이다._

![정밀도 설정별 학습 곡선](/assets/img/posts/fp16-bf16-fp8-precision/training-curves.webp)
_그림 3. 왼쪽은 평가 loss(log 축), 오른쪽은 `opt.step()` 전후로 값이 그대로인 첫 층 가중치 비율이다. pure BF16은 첫 스텝부터 절반, 250 스텝 뒤에는 90% 이상의 가중치가 업데이트되지 않는다. (출처: 직접 작성)_

autocast BF16은 1000 스텝까지 FP32와 같은 곡선을 따랐다. forward 행렬곱을 BF16으로 해도 가중치와 Adam 상태가 FP32이므로 업데이트가 모두 반영된다. 3000 스텝의 loss는 FP32의 약 3배(8.3e-7 대 2.6e-7)이다. loss가 1e-6 근처까지 내려가면 BF16 forward의 반올림 오차(상대 1e-3 수준)가 남은 오차와 비슷한 크기가 되기 때문으로 보인다.

pure BF16은 첫 스텝에서 이미 첫 층 가중치의 49.8%가 업데이트되지 않았고, 마지막에는 96.6%가 그대로였다. 첫 층 가중치는 `nn.Linear` 기본 초기화에 따라 ±1/16 = ±0.0625 범위의 균등분포이다. 크기가 $$2^{-5} = 0.03125$$ 이상인 가중치의 BF16 간격은 $$2^{-5} \times 2^{-7} = 2^{-12} \approx 2.4 \times 10^{-4}$$이고, 절반은 1.2e-4이다. Adam의 첫 업데이트는 크기가 학습률 1e-4와 거의 같으므로 이 가중치들은 움직이지 않는다. 균등분포에서 크기가 0.03125 이상인 원소가 정확히 절반이므로 49.8%와 맞는다. 학습이 진행되어 Adam의 업데이트가 작아질수록 사라지는 비율이 늘어나고, loss는 5.1e-3에서 거의 내려가지 않는다. NaN도 inf도 나지 않으므로 오류 없이 조용히 학습이 덜 되는 것이 이 실패의 특징이다.

pure FP16은 첫 스텝부터 NaN이었다. 원인을 따로 확인했다.

```python
m = make().to(torch.float16)
x, y = X[:512].half(), Y[:512]
loss = ((m(x).float() - y) ** 2).mean()
loss.backward()
gw = m[0].weight.grad
print("grad==0 비율:", (gw == 0).float().mean().item())
print("grad**2 == 0 비율(fp16):", ((gw * gw) == 0).float().mean().item())
print("eps 1e-8 in fp16:", torch.tensor(1e-8, dtype=torch.float16).item())
opt = torch.optim.Adam(m.parameters(), lr=1e-4)
opt.step()
print("step 뒤 weight NaN 비율:", m[0].weight.isnan().float().mean().item())
```

```text
== (c) pure_fp16 + Adam이 첫 스텝에 NaN이 되는 이유 ==
grad==0 비율: 0.0004119873046875
grad**2 == 0 비율(fp16): 0.4262237548828125
eps 1e-8 in fp16: 0.0
step 뒤 weight NaN 비율: 0.0042266845703125
```

기울기 자체가 0인 원소는 0.04%뿐이지만 기울기를 제곱하면 42.6%가 FP16 범위 아래로 내려가 0이 된다. Adam은 이 제곱의 이동 평균 $$v$$로 나누고, 분모의 eps 1e-8은 FP16에서 0이다. 분모가 0인 원소에서 분자도 0이면 0/0 = NaN, 분자가 0이 아니면 inf가 된다. 첫 스텝 뒤 첫 층 가중치의 0.42%가 NaN이 되었고, 다음 forward에서 NaN이 출력 전체로 퍼졌다. loss scaling만으로는 이 문제가 풀리지 않는다. GradScaler는 `step` 전에 기울기를 원래 크기로 되돌리기 때문이다. FP16 학습에서도 optimizer 상태는 FP32로 둔다.

### 6.3 FP32 master weight

두 실패의 해법은 같다. 파라미터의 원본(master weight)과 optimizer 상태를 FP32로 두고, forward·backward의 행렬곱에만 낮은 정밀도를 쓴다. Micikevicius et al. (2018)의 mixed precision 학습이 이 구성이고, `torch.autocast`는 파라미터를 FP32로 둔 채 연산 입력만 바꿔 같은 효과를 낸다. 대가는 메모리이다. FP32 master weight 4바이트, Adam 상태 8바이트에 BF16 사본까지 두면 파라미터 하나에 16바이트 정도가 든다. 이 메모리를 GPU 여러 장에 나누는 방법은 [ZeRO 글]({% post_url 2025-09-03-distributed-zero-stages %})에서 다룬다.

메모리가 모자라 꼭 BF16 가중치를 써야 한다면, 반올림으로 버려지는 부분을 보존하는 방법이 있다. Kahan summation으로 버린 오차를 따로 누적하거나, stochastic rounding으로 기대값이 맞게 반올림하는 방식이다. 두 방법 모두 PyTorch 기본 optimizer에는 들어 있지 않다(PyTorch 2.11 기준). 이 글에서는 실험하지 않았다.

## 7. 함정과 체크리스트

- **FP16 overflow**: 65504를 넘는 중간값(제곱합, 큰 logit의 `exp`, -1e9 마스크)은 inf가 된다. 마스크 값은 `torch.finfo(dtype).min`을 쓰고, softmax·layer norm은 PyTorch 내장 함수를 쓴다. autocast에는 이런 연산을 FP32로 돌리는 목록이 있다([AMP 글]({% post_url 2026-01-13-pytorch-amp-gradscaler %})).
- **FP16 underflow**: 6e-8보다 작은 기울기는 0이 된다. FP16 학습은 GradScaler 없이 하지 않는다. BF16은 범위가 FP32와 같아 loss scaling이 필요 없다.
- **BF16 정밀도**: 유효 숫자가 2~3자리이다. 가중치·optimizer 상태·누적 버퍼(EMA, running loss, 기울기 누적)를 BF16으로 두면 작은 덧셈이 사라진다. 이들은 FP32로 둔다.
- **`model.half()`/`model.bfloat16()` + 일반 optimizer**: 파라미터를 통째로 낮은 정밀도로 바꾸는 것과 autocast는 다르다. autocast는 파라미터를 FP32로 두고 연산 입력만 바꾼다.
- **Adam eps**: 기본값 1e-8은 FP16에서 0이다. FP16 상태로 Adam을 돌리면 분모가 0이 될 수 있다.
- **TF32**: `allow_tf32`·`set_float32_matmul_precision("high")`는 FP32 행렬곱을 1.7배 빠르게 하는 대신 오차를 FP16 수준(1e-4)으로 키운다. cuDNN 합성곱은 기본값이 TF32이다. 정확도 비교 실험에서는 둘 다 끈다.
- **FP8 변환**: `.to(torch.float8_e4m3fn)`는 포화하지 않아, 반올림 결과가 448을 넘는 값은 NaN이 된다. 스케일을 곱하고 `clamp`한 뒤 바꾼다. 스케일 없이 바꾸면 작은 값이 모두 0이 된다.
- **FP8 하드웨어**: `torch._scaled_mm`은 sm_89(Ada)·sm_90(Hopper) 이상, 또는 ROCm MI300 이상에서만 돈다. Ampere에서는 FP8을 저장 형식으로만 쓸 수 있다.
- **누적 dtype**: `torch.sum`·행렬곱은 FP16·BF16 입력에서도 FP32로 누적한다. Python 반복문으로 직접 누적하면 이 보호가 없다. 필요하면 `sum(dtype=torch.float32)`처럼 누적 dtype을 지정한다.

## 8. 정리

FP16과 BF16은 16비트를 범위와 정밀도에 다르게 나눈다. FP16은 eps 9.8e-4로 정밀하지만 범위가 6e-8~65504라서 큰 값은 inf, 작은 기울기는 0이 된다. 그래서 FP16 학습에는 loss scaling이 필요하다. BF16은 FP32와 범위가 같아 loss scaling이 필요 없지만 eps가 7.8e-3이라서, 가중치에 작은 업데이트를 더하면 사라진다. 그래서 BF16 학습도 파라미터와 optimizer 상태는 FP32로 두고 연산만 BF16으로 한다.

RTX 3060에서 4096 행렬곱은 TF32로 1.72배, FP16·BF16으로 3.4배 빨라졌고, 오차는 각각 2.9e-4, 3.6e-4, 2.9e-3이었다. FP8은 범위가 더 좁아 텐서별 스케일이 필수이다. 스케일을 쓰면 E4M3 행렬곱의 입력 반올림 오차는 3.7e-2로 BF16의 16배이다. 현재 FP8 학습은 이 오차를 Linear 행렬곱에만 허용하도록 구성한다.

다음 글은 [torch.compile 내부: Dynamo, AOTAutograd, Inductor]({% post_url 2026-01-28-pytorch-torch-compile-internals %})이다. 학습된 모델을 INT8로 바꾸는 양자화는 [PTQ와 QAT 글]({% post_url 2026-11-12-pytorch-quantization-ptq-qat %})에서 다룬다.

## 참고 자료

- [PyTorch 문서: torch.finfo](https://docs.pytorch.org/docs/stable/type_info.html)
- [PyTorch 문서: torch.set_float32_matmul_precision](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html)
- [PyTorch 문서: CUDA semantics, TensorFloat-32 (TF32) on Ampere (and later) devices](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)
- [PyTorch 문서: Automatic Mixed Precision package - torch.amp](https://docs.pytorch.org/docs/stable/amp.html)
- [PyTorch 소스: aten/src/ATen/AccumulateType.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/AccumulateType.h)
- [PyTorch 소스: torch/__init__.py (set_float32_matmul_precision)](https://github.com/pytorch/pytorch/blob/main/torch/__init__.py)
- [PyTorch 소스: aten/src/ATen/native/native_functions.yaml (_scaled_mm)](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml)
- [Micikevicius et al., FP8 Formats for Deep Learning, arXiv:2209.05433](https://arxiv.org/abs/2209.05433)
- [Micikevicius et al., Mixed Precision Training, arXiv:1710.03740](https://arxiv.org/abs/1710.03740)
- [Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training, arXiv:1905.12322](https://arxiv.org/abs/1905.12322)
- [torchao 문서: Float8 training](https://docs.pytorch.org/ao/main/workflows/training.html)
- [PyTorch 블로그: Supercharging Training using float8 and FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/)
- [NVIDIA Transformer Engine (GitHub)](https://github.com/NVIDIA/TransformerEngine)
- [NVIDIA H100 제품 사양](https://www.nvidia.com/en-us/data-center/h100/)
