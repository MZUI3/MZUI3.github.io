---
title: "[PyTorch] FlashAttention과 scaled_dot_product_attention: online softmax 원리와 백엔드 선택"
date: 2026-02-08 16:01:00 +0900
last_modified_at: 2026-05-03 20:59:00 +0900
categories: [PyTorch, Performance]
tags: [pytorch, flashattention, attention, sdpa, cuda, memory, flexattention, online-softmax]
description: "attention 메모리가 시퀀스 길이의 제곱으로 늘지 않게 하는 online softmax와 타일링을 직접 구현해 확인하고, F.scaled_dot_product_attention이 FLASH·EFFICIENT·cuDNN·MATH 백엔드 가운데 무엇을 고르는지 RTX 3060에서 측정한다."
math: true
---

> - **먼저 읽을 글**: [Attention Is All You Need]({% post_url 2025-07-21-attention-is-all-you-need %}), [CUDA 캐싱 할당기]({% post_url 2025-04-04-pytorch-cuda-caching-allocator %})
> - **다루는 API**: `F.scaled_dot_product_attention`, `torch.nn.attention.sdpa_kernel`, `SDPBackend`, `torch.backends.cuda.can_use_*`, `flex_attention`
{: .prompt-tip }

> 시퀀스 길이를 4096에서 8192로 늘렸더니 직접 짠 attention 한 층이 forward만으로 4 GB를 넘게 썼고, 같은 계산을 하는 MATH 백엔드는 학습 단계에서 OOM이 났다. 같은 텐서를 `F.scaled_dot_product_attention`에 넣으면 16 MB로 끝난다. 계산 결과는 같은데 메모리가 수백 배 차이 나는 이유는 무엇이고, PyTorch는 그 안에서 어떤 커널을 골랐는가.

## 1. 문제 재현: N×N 행렬 하나가 메모리를 다 쓴다

attention을 교과서대로 짜면 점수 행렬 $$S = QK^\top$$와 확률 행렬 $$P = \mathrm{softmax}(S)$$를 통째로 만든다. 두 행렬의 크기는 배치·헤드마다 $$N \times N$$이다. 아래 코드는 fp16, 배치 2, 헤드 8, 헤드 차원 64, 시퀀스 길이 8192에서 직접 구현과 `F.scaled_dot_product_attention`(이하 SDPA)의 추가 메모리를 비교한다. Windows에서는 VRAM을 넘긴 할당이 OOM 대신 공유 메모리로 넘어가 느려지므로([메모리 단편화 글]({% post_url 2025-04-09-pytorch-cuda-memory-fragmentation %}) 참고), `set_per_process_memory_fraction(0.6)`으로 약 7.2GB 상한을 건다.

```python
# repro.py (import 생략)
torch.cuda.set_per_process_memory_fraction(0.6)   # 12GB 중 약 7.2GB만 쓰게 상한
B, H, N, D = 2, 8, 8192, 64
q, k, v = (torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) for _ in range(3))

def naive(q, k, v):
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])   # (B,H,N,N)
    return torch.softmax(s, dim=-1) @ v

def peak(fn):
    torch.cuda.synchronize(); base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20

print(f"q,k,v 각각 {q.numel()*2/2**20:.0f} MB, N×N 점수 행렬 {B*H*N*N*2/2**30:.1f} GB(fp16)")
try:
    print(f"naive: {peak(lambda: naive(q, k, v)):.0f} MB")
except torch.OutOfMemoryError as e:
    print("naive: OOM ->", str(e).split(".")[0])
print(f"SDPA : {peak(lambda: F.scaled_dot_product_attention(q, k, v)):.0f} MB")
```

```text
q,k,v 각각 16 MB, N×N 점수 행렬 2.0 GB(fp16)
naive: 4120 MB
SDPA : 16 MB
```

입력 q·k·v는 각각 16 MB인데, 그 사이에 만드는 점수 행렬 하나가 2 GB이다. 점수 행렬과 softmax 결과가 동시에 살아 있어 forward만으로 4120 MB를 썼다. 같은 계산을 하는 MATH 백엔드는 autograd가 확률 행렬을 저장하므로, 5장의 측정에서 N=8192의 forward+backward가 7.2GB 상한을 넘었다. SDPA는 출력 텐서 크기인 16 MB만 더 썼다. 점수 행렬을 메모리에 한 번도 만들지 않았다는 뜻이다. 이 글에서는 그 방법인 FlashAttention 계열의 online softmax와 타일링을 수식과 직접 구현으로 확인하고, PyTorch가 같은 함수 호출 뒤에서 어떤 커널을 고르는지 본다.

## 2. 원리: 느린 것은 연산이 아니라 메모리 왕복이다

### 2.1 표준 attention의 HBM 읽기·쓰기

GPU 메모리는 두 층으로 나뉜다. 용량이 큰 HBM(RTX 3060은 GDDR6 12GB, 이 글에서는 편의상 HBM으로 부른다)과, SM마다 붙은 작은 SRAM(shared memory·레지스터)이다. 행렬곱 커널은 타일을 SRAM에 올려 계산하지만 커널과 커널 사이에서 넘기는 중간 결과는 HBM에 써야 한다.

표준 attention은 커널 세 개로 나뉜다. ① $$S = QK^\top / \sqrt{d}$$를 계산해 HBM에 쓴다. ② $$S$$를 읽어 softmax한 $$P$$를 HBM에 쓴다. ③ $$P$$를 읽어 $$O = PV$$를 쓴다. FlashAttention 논문(Dao et al., 2022)은 이 과정의 HBM 접근량을 다음처럼 정리한다.

$$
\text{표준 attention: } \Theta(Nd + N^2) \qquad \text{FlashAttention: } \Theta\!\left(\frac{N^2 d^2}{M}\right)
$$

여기서 $$M$$은 SRAM 크기이다. $$d$$가 64~128이고 $$M$$이 수십~수백 KB이면 $$d^2/M$$은 1보다 훨씬 작다. 논문은 A100에서 GPT-2 medium의 attention(N=1024, d=64)을 예로 든다. HBM 읽기·쓰기는 40.3 GB에서 4.4 GB로 줄고 실행 시간은 41.7 ms에서 7.3 ms로 줄었다. 같은 표에서 연산량은 66.6 GFLOP에서 75.2 GFLOP으로 오히려 늘었다. backward 재계산 때문이다. 논문은 attention이 연산량보다 메모리 대역폭에 묶인(memory-bound) 연산이라는 데서 출발한다.

![표준 attention과 FlashAttention의 HBM 왕복 비교](/assets/img/posts/pytorch-flashattention-sdpa/hbm-io.webp)
_그림 1. 표준 attention은 N×N 행렬 S와 P를 HBM에 쓰고 다시 읽는다. FlashAttention은 Q·K·V 타일을 SRAM에 올려 커널 하나 안에서 끝내고 O와 logsumexp만 HBM에 쓴다. (출처: Dao et al. 2022의 그림을 바탕으로 다시 그림)_

### 2.2 online softmax: 행 전체를 보지 않고 softmax하기

타일링을 막는 것은 softmax이다. 한 행의 softmax는 그 행의 최댓값과 지수 합을 알아야 계산할 수 있다.

$$
\mathrm{softmax}(s)_j = \frac{e^{s_j - m}}{\sum_k e^{s_k - m}}, \qquad m = \max_k s_k
$$

$$m$$을 빼는 것은 fp16·fp32에서 $$e^{s}$$가 넘치지 않게 하는 안정화이다. 키를 블록 단위로 나눠 보면 앞 블록을 처리할 때는 뒤 블록의 최댓값을 모른다. online softmax(Milakov & Gimelshein, 2018)는 지금까지 본 값의 최댓값 $$m$$과 합 $$\ell$$만 들고 다니다가 새 블록에서 최댓값이 바뀌면 이전 누적값을 보정한다. 쿼리 블록 $$Q_i$$와 키·값 블록 $$K_j, V_j$$를 처리하는 FlashAttention-2(Dao, 2023)의 forward 갱신식은 다음과 같다.

$$
S_{ij} = \frac{Q_i K_j^\top}{\sqrt{d}}, \qquad m^{(j)} = \max\!\left(m^{(j-1)}, \mathrm{rowmax}(S_{ij})\right), \qquad \tilde P_{ij} = e^{S_{ij} - m^{(j)}}
$$

$$
\alpha = e^{m^{(j-1)} - m^{(j)}}, \qquad \ell^{(j)} = \alpha\, \ell^{(j-1)} + \mathrm{rowsum}(\tilde P_{ij}), \qquad A^{(j)} = \alpha\, A^{(j-1)} + \tilde P_{ij} V_j
$$

마지막 블록까지 돈 뒤 $$O_i = A / \ell$$로 한 번만 나눈다. 보정 계수 $$\alpha$$는 최댓값이 그대로이면 1이고, 커지면 1보다 작아져 이전 항의 크기를 새 기준에 맞춘다. FlashAttention-1은 블록마다 출력을 정규화해 다시 썼고 FlashAttention-2는 위처럼 정규화를 마지막으로 미뤄 matmul이 아닌 연산(나눗셈·지수)을 줄였다.

![online softmax 갱신 예](/assets/img/posts/pytorch-flashattention-sdpa/online-softmax.webp)
_그림 2. 한 행의 점수 16개를 블록 4개로 나눠 처리하는 예이다. 세 번째 블록에서 최댓값이 4.08에서 6.65로 바뀌므로 그때까지의 합과 출력에 α = 0.077을 곱한다. (출처: 직접 작성)_

### 2.3 backward: 행렬을 저장하지 않고 다시 계산한다

표준 attention의 autograd는 backward에 쓰려고 $$P$$($$N \times N$$)를 저장한다. FlashAttention은 행마다 스칼라 하나인 logsumexp $$L_i = m_i + \log \ell_i$$만 저장한다. backward에서는 $$Q, K$$ 타일로 $$S_{ij}$$를 다시 계산하고 $$P_{ij} = e^{S_{ij} - L_i}$$로 확률을 복원한다. 저장량은 $$O(N^2)$$에서 $$O(N)$$으로 줄고 그 대가로 $$QK^\top$$ 계산을 한 번 더 한다. 메모리 대역폭이 병목인 연산이라 이 재계산은 시간을 거의 늘리지 않는다는 것이 논문의 주장이다. [gradient checkpointing]({% post_url 2025-05-01-pytorch-gradient-checkpointing %})을 커널 안에서 타일 단위로 하는 것과 같은 발상이다.

FlashAttention보다 조금 앞서 Rabe & Staats(2021)가 청크 단위 계산으로 attention 메모리를 $$O(\sqrt{N})$$으로 줄이는 방법을 냈다. xFormers의 memory-efficient attention 커널은 이 계열을 CUTLASS로 구현한 것이고, PyTorch는 이 커널을 `EFFICIENT_ATTENTION` 백엔드로 가져왔다.

## 3. 직접 구현: 타일 online softmax attention

2.2절의 갱신식을 PyTorch로 그대로 옮긴다. 쿼리 블록 64행, 키 블록 64열 단위로 돈다. GPU 커널처럼 빠르지는 않지만 어느 순간에도 $$B_r \times B_c$$ 크기의 점수 타일만 존재한다.

```python
# online_softmax.py
def standard_attention(q, k, v):
    # N×N 점수 행렬 S와 확률 행렬 P를 통째로 만든다
    s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    p = torch.softmax(s, dim=-1)
    return p @ v

def tiled_attention(q, k, v, Br=64, Bc=64):
    # FlashAttention-2 방식 forward: Q 블록마다 K/V 블록을 돌며 running max m, running sum l 갱신
    N, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
    for i in range(0, N, Br):
        qi = q[..., i:i+Br, :].float()
        m = torch.full(qi.shape[:-1], -float("inf"), device=q.device)   # 행별 최댓값
        l = torch.zeros(qi.shape[:-1], device=q.device)                   # 행별 exp 합
        acc = torch.zeros_like(qi)                                        # 정규화 전 출력
        for j in range(0, N, Bc):
            kj = k[..., j:j+Bc, :].float(); vj = v[..., j:j+Bc, :].float()
            s = (qi @ kj.transpose(-2, -1)) * scale                       # Br×Bc 타일만
            m_new = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - m_new[..., None])
            alpha = torch.exp(m - m_new)                                  # 이전 누적값 보정 계수
            l = alpha * l + p.sum(-1)
            acc = alpha[..., None] * acc + p @ vj
            m = m_new
        out[..., i:i+Br, :] = (acc / l[..., None]).to(q.dtype)
        lse[..., i:i+Br] = m + torch.log(l)                               # backward용으로 저장
    return out, lse
```

float64로 계산한 표준 attention을 기준값으로 두고 fp32·fp16 입력에서 두 구현의 최대 절대 오차를 잰다. N은 블록 크기 64의 배수가 아닌 1000으로 잡았다. 마지막 블록은 슬라이싱으로 짧아진다.

```python
# online_softmax.py (계속)
B, H, N, d = 2, 4, 1000, 64   # N이 블록 크기의 배수가 아니어도 된다
q, k, v = (torch.randn(B, H, N, d, device="cuda", dtype=torch.float64) for _ in range(3))
ref = standard_attention(q, k, v)                                     # float64 기준값
for dt in (torch.float32, torch.float16):
    qq, kk, vv = q.to(dt), k.to(dt), v.to(dt)
    o_std = standard_attention(qq.float(), kk.float(), vv.float()) if dt == torch.float32 else standard_attention(qq, kk, vv)
    o_tile, lse = tiled_attention(qq, kk, vv)
    print(f"{str(dt):14s} 표준 vs 기준 max|err| = {(o_std.double()-ref).abs().max().item():.2e}   "
          f"타일 vs 기준 max|err| = {(o_tile.double()-ref).abs().max().item():.2e}")
# 저장한 logsumexp로 P를 다시 만들 수 있는지(backward 재계산의 근거)
s = (q @ k.transpose(-2, -1)) / math.sqrt(d)
_, lse = tiled_attention(q.float(), k.float(), v.float())
p_re = torch.exp(s - lse.double()[..., None])
print("lse로 재계산한 P vs softmax(S) max|err| =", f"{(p_re - torch.softmax(s, -1)).abs().max().item():.2e}")
print("P 행 합 범위:", f"{p_re.sum(-1).min().item():.6f} ~ {p_re.sum(-1).max().item():.6f}")
```

```text
torch.float32  표준 vs 기준 max|err| = 5.60e-07   타일 vs 기준 max|err| = 2.92e-07
torch.float16  표준 vs 기준 max|err| = 8.01e-04   타일 vs 기준 max|err| = 3.13e-04
lse로 재계산한 P vs softmax(S) max|err| = 2.77e-08
P 행 합 범위: 0.999999 ~ 1.000001
```

타일 구현의 오차는 두 dtype 모두 표준 구현보다 작다. fp16에서 차이가 큰 이유는 누적 방식에 있다. 표준 구현은 fp16 행렬곱과 fp16 softmax를 그대로 쓰고, 타일 구현은 타일을 fp32로 올려 $$m, \ell, A$$를 fp32로 누적한다. 실제 FlashAttention 커널도 fp16·bf16 입력을 받아 누적은 fp32로 한다. 마지막 두 줄은 2.3절의 재계산을 확인한다. 행마다 fp32 스칼라 하나(lse)만 있으면 $$P$$를 오차 $$10^{-8}$$ 수준으로 다시 만들 수 있다. 이 오차는 lse를 fp32로 저장한 데서 온다.

## 4. 내부 들여다보기: SDPA 백엔드와 선택 규칙

### 4.1 네 가지 백엔드

`F.scaled_dot_product_attention`은 Python 함수 하나이지만 CUDA 텐서에서는 다음 커널 가운데 하나로 디스패치된다. 열거형은 `torch.nn.attention.SDPBackend`이다.

| 백엔드 | 구현 | 저장하는 것 | 주요 조건(PyTorch 2.11, CUDA) |
|---|---|---|---|
| `FLASH_ATTENTION` | Tri Dao의 FlashAttention-2 커널 | O, logsumexp | fp16·bf16, head dim ≤ 256, sm80 이상, **빌드에 포함되어야 함** |
| `EFFICIENT_ATTENTION` | xFormers memory-efficient(CUTLASS) | O, logsumexp | fp32도 가능, head dim은 8의 배수, 임의 마스크 가능 |
| `CUDNN_ATTENTION` | cuDNN 9 fused attention | O, logsumexp | fp16·bf16, head dim은 8의 배수이고 128 이하 |
| `MATH` | ATen 연산 조합(matmul·softmax·matmul) | N×N 확률 행렬 | 제약 없음(최후의 대안) |

조건 열은 아래 실험 출력과 `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp`의 검사 함수 이름(`check_head_dim_size_mem_efficient`, `check_cudnn_tensor_shapes` 등)에서 확인한 것이다. FLASH 행은 이 환경에 커널이 없어 문서와 소스 기준으로 적었다. 세부 조건은 버전마다 바뀌므로 이 표는 2.11 기준으로만 읽어야 한다.

### 4.2 이 컴퓨터에서 쓸 수 있는 백엔드

각 백엔드를 `sdpa_kernel`로 하나씩 강제해 실행해 본다.

```python
# probe.py (일부)
print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("is_flash_attention_available", torch.backends.cuda.is_flash_attention_available())
q = torch.randn(2, 8, 1024, 64, device="cuda", dtype=torch.float16)
for b in [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]:
    try:
        with sdpa_kernel(b):
            o = F.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        print(b.name, "OK")
    except Exception as e:
        print(b.name, "FAIL", type(e).__name__, str(e).splitlines()[:6])
```

```text
2.11.0+cu128 12.8 91900 NVIDIA GeForce RTX 3060 (8, 6)
is_flash_attention_available False
FLASH_ATTENTION FAIL RuntimeError ['No available kernel. Aborting execution.']
EFFICIENT_ATTENTION OK
CUDNN_ATTENTION OK
MATH OK
```

`FLASH_ATTENTION`만 실패한다. 실행 중 경고는 `Torch was not compiled with flash attention.`(`sdp_utils.cpp:797`)였다. RTX 3060은 sm86이라 아키텍처 조건은 맞는다. 이 Windows용 휠이 FlashAttention 커널 없이 빌드된 것이다. `torch.backends.cuda.flash_sdp_enabled()`는 `True`를 돌려주지만 여기에 속으면 안 된다. 이 함수는 "허용 플래그"를 읽을 뿐이고, 커널이 바이너리에 들어 있는지는 `is_flash_attention_available()`이 알려 준다. 그래서 이 글의 측정에서 FlashAttention-2 커널은 빠지고, 같은 원리의 `EFFICIENT_ATTENTION`과 `CUDNN_ATTENTION`이 그 자리를 대신한다. Linux용 공식 휠이나 A100·H100 같은 환경에서 FLASH 백엔드가 내는 수치는 측정하지 못했다.

### 4.3 기본 우선순위와 조건별 선택

SDPA는 허용된 백엔드를 우선순위 순서로 검사해 처음 통과하는 것을 쓴다. 우선순위는 `torch._C._get_sdp_priority_order()`로 읽을 수 있고, 실제 선택 결과는 `torch._fused_sdp_choice`가 돌려준다.

```python
# inspect_dispatch.py (텐서 생성 부분 생략)
print("priority:", [SDPBackend(i).name for i in torch._C._get_sdp_priority_order()])

def choice(q, k, v, mask=None, causal=False, dropout=0.0):
    return SDPBackend(torch._fused_sdp_choice(q, k, v, mask, dropout, causal)).name

cases = {
    "fp16, D=64":            dict(t=mk()),
    "bf16, D=64":            dict(t=mk(dtype=torch.bfloat16)),
    "fp32, D=64":            dict(t=mk(dtype=torch.float32)),
    "fp16, D=128":           dict(t=mk(D=128)),
    "fp16, D=256":           dict(t=mk(D=256)),
    "fp16, D=72":            dict(t=mk(D=72)),
    "fp16, D=60(8의 배수 X)": dict(t=mk(D=60)),
    "fp16, is_causal":       dict(t=mk(), causal=True),
    "fp16, bool mask":       dict(t=mk(), mask=torch.ones(1024, 1024, device="cuda", dtype=torch.bool).tril()),
    "fp16, float mask":      dict(t=mk(), mask=torch.zeros(1, 1, 1024, 1024, device="cuda", dtype=torch.float16)),
    "fp16, dropout=0.1":     dict(t=mk(), dropout=0.1),
}
for name, c in cases.items():
    q, k, v = c["t"]
    print(f"{name:24s} -> {choice(q, k, v, c.get('mask'), c.get('causal', False), c.get('dropout', 0.0))}")
```

```text
priority: ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'MATH', 'CUDNN_ATTENTION', 'OVERRIDEABLE']
fp16, D=64               -> EFFICIENT_ATTENTION
bf16, D=64               -> EFFICIENT_ATTENTION
fp32, D=64               -> EFFICIENT_ATTENTION
fp16, D=128              -> EFFICIENT_ATTENTION
fp16, D=256              -> EFFICIENT_ATTENTION
fp16, D=72               -> EFFICIENT_ATTENTION
fp16, D=60(8의 배수 X)      -> MATH
fp16, is_causal          -> EFFICIENT_ATTENTION
fp16, bool mask          -> EFFICIENT_ATTENTION
fp16, float mask         -> EFFICIENT_ATTENTION
fp16, dropout=0.1        -> EFFICIENT_ATTENTION
```

이 결과에서 알 수 있는 것은 세 가지이다.

- 기본 우선순위에서 `CUDNN_ATTENTION`은 `MATH`보다 뒤에 있다. `MATH`는 항상 통과하므로 기본 설정에서는 cuDNN 백엔드가 자동으로 선택되는 일이 없다. cuDNN 커널을 쓰려면 4.4절처럼 직접 지정해야 한다.
- head dim이 8의 배수가 아니면(D=60) 융합 커널을 하나도 못 쓰고 `MATH`로 떨어진다. 이때 메모리는 다시 $$O(N^2)$$이 된다. 모델을 설계할 때 head dim을 64·128처럼 8의 배수로 두는 이유이다.
- fp32 입력도 `EFFICIENT_ATTENTION`은 받는다. FLASH와 cuDNN은 fp16·bf16만 받는다.

왜 못 쓰는지는 `can_use_*` 함수에 `debug=True`를 주면 경고로 나온다.

```python
# why_not.py (일부)
def reasons(fn, q, k, v, mask=None, dropout=0.0, causal=False):
    p = SDPAParams(q, k, v, mask, dropout, causal, False)  # enable_gqa=False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ok = fn(p, debug=True)
    msgs = [str(x.message).split(" (Triggered")[0] for x in w]
    return ok, msgs

for title, t in [("fp16 D=64", mk()), ("fp32 D=64", mk(dtype=torch.float32)), ("fp16 D=60", mk(D=60)), ("fp16 D=256", mk(D=256))]:
    print(f"== {title}")
    for fn in (can_use_flash_attention, can_use_efficient_attention, can_use_cudnn_attention):
        ok, msgs = reasons(fn, *t)
        print(f"  {fn.__name__:28s} {ok}  {msgs}")
```

Python `warnings`로 잡으려 했지만 목록은 비어 있었다. C++ 쪽 `TORCH_WARN`이 경고를 표준 오류로 바로 찍기 때문이다. 표준 오류의 경고 줄은 다음과 같다(같은 문장의 반복 3줄은 뺐다).

```text
[W1219 03:37:52.000000000 sdp_utils.cpp:797] Warning: Torch was not compiled with flash attention. (function can_use_flash_attention)
[W1219 03:37:52.000000000 sdp_utils_cpp.h:101] Warning: Expected query, key and value to all be of dtype: {Half, BFloat16}. Got Query dtype: float, Key dtype: float, and Value dtype: float instead. (function check_tensor_dtype)
[W1219 03:37:52.000000000 sdp_utils.cpp:265] Warning: Mem efficient attention requires last dimension of inputs to be divisible by 8. Got Query.size(-1): 60, Key.size(-1): 60, Value.size(-1): 60 instead. (function check_head_dim_size_mem_efficient)
[W1219 03:37:52.000000000 sdp_utils.cpp:528] Warning: head_dim should be a multiple of 8 (function check_cudnn_tensor_shapes)
[W1219 03:37:52.000000000 sdp_utils.cpp:522] Warning: head_dim should be no more than 128 (function check_cudnn_tensor_shapes)
```

표준 출력의 판정 결과는 다음과 같다.

```text
== fp16 D=64
  can_use_flash_attention      False  []
  can_use_efficient_attention  True  []
  can_use_cudnn_attention      True  []
== fp32 D=64
  can_use_flash_attention      False  []
  can_use_efficient_attention  True  []
  can_use_cudnn_attention      False  []
== fp16 D=60
  can_use_flash_attention      False  []
  can_use_efficient_attention  False  []
  can_use_cudnn_attention      False  []
== fp16 D=256
  can_use_flash_attention      False  []
  can_use_efficient_attention  True  []
  can_use_cudnn_attention      False  []
```

앞의 경고는 순서대로 FLASH 커널이 빌드되지 않았다는 사실, cuDNN이 fp32 입력을 거부한 이유, EFFICIENT와 cuDNN이 D=60을 거부한 이유, cuDNN이 D=256을 거부한 이유를 알려 준다.

### 4.4 `sdpa_kernel`로 백엔드 고르기

`torch.nn.attention.sdpa_kernel`은 컨텍스트 매니저이다. 소스(`torch/nn/attention/__init__.py`)를 보면 블록에 들어갈 때 현재 허용 플래그를 저장하고 넘겨받은 백엔드만 켠다. 나올 때는 원래 플래그로 되돌린다. `set_priority=True`이면 우선순위 순서도 같은 방식으로 바꿨다가 되돌린다.

```python
# priority.py
q = k = v = torch.randn(2, 8, 1024, 64, device="cuda", dtype=torch.float16)
pick = lambda: SDPBackend(torch._fused_sdp_choice(q, k, v, None, 0.0, False)).name
order = lambda: [SDPBackend(i).name for i in torch._C._get_sdp_priority_order()]
print("기본                      :", pick())
with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]):
    print("[CUDNN, MATH]만 허용       :", pick())
with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION], set_priority=True):
    print("set_priority=True          :", pick(), order())
print("블록을 나온 뒤             :", pick(), order())
print("flash 빌드 포함 여부       :", torch.backends.cuda.is_flash_attention_available())
```

```text
기본                      : EFFICIENT_ATTENTION
[CUDNN, MATH]만 허용       : MATH
set_priority=True          : CUDNN_ATTENTION ['CUDNN_ATTENTION', 'EFFICIENT_ATTENTION', 'FLASH_ATTENTION', 'MATH', 'OVERRIDEABLE']
블록을 나온 뒤             : EFFICIENT_ATTENTION ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'MATH', 'CUDNN_ATTENTION', 'OVERRIDEABLE']
flash 빌드 포함 여부       : False
```

두 번째 줄이 함정이다. 리스트의 순서는 우선순위가 아니다. `[CUDNN, MATH]`를 넘기면 두 백엔드가 "허용"될 뿐이고, 기본 우선순위에서 `MATH`가 cuDNN보다 앞이므로 `MATH`가 선택된다. cuDNN을 먼저 쓰려면 `set_priority=True`를 함께 준다. 실패하는 방식도 다르다. 백엔드를 하나만 허용했는데 조건이 맞지 않으면 4.2절처럼 `No available kernel` 오류가 난다. `MATH`를 같이 허용해 두면 조건이 어긋났을 때 조용히 느린 경로로 떨어진다. 성능을 확인하는 코드에서는 하나만 허용해 오류로 드러나게 하는 편이 안전하다.

### 4.5 융합 커널도 logsumexp를 저장한다

2.3절의 logsumexp는 PyTorch 커널에서도 직접 볼 수 있다. SDPA가 호출하는 aten op를 바로 부르면 출력과 함께 lse가 나온다.

```python
# inspect_lse.py (import 생략)
q, k, v = (torch.randn(1, 4, 1000, 64, device="cuda", dtype=torch.float16) for _ in range(3))
out, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention(
    q, k, v, None, compute_log_sumexp=True)
print("out", tuple(out.shape), out.dtype, "| lse", tuple(lse.shape), lse.dtype)
o_t, lse_t = tiled_attention(q, k, v)
print("lse 앞 1000칸 vs 직접 구현 max|err| =", f"{(lse[..., :1000] - lse_t).abs().max().item():.2e}")
print("out vs 직접 구현 max|err| =", f"{(out - o_t).abs().max().item():.2e}")
# cuDNN 경로도 lse를 돌려준다
r = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False, False)
print("cudnn 반환 개수", len(r), "| lse", tuple(r[1].shape), r[1].dtype)
```

```text
out (1, 4, 1000, 64) torch.float16 | lse (1, 4, 1024) torch.float32
lse 앞 1000칸 vs 직접 구현 max|err| = 9.54e-07
out vs 직접 구현 max|err| = 1.22e-04
cudnn 반환 개수 9 | lse (1, 4, 1000, 1) torch.float32
```

efficient 커널의 lse는 길이 1000을 1024로 올려 잡은 fp32 텐서이고 3장의 직접 구현과 $$10^{-6}$$ 안에서 같다. 커널이 backward에 쓰려고 저장하는 것은 이 $$N$$개짜리 벡터와 출력뿐이다. `MATH` 백엔드는 autograd가 softmax 결과 $$P$$를 저장한다. 5장의 메모리 차이는 여기서 나온다.

## 5. 측정: 시퀀스 길이별 시간과 peak memory

### 5.1 측정 조건

- RTX 3060 12GB, PyTorch 2.11.0(CUDA 12.8, cuDNN 9.19), Windows 11
- fp16, B=2, H=8, D=64, 마스크 없음과 `is_causal=True` 두 가지, N = 512~16384
- 백엔드마다 `sdpa_kernel(백엔드)` 하나만 허용
- forward 시간, forward+backward 시간: 워밍업 3회 후 10회, CUDA Event로 재고 중앙값
- peak memory: 측정 직전 `memory_allocated()`를 기준으로 `max_memory_allocated()`의 증가분. 입력 q·k·v와 upstream gradient는 기준에 포함된다
- `set_per_process_memory_fraction(0.6)`으로 상한 약 7.2GB, 다른 GPU 실험과 겹치지 않게 실행

```python
# bench.py (핵심만)
with sdpa_kernel(be):
    fwd = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    def fb():
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal); o.backward(g)
    r["fwd_ms"] = timed(fwd)
    r["fwdbwd_ms"] = timed(fb)
    ...
```

### 5.2 결과

표 1은 마스크 없는 경우의 시간(ms, 중앙값)이다. 행마다 가장 빠른 값을 굵게 표시했다.



| N | MATH fwd | EFFICIENT fwd | cuDNN fwd | MATH fwd+bwd | EFFICIENT fwd+bwd | cuDNN fwd+bwd |

|---:|---:|---:|---:|---:|---:|---:|

| 512 | 0.92 | **0.13** | 0.16 | 1.95 | 0.54 | **0.46** |

| 1024 | 3.21 | **0.30** | 0.30 | 6.94 | 1.46 | **1.00** |

| 2048 | 12.23 | 0.91 | **0.82** | 27.11 | 5.43 | **3.85** |

| 4096 | 46.20 | 3.62 | **3.08** | 107.13 | 22.95 | **13.97** |

| 8192 | OOM | 15.72 | **13.74** | OOM | 86.95 | **51.34** |

| 16384 | OOM | 64.78 | **53.22** | OOM | 338.20 | **202.14** |



표 2는 같은 실행의 forward+backward 추가 peak memory(MB)이다.



| N | MATH | EFFICIENT | cuDNN |

|---:|---:|---:|---:|

| 512 | 71.0 | **7.1** | 8.1 |

| 1024 | 270.0 | **14.1** | 16.1 |

| 2048 | 1,052.0 | **28.3** | 32.3 |

| 4096 | 4,152.0 | **56.5** | 64.5 |

| 8192 | OOM | **113.0** | 129.0 |

| 16384 | OOM | **226.1** | 259.0 |



표 3은 `is_causal=True`의 forward+backward 시간과 표 1 대비 비율이다. 두 표는 따로 실행한 결과이다.



| N | EFFICIENT | cuDNN | EFFICIENT 비율 | cuDNN 비율 |

|---:|---:|---:|---:|---:|

| 512 | **0.40** | 0.43 | 0.73 | 0.94 |

| 1024 | 0.86 | **0.73** | 0.59 | 0.73 |

| 2048 | 2.84 | **2.06** | 0.52 | 0.53 |

| 4096 | 11.29 | **7.02** | 0.49 | 0.50 |

| 8192 | 41.02 | **25.81** | 0.47 | 0.50 |

| 16384 | 165.13 | **99.06** | 0.49 | 0.49 |

![백엔드별 시간과 메모리](/assets/img/posts/pytorch-flashattention-sdpa/bench.webp)
_그림 3. 마스크 없는 경우의 forward+backward 시간과 추가 peak memory이다. 두 축 모두 로그 눈금이다. MATH의 메모리는 N이 2배가 될 때 약 4배, 융합 커널은 2배로 늘어난다. (출처: 직접 작성)_

표에서 읽을 수 있는 것은 다음과 같다.

- **메모리 증가율**이 다르다. MATH는 N이 2배가 될 때 약 4배(1,052 → 4,152 MB)로 늘고, N=8192에서 7.2GB 상한을 넘었다. 융합 커널 두 개는 정확히 2배씩 늘어난다. N=4096에서 EFFICIENT의 추가 메모리는 MATH의 약 1/73이다. 융합 커널이 더 쓰는 메모리는 출력·gradient·logsumexp처럼 $$N \times d$$ 또는 $$N$$ 크기의 텐서뿐이다.
- forward+backward 시간은 N=1024~4096에서 EFFICIENT가 MATH보다 4.7~5.0배, cuDNN이 6.9~7.7배 빠르다. 메모리 왕복을 줄인 효과가 시간에도 그대로 나타난다.
- forward는 두 융합 커널이 비슷하고, backward에서 cuDNN이 EFFICIENT보다 빠르다. N=16384의 forward+backward는 cuDNN 202 ms, EFFICIENT 338 ms이다. 그런데 4.3절에서 본 대로 기본 우선순위로는 EFFICIENT가 선택된다. 이 GPU에서는 `set_priority=True`로 cuDNN을 앞에 두는 것이 학습 속도에 유리했다.
- `is_causal=True`는 N이 2048 이상이면 시간이 약 0.5배가 된다. 가려진 타일을 건너뛰므로 계산량이 절반이 된다. N이 작으면 비율이 1에 더 가깝다. 블록 수가 적어 건너뛸 수 있는 타일의 비중이 작고, 커널을 실행할 때 드는 고정 비용의 몫이 크기 때문으로 보인다.
- 시간은 둘 다 $$N^2$$에 비례한다(N이 2배일 때 약 4배). FlashAttention 계열은 메모리를 줄일 뿐 계산량 $$O(N^2 d)$$는 그대로이다.

이 수치는 RTX 3060(sm86) 한 장의 결과이다. FlashAttention-2 논문은 A100에서 FLASH 커널이 이론 최대 FLOPS의 50~73%에 이른다고 보고한다. 이 환경에는 FLASH 커널이 없어 그 비교는 하지 못했다.

### 5.3 MATH 백엔드는 fp16 입력을 fp32로 올린다

MATH의 forward peak는 N=4096에서 2368 MB였다. fp16 점수 행렬 하나는 512 MB이므로 4배가 넘는다. 원인은 `allow_fp16_bf16_reduction_math_sdp` 플래그에 있다. 기본값 `False`에서 MATH 백엔드는 fp16·bf16 입력을 fp32로 올려 계산한다.

```python
# math_upcast.py (import 생략)
q, k, v = (torch.randn(2, 8, 4096, 64, device="cuda", dtype=torch.float16) for _ in range(3))
print("N×N 점수 행렬 1개 크기: fp16 %.0f MB, fp32 %.0f MB" % (2*8*4096*4096*2/2**20, 2*8*4096*4096*4/2**20))
for allow in (False, True):
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(allow)
    with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize()
        base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize()
    print(f"allow_fp16_bf16_reduction_math_sdp({allow}): forward peak {(torch.cuda.max_memory_allocated()-base)/2**20:.0f} MB")
```

```text
N×N 점수 행렬 1개 크기: fp16 512 MB, fp32 1024 MB
allow_fp16_bf16_reduction_math_sdp(False): forward peak 2368 MB
allow_fp16_bf16_reduction_math_sdp(True): forward peak 1288 MB
```

fp32 점수 행렬과 확률 행렬이 동시에 살아 있는 순간에 메모리가 2 GB를 넘는다. 플래그를 켜면 fp16으로 계산해 절반 가까이 줄지만 여전히 $$O(N^2)$$이다. 정확도 기준값을 만드는 용도가 아니라면 MATH로 떨어지지 않게 하는 쪽이 근본 대책이다.

## 6. causal mask와 FlexAttention

### 6.1 `is_causal=True`와 명시적 마스크

decoder의 causal attention은 $$j > i$$인 키를 가린다. 같은 마스크를 `attn_mask`에 bool 행렬로 넘길 수도 있고 `is_causal=True`로 알릴 수도 있다. 두 방식은 결과가 같지만 커널이 아는 정보가 다르다. `is_causal=True`이면 커널은 대각선 위쪽 타일을 아예 계산하지 않고 건너뛴다. bool 행렬을 넘기면 커널은 마스크가 어떤 모양인지 모르므로 모든 타일을 계산하고 마스크 텐서를 읽어 가린다.

FlexAttention(`torch.nn.attention.flex_attention`, PyTorch 2.5부터)은 마스크와 점수 변형을 Python 함수로 받아 `torch.compile`이 Triton 커널을 생성하게 한다. `create_block_mask`는 `mask_mod` 함수를 128×128 블록 단위로 평가해 완전히 가려진 블록 목록을 미리 만든다. 커널은 그 블록을 건너뛴다. 아래에서는 causal과 causal+sliding window(512)를 SDPA와 비교한다.

```python
# flex_causal.py (import·timed 함수 생략)
B, H, N, D = 2, 8, 4096, 64
q, k, v = (torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
causal = lambda b, h, qi, ki: qi >= ki
window = lambda b, h, qi, ki: (qi >= ki) & (qi - ki < 512)
bm_causal = create_block_mask(causal, B=None, H=None, Q_LEN=N, KV_LEN=N)
bm_window = create_block_mask(window, B=None, H=None, Q_LEN=N, KV_LEN=N)
print(f"causal 블록 희소도 {bm_causal.sparsity():.1f}%, window 블록 희소도 {bm_window.sparsity():.1f}%")
flex = torch.compile(flex_attention)
dense_mask = torch.ones(N, N, device="cuda", dtype=torch.bool).tril()

ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
o_flex = flex(q, k, v, block_mask=bm_causal)
print("flex causal vs is_causal max|err| =", f"{(o_flex - ref).abs().max().item():.2e}")
# 이어서 각 방식의 forward 시간을 잰다(no_grad, 워밍업 3회 + 10회 중앙값).
# 다른 부하의 영향을 줄이려고 후보를 번갈아 5바퀴 재고, 5개 값의 중앙값과 범위를 출력한다.
```

```text
causal 블록 희소도 48.4%, window 블록 희소도 85.4%
flex causal vs is_causal max|err| = 4.88e-04
SDPA EFFICIENT_ATTENTION 마스크 없음              3.919 ms  (5회 범위 3.684~11.275)
SDPA EFFICIENT_ATTENTION is_causal=True      2.056 ms  (5회 범위 1.962~4.656)
SDPA CUDNN_ATTENTION 마스크 없음                  3.606 ms  (5회 범위 3.513~3.829)
SDPA CUDNN_ATTENTION is_causal=True          1.968 ms  (5회 범위 1.888~2.209)
SDPA EFFICIENT_ATTENTION bool mask(tril)     5.352 ms  (5회 범위 4.957~5.526)
flex_attention causal                        1.998 ms  (5회 범위 1.825~2.052)
flex_attention causal+window 512             0.575 ms  (5회 범위 0.551~0.656)
```

첫 번째 행의 범위(3.684~11.275 ms)는 측정 중 한 바퀴에서 다른 GPU 부하가 겹친 흔적이다. 비교는 중앙값으로 한다.

- `is_causal=True`는 마스크 없는 경우의 약 절반(EFFICIENT 3.92 → 2.06 ms, cuDNN 3.61 → 1.97 ms)이다. 대각선 위쪽 타일을 건너뛰어 계산량이 절반으로 줄었다.
- 같은 causal 마스크를 bool 행렬로 넘기면 5.35 ms로, 마스크가 없을 때보다 오히려 느리다. 모든 타일을 계산하고, 4096×4096 마스크 텐서(16 MB)를 HBM에서 추가로 읽는다.
- FlexAttention의 causal은 2.00 ms로 `is_causal=True`와 같은 수준이다. `create_block_mask`가 128×128 블록의 48.4%를 비어 있는 블록으로 표시했고 커널이 그 블록을 건너뛴다. 결과 차이는 fp16 수준인 $$4.9 \times 10^{-4}$$이다.
- causal에 sliding window 512를 더하면 블록의 85.4%가 비고 시간은 0.575 ms로 줄어든다. SDPA에는 이런 마스크를 알리는 인자가 없어 bool 행렬로 넘겨야 하고, 그러면 위의 5.35 ms 경로를 탄다.

FlexAttention은 `score_mod`로 ALiBi·relative position bias 같은 점수 변형도 받는다. 대신 처음 호출할 때 `torch.compile`이 Triton 커널을 만드는 시간이 들고, `mask_mod`가 바뀌면 블록 마스크를 다시 만들어야 한다. compile 과정 자체는 [torch.compile 내부 글]({% post_url 2026-01-28-pytorch-torch-compile-internals %})에서 다룬다. 정해진 패턴(마스크 없음, causal)에는 SDPA가, 블록 희소성이 있는 사용자 정의 마스크에는 FlexAttention이 맞는 것으로 보인다.

## 7. 함정과 체크리스트

- **빌드에 FLASH가 없을 수 있다.** `flash_sdp_enabled()`는 허용 플래그일 뿐이다. 커널 존재 여부는 `torch.backends.cuda.is_flash_attention_available()`로 확인한다. PyTorch 2.11 Windows 휠(cu128)에서는 `False`였다.
- **head dim은 8의 배수로 둔다.** D=60처럼 어긋나면 모든 융합 커널이 거부하고 `MATH`로 떨어진다. 경고 없이 메모리가 $$O(N^2)$$으로 돌아간다.
- **`sdpa_kernel`의 리스트 순서는 우선순위가 아니다.** 순서를 바꾸려면 `set_priority=True`를 준다. 기본 우선순위에서 cuDNN은 MATH 뒤에 있어 자동으로 선택되지 않는다.
- **성능을 확인할 때는 백엔드 하나만 허용한다.** 조건이 어긋나면 `No available kernel` 오류로 드러난다. 여러 개를 허용하면 조용히 MATH로 떨어질 수 있다.
- **어떤 커널이 선택될지는 `torch._fused_sdp_choice`로 미리 볼 수 있다.** 이유는 `torch.backends.cuda.can_use_efficient_attention(SDPAParams(...), debug=True)`가 경고로 알려 준다. 둘 다 내부 API에 가까우니 디버깅 용도로만 쓴다.
- **causal이면 `is_causal=True`를 쓴다.** 같은 모양의 bool 행렬을 넘기면 결과는 같지만 타일 건너뛰기가 일어나지 않고 N×N 마스크 텐서도 메모리에 남는다.
- **MATH의 fp16 메모리는 fp32 기준이다.** `allow_fp16_bf16_reduction_math_sdp(False)`(기본값)에서는 fp32로 올려 계산한다.
- **cuDNN 백엔드는 head dim 128 이하, fp16·bf16만 받는다.** 이 환경에서는 forward+backward가 EFFICIENT보다 1.4~1.7배 빨랐다(N ≥ 1024). 쓰려면 `set_priority=True`로 앞에 두고, 조건이 어긋날 때를 대비해 EFFICIENT를 그 뒤에 둔다.
- **Windows에서 메모리 한계 실험은 상한을 건다.** VRAM을 넘긴 할당은 OOM 대신 공유 메모리로 넘어가 수십 배 느려진다. `set_per_process_memory_fraction`을 쓴다.

## 8. 정리

표준 attention의 비용은 N×N 행렬을 HBM에 쓰고 다시 읽는 데서 나온다. FlashAttention은 online softmax로 행의 최댓값과 합을 블록마다 보정하며 누적해 이 행렬을 만들지 않는다. backward는 행마다 logsumexp 하나만 저장하고 타일을 다시 계산한다. 직접 구현한 타일 attention은 fp16에서 표준 구현보다 오차가 작았고, PyTorch의 efficient 커널이 내놓는 lse와도 $$10^{-6}$$ 안에서 같았다.

PyTorch 2.11의 SDPA는 FLASH → EFFICIENT → MATH → cuDNN 순서로 검사한다. 이 Windows 환경에는 FLASH 커널이 빌드되어 있지 않아 기본 선택은 EFFICIENT였다. RTX 3060에서 EFFICIENT·cuDNN은 MATH보다 forward+backward가 4.7~7.7배 빨랐고(N=1024~4096), 추가 메모리는 N에 비례해 N=4096에서 MATH의 약 1/64~1/73이었다. MATH는 N=8192에서 7.2GB 상한을 넘었다.

attention 커널을 Triton으로 직접 짜는 과정은 [Triton fused softmax 글]({% post_url 2026-04-09-triton-fused-softmax %})에서, fp16·bf16의 수치 범위와 누적 정밀도는 [FP16·BF16·FP8 글]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})에서 다룬다. 다음 글은 [PyTorch Profiler·Nsight Systems로 GPU 병목 찾기]({% post_url 2026-02-17-pytorch-profiler-nsight %})이다.

## 참고 자료

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. 2023. [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)
- Maxim Milakov, Natalia Gimelshein. *Online normalizer calculation for softmax*. 2018. [https://arxiv.org/abs/1805.02867](https://arxiv.org/abs/1805.02867)
- Markus N. Rabe, Charles Staats. *Self-attention Does Not Need O(n²) Memory*. 2021. [https://arxiv.org/abs/2112.05682](https://arxiv.org/abs/2112.05682)
- PyTorch 문서, `torch.nn.functional.scaled_dot_product_attention`: [https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- PyTorch 문서, `torch.nn.attention.sdpa_kernel`: [https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)
- PyTorch 문서, FlexAttention: [https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)
- PyTorch 블로그, *FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention* (2024): [https://pytorch.org/blog/flexattention/](https://pytorch.org/blog/flexattention/)
- PyTorch 소스, 백엔드 선택과 조건 검사: [aten/src/ATen/native/transformers/cuda/sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp), [aten/src/ATen/native/transformers/sdp_utils_cpp.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/sdp_utils_cpp.h)
- PyTorch 소스, `sdpa_kernel` 컨텍스트 매니저: [torch/nn/attention/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/nn/attention/__init__.py), `can_use_*` 함수: [torch/backends/cuda/__init__.py](https://github.com/pytorch/pytorch/blob/main/torch/backends/cuda/__init__.py)
- xFormers memory-efficient attention: [https://github.com/facebookresearch/xformers](https://github.com/facebookresearch/xformers)
