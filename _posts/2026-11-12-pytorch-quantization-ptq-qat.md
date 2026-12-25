---
title: "[PyTorch] 양자화 정리: PTQ와 QAT, dynamic·static quantization 실습"
date: 2026-11-12 23:41:00 +0900
last_modified_at: 2026-12-11 23:20:00 +0900
categories: [PyTorch, Deployment]
tags: [pytorch, quantization, int8, ptq, qat, torchao, pt2e, onednn]
description: "affine 양자화의 scale·zero point부터 dynamic·static PTQ·QAT까지 PyTorch 2.11에서 직접 돌려 본다. CIFAR-10 ResNet-18을 CPU INT8로 바꿔 정확도·크기·지연 시간을 재고, VNNI 없는 CPU에서 per-channel PTQ가 떨어지는 원인과 2비트에서 QAT가 필요한 이유를 실험으로 보인다."
math: true
---

> - **먼저 읽을 글**: [Straight-Through Estimator]({% post_url 2025-05-12-pytorch-straight-through-estimator %}), [FP16·BF16·FP8 비교]({% post_url 2026-01-19-fp16-bf16-fp8-precision %})
> - **다루는 API**: `torch.ao.quantization.quantize_dynamic`, `prepare`·`convert`, `prepare_qat`, `FakeQuantize`, `torchao.quantization.quantize_`, `prepare_pt2e`·`convert_pt2e`, `X86InductorQuantizer`
{: .prompt-tip }

> CPU 서버에 올릴 ResNet을 INT8로 바꾸려고 PyTorch 튜토리얼대로 `get_default_qconfig("onednn")`을 쓰고 calibration을 돌렸다. 정확도가 92.85%에서 91.61%로 1.2%p 떨어졌다. 튜토리얼이 권하는 per-channel 가중치 대신 per-tensor로 바꾸자 오히려 92.67%로 올라갔다. calibration 이미지를 16장에서 1024장으로 늘려도 숫자는 거의 그대로였다. 원인은 데이터도 observer도 아니고 CPU 명령어였다.

양자화(quantization)는 FP32 텐서를 INT8 같은 좁은 정수와 실수 배율 하나로 나타내는 일이다. 가중치를 저장하는 메모리가 1/4이 되고 정수 행렬곱 커널이 있는 하드웨어에서는 계산도 빨라진다. 대신 반올림 오차가 생기는데, 이 오차를 언제 어떻게 정하느냐에 따라 방식이 나뉜다.

이 글은 affine 양자화 수식에서 시작해 dynamic quantization, static PTQ(post-training quantization), QAT(quantization-aware training)를 같은 모델로 차례로 돌린다. 실습은 PyTorch 2.11의 eager mode `torch.ao.quantization`으로 한다. 이 API는 2.11에서 deprecated 경고를 내므로, 지금 권장 경로인 torchao의 `quantize_`와 PT2E도 같이 돌려 비교한다. GPU INT8 추론(TensorRT 등)은 [배포 경로 글]({% post_url 2026-12-11-pytorch-deployment-export-onnx-tensorrt %})에서 다룬다.

## 1. affine 양자화: scale과 zero point

실수 $$x$$를 $$b$$비트 정수 $$q \in [q_{\min}, q_{\max}]$$로 바꾸는 affine 양자화는 다음과 같다.

$$
q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = (q - z)\cdot s
$$

$$s$$는 scale(정수 한 칸이 나타내는 실수 간격), $$z$$는 zero point(실수 0에 대응하는 정수)이다. $$\hat{x}$$는 복원(dequantize)한 값이다. 범위 안의 값은 오차가 $$s/2$$ 이하이고, 범위 밖의 값은 끝값으로 잘린다(clipping). 범위를 넓게 잡으면 잘림은 줄고 $$s$$가 커져 반올림 오차가 커진다. 양자화 방식의 차이는 대부분 이 범위 $$[\alpha, \beta]$$를 어떻게 정하느냐에서 나온다.

PyTorch observer의 `_calculate_qparams`(`torch/ao/quantization/observer.py`)는 관측한 최솟값·최댓값으로 두 방식의 qparams를 계산한다.

- 비대칭(affine): $$s = (\beta - \alpha)/(q_{\max} - q_{\min})$$, $$z = q_{\min} - \mathrm{round}(\alpha / s)$$이다. ReLU 뒤 activation처럼 한쪽으로 치우친 분포에 쓴다. PyTorch는 activation을 `quint8`([0, 255])로 둔다.
- 대칭(symmetric): $$s = \max(\lvert\alpha\rvert, \lvert\beta\rvert) / ((q_{\max} - q_{\min})/2)$$, $$z = 0$$이다. 0 근처에 대칭인 가중치에 쓴다. `qint8`([-128, 127])이고 zero point가 0이라 정수 행렬곱에서 보정 항이 하나 줄어든다.

![affine 양자화 매핑](/assets/img/posts/pytorch-quantization-ptq-qat/affine-mapping.webp)
_그림 1. 비대칭 양자화는 [0, 6] 같은 치우친 범위를 [0, 255] 전체에 펼친다. 대칭 양자화는 실수 0을 정수 0에 고정하고 양쪽을 같은 폭으로 나눈다. (출처: 직접 작성)_

`quantize_dynamic`으로 `nn.Linear(4, 3)` 하나를 INT8로 바꾸고 저장된 값을 꺼내 보면 수식이 그대로 보인다.

```python
m = nn.Sequential(nn.Linear(4, 3))
qm = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
w = qm[0].weight()
print("dtype:", w.dtype, "| qscheme:", w.qscheme())
print("scale:", w.q_scale(), "| zero_point:", w.q_zero_point())
print("int_repr:\n", w.int_repr())
print("원래 가중치:\n", m[0].weight.data)
print("복원(dequantize):\n", w.dequantize())
print("최대 오차:", (w.dequantize() - m[0].weight.data).abs().max().item(), "<= scale/2 =", w.q_scale() / 2)
```

```text
dtype: torch.qint8 | qscheme: torch.per_tensor_affine
scale: 0.003227628068998456 | zero_point: 0
int_repr:
 tensor([[  -1,   83, -128, -114],
        [ -60,   42,   -3,  123],
        [ -14,   41,  -47,  -30]], dtype=torch.int8)
원래 가중치:
 tensor([[-0.0037,  0.2682, -0.4115, -0.3680],
        [-0.1926,  0.1341, -0.0099,  0.3964],
        [-0.0444,  0.1323, -0.1511, -0.0983]])
복원(dequantize):
 tensor([[-0.0032,  0.2679, -0.4131, -0.3679],
        [-0.1937,  0.1356, -0.0097,  0.3970],
        [-0.0452,  0.1323, -0.1517, -0.0968]])
최대 오차: 0.0016138255596160889 <= scale/2 = 0.001613814034499228
```

가중치의 최대 절댓값 0.4115를 127.5칸으로 나눈 값이 scale 0.003228이다. -0.4115는 정확히 -127.5칸에 놓여 -128로 반올림되고 이 원소의 오차가 $$s/2$$와 같다. 출력의 마지막 자리 차이는 FP32 반올림 오차이다. qscheme은 `per_tensor_affine`으로 찍히지만 zero point가 0이므로 실제로는 대칭이다.

### per-tensor와 per-channel

per-tensor는 텐서 하나에 scale 하나를 쓴다. per-channel은 conv·linear 가중치의 출력 채널마다 scale을 따로 둔다. 출력 채널 $$c$$의 결과는 그 채널의 가중치로만 만들어지므로, 채널별 scale은 결과에 곱해 주기만 하면 된다. activation은 입력 채널을 따라 더해지므로 per-channel로 두기 어렵고 보통 per-tensor를 쓴다.

![채널별 가중치 범위](/assets/img/posts/pytorch-quantization-ptq-qat/per-channel-range.webp)
_그림 2. 학습한 CIFAR-10 ResNet-18에서 BN을 접은 conv 가중치의 출력 채널별 최대 절댓값이다. 첫 conv는 최대와 최소 채널의 차이가 12.4배이다. per-tensor로 양자화하면 작은 채널은 정수 몇 칸만 쓰게 된다. (출처: 직접 작성)_

그림 2의 첫 conv에서 가장 작은 채널은 per-tensor scale로 보면 [-128, 127] 가운데 약 ±10칸만 쓴다. per-channel이면 모든 채널이 ±127칸을 쓴다. Conv와 BN을 융합(fusion)하면 BN의 $$\gamma/\sigma$$가 채널마다 가중치에 곱해지므로 채널 간 차이가 더 벌어진다. 융합 전 같은 conv에서는 이 비가 4.6배였다. 이론상 per-channel이 유리하다. 그런데 도입부의 실험에서는 per-channel이 더 나빴다. 4장에서 원인을 찾는다.

## 2. 방식 지도: 무엇을 언제 정하나

세 방식은 가중치와 activation의 qparams를 정하는 시점이 다르다.

| 방식 | 가중치 | activation qparams | 데이터 | 학습 | 맞는 모델 |
|---|---|---|---|---|---|
| dynamic | 미리 INT8로 변환 | 실행 중 배치마다 min/max로 계산 | 필요 없음 | 없음 | Linear·LSTM 위주(Transformer, RNN) |
| static PTQ | 미리 INT8로 변환 | calibration 데이터로 미리 고정 | 수백~수천 개 | 없음 | CNN 등 activation 분포가 안정한 모델 |
| QAT | 학습 중 fake quant, 끝나고 INT8로 변환 | 학습 중 이동 평균으로 정하고 고정 | 학습 데이터 | 미세조정 | PTQ로 정확도가 많이 떨어지는 경우, 저비트 |

**dynamic quantization**은 activation을 실행할 때마다 양자화하므로 calibration이 필요 없다. 대신 매 호출마다 min/max를 구하는 비용이 들고 연산 사이에는 FP32로 돌아온다. **static PTQ**는 observer를 넣은 모델에 대표 데이터를 흘려 activation 범위를 기록하고(calibration), 그 값으로 고정한 INT8 모델을 만든다. 연산과 연산 사이도 INT8로 이어진다. QAT는 학습 그래프에 quantize→dequantize를 흉내 내는 fake quant를 넣고 미세조정해서 모델이 반올림 오차에 맞춰 가중치를 옮기게 한다. fake quant의 `round`는 기울기가 0이므로 backward는 STE(straight-through estimator)로 통과시킨다. 이 부분은 [STE 글]({% post_url 2025-05-12-pytorch-straight-through-estimator %})에서 자세히 다룬다.

PyTorch의 fake quant 연산 `torch.fake_quantize_per_tensor_affine`으로 STE를 확인한다. 정수 범위는 [-8, 7], scale은 0.05이고 실수로는 [-0.40, 0.35]에 해당한다.

```python
x = torch.tensor([-1.0, -0.26, 0.0, 0.13, 0.5, 1.2], requires_grad=True)
scale, zp = 0.05, 0                                 # 정수 [-8, 7] -> 실수 [-0.40, 0.35]
y = torch.fake_quantize_per_tensor_affine(x, scale, zp, quant_min=-8, quant_max=7)
y.sum().backward()
```

```text
x     : [-1.0, -0.25999999046325684, 0.0, 0.12999999523162842, 0.5, 1.2000000476837158]
fq(x) : [-0.4, -0.25, 0.0, 0.15, 0.35, 0.35]
grad  : [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
```

forward는 격자 위의 값을 FP32로 돌려준다. backward의 기울기는 범위 안에서 1, 잘린 원소에서 0이다. clipped STE와 같은 규칙이다.

## 3. PyTorch 2.11의 양자화 도구 현황

PyTorch의 양자화 API는 세 갈래이고, 2.11에서 권장 경로가 torchao로 옮겨 갔다.

1. eager mode `torch.ao.quantization`: `QuantStub`·`DeQuantStub`을 모델에 직접 넣고 `prepare`→calibration→`convert`로 모듈을 교체한다. 이 글의 실습 대부분이 이 API이다.
2. FX graph mode `torch.ao.quantization.quantize_fx`: `prepare_fx`·`convert_fx`로 그래프를 자동 변환한다.
3. PT2E: `torch.export`로 ATen 그래프를 잡고, 백엔드별 `Quantizer`가 어디에 observer를 넣을지 정한다. `prepare_pt2e`→calibration→`convert_pt2e` 뒤 Inductor가 INT8 커널로 낮춘다.

PyTorch 2.11의 `torch/ao/quantization/utils.py`에는 `DEPRECATION_WARNING`이 있고, `quantize.py`의 `quantize`·`quantize_dynamic`·`prepare`·`convert`에 `@typing_extensions.deprecated`로 붙어 있다. 경고 문장은 다음과 같이 시작한다.

```text
torch.ao.quantization is deprecated and will be removed in 2.10.
For migrations of users:
1. Eager mode quantization (torch.ao.quantization.quantize, torch.ao.quantization.quantize_dynamic), please migrate to use torchao eager mode quantize_ API instead
2. FX graph mode quantization (torch.ao.quantization.quantize_fx.prepare_fx,torch.ao.quantization.quantize_fx.convert_fx, please migrate to use torchao pt2e quantization API instead (prepare_pt2e, convert_pt2e)
...
```

경고에는 2.10에서 제거한다고 적혀 있지만 2.11에도 API는 남아 있고 동작한다. PyTorch 2.11 기준 권장 경로는 다음과 같다.

- 가중치·activation 양자화를 모듈 단위로 바로 적용: torchao `quantize_(model, config)`. `Int8WeightOnlyConfig`, `Int8DynamicActivationInt8WeightConfig`, `Int4WeightOnlyConfig` 등 config 객체로 방식을 고른다. 주로 LLM·GPU를 겨냥한다.
- 그래프 단위 static 양자화와 QAT: torchao의 PT2E(`torchao.quantization.pt2e`의 `prepare_pt2e`, `prepare_qat_pt2e`, `convert_pt2e`)와 백엔드 quantizer(`X86InductorQuantizer` 등).

eager mode API로 실습하는 이유는 두 가지이다. INT8 모듈(`QuantizedConv2d`, `DynamicQuantizedLinear`)이 scale·zero point를 그대로 보여 줘서 내부를 들여다보기 쉽다. 그리고 지금도 별도 컴파일 없이 CPU INT8 커널로 돈다. 4장 끝과 5장에서 같은 모델을 torchao 경로로도 돌린다.

이 빌드의 양자화 엔진은 하나뿐이다.

```python
print(torch.backends.quantized.supported_engines, torch.backends.quantized.engine)
```

```text
['onednn'] onednn
```

x86 서버용 엔진 `fbgemm`·`x86`과 모바일용 `qnnpack`은 이 Windows 빌드에 없다. 아래 실험의 INT8 커널은 모두 oneDNN이다.

## 4. 실습

### (a) dynamic quantization: Transformer 인코더와 LSTM

BERT 계열 인코더 블록 6개(d=512, head 8, FFN 2048)를 `nn.Linear`로 직접 만들고 2층 LSTM(hidden 512)과 함께 `quantize_dynamic`으로 바꾼다. 입력은 배치 8, 길이 128이다. 지연 시간은 CPU 8스레드에서 `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=2.0)`의 중앙값이다. 아래 코드에서 모델 정의와 측정 함수는 생략했다.

```python
for name, model, x in [("Encoder(6층, d=512)", Encoder().eval(), torch.randn(8, 128, 512)),
                       ("LSTM(2층, h=512)", LSTMNet().eval(), torch.randn(8, 128, 256))]:
    qmodel = torch.ao.quantization.quantize_dynamic(model, {nn.Linear, nn.LSTM}, dtype=torch.qint8)
    with torch.inference_mode():
        y, yq = model(x), qmodel(x)
        rel = ((y - yq).norm() / y.norm()).item()
        cos = nn.functional.cosine_similarity(y.flatten(), yq.flatten(), dim=0).item()
        t32, t8 = bench(model, x), bench(qmodel, x)
    ...
```

```text
[Encoder(6층, d=512)] 입력 (8, 128, 512)
  크기  FP32   75.7 MB -> INT8   19.1 MB
  지연  FP32  381.5 ms -> INT8  239.2 ms (x1.59)
  출력  상대오차 0.0142, cos 0.99991
[LSTM(2층, h=512)] 입력 (8, 128, 256)
  크기  FP32   15.2 MB -> INT8    3.8 MB
  지연  FP32   77.6 ms -> INT8   94.2 ms (x0.82)
  출력  상대오차 0.0169, cos 0.99986
LSTMNet(
  (lstm): DynamicQuantizedLSTM(256, 512, num_layers=2, batch_first=True)
  (fc): DynamicQuantizedLinear(in_features=512, out_features=256, dtype=torch.qint8, qscheme=torch.per_tensor_affine)
)
```

두 모델 모두 크기가 1/4로 줄었고 출력의 상대 오차는 1.4~1.7%이다. 속도는 갈렸다. 인코더는 행렬곱이 시간 대부분을 차지해서 1.59배 빨라졌다. LSTM은 오히려 18% 느려졌다. 시간 단계마다 작은 행렬곱(배치 8 × 512)을 128번 순서대로 돌리므로 단계마다 activation을 양자화하는 비용이 INT8 행렬곱으로 아낀 시간보다 컸던 것으로 보인다. 이 측정은 oneDNN 엔진 기준이고, fbgemm 엔진이 있는 빌드에서는 결과가 다를 수 있다(이 환경에서는 재지 못했다). dynamic quantization은 크기를 확실히 줄이지만 속도는 모델 구조와 엔진을 함께 놓고 재 봐야 한다.

같은 인코더를 권장 경로인 torchao `quantize_`로도 바꿨다. 별도 실행이라 FP32 기준 시간이 위와 다르다(아래 주의 참고).

```python
for name, cfg in [("torchao int8 dyn-act/int8 weight", Int8DynamicActivationInt8WeightConfig()),
                  ("torchao int8 weight-only", Int8WeightOnlyConfig())]:
    m = copy.deepcopy(model); quantize_(m, cfg)
    rows += [(name, m), (name + " + compile", torch.compile(m))]
```

```text
FP32 eager                                 534.9 ms  상대오차 0.0000
FP32 + compile                             509.1 ms  상대오차 0.0000
torchao int8 dyn-act/int8 weight         50213.0 ms  상대오차 0.0074
torchao int8 dyn-act/int8 weight + compile 50975.2 ms  상대오차 0.0074
torchao int8 weight-only                   577.5 ms  상대오차 0.0027
torchao int8 weight-only + compile         512.5 ms  상대오차 0.0027
```

torchao의 INT8 dynamic activation 경로는 이 CPU에서 FP32보다 약 94배 느렸다. weight-only는 FP32와 속도가 비슷했다. torchao의 이 config들은 CUDA 커널과 Inductor가 만드는 GPU 코드를 주로 겨냥하고, Windows CPU에서는 빠른 INT8 커널 없이 느린 일반 경로로 도는 것으로 보인다(이 환경에서 원인을 더 추적하지 않았다). 크기는 eager mode와 비슷한 19.2 MB였다. torchao 문서가 x86 CPU용으로 안내하는 경로는 PT2E + `X86InductorQuantizer`이다. 이 경로는 5장에서 측정한다.

FP32 인코더가 첫 실행에서 381.5 ms, 두 번째 실행에서 534.9 ms로 나왔다. 두 실행 모두 다른 실험과 겹치지 않게 돌렸지만 같은 컴퓨터에서 다른 작업이 CPU를 같이 쓰고 있었다. 그래서 속도는 같은 실행 안의 상대 비교로만 읽는다.

### (b) static PTQ: CIFAR-10 ResNet-18

기준 모델은 torchvision의 quantizable ResNet-18(`torchvision.models.quantization.resnet18`)이다. 이 클래스에는 `QuantStub`·`DeQuantStub`, residual 덧셈을 INT8로 하는 `FloatFunctional`, `fuse_model()`이 이미 들어 있다. CIFAR-10에 맞게 첫 conv를 3×3·stride 1로 바꾸고 maxpool을 없앴다. RTX 3060에서 15 epoch(BF16 autocast, OneCycle, label smoothing 0.1) 학습해 테스트 정확도 92.85%의 FP32 모델을 만들었다.

```text
epoch 14 loss 0.612 test acc 92.33% (202s)
epoch 15 loss 0.609 test acc 92.85% (217s)
```

static PTQ는 융합, observer 삽입, calibration, 변환의 네 단계로 진행한다.

```python
def ptq(fp32, calib_x, qconfig=None, bs=128):
    m = copy.deepcopy(fp32).eval()
    m.fuse_model(is_qat=False)                       # Conv+BN+ReLU 융합
    m.qconfig = qconfig or tq.get_default_qconfig("x86")
    tq.prepare(m, inplace=True)                      # observer 삽입
    with torch.inference_mode():
        for k in range(0, calib_x.size(0), bs):      # calibration: 범위만 기록
            m(calib_x[k:k+bs])
    tq.convert(m, inplace=True)                      # INT8 모듈로 교체
    return m
```

먼저 엔진 이름에 맞춰 `get_default_qconfig("onednn")`으로 calibration 크기를 바꿔 가며 돌렸다. calibration 데이터는 학습 세트에서 뽑았고 정확도는 테스트 세트 10,000장으로 쟀다.

```text
onednn 기본 qconfig: QConfig(activation=functools.partial(<class 'torch.ao.quantization.observer.HistogramObserver'>, reduce_range=False){}, weight=functools.partial(<class 'torch.ao.quantization.observer.PerChannelMinMaxObserver'>, dtype=torch.qint8, qscheme=torch.per_channel_symmetric){})
FP32 정확도: 92.85%
PTQ 기본 qconfig, calibration    16장: 91.65%  (calib+convert 10.7s)
PTQ 기본 qconfig, calibration   128장: 91.71%  (calib+convert 11.2s)
PTQ 기본 qconfig, calibration  1024장: 91.61%  (calib+convert 16.6s)
PTQ act MinMax / w per-tensor   : 92.67%
PTQ act MinMax / w per-channel  : 91.75%
PTQ act Histogram / w per-tensor: 92.60%
```

calibration은 16장으로도 충분했다. 16장과 1024장의 정확도 차이는 0.1%p 안쪽이다. 문제는 granularity에 있다. observer를 바꿔도 per-channel이면 91.6~91.8%, per-tensor면 92.6~92.7%이다. 그림 2의 분포로는 per-channel이 더 좋아야 한다.

변환된 블록을 출력해 보면 BN과 ReLU가 conv에 흡수되고 덧셈에도 scale·zero point가 붙어 있다.

```text
QuantizableBasicBlock(
  (conv1): QuantizedConvReLU2d(64, 64, kernel_size=(3, 3), stride=(1, 1), scale=0.008568407036364079, zero_point=0, padding=(1, 1))
  (bn1): Identity()
  (relu): Identity()
  (conv2): QuantizedConv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), scale=0.019845720380544662, zero_point=143, padding=(1, 1))
  (bn2): Identity()
  (add_relu): QFunctional(
    scale=0.013480627909302711, zero_point=0
    (activation_post_process): Identity()
  )
)
```

ReLU가 붙은 conv의 출력은 zero point가 0이고, ReLU가 없는 `conv2` 출력은 음수도 있어서 zero point가 143이다. 1장의 비대칭 양자화가 그대로 나타난다.

### per-channel이 더 나빴던 이유: VNNI와 reduce_range

실행 중에 다음 경고가 떴다.

```text
UserWarning: Default qconfig of oneDNN backend with reduce_range of false may have accuracy issues on CPU without Vector Neural Network Instruction support.
```

`torch/ao/quantization/qconfig.py`의 `get_default_qconfig`는 `torch.cpu._is_vnni_supported()`가 거짓이면 이 경고를 낸다. 이 컴퓨터의 Ryzen 7 5800X는 AVX2까지만 있고 AVX-512 VNNI가 없다. 여기서 의심한 것은 정수 누적의 포화(saturation)이다. VNNI가 없는 x86 CPU의 INT8 내적은 보통 `vpmaddubsw` 명령을 쓴다. 이 명령은 u8×s8 곱 두 개를 더해 16비트 부호 있는 정수에 담고, 넘치면 32767에서 자른다. activation이 [0, 255], 가중치가 [-128, 127]이면 곱 두 개의 합은 최대 $$2 \times 255 \times 128 = 65280$$으로 16비트를 넘는다. per-channel은 작은 채널의 가중치도 ±127까지 펼치므로 큰 정수 곱이 더 자주 나온다. observer의 `reduce_range`는 activation을 7비트([0, 127])로 줄여 합을 $$2 \times 127 \times 128 = 32512$$ 아래로 묶는다. observer 문서도 이 옵션을 "instruction overflow를 피하는 데 필요할 때가 있다"고 설명한다.

두 가지로 확인한다. `reduce_range`를 켜 보고, 같은 qparams로 INT8 커널 대신 FP32에서 fake quant만 돌린 시뮬레이션 정확도와 비교한다. 시뮬레이션에는 16비트 포화가 없다.

```python
def qc(rr, per_channel):
    w = (PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric) if per_channel
         else MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric))
    return tq.QConfig(HistogramObserver.with_args(dtype=torch.quint8, reduce_range=rr), w)
# simulated(): 같은 observer로 범위를 잡고 FakeQuantize만 넣은 FP32 모델 (전체 코드는 실험 폴더 ptq_rr.py)
```

```text
CPU capability: AVX2
w per-tensor  | act reduce_range=False | INT8 커널 92.60% | fake quant 시뮬레이션 92.78%
w per-tensor  | act reduce_range=True  | INT8 커널 92.80% | fake quant 시뮬레이션 92.81%
w per-channel | act reduce_range=False | INT8 커널 91.61% | fake quant 시뮬레이션 92.83%
w per-channel | act reduce_range=True  | INT8 커널 92.85% | fake quant 시뮬레이션 92.84%
```

per-channel + `reduce_range=False`만 INT8 커널과 시뮬레이션이 1.2%p 벌어진다. 나머지 세 조합은 차이가 0.2%p 이하이다. 같은 qparams에서 수학적 결과(시뮬레이션)는 멀쩡하고 커널 결과만 나쁘므로 원인은 양자화 오차가 아니라 커널의 정수 누적에 있다. `reduce_range=True`로 바꾸면 per-channel이 92.85%로 FP32와 같아진다. activation 비트를 하나 버렸는데도 시뮬레이션 정확도는 그대로이다. 이 모델에서는 7비트 activation으로도 충분했다.

`get_default_qconfig("x86")`(fbgemm 계열 기본값)은 처음부터 `HistogramObserver(reduce_range=True)` + per-channel 가중치이다. 이후 실험에서는 엔진을 oneDNN 그대로 두고 qconfig만 `"x86"`용으로 쓴다. VNNI가 있는 CPU(Intel Cascade Lake 이후, AMD Zen 4 이후)에서는 `reduce_range=False`로 8비트를 다 쓸 수 있다.

### (c) QAT: fake quant로 3 epoch 미세조정

QAT는 같은 FP32 모델에서 출발한다. `fuse_model(is_qat=True)`는 BN을 접지 않고 `ConvBnReLU2d`로 묶어 학습 중에도 BN 통계를 갱신한다. `prepare_qat`가 가중치와 activation에 `FakeQuantize`를 넣는다. fake quant는 GPU에서도 돌므로 미세조정은 RTX 3060에서 하고 변환만 CPU에서 한다.

```python
m = copy.deepcopy(fp32).train()
m.fuse_model(is_qat=True)
m.qconfig = tq.get_default_qat_qconfig("x86")     # activation: quint8, reduce_range=True
tq.prepare_qat(m, inplace=True)                   # FakeQuantize 삽입
m.to("cuda")
# SGD lr 0.01, cosine, 3 epoch. 마지막 epoch에는 observer와 BN 통계를 고정한다
for ep in range(EPOCHS):
    if ep == EPOCHS - 1:
        m.apply(tq.disable_observer)
        m.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
    ...
m.to("cpu").eval()
q = tq.convert(m)                                 # INT8 모듈로 교체
```

```text
W8A8 PTQ(calibration 1024장, fake quant) 정확도: 92.80%
ConvBnReLU2d(
  64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
  (bn): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (weight_fake_quant): FusedMovingAvgObsFakeQuantize(
    fake_quant_enabled=tensor([1], device='cuda:0'), observer_enabled=tensor([1], device='cuda:0'), scale=tensor([1.], device='cuda:0'), zero_point=tensor([0], device='cuda:0', dtype=torch.int32), dtype=torch.qint8, quant_min=-128, quant_max=127, qscheme=torch.per_channel_symmetric, reduce_range=False
    (activation_post_process): MovingAveragePerChannelMinMaxObserver(min_val=tensor([], device='cuda:0'), max_val=tensor([], device='cuda:0'))
  )
  (activation_post_process): FusedMovingAvgObsFakeQuantize(
    fake_quant_enabled=tensor([1], device='cuda:0'), observer_enabled=tensor([1], device='cuda:0'), scale=tensor([1.], device='cuda:0'), zero_point=tensor([0], device='cuda:0', dtype=torch.int32), dtype=torch.quint8, quant_min=0, quant_max=127, qscheme=torch.per_tensor_affine, reduce_range=True
    (activation_post_process): MovingAverageMinMaxObserver(min_val=inf, max_val=-inf)
  )
)
QAT W8 epoch 1 loss 0.590 fake quant test acc 92.56% (47s)
QAT W8 epoch 2 loss 0.563 fake quant test acc 92.73% (94s)
QAT W8 epoch 3 loss 0.559 fake quant test acc 92.99% (140s)
QAT -> INT8 변환(CPU onednn 커널) 정확도: 93.01%
```

`ConvBnReLU2d` 안에 가중치용(per-channel, [-128, 127])과 출력 activation용([0, 127], `reduce_range=True`) fake quant가 하나씩 들어간다. 학습 전 scale은 1이고, observer가 이동 평균으로 범위를 채운다. QAT 후 INT8 모델은 93.01%로 FP32(92.85%)보다 0.16%p 높다. 이 차이는 양자화를 견디는 능력이 생겨서라기보다 3 epoch 더 학습한 효과일 수 있다. FP32를 같은 조건으로 3 epoch 더 학습한 대조군은 돌리지 않았다. INT8에서는 PTQ가 이미 FP32와 같았으므로, 이 모델에서 QAT로 얻은 실질 이득은 없다고 보는 편이 맞다.

### QAT가 필요해지는 곳: 2비트 가중치

INT8로는 PTQ와 QAT의 차이가 드러나지 않는다. 같은 스크립트로 가중치 비트만 줄여 fake quant 정확도(activation은 8비트 그대로)를 쟀다. 4비트·3비트는 PTQ만 확인했다.

```python
qmax = 2 ** (wbits - 1) - 1                   # 4bit: [-8, 7], 2bit: [-2, 1]
w = FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver,
    quant_min=-qmax - 1, quant_max=qmax, dtype=torch.qint8, qscheme=torch.per_channel_symmetric)
```

```text
W4A8 PTQ(calibration 1024장, fake quant) 정확도: 92.33%
W3A8 PTQ(calibration 1024장, fake quant) 정확도: 91.80%
W2A8 PTQ(calibration 1024장, fake quant) 정확도: 12.32%
QAT W2 epoch 1 loss 0.673 fake quant test acc 88.16% (48s)
QAT W2 epoch 2 loss 0.670 fake quant test acc 87.83% (95s)
QAT W2 epoch 3 loss 0.640 fake quant test acc 90.79% (141s)
```

per-channel 4비트까지는 PTQ도 92.33%로 0.5%p만 떨어진다. 2비트([-2, 1], 네 값)에서 PTQ는 12.32%로 무너진다. 같은 설정의 QAT는 3 epoch 만에 90.79%까지 회복한다. 가중치가 반올림 격자에 맞춰 옮겨 가는 효과가 저비트에서 드러난다.

이 저비트 실험은 FP32에서 fake quant로 흉내 낸 정확도이다. eager mode에는 4비트 이하 conv 커널이 없어서 실제 INT4·INT2 모델로 변환해 속도를 재지는 못했다.

## 5. 측정: 정확도·크기·CPU 지연 시간

측정은 CPU 8스레드에서 했다. 입력은 CIFAR-10 테스트 이미지 배치 1·32, 지연 시간은 워밍업 3회 뒤 `Timer.blocked_autorange(min_run_time=3.0)`의 중앙값이다. 크기는 `state_dict`를 `torch.save`한 바이트 수이다. 정확도는 4장의 값이고, compile 행의 정확도는 아래 `pt2e_bench.py` 실행에서 잰 값이다.

```text
모델                              크기MB   bs=1 ms  bs=32 ms
FP32 eager                      44.8     17.84    462.55
dynamic (fc만 INT8)              44.8     17.66    459.86
static PTQ eager INT8           11.3      7.82    163.36
QAT eager INT8                  11.3      8.07    163.44
FP32 + torch.compile             nan     17.17    343.22
PT2E PTQ + Inductor INT8         nan     16.88    343.19
```

| 방식 | 정확도 | 크기 | bs=1 | bs=32 |
|---|---|---|---|---|
| FP32 eager | 92.85% | 44.8 MB | 17.84 ms | 462.55 ms |
| dynamic (fc만 INT8) | - | 44.8 MB | 17.66 ms | 459.86 ms |
| static PTQ INT8 (`x86` qconfig) | 92.85% | **11.3 MB** | **7.82 ms** | **163.36 ms** |
| QAT INT8 (3 epoch) | **93.01%** | **11.3 MB** | 8.07 ms | 163.44 ms |
| FP32 + `torch.compile` | 92.85% | - | 17.17 ms | 343.22 ms |

static INT8은 크기가 1/4이고 배치 32에서 2.8배 빠르다. dynamic quantization은 ResNet에서 마지막 `fc`만 바꾸므로 크기도 속도도 그대로이다. conv 위주 모델에는 static이 맞다.

위 출력의 PT2E INT8 행은 FP32 + compile과 시간이 같아서 표에서 뺐다. torchao의 x86 Inductor 튜토리얼은 `torch._inductor.config.freezing = True`를 켜고 컴파일하라고 안내한다. freezing은 가중치를 상수로 접어 Inductor가 quantize·dequantize와 conv를 묶은 INT8 패턴을 찾게 한다. 같은 PT2E 모델을 freezing을 끈 상태와 켠 상태로 다시 쟀다(`pt2e_bench.py`, 별도 실행).

```python
for freezing in [False, True]:
    icfg.freezing = freezing          # torch._inductor.config
    torch._dynamo.reset()
    for name, base in [("FP32", fp32), ("PT2E INT8", gm)]:
        cm = torch.compile(copy.deepcopy(base))
        ...
```

```text
PT2E q/dq 그래프(컴파일 전) 정확도: 92.85%
freezing=False FP32       정확도 92.85%  bs=1  16.51 ms  bs=32  337.93 ms
freezing=False PT2E INT8  정확도 92.85%  bs=1  17.27 ms  bs=32  344.50 ms
freezing=True  FP32       정확도 92.85%  bs=1  12.13 ms  bs=32  294.41 ms
freezing=True  PT2E INT8  정확도 92.85%  bs=1  12.13 ms  bs=32  297.94 ms
```

PT2E 경로의 정확도는 92.85%로 FP32와 같다. `get_default_x86_inductor_quantization_config`의 `reduce_range` 기본값은 `False`이고, 소스 주석에는 VNNI가 없는 CPU에서는 `True`로 두라고 적혀 있다. 그런데도 정확도가 떨어지지 않았다. 4장의 포화가 eager mode oneDNN 커널에서만 나타났다는 뜻이다. freezing을 켜면 FP32와 INT8이 모두 빨라지지만 INT8은 FP32 + freezing보다 빠르지 않았다. 정확도가 FP32와 소수 둘째 자리까지 같고 속도도 같으므로 이 AVX2 CPU에서는 INT8 conv 패턴이 적용되지 않고 dequantize 뒤 FP32 conv로 돈 것으로 보인다. 생성 코드까지 열어 원인을 확인하지는 못했다. 이 CPU에서 가장 빠른 INT8 경로는 eager mode의 oneDNN 모듈이었다.

![CPU 추론 결과](/assets/img/posts/pytorch-quantization-ptq-qat/results.webp)
_그림 3. 배치 32 CPU 지연 시간과 정확도이다. eager mode static INT8(PTQ·QAT)은 FP32 eager보다 2.8배 빠르고 정확도가 같거나 높다. PT2E INT8은 freezing을 켜도 FP32 + compile과 비슷하다. (출처: 직접 작성)_

## 6. 함정과 체크리스트

- **엔진과 CPU 명령어를 먼저 확인한다.** `torch.backends.quantized.supported_engines`와 `torch.backends.cpu.get_cpu_capability()`를 찍는다. VNNI가 없는 CPU에서 `reduce_range=False` qconfig를 쓰면 정수 누적이 포화해 정확도가 떨어진다. 이 글에서는 1.2%p였다. INT8 커널 정확도를 fake quant 시뮬레이션과 비교하면 양자화 오차와 커널 문제를 가를 수 있다.
- **calibration 데이터는 많지 않아도 된다.** 이 모델은 16장이든 1024장이든 정확도가 거의 같았다. 대신 실제 입력 분포와 같은 전처리를 거친 데이터를 써야 한다.
- **eager mode는 모델을 고쳐야 한다.** `QuantStub`·`DeQuantStub`을 넣고, `x + y`는 `FloatFunctional.add`로, 재사용하는 ReLU는 따로 나눠야 융합과 변환이 된다. torchvision의 `models.quantization` 아래 모델은 이 작업이 되어 있다. 직접 만든 모델이면 PT2E가 그래프에서 자동으로 처리한다.
- **QAT 융합은 `is_qat=True`로 한다.** 학습 모드에서 BN을 접으면 BN 통계가 갱신되지 않는다. 마지막 epoch 근처에서 `disable_observer`와 `freeze_bn_stats`로 scale과 BN을 고정해야 변환한 모델이 학습 끝의 fake quant 모델과 같아진다.
- **dynamic quantization이 늘 빠르지는 않다.** LSTM은 oneDNN에서 18% 느려졌다. 크기만 목적이면 상관없지만 속도가 목적이면 재 본다.
- **torchao config가 CPU에서 빠르다고 가정하지 않는다.** `Int8DynamicActivationInt8WeightConfig`는 이 CPU에서 FP32보다 94배 느렸다. x86 CPU용 권장 경로는 PT2E + `X86InductorQuantizer` + `torch.compile`(freezing)이지만, 이 AVX2 CPU에서는 FP32 + compile보다 빠르지 않았다. 배포할 CPU에서 FP32 + compile과 나란히 재 본다.
- **QAT 이득은 대조군과 비교한다.** QAT는 추가 학습을 포함하므로 같은 epoch만큼 FP32를 더 학습한 모델과 비교해야 양자화 적응 효과만 볼 수 있다.
- **eager mode API는 deprecated이다.** PyTorch 2.11은 경고만 내고 동작하지만 새 코드는 torchao(`quantize_`, PT2E)로 작성한다.

## 7. 정리

양자화는 실수 범위를 정수 격자에 맞추는 scale·zero point를 언제 정하느냐로 나뉜다. dynamic은 activation 범위를 실행 중에, static PTQ는 calibration으로 미리, QAT는 학습 중에 정한다. CIFAR-10 ResNet-18에서 INT8 static PTQ는 `reduce_range`만 맞추면 FP32와 같은 92.85%였고, QAT가 필요한 지점은 2비트 가중치처럼 PTQ가 무너지는 저비트였다. 같은 INT8 모델이라도 CPU 명령어(VNNI)와 엔진(oneDNN, fbgemm)에 따라 정확도와 속도가 달라진다. 숫자는 배포할 하드웨어에서 다시 재야 한다.

양자화 입문과 가지치기는 [가지치기와 양자화]({% post_url 2025-07-24-pruning-and-quantization %}), ViT의 PTQ 연구는 [PTQ for ViT 리뷰]({% post_url 2025-11-18-ptq-vit %})에 있다. 다음 글은 [모델 배포 경로 비교: TorchScript, torch.export, ONNX, TensorRT]({% post_url 2026-12-11-pytorch-deployment-export-onnx-tensorrt %})이다.

## 참고 자료

- [PyTorch 문서: Quantization](https://docs.pytorch.org/docs/stable/quantization.html)
- [torchao 문서: Quantization Overview](https://docs.pytorch.org/ao/stable/contributing/quantization_overview.html)
- [torchao issue #2259: torch.ao.quantization 이전 계획](https://github.com/pytorch/ao/issues/2259)
- [torchao 튜토리얼: PT2E Quantization with X86 Backend through Inductor](https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_x86_inductor.html)
- [torchao 튜토리얼: PT2E Quantization-Aware Training](https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_qat.html)
- PyTorch 소스: [torch/ao/quantization/observer.py](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/observer.py)(`_calculate_qparams`, `reduce_range`), [torch/ao/quantization/qconfig.py](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/qconfig.py)(`get_default_qconfig`, VNNI 경고), [torch/ao/quantization/fake_quantize.py](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/fake_quantize.py), [torch/ao/quantization/utils.py](https://github.com/pytorch/pytorch/blob/main/torch/ao/quantization/utils.py)(`DEPRECATION_WARNING`)
- torchvision 소스: [torchvision/models/quantization/resnet.py](https://github.com/pytorch/vision/blob/main/torchvision/models/quantization/resnet.py)
- torchao 소스: [torchao/quantization/quant_api.py](https://github.com/pytorch/ao/blob/main/torchao/quantization/quant_api.py)(`quantize_`, `Int8DynamicActivationInt8WeightConfig`), [torchao/quantization/pt2e/quantizer/x86_inductor_quantizer.py](https://github.com/pytorch/ao/blob/main/torchao/quantization/pt2e/quantizer/x86_inductor_quantizer.py)
- Jacob, B. et al. (2018). [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877). CVPR.
- Krishnamoorthi, R. (2018). [Quantizing deep convolutional networks for efficient inference: A whitepaper](https://arxiv.org/abs/1806.08342).
- Nagel, M. et al. (2021). [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295).
