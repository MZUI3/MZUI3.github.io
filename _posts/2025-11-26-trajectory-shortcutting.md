---
title: "[Robotics] Fast Smoothing of Manipulator Trajectories using Optimal Bounded-Acceleration Shortcuts: 포물선-직선 shortcut의 닫힌 해"
date: 2025-11-26 15:25:00 +0900
categories: [Robotics, Motion Planning]
tags: [trajectory-smoothing, shortcutting, time-optimal, bang-bang, manipulator, collision-checking, puma, asimo, icra]
description: "Fast Smoothing of Manipulator Trajectories using Optimal Bounded-Acceleration Shortcuts(ICRA 2010) 논문 리뷰. 샘플링 플래너의 꺾인 경로를 속도·가속도 한계 아래 시간 최적인 포물선-직선 shortcut으로 매끄럽게 만드는 방법, 단일 관절 닫힌 해와 다관절 동기화, 정확한 충돌 검사, PUMA·ASIMO 실험 수치를 그림과 작은 실험으로 정리한다."
math: true
---

> - **논문**: Fast Smoothing of Manipulator Trajectories using Optimal Bounded-Acceleration Shortcuts
> - **저자**: Kris Hauser, Victor Ng-Thow-Hing (Indiana University, Honda Research Institute)
> - **학회**: ICRA 2010, pp. 2493–2498
{: .prompt-tip }

> PRM이나 RRT 같은 샘플링 플래너는 빠르게 충돌 없는 경로를 찾지만, 그 결과는 **정점마다 멈춰야 정확히 따라갈 수 있는 꺾인 선**이다. 그대로 실행하면 느리고 부자연스럽다. 스플라인 피팅은 원래 경로를 벗어나 충돌할 수 있고, 수치 궤적 최적화는 반복마다 충돌 검사를 해야 해서 비싸다. 이 논문은 로봇공학과 애니메이션에서 오래 쓰인 shortcut 휴리스틱을 두 가지로 바꾼다. 구성 공간이 아니라 구성·속도 상태 공간에서 동작하고, 직선 대신 **속도·가속도 한계 아래 시간 최적인 포물선-직선 구간**을 shortcut으로 쓴다. 주요 기여는 이 구간의 닫힌 해이다. PUMA와 ASIMO에서 몇 초의 계산으로 실행 시간을 평균 40~46% 줄였다.

## 1. 문제: 빠르고, 안전하고, 자연스러운 움직임을 한 번에

고자유도 로봇이 사람 환경에서 움직이려면 세 가지를 동시에 만족해야 한다. 계획이 빨라야 하고(속도), 충돌이 없어야 하며(안전), 보기에 부자연스럽지 않아야 한다(미감). 비용 함수 최적화(장애물 포텐셜, 시간, 토크, 에너지)는 품질이 좋지만 반복마다 수백~수천 지점의 충돌 질의가 필요해 실시간으로 쓰기에는 너무 느리다. Figure 1의 경로 하나를 충돌 검사하는 데만 0.15초가 걸린다. shortcut은 최적성은 없지만 빠르고 구현이 쉬우며 실제로 품질 좋은 경로를 낸다.

![PUMA가 테이블 아래 컵을 잡는 경로](/assets/img/posts/trajectory-shortcutting/fig1.webp)
_Figure 1. 흰 점선이 샘플링 플래너가 만든 원래 엔드이펙터 경로, 주황 곡선이 무작위 shortcut 100번 뒤의 경로이다. 실행 시간이 9.4초에서 4.0초로 줄었다. (출처: Hauser & Ng-Thow-Hing, 2010)_

## 2. 방법

### 가정과 알고리즘

궤적 $$u(t)$$는 조각별 상수 가속도(포물선과 직선의 연결)로 표현된다. 이 궤적이 실현 가능하려면 (1) 구성이 충돌 없는 집합 $$\mathcal{F}$$에 있고, (2) $$\lvert u'(t) \rvert \le v_{max}$$, (3) $$\lvert u''(t) \rvert \le a_{max}$$를 원소별로 만족해야 한다. 목표는 실현 가능성을 지키며 실행 시간을 최대한 줄이는 것이다(시간 최적 궤적은 장애물에 바짝 붙으므로, 실제로는 여유 마진이나 가중 목적을 넣을 수 있다).

1. 꺾인 선 경로를 각 정점에서 멈추는 시간 최적 궤적으로 바꾼다.
2. $$N$$번 반복: 궤적 위의 두 시각 $$t_a, t_b$$를 무작위로 뽑아 상태 $$(a, c) = (u(t_a), u'(t_a))$$, $$(b, d) = (u(t_b), u'(t_b))$$를 얻고, 두 상태를 잇는 시간 최적 보간 $$s(t)$$를 계산한다. 충돌이 없으면 그 구간을 $$s$$로 바꾼다.

![shortcut 알고리즘 진행 과정](/assets/img/posts/trajectory-shortcutting/fig2.webp)
_Figure 2. (a) 샘플링 플래너의 꺾인 경로 → (b) 정점마다 멈추는 궤적으로 변환 → (c) 무작위 shortcut이 충돌해 기각 → (d), (e) 충돌 없는 shortcut 두 번을 채택 → (f) 최종 궤적. (출처: Hauser & Ng-Thow-Hing, 2010)_

1단계에서 직선 구간 하나를 따라갈 때는 보간 변수의 속도·가속도 한계를 관절별 한계를 이동량으로 나눈 값의 최솟값($$v_s = \min_k v^k_{max}/\lvert b^k - a^k \rvert$$, $$a_s$$도 같은 방식)으로 잡고, 가속 포물선 → (필요하면) 등속 직선 → 감속 포물선으로 움직인다.

### 단일 관절 시간 최적 보간

위치 $$x_1 \to x_2$$, 속도 $$v_1 \to v_2$$를 $$\lvert v \rvert \le v_{max}$$, $$\lvert a \rvert \le a_{max}$$ 아래 가장 빨리 잇는 궤적은 bang-bang 원리에 따라 네 가지 원시 동작 조합 중 하나이다. 조합은 $$P^+P^-$$, $$P^-P^+$$(가속도 부호가 반대인 포물선 둘), $$P^+L^+P^-$$, $$P^-L^-P^+$$(최대 속도 직선이 사이에 끼는 경우)이다. 조합마다 변곡 시각을 대수적으로 푼다.

- $$P^+P^-$$: 변곡 시각 $$t_P$$는 이차방정식 $$a_{max} t^2 + 2 v_1 t + \frac{v_1^2 - v_2^2}{2 a_{max}} + x_1 - x_2 = 0$$의 해 중 $$0 \le t$$이고 최고 속도 $$v_1 + a_{max} t_P$$가 한계 안인 것, 총 시간 $$T = 2 t_P + (v_1 - v_2)/a_{max}$$.
- $$P^+L^+P^-$$: 직선 구간 길이 $$t_L = \frac{v_2^2 + v_1^2 - 2 v_{max}^2}{2 v_{max} a_{max}} + \frac{x_2 - x_1}{v_{max}}$$, 가속 $$t_{P1} = (v_{max} - v_1)/a_{max}$$, 감속 구간까지 셋 다 음수가 아니어야 유효하고 $$T = t_{P1} + t_L + t_{P2}$$.
- 나머지 둘은 $$a_{max}$$(와 $$v_{max}$$)의 부호를 뒤집은 것이다.

유효한 조합 중 최소 $$T$$를 고른다. 이것이 함수 $$f(x_1, x_2, v_1, v_2, v_{max}, a_{max})$$이다. 논문은 유도 과정을 생략하고 결과 식만 적었다.

![단일 관절 시간 최적 보간의 네 가지 경우](/assets/img/posts/trajectory-shortcutting/fig5.webp)
_Figure 5. 최대 속도·가속도가 1일 때의 단일 관절 시간 최적 궤적(가로축이 시간). 네모는 포물선과 직선 구간이 바뀌는 변곡점이다. 아래 3장의 코드가 이 네 경우의 시간을 다시 계산한다. (출처: Hauser & Ng-Thow-Hing, 2010)_

### 다관절: 가장 느린 관절에 맞추는 최소 가속도 보간

관절은 독립이라고 가정하므로 가장 느린 관절이 전체 시간 $$T = \max_k f(\cdot)$$를 정하고, 나머지 관절은 **종료 시각 $$T$$를 고정한 채 가속도를 최소화하는 보간** $$g(\cdot, T, t)$$를 쓴다. 같은 네 조합마다 가속도 $$a$$를 이차방정식 $$T^2 a^2 + \sigma(2T(v_1 + v_2) + 4(x_1 - x_2)) a - (v_2 - v_1)^2 = 0$$($$\sigma = \pm 1$$) 또는 직선이 포함된 경우의 닫힌 식으로 푼다. 그런 다음 전환 시각 $$t_S = \frac{1}{2}(T + (v_2 - v_1)/a)$$가 $$[0, T]$$에 있고 최고 속도가 한계 안인지 확인한다. 모든 관절이 동시에 도착하므로 움직임이 자연스럽다.

![2관절 시간 최적 궤적](/assets/img/posts/trajectory-shortcutting/fig4.webp)
_Figure 4. 두 관절의 최대 속도·가속도가 모두 1일 때 (0, 0)에서 (3, 1)로 가는 시간 최적 궤적. (a)~(d)는 시작·끝 속도만 다르다. 네모는 x축 관절, 마름모는 y축 관절의 변곡점이고, 끝 속도가 0이 아니면 경로가 크게 휘어진다. (출처: Hauser & Ng-Thow-Hing, 2010)_

### 정확한 충돌 검사

이산화해서 점검하면 해상도 $$\epsilon$$보다 작은 침투를 놓치고, shortcut이 거듭되어 장애물에 가까워질수록 위험하다. 저자들은 Schwarzer 등의 적응형 이분법을 포물선 경로로 확장한다. 구간 $$[t_1, t_2]$$에서 로봇 기하가 움직이는 최대 작업공간 거리 $$\lambda$$를 구한다(포물선은 경로의 경계 상자 대각선으로 $$\Delta q$$를 대체). 양 끝의 장애물 거리가 $$\delta_1, \delta_2$$일 때 $$\lambda \le \delta_1 + \delta_2$$면 구간 전체에 충돌이 없음이 **보장**되고, 아니면 구간을 이분해 재귀한다. 세밀한 이산화보다 2~10배 느리지만 정확하다.

![적응형 이분법으로 하는 정확한 충돌 검사](/assets/img/posts/trajectory-shortcutting/fig6.webp)
_Figure 6. (a) 검사할 궤적 구간. (b) 양 끝의 충돌 없는 이웃(노란 상자)과 경로의 경계 상자(점선). 두 이웃이 경로를 덮지 못하면 (c) 구간을 이분해 재귀한다. (d) 오른쪽 절반을 다시 나눠 맨 오른쪽 4분의 1이 끝점 이웃 안에 있음을 확인하고, (e) 셋째 4분의 1을 나눠 다섯째·여섯째 8분의 1도 통과시킨 뒤, (f) 왼쪽 절반으로 돌아가 계속한다. (출처: Hauser & Ng-Thow-Hing, 2010)_

## 3. 코드로 보기: 보간 시간과 shortcut 효과

논문 Figure 5의 네 경우에서 단일 관절 시간 최적 보간 시간을 닫힌 해로 계산한다. 이어서 원형 장애물을 피하는 2관절 꺾인 경로에서 정점마다 멈추는 실행 시간이 shortcut으로 어떻게 줄어드는지, 남은 정점을 속도를 유지한 채 지나면 얼마나 더 줄어드는지 본다.

```python
import numpy as np, math
rng = np.random.default_rng(0)
def interp_time(x1, x2, v1, v2, vmax, amax):
    """execution time of the time-optimal 1-D trajectory under |v|<=vmax, |a|<=amax (bang-bang classes)."""
    best = math.inf
    for s in (1, -1):                                   # P+P- (s=1) and P-P+ (s=-1)
        a = s * amax
        A, B, C = a, 2 * v1, (v1 ** 2 - v2 ** 2) / (2 * a) + x1 - x2
        disc = B * B - 4 * A * C
        if disc >= 0:
            for tp in ((-B + math.sqrt(disc)) / (2 * A), (-B - math.sqrt(disc)) / (2 * A)):
                T = 2 * tp + (v1 - v2) / a
                if tp >= 0 and T >= tp and abs(v1 + a * tp) <= vmax + 1e-9: best = min(best, T)
        vm = s * vmax                                   # P+L+P- / P-L-P+
        tp1 = (vm - v1) / a; tp2 = (vm - v2) / a
        tl = (v2 ** 2 + v1 ** 2 - 2 * vm ** 2) / (2 * vm * a) + (x2 - x1) / vm
        if tp1 >= 0 and tp2 >= 0 and tl >= 0: best = min(best, tp1 + tl + tp2)
    return best
def shortcut_time(a, b, va, vb, vmax, amax):            # multi-joint: the slowest joint decides
    return max(interp_time(a[k], b[k], va[k], vb[k], vmax[k], amax[k]) for k in range(len(a)))

print("1-D time-optimal interpolants (vmax = amax = 1), the paper's Fig. 5 cases:")
for (x1, x2, v1, v2) in [(0, 1, 0, 0), (0, 3, 0, 0), (0, 0, 1, 0), (0, -0.5, 1, 1)]:
    print(f"  x {x1:>4} -> {x2:>4}, v {v1} -> {v2}:  T = {interp_time(x1, x2, v1, v2, 1, 1):.3f} s")

# a jerky piecewise-linear path (2 joints) around a disc obstacle: stop-at-every-milestone execution time vs. shortcutting
path = np.array([[0, 0], [1, 1.2], [2, 1.5], [3, 1.3], [4, 1.6], [5, 0.5], [6, 0]], float)
obstacle, rad = np.array([3.0, 0.3]), 0.9
vmax, amax = np.ones(2), np.ones(2)
def seg_time(a, b): return shortcut_time(a, b, np.zeros(2), np.zeros(2), vmax, amax)
def collision_free(a, b):
    pts = a[None] + np.linspace(0, 1, 40)[:, None] * (b - a)[None]
    return np.all(np.linalg.norm(pts - obstacle, axis=1) > rad)
nodes = [p.copy() for p in path]
T0 = sum(seg_time(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1))
print(f"\ninitial trajectory (stop at each of {len(nodes)} milestones): {T0:.2f} s")
for it in range(60):                                     # shortcutting on the milestone list, timed with the optimal interpolant
    if len(nodes) >= 3:
        i, j = sorted(rng.choice(len(nodes), 2, replace=False))
        if j - i >= 2 and collision_free(nodes[i], nodes[j]):
            old = sum(seg_time(nodes[k], nodes[k + 1]) for k in range(i, j)); new = seg_time(nodes[i], nodes[j])
            if new < old: nodes = nodes[:i + 1] + nodes[j:]
    if it in (9, 19, 39, 59):
        print(f"  after {it+1:>2} shortcut attempts: {len(nodes)} milestones, {sum(seg_time(nodes[k], nodes[k+1]) for k in range(len(nodes)-1)):.2f} s")
# the same milestones, but passing through interior milestones with a non-zero velocity instead of stopping
through = 0; v_prev = np.zeros(2)
for k in range(len(nodes) - 1):
    d = nodes[k + 1] - nodes[k]; v_next = np.zeros(2) if k == len(nodes) - 2 else 0.5 * d / np.abs(d).max()
    through += shortcut_time(nodes[k], nodes[k + 1], v_prev, v_next, vmax, amax); v_prev = v_next
print(f"  same milestones, non-zero velocity at interior milestones: {through:.2f} s")
```

```text
1-D time-optimal interpolants (vmax = amax = 1), the paper's Fig. 5 cases:
  x    0 ->    1, v 0 -> 0:  T = 2.000 s
  x    0 ->    3, v 0 -> 0:  T = 4.000 s
  x    0 ->    0, v 1 -> 0:  T = 2.414 s
  x    0 -> -0.5, v 1 -> 1:  T = 4.500 s

initial trajectory (stop at each of 7 milestones): 12.30 s
  after 10 shortcut attempts: 3 milestones, 8.00 s
  after 20 shortcut attempts: 3 milestones, 8.00 s
  after 40 shortcut attempts: 3 milestones, 8.00 s
  after 60 shortcut attempts: 3 milestones, 8.00 s
  same milestones, non-zero velocity at interior milestones: 7.25 s
```

- 네 경우의 보간 시간(2.0, 4.0, 2.41, 4.5초)은 논문 Figure 5의 곡선과 일치한다. 0에서 3까지 정지 상태로 가면 가속 1초, 최대 속도 직선 2초, 감속 1초의 $$P^+L^+P^-$$가 된다. 속도 1로 출발해 제자리에 멈추려면 $$P^-P^+$$로 2.41초가 든다.
- 7개 정점에서 모두 멈추면 12.3초인 경로가 shortcut 10회 안에 정점 3개, 8.0초로 줄고 이후 수렴한다. 논문 Figure 8처럼 **처음 몇 번의 shortcut이 대부분의 이득**을 낸다. 속도를 유지하며 남은 정점을 지나면 7.25초로 더 줄어드는데, 이 차이가 속도까지 잇는 상태 공간 shortcut의 몫이다.

## 4. 실험

| 실험 | 초기 경로 | shortcut 횟수 | 계산 시간 | 실행 시간 |
|---|---|---|---|---|
| PUMA 760, Figure 1의 경로 1개 | SBL | 100 | - | 9.4초 → 4.0초 |
| PUMA 760, 경로 10개 | SBL, 5.7~10.4초 | 200 | 계획 0.6초 + 평활화 2.6초 = 3.2초 (평균) | 4.1~6.6초, 평균 40% 감소 |
| ASIMO, 동작 10개 | SBL | 50 | 평균 0.9초 | 평균 2.4초 감소 (46%) |

**PUMA 760 시뮬레이션.** 약 8,000 폴리곤인 로봇이 20,000 폴리곤 이상인 환경에서 테이블 아래의 컵을 잡는 작업이다. SBL 플래너가 만든 초기 경로 10개의 최적 실행 시간은 5.7~10.4초였고, **200회 shortcut 후 평균 40% 감소**해 4.1~6.6초가 됐다. 3GHz PC에서 계획에 0.6초, 평활화에 2.6초, 총 3.2초가 걸렸다. 닫힌 해 덕분에 shortcut 자체에 드는 시간은 무시할 만하고, 평활화 시간은 대부분 충돌 검사가 차지한다. 실행 시간은 초반에 빠르게 줄고 이후에는 줄어드는 폭이 점점 작아진다(Figure 7, 8).

![shortcut 횟수에 따른 실행 시간](/assets/img/posts/trajectory-shortcutting/fig7.webp)
_Figure 7. Figure 1 예제의 초기 경로 10개의 shortcut 횟수별 실행 시간. 대부분의 경로가 처음 20~50번 사이에 크게 줄고, 이후로는 계단식으로 조금씩만 줄어든다. (출처: Hauser & Ng-Thow-Hing, 2010)_

**온라인 평활화.** 평활화를 끝내고 실행하면 언제 멈출지 정하기 어렵지만, shortcut을 현재 시각 이후의 경로에서만 뽑으면 실행과 평활화를 병렬로 돌릴 수 있다. 로봇을 멈추지 않고도 고품질 경로가 나온다(Figure 9).

![온라인 평활화의 총 소요 시간](/assets/img/posts/trajectory-shortcutting/fig9.webp)
_Figure 9. Figure 1 예제의 초기 경로 10개에서 평균과 최소·최대. 평활화를 먼저 끝내면(가운데) 실행 시간은 줄지만 계산 시간(보라)이 더해진다. 온라인 평활화(오른쪽)는 계산이 실행과 겹쳐 전체 시간이 가장 짧다. (출처: Hauser & Ng-Thow-Hing, 2010)_

**ASIMO.** 테이블 위 물체를 미는 시스템에 통합했다. SBL이 만든 동작 10개에서 50회 shortcut이 평균 0.9초의 계산으로 실행 시간을 평균 2.4초(초기 대비 46%) 줄였고, 관찰자들은 움직임이 훨씬 자연스럽다고 판단했다. 시뮬레이션뿐 아니라 실제 ASIMO 팔로도 실행했다.

### 구현 디테일

| 항목 | 값 |
|---|---|
| 초기 경로 플래너 | SBL (Sánchez & Latombe) |
| 모델 규모 | PUMA CAD 모델 약 8,000 폴리곤, 환경 20,000 폴리곤 이상 |
| 계산 환경 | 3 GHz PC |
| 충돌 검사 | Schwarzer 등의 적응형 이분법을 포물선 경로로 확장. 세밀한 이산화 대비 2~10배 느림 |
| 충돌 검사 비용 감각 | Figure 1 경로 하나를 이산 점검하는 데 약 0.15초 |
| 온라인 평활화 | 현재 시각 이후(약간의 여유를 둔) 구간에서만 shortcut을 뽑음 |
| 코드 | 저자들이 C++ 구현을 공개했다고 적혀 있음 |

실험에 쓴 최대 속도·가속도 값은 논문에 적혀 있지 않다.

## 5. 해석

**1. 기여는 휴리스틱이 아니라 닫힌 해이다.** shortcut 자체는 오래된 기법이고, 이 논문이 더한 것은 속도·가속도 제약 아래 두 상태를 잇는 시간 최적 보간을 반복 없이 계산하는 공식이다. 그 덕분에 shortcut을 만드는 시간은 무시할 만하고, 남는 병목이 충돌 검사뿐이라는 점이 실용성의 근거이다.

**2. 구성 공간에서 상태 공간으로의 전환이 품질을 바꾼다.** 위 toy에서 같은 정점을 멈추지 않고 지나기만 해도 10% 가까이 줄었다. 속도를 잇는 shortcut은 정점에서 멈추지 않게 해 "로봇 같은" 끊김을 지우고, ASIMO 관찰자들이 느낀 자연스러움도 여기서 온다.

**3. 최적성은 포기하고 안전성은 포기하지 않았다.** 지역 최적성도 보장하지 않지만, 정확한 충돌 검사를 포물선 경로로 확장해 shortcut이 장애물에 가까워질수록 커지는 위험을 막았다. [Motion Planning Diffusion]({% post_url 2025-11-24-motion-planning-diffusion %})처럼 학습된 사전으로 좋은 초기 궤적을 얻는 최근 방법도, 마지막에는 이렇게 제약을 보장하는 후처리가 필요하다.

**4. 한계는 입력 경로와 독립 관절 가정이다.** 후처리이므로 위상이 나쁜 입력 경로(장애물을 멀리 돌아가는 경로)는 고치지 못하고, 관절별 박스 한계는 실제 토크·동역학 결합을 단순화한 것이다. 저자들도 계획과 평활화의 통합, 비균일 shortcut 전략을 후속 과제로 적었고, 이후 연구가 jerk 한계와 동역학 제약으로 확장했다.

**5. 평가를 읽을 때 주의할 점.** 실험은 두 로봇에서 각각 10개 안팎의 경로로 했고, 비교 대상(스플라인, 수치 최적화)과 정량적으로 비교한 결과는 없다. "자연스러움"은 관찰자 판단이다. 위 toy는 정점 간 직선 shortcut만 시도하고 속도를 잇는 상태 공간 shortcut은 마지막 한 줄로만 흉내 냈다.

## 6. 정리

| 항목 | 내용 |
|---|---|
| 문제 | 샘플링 플래너의 꺾인 경로는 정점마다 멈춰야 하고 느리며 부자연스러움 |
| 핵심 | 상태(위치·속도) 공간에서 두 점을 잇는 시간 최적 포물선-직선 구간으로 shortcut |
| 닫힌 해 | 4가지 bang-bang 조합($$P^+P^-$$, $$P^-P^+$$, $$P^+L^+P^-$$, $$P^-L^-P^+$$)의 변곡 시각을 대수적으로 계산 |
| 다관절 | 가장 느린 관절의 $$T$$에 맞춰 나머지는 최소 가속도 보간 |
| 충돌 검사 | 적응형 이분법 + 포물선 경계 상자로 정확한 보장 |
| 결과 | PUMA 200회 shortcut 평균 -40%(5.7~10.4초 → 4.1~6.6초, 3.2초 계산), ASIMO 50회 -46%(0.9초), 온라인 평활화 가능 |

## References

- Hauser, Ng-Thow-Hing, "Fast Smoothing of Manipulator Trajectories using Optimal Bounded-Acceleration Shortcuts," ICRA 2010, pp. 2493–2498.
- Geraerts, Overmars, "Creating High-quality Paths for Motion Planning," IJRR 2007.
- Schwarzer, Saha, Latombe, "Exact Collision Checking of Robot Paths," WAFR 2002.
- Sánchez, Latombe, "On Delaying Collision Checking in PRM Planning: Application to Multi-Robot Coordination," IJRR 2002.
- Kunz, Stilman, "Time-Optimal Trajectory Generation for Path Following with Bounded Acceleration and Velocity," RSS 2012.
