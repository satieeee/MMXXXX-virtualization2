"""
声场粒子光环可视化器 (紧凑炫彩缩放版)
=====================================
功能：
- 初始窗口 500×500（支持自由拉伸）
- 底部彩虹色彩滑条（鼠标拖拽改变粒子全场色相）
- 🕹️ 新增功能：支持鼠标滚轮（向上滚放大圆环，向下滚缩小圆环）
"""

import math
import random
import threading
import warnings
import numpy as np
import pygame
import soundcard as sc

try:
    from soundcard import SoundcardRuntimeWarning
    warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)
except ImportError:
    pass

# ──────────────────────────────────────────────
#  常量 / 初始值
# ──────────────────────────────────────────────
INIT_W, INIT_H = 500, 500
MIN_W,  MIN_H  = 400, 400
FPS            = 90

SAMPLE_RATE = 44100
BLOCK_SIZE  = 2048
FFT_BANDS   = 64

NUM_RINGS          = 4
RADIUS_RATIOS      = [0.189, 0.256, 0.322, 0.389]
PARTICLES_PER_RING = [220, 280, 340, 400]

BG_COLOR = (2, 4, 18)

_SKIP_KW = ["hands-free", "handsfree", "hands free", "hfp", "sco", "headset"]
_STEREO_KW = ["stereo mix", "立体声混音", "混音", "what u hear", "what you hear", "wave out"]


def hsv_to_rgb(h, s, v):
    c = v * s
    x = c * (1 - abs((h / 60.0) % 2 - 1))
    m = v - c
    if 0 <= h < 60:   r, g, b = c, x, 0
    elif 60 <= h < 120: r, g, b = x, c, 0
    elif 120 <= h < 180: r, g, b = 0, c, x
    elif 180 <= h < 240: r, g, b = 0, x, c
    elif 240 <= h < 300: r, g, b = x, 0, c
    else:               r, g, b = c, 0, x
    return int((r + m) * 255), int((g + m) * 255), int((b + m) * 255)


# ──────────────────────────────────────────────
#  设备选择
# ──────────────────────────────────────────────
def _pick_device():
    def is_call(name):
        return any(k in name.lower() for k in _SKIP_KW)
    def is_stereo(name):
        return any(k in name.lower() for k in _STEREO_KW)

    all_mics = sc.all_microphones(include_loopback=True)
    print("\n[音频] 🔍 正在为你扫描全机硬件通道...")

    try:
        default_spk = sc.default_speaker()
        print(f"[音频] ⚡ 探测到系统当前默认出声物理设备: {default_spk.name}")
        for m in all_mics:
            try:
                if default_spk.name.lower() in m.name.lower():
                    return m, f"精准对齐输出 → {m.name}"
            except Exception: continue
    except Exception as e:
        print(f"[音频] 获取默认物理输出失败（已跳过）: {e}")

    for m in all_mics:
        try:
            if is_stereo(m.name) and not is_call(m.name):
                return m, f"通用立体声混音 → {m.name}"
        except Exception: continue

    for m in all_mics:
        try:
            if not is_call(m.name):
                return m, f"自动回环通道 → {m.name}"
        except Exception: continue

    return None, "demo"


# ──────────────────────────────────────────────
#  音频采集
# ──────────────────────────────────────────────
class AudioCapture:
    def __init__(self):
        self.spectrum  = np.zeros(FFT_BANDS)
        self.amplitude = 0.0
        self.running   = False
        self._lock     = threading.Lock()

    def start(self):
        self.running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def stop(self):
        self.running = False

    def _capture_loop(self):
        mic, label = _pick_device()
        if mic is None:
            self._demo()
            return
        print(f"[音频] 使用: {label}")
        try:
            with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK_SIZE) as rec:
                rec.record(numframes=BLOCK_SIZE)
                while self.running:
                    self._process(rec.record(numframes=BLOCK_SIZE)[:, 0])
        except Exception as e:
            print(f"[音频] 录制出错 → 进入演示模式: {e}")
            self._demo()

    def _demo(self):
        t = 0.0
        while self.running:
            freq = np.linspace(20, 8000, FFT_BANDS)
            amp  = (0.3 + 0.7 * abs(math.sin(t * 1.2))) * np.exp(-freq / 3000)
            amp += 0.15 * np.random.rand(FFT_BANDS)
            with self._lock:
                self.spectrum  = np.clip(amp, 0, 1)
                self.amplitude = float(np.mean(amp)) * 2.0
            t += 0.05
            threading.Event().wait(1 / FPS)

    def _process(self, samples: np.ndarray):
        win   = np.hanning(len(samples))
        fft   = np.abs(np.fft.rfft(samples * win))[: len(samples) // 2]
        bsz   = max(1, len(fft) // FFT_BANDS)
        bands = np.array([np.max(fft[i*bsz:(i+1)*bsz]) for i in range(FFT_BANDS)])
        bands /= (np.max(bands) + 1e-6)
        with self._lock:
            self.spectrum  = self.spectrum * 0.6 + bands * 0.4
            self.amplitude = float(np.mean(self.spectrum))

    def get_state(self):
        with self._lock:
            return self.spectrum.copy(), self.amplitude


# ──────────────────────────────────────────────
#  粒子
# ──────────────────────────────────────────────
class Particle:
    def __init__(self, ring_idx: int, angle: float, radius_ratio: float):
        self.ring_idx     = ring_idx
        self.angle        = angle
        self.radius_ratio = radius_ratio
        self.base_radius  = 0.0
        self.radius       = 0.0
        self.size         = random.uniform(1.2, 3.0)
        self.phase        = random.uniform(0, math.pi * 2)
        self.speed        = random.uniform(0.003, 0.012)
        self.energy       = 0.0
        self.color_idx    = 0.0

    def set_base_radius(self, ref: float, zoom_scale: float = 1.0):
        """ 💡 结合窗口基准参考与用户鼠标滚轮的 zoom_scale 计算基础半径 """
        self.base_radius = self.radius_ratio * ref * zoom_scale

    def update(self, spectrum: np.ndarray, amplitude: float, t: float):
        band   = int((self.angle / (math.pi * 2)) * FFT_BANDS) % FFT_BANDS
        compressed_energy = math.pow(float(spectrum[band]), 0.3)
        target = compressed_energy * (0.2 + 0.2 * amplitude)
        self.energy = self.energy * 0.4 + target * 0.19

        self.angle += self.speed * (1.0 + self.energy * 2.0)
        if self.angle > math.pi * 2:
            self.angle -= math.pi * 2

        bounce       = math.sin(t * 3.0 + self.phase) * (self.base_radius * 0.025)
        push         = self.energy * self.base_radius * (4.18 + self.ring_idx * 7)
        self.radius  = self.base_radius + push + bounce
        self.color_idx = min(1.0, self.energy * 2.0 + amplitude * 0.3)

    def pos(self, cx, cy):
        return (
            cx + int(self.radius * math.cos(self.angle)),
            cy + int(self.radius * math.sin(self.angle)),
        )

    def get_dynamic_color(self, base_hue):
        current_hue = (base_hue + self.color_idx * 25) % 360
        saturation = 0.5 + (1.0 - self.color_idx) * 0.15
        brightness = 0.95 + self.color_idx * 0.8
        return hsv_to_rgb(current_hue, min(1.0, saturation), min(1.0, brightness))

    def alpha(self):
        return min(255, int([200, 180, 160, 140][self.ring_idx] + self.energy * 80))

    def draw_size(self, zoom_scale: float = 1.0):
        """ 💡 粒子的物理大小也会跟随缩放系数等比微调，防止放大后粒子过小 """
        return (self.size + self.energy * 2.5) * max(0.6, min(1.5, zoom_scale))


# ──────────────────────────────────────────────
#  主可视化器
# ──────────────────────────────────────────────
class SoundRingVisualizer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((INIT_W, INIT_H), pygame.RESIZABLE)
        pygame.display.set_caption("DEMO1")

        self.w, self.h = INIT_W, INIT_H
        self._rebuild_surfs()

        # 🎨 色彩与 🔍 缩放核心变量
        self.hue_value = 210.0
        self.slider_dragging = False
        self.zoom_scale = 1.0       # 👈 初始缩放比例（1.0为标准大小）

        self.particles: list[Particle] = []
        for ri in range(NUM_RINGS):
            n = PARTICLES_PER_RING[ri]
            for i in range(n):
                angle = (i / n) * math.pi * 2 + random.uniform(-0.02, 0.02)
                p = Particle(ri, angle, RADIUS_RATIOS[ri])
                p.set_base_radius(self._ref(), self.zoom_scale)
                self.particles.append(p)

        self.audio = AudioCapture()
        self.clock = pygame.time.Clock()
        self.t     = 0.0
        self._font = pygame.font.SysFont("SimHei", 12)

    def _ref(self):
        return min(self.w, self.h - 60)

    def _rebuild_surfs(self):
        self.psurf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self.gsurf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)

    def _on_resize(self, new_w, new_h):
        self.w = max(new_w, MIN_W)
        self.h = max(new_h, MIN_H)
        self._rebuild_surfs()
        self._update_particles_radius()

    def _update_particles_radius(self):
        """ 💡 统合刷新所有粒子半径的方法 """
        ref = self._ref()
        for p in self.particles:
            p.set_base_radius(ref, self.zoom_scale)

    def _draw_ui_and_slider(self):
        slider_w, slider_h = int(self.w * 0.7), 8
        slider_x = (self.w - slider_w) // 2
        slider_y = self.h - 35

        pygame.draw.rect(self.screen, (40, 45, 60), (slider_x, slider_y, slider_w, slider_h), border_radius=4)

        for idx in range(slider_w):
            sample_hue = (idx / slider_w) * 360.0
            r_c, g_c, b_c = hsv_to_rgb(sample_hue, 0.9, 0.8)
            pygame.draw.line(self.screen, (r_c, g_c, b_c), (slider_x + idx, slider_y + 2), (slider_x + idx, slider_y + 6))

        handle_x = slider_x + int((self.hue_value / 360.0) * slider_w)
        handle_y = slider_y + slider_h // 2

        curr_rgb = hsv_to_rgb(self.hue_value, 0.9, 1.0)
        pygame.draw.circle(self.screen, (*curr_rgb, 100), (handle_x, handle_y), 10)
        pygame.draw.circle(self.screen, (255, 255, 255), (handle_x, handle_y), 7)

        lbl = self._font.render(f"拖拽滑条改变颜色 | 🖱️ 鼠标滚轮自由缩放圆环 ({int(self.zoom_scale * 100)}%)", True, (150, 160, 190))
        self.screen.blit(lbl, (slider_x, slider_y - 18))

    def _check_slider_collision(self, mouse_pos):
        mx, my = mouse_pos
        slider_w = int(self.w * 0.7)
        slider_x = (self.w - slider_w) // 2
        slider_y = self.h - 35

        if slider_x - 10 <= mx <= slider_x + slider_w + 10 and slider_y - 15 <= my <= slider_y + 20:
            pct = max(0.0, min(1.0, (mx - slider_x) / slider_w))
            self.hue_value = pct * 360.0
            return True
        return False

    def run(self):
        self.audio.start()
        running = True

        while running:
            mx, my = pygame.mouse.get_pos()

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_f:
                        pygame.display.toggle_fullscreen()
                elif ev.type == pygame.VIDEORESIZE:
                    self._on_resize(ev.w, ev.h)

                # 🖱️ 鼠标点击与滚轮缩放事件侦听
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 1: # 左键按下触发滑块
                        if self._check_slider_collision((mx, my)):
                            self.slider_dragging = True

                    # 🔍 滚轮向上滚动：放大圆环 (最高限制 3.0 倍)
                    elif ev.button == 4:
                        self.zoom_scale = min(3.0, self.zoom_scale + 0.05)
                        self._update_particles_radius()

                    # 🔍 滚轮向下滚动：缩小圆环 (最低限制 0.3 倍)
                    elif ev.button == 5:
                        self.zoom_scale = max(0.3, self.zoom_scale - 0.05)
                        self._update_particles_radius()

                elif ev.type == pygame.MOUSEBUTTONUP:
                    if ev.button == 1:
                        self.slider_dragging = False

            if self.slider_dragging:
                slider_w = int(self.w * 0.7)
                slider_x = (self.w - slider_w) // 2
                pct = max(0.0, min(1.0, (mx - slider_x) / slider_w))
                self.hue_value = pct * 360.0

            cur_w, cur_h = self.screen.get_size()
            if (cur_w, cur_h) != (self.w, self.h):
                self._on_resize(cur_w, cur_h)

            cx, cy = self.w // 2, (self.h - 40) // 2
            spectrum, amplitude = self.audio.get_state()
            self.t += 0.016

            self.screen.fill(BG_COLOR)
            self.psurf.fill((0, 0, 0, 0))
            self.gsurf.fill((0, 0, 0, 0))

            # 背景氛围随动（同样乘以 zoom_scale）
            ref = self._ref()
            glow_rgb = hsv_to_rgb(self.hue_value, 0.8, 0.6)
            for ratio in RADIUS_RATIOS:
                r = int(ratio * ref * self.zoom_scale)
                a = int(min(50, amplitude * 180))
                w = max(1, int(r * 0.18))
                if r > 0:
                    pygame.draw.circle(self.gsurf, (*glow_rgb, a), (cx, cy), r, w)

            # 绘制粒子
            for p in self.particles:
                p.update(spectrum, amplitude, self.t)
                x, y  = p.pos(cx, cy)
                color = p.get_dynamic_color(self.hue_value)
                alpha = p.alpha()
                sz    = p.draw_size(self.zoom_scale) # 传入缩放系数调整粒子个体大小

                if 0 <= x < self.w and 0 <= y < self.h:
                    pygame.draw.circle(self.psurf, (*color, alpha), (x, y), max(1, int(sz)))
                    if p.energy > 0.1:
                        pygame.draw.circle(self.psurf, (*color, int(alpha * 0.83)), (x, y), max(4, int(sz * 3.5)))

            self.screen.blit(self.gsurf, (0, 0))
            self.screen.blit(self.psurf, (0, 0))

            # 底部控制区绘制
            self._draw_ui_and_slider()

            hud = self._font.render(
                f"FPS {int(self.clock.get_fps())}  能量级 {amplitude:.2f}  缩放比例 {int(self.zoom_scale * 100)}%",
                True, (80, 110, 160)
            )
            self.screen.blit(hud, (12, 12))

            pygame.display.flip()
            self.clock.tick(FPS)

        self.audio.stop()
        pygame.quit()


if __name__ == "__main__":
    SoundRingVisualizer().run()