"""
声场流向波形可视化器 (高对比度·硬核频段分色版)
===========================================================
功能：
- 初始窗口 500×500（支持自由无级拉伸）
- 💡 视觉色彩重构：取消了模糊的混合色，改用【绝对权重竞速着色】。
  哪种频段能量最强，波形瞬间变为该频段的纯正高饱和霓虹色，颜色区分度极高！
- 🟡 亮黄色滚动曲线：实时监听并图表化“音量响度 (Loudness)”的历史走势。
- 🔴 荧光粉滚动曲线：实时监听并图表化“高频瞬态活跃度 (Hi-Transient)”的走势。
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
MIN_W,  MIN_H  = 100, 00
FPS            = 90

SAMPLE_RATE = 44100
BLOCK_SIZE  = 2048
FFT_BANDS   = 128

BG_COLOR = (4, 6, 22)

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
#  全局物理音频设备扫描函数
# ──────────────────────────────────────────────
def _pick_device():
    def is_call(name):
        return any(k in name.lower() for k in _SKIP_KW)
    def is_stereo(name):
        return any(k in name.lower() for k in _STEREO_KW)

    try:
        all_mics = sc.all_microphones(include_loopback=True)
    except Exception as e:
        print(f"[音频] 扫描硬件设备失败: {e}")
        return None, "demo"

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
        self.bands_max_smooth = np.ones(FFT_BANDS) * 0.5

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

        freqs = np.linspace(0, len(fft)-1, FFT_BANDS)
        bands = np.interp(freqs, np.arange(len(fft)), fft)

        with self._lock:
            self.bands_max_smooth = self.bands_max_smooth * 0.98 + np.clip(bands, 0.01, 20.0) * 0.02
            mean_val = np.mean(bands) + 1e-6
            std_bands = np.power(bands / (self.bands_max_smooth + 1e-6), 0.45)
            bands = std_bands * mean_val * 1.5

            self.spectrum  = self.spectrum * 0.65 + bands * 0.35
            self.amplitude = float(np.mean(self.spectrum))

    def get_state(self):
        with self._lock:
            return self.spectrum.copy(), self.amplitude


# ──────────────────────────────────────────────
#  主流向波形可视化器
# ──────────────────────────────────────────────
class ScrollingWaveVisualizer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((INIT_W, INIT_H), pygame.RESIZABLE)
        pygame.display.set_caption("DEMO2")

        self.w, self.h = INIT_W, INIT_H
        self._rebuild_history()

        self.zoom_scale = 1.0
        self.audio = AudioCapture()
        self.clock = pygame.time.Clock()

        self.smooth_punch = 0.0

        self._font = pygame.font.SysFont("Consolas", 12)
        self._font_zh = pygame.font.SysFont("SimHei", 12)

    def _rebuild_history(self):
        # 缓存数据：(波形比例, 低频比, 中频比, 高频比, 归一化响度指标, 归一化高频瞬态)
        self.history = [(0.0, 0.33, 0.33, 0.33, 0.0, 0.0)] * self.w

    def _on_resize(self, new_w, new_h):
        old_w = self.w
        self.w = max(new_w, MIN_W)
        self.h = max(new_h, MIN_H)

        if self.w > old_w:
            self.history = [(0.0, 0.33, 0.33, 0.33, 0.0, 0.0)] * (self.w - old_w) + self.history
        elif self.w < old_w:
            self.history = self.history[old_w - self.w:]

    def _draw_dashboard(self, amplitude, wl, wh, bass_punch):
        db_loudness = 20 * math.log10(amplitude + 1e-3) + 12.0
        db_loudness = max(-40.0, min(6.0, db_loudness))

        panel_surf = pygame.Surface((190, 95), pygame.SRCALPHA)
        panel_surf.fill((12, 16, 35, 220))
        self.screen.blit(panel_surf, (10, 10))
        pygame.draw.rect(self.screen, (45, 60, 110), (10, 10, 190, 95), 1, border_radius=3)

        txt_fps   = self._font.render(f"FPS        : {int(self.clock.get_fps())}", True, (130, 145, 180))
        txt_loud  = self._font.render(f"Loudness   : {db_loudness:.1f} dB", True, (255, 220, 60))
        txt_punch = self._font.render(f"Bass Punch : {bass_punch * 100:.1f}%", True, (255, 90, 120))
        txt_ratio = self._font.render(f"Freq (L/H) : {int(wl*100)}% / {int(wh*100)}%", True, (60, 220, 180))

        self.screen.blit(txt_fps, (18, 16))
        self.screen.blit(txt_loud, (18, 34))
        self.screen.blit(txt_punch, (18, 52))
        self.screen.blit(txt_ratio, (18, 70))

        pygame.draw.line(self.screen, (255, 220, 60), (18, 92), (35, 92), 2)
        lbl_l = self._font_zh.render("响度线", True, (130, 145, 180))
        self.screen.blit(lbl_l, (40, 86))

        pygame.draw.line(self.screen, (255, 80, 160), (100, 92), (117, 92), 2)
        lbl_h = self._font_zh.render("高频瞬态", True, (130, 145, 180))
        self.screen.blit(lbl_h, (122, 86))

    def run(self):
        self.audio.start()
        running = True

        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                elif ev.type == pygame.VIDEORESIZE:
                    self._on_resize(ev.w, ev.h)
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 4:
                        self.zoom_scale = min(4.0, self.zoom_scale + 0.1)
                    elif ev.button == 5:
                        self.zoom_scale = max(0.2, self.zoom_scale - 0.1)

            cur_w, cur_h = self.screen.get_size()
            if (cur_w, cur_h) != (self.w, self.h):
                self._on_resize(cur_w, cur_h)

            spectrum, amplitude = self.audio.get_state()

            # 解构频带
            b_low  = float(np.sum(spectrum[0:22])) + 1e-6
            b_mid  = float(np.sum(spectrum[22:65])) + 1e-6
            b_high = float(np.sum(spectrum[65:128])) + 1e-6

            # 强化中高频灵敏度
            b_mid  *= 1.3
            b_high *= 2.0
            total_energy = b_low + b_mid + b_high

            wl  = b_low / total_energy
            wm  = b_mid / total_energy
            wh  = b_high / total_energy

            current_punch = max(0.0, b_low - self.smooth_punch)
            self.smooth_punch = self.smooth_punch * 0.85 + b_low * 0.15
            norm_punch = min(1.0, current_punch * 0.5)

            norm_loudness_chart = min(0.95, amplitude * 1.3)
            norm_high_chart     = min(0.95, wh * (amplitude * 2.0 + 0.2))
            norm_height_ratio   = min(1.0, amplitude * 1.5 * self.zoom_scale)

            self.history.append((norm_height_ratio, wl, wm, wh, norm_loudness_chart, norm_high_chart))
            self.history.pop(0)

            self.screen.fill(BG_COLOR)

            mid_y = (self.h - 30) // 2
            dynamic_max_range = max(10, mid_y - 20)

            chart_loudness_points = []
            chart_high_points     = []

            # ──────────────────────────────────────────
            # 🎨 硬核绝对分色渲染核心
            # ──────────────────────────────────────────
            for x in range(self.w):
                h_ratio, l_w, m_w, h_w, c_loud, c_hi = self.history[x]

                # 记录图表曲线点
                y_chart_loud = int(mid_y - (c_loud * dynamic_max_range * 0.85))
                y_chart_high = int(mid_y + (c_hi * dynamic_max_range * 0.85))
                chart_loudness_points.append((x, y_chart_loud))
                chart_high_points.append((x, y_chart_high))

                if h_ratio < 0.005:
                    continue

                actual_h_val = h_ratio * dynamic_max_range

                # ✨ 核心改进：拒绝平滑过渡，采用“强者胜出”硬核分段
                # 找出当前历史节点中占比最大的那个绝对频带，并赋予极高饱和度的独立色
                max_weight = max(l_w, m_w, h_w)
                if max_weight == l_w:
                    # 🔴 低频绝对主导：高亮烈焰红 (100% 纯正)
                    mix_color = (255, 30, 30)
                elif max_weight == m_w:
                    # 🟢 中频绝对主导：科幻荧光绿
                    mix_color = (0, 245, 100)
                else:
                    # 🔵 高频绝对主导：极光激光蓝
                    mix_color = (0, 180, 255)

                top_y = int(mid_y - actual_h_val)
                bot_y = int(mid_y + actual_h_val)

                # 垂直线填充（保持一定的能量亮暗渐变，但色相绝对纯正）
                alpha_factor = min(1.0, h_ratio + 0.2)
                fade_color = (int(mix_color[0] * alpha_factor), int(mix_color[1] * alpha_factor), int(mix_color[2] * alpha_factor))

                pygame.draw.line(self.screen, fade_color, (x, top_y), (x, bot_y), 1)

                # 最外侧霓虹白亮边缘
                edge_color = (min(255, mix_color[0] + 60), min(255, mix_color[1] + 60), min(255, mix_color[2] + 60))
                self.screen.set_at((x, top_y), edge_color)
                self.screen.set_at((x, bot_y), edge_color)

            # 📈 绘制监听走势双线（加粗显示，强化图表存在感）
            if len(chart_loudness_points) > 1:
                pygame.draw.lines(self.screen, (255, 220, 60), False, chart_loudness_points, 2) # 黄色响度
                pygame.draw.lines(self.screen, (255, 60, 150), False, chart_high_points, 2)     # 粉色高频

            # 中央音频轴
            pygame.draw.line(self.screen, (35, 48, 85), (0, mid_y), (self.w, mid_y), 1)

            # 刷新仪表盘和底栏
            self._draw_dashboard(amplitude, wl, wh, norm_punch)

            text_x = self.w // 2 - 130
            text_y = self.h - 22
            lbl_ui = self._font_zh.render(f"硬核多维分色监听中 | 红色:低音 | 绿色:人声 | 蓝色:高音", True, (110, 130, 170))
            self.screen.blit(lbl_ui, (text_x, text_y))

            pygame.display.flip()
            self.clock.tick(FPS)

        self.audio.stop()
        pygame.quit()


if __name__ == "__main__":
    ScrollingWaveVisualizer().run()