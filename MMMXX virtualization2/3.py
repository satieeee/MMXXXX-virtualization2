"""
3D 空间音频星形仪 (BPM 首拍对齐蓄力版)
==================================================
优化特性：
  - 进入程序后，视角会绝对静止在第一个角，处于“蓄力等待”状态。
  - 只有当时间完美卡上第一个节拍点时，才会触发第一次变速移动，此后完全卡点运转。
"""

import sys
import math
import random
import threading
import warnings
import numpy as np
import pygame
from pygame.locals import *

# 强行封锁不连续数据警告
warnings.filterwarnings("ignore", message=".*data discontinuity.*")

import soundcard as sc

try:
    from OpenGL.GL import *
    from OpenGL.GLU import *
except ImportError:
    print("错误: 请先安装 PyOpenGL! 命令: pip install pyopengl")
    sys.exit()

# ──────────────────────────────────────────────
#  BPM 输入交互
# ──────────────────────────────────────────────
print("="*50)
print(" 🪐 3D 空间音频星形仪 - 节拍对齐模式")
print("="*50)
try:
    USER_BPM = float(input("请输入你正在播放的音乐 BPM (例如 120, 128, 140): ").strip())
    if USER_BPM <= 0:
        USER_BPM = 120.0
except ValueError:
    print("[提示] 输入无效，已默认使用 120 BPM")
    USER_BPM = 120.0

BEAT_INTERVAL = 60.0 / USER_BPM
MOVE_DURATION = BEAT_INTERVAL * 2.0

# ──────────────────────────────────────────────
#  常量与配置
# ──────────────────────────────────────────────
WIN_W, WIN_H = 800, 600
FPS = 60
SAMPLE_RATE = 44100
BLOCK_SIZE = 2048

STAR_POINTS = 5
PARTICLE_COUNT = 360

# ──────────────────────────────────────────────
#  音频采集引擎
# ──────────────────────────────────────────────
class AudioEngine:
    def __init__(self):
        self.low_energy = 0.0
        self.high_energy = 0.0
        self.running = False
        self._lock = threading.Lock()
        self.low_peak = 0.1
        self.high_peak = 0.1

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        mic = None
        try:
            mics = sc.all_microphones(include_loopback=True)
            for m in mics:
                if any(k in m.name.lower() for k in ["stereo", "混音", "loopback", "what", "sound"]):
                    mic = m
                    break
            if not mic and mics:
                mic = sc.default_speaker()
        except Exception:
            pass

        if mic is None:
            self._demo_mode()
            return

        try:
            with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK_SIZE) as rec:
                while self.running:
                    data = rec.record(numframes=BLOCK_SIZE)[:, 0]
                    win = np.hanning(len(data))
                    fft = np.abs(np.fft.rfft(data * win))[:len(data)//2]

                    raw_low = float(np.mean(fft[0:15]))
                    raw_high = float(np.mean(fft[35:100]))

                    with self._lock:
                        self.low_peak = max(self.low_peak * 0.995, raw_low, 0.001)
                        self.high_peak = max(self.high_peak * 0.995, raw_high, 0.001)

                        norm_low = raw_low / self.low_peak
                        norm_high = raw_high / self.high_peak

                        self.low_energy = self.low_energy * 0.35 + norm_low * 0.65
                        self.high_energy = self.high_energy * 0.35 + norm_high * 0.65
        except Exception:
            self._demo_mode()

    def _demo_mode(self):
        t = 0.0
        while self.running:
            with self._lock:
                self.low_energy = 0.2 + 0.8 * abs(math.sin(t * 2.2) * math.cos(t * 0.7))
                self.high_energy = 0.1 + 0.9 * abs(math.cos(t * 3.1) * math.sin(t * 1.4))
            t += 0.04
            pygame.time.wait(16)

    def get_gains(self):
        with self._lock:
            return self.low_energy, self.high_energy


# ──────────────────────────────────────────────
#  3D 图形与几何核心
# ──────────────────────────────────────────────
class CubeVertices:
    SCALE = 2.2
    data = [
        [-SCALE, -SCALE, -SCALE], [ SCALE, -SCALE, -SCALE], [ SCALE,  SCALE, -SCALE], [-SCALE,  SCALE, -SCALE],
        [-SCALE, -SCALE,  SCALE], [ SCALE, -SCALE,  SCALE], [ SCALE,  SCALE,  SCALE], [-SCALE,  SCALE,  SCALE]
    ]
    edges = [
        (0,1), (1,2), (2,3), (3,0),
        (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7)
    ]

def draw_cube():
    glLineWidth(2.0)
    glColor4f(0.4, 0.6, 1.0, 0.6)
    glBegin(GL_LINES)
    for edge in CubeVertices.edges:
        for vertex in edge:
            glVertex3fv(CubeVertices.data[vertex])
    glEnd()

def draw_diagonal_plane():
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(0.05, 0.15, 0.35, 0.1)

    s = CubeVertices.SCALE
    glBegin(GL_QUADS)
    glVertex3f(-s, -s,  s)
    glVertex3f( s, -s,  s)
    glVertex3f( s,  s, -s)
    glVertex3f(-s,  s, -s)
    glEnd()

def draw_star_particles(low_gain, high_gain):
    glPointSize(4.0)
    glBegin(GL_POINTS)

    for i in range(PARTICLE_COUNT):
        theta = math.radians(i)
        shape_cos = math.cos(STAR_POINTS * theta)

        if shape_cos >= 0:
            r = 0.6 + (shape_cos**2) * (0.1 + high_gain * 0.9)
        else:
            r = 0.6 + (abs(shape_cos)**2) * (0.05 + low_gain * 0.8)

        local_x = r * math.cos(theta)
        local_y = r * math.sin(theta)

        cos45 = 0.7071
        world_x = local_x
        world_y = local_y * cos45
        world_z = -local_y * cos45

        dynamic_brightness = 0.5 + 0.5 * max(low_gain, high_gain)
        glColor4f(0.0, 0.5 * dynamic_brightness, 1.0, 0.9)
        glVertex3f(world_x, world_y, world_z)
    glEnd()


# ──────────────────────────────────────────────
#  主程序环境
# ──────────────────────────────────────────────
def main():
    pygame.init()
    pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption(f"DEMO3 [{USER_BPM} BPM]")
    clock = pygame.time.Clock()

    audio = AudioEngine()
    audio.start()

    glEnable(GL_DEPTH_TEST)

    # 随机选择初始角和目标角
    start_vertex = np.array(random.choice(CubeVertices.data))
    end_vertex = np.array(random.choice(CubeVertices.data))
    while np.array_equal(start_vertex, end_vertex):
        end_vertex = np.array(random.choice(CubeVertices.data))

    beat_timer = 0.0

    # 💡 核心控制锁：标记第一个拍子是否已经踩上
    is_first_beat_triggered = False

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        beat_timer += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == KEYDOWN and event.key == K_ESCAPE:
                running = False
            elif event.type == VIDEORESIZE:
                glViewport(0, 0, event.w, event.h)

        # ──────────────────────────────────────────
        #  🧠 卡点逻辑判定
        # ──────────────────────────────────────────
        if beat_timer >= MOVE_DURATION:
            beat_timer = 0.0

            # 第一次到点，激活运动锁
            if not is_first_beat_triggered:
                is_first_beat_triggered = True
                print("[节拍捕捉] 🎸 成功卡上首个节拍点！开始画面运镜...")

            # 将当下的终点变成新的起点，再随机找个新终点
            start_vertex = end_vertex
            new_target = np.array(random.choice(CubeVertices.data))
            while np.array_equal(start_vertex, new_target):
                new_target = np.array(random.choice(CubeVertices.data))
            end_vertex = new_target

        # 💡 计算视角位置
        if not is_first_beat_triggered:
            # 在踩上第一个拍子之前，画面保持绝对静止，停留在最初的顶点
            cam_pos = start_vertex
        else:
            # 已经卡上点后，执行 Smoothstep 变速直线插值
            t_linear = min(1.0, beat_timer / MOVE_DURATION)
            t_smooth = t_linear * t_linear * (3.0 - 2.0 * t_linear)
            cam_pos = start_vertex + (end_vertex - start_vertex) * t_smooth

        # ──────────────────────────────────────────
        #  OpenGL 渲染流
        # ──────────────────────────────────────────
        low_gain, high_gain = audio.get_gains()

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (WIN_W / WIN_H), 0.1, 50.0)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # 相机位置填入动态点 cam_pos
        gluLookAt(cam_pos[0], cam_pos[1], cam_pos[2],
                  0.0,        0.0,        0.0,
                  0.0,        1.0,        0.0)

        draw_cube()
        draw_diagonal_plane()
        draw_star_particles(low_gain, high_gain)

        pygame.display.flip()

    audio.running = False
    pygame.quit()

if __name__ == "__main__":
    main()