# coding: utf-8
"""
音频流管理模块

提供 AudioStreamManager 类用于管理音频输入流，包括流的创建、
启动、停止和设备检测。
"""

from __future__ import annotations

import asyncio
from collections import deque
import math
import sys
import time
import threading
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
import sounddevice as sd

from config_client import ClientConfig as Config
from core.client.state import console
from . import logger

if TYPE_CHECKING:
    from core.client.state import ClientState
    from ..app import CapsWriterClient



class AudioStreamManager:
    """
    音频流管理器

    负责管理音频输入流的生命周期，包括：
    - 检测和选择音频设备
    - 创建和启动音频流
    - 处理音频数据回调
    - 流的重启和关闭

    Attributes:
        state: 客户端状态实例
        sample_rate: 采样率（默认 48000Hz）
        block_duration: 每个数据块的时长（秒，默认 0.05s）
    """

    SAMPLE_RATE = 48000
    BLOCK_DURATION = 0.05  # 50ms

    def __init__(self, app: CapsWriterClient):
        """
        初始化音频流管理器

        Args:
            app: 客户端 App 实例
        """
        self.app = app
        self._channels = 1
        self._running = False  # 标志是否应该运行
        self._lock = threading.Lock()
        self._pre_roll: deque[Tuple[float, np.ndarray]] = deque()
        self._active_queue: Optional[asyncio.Queue] = None

    @property
    def state(self) -> ClientState:
        """快捷访问状态单例"""
        return self.app.state

    @staticmethod
    def _get_pre_roll_duration() -> float:
        """获取预录缓冲时长（秒）"""
        return max(0.0, float(getattr(Config, 'pre_roll_duration', 0.0)))

    def _enqueue_threadsafe(self, queue: Optional[asyncio.Queue], item: dict) -> None:
        """线程安全地将消息投入事件循环队列（按调用顺序保序）"""
        loop = self.app.loop
        if not loop or queue is None:
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            # 事件循环已关闭时静默忽略
            pass

    def begin_recording(self, start_time: float) -> asyncio.Queue:
        """
        原子切换到录音状态，取出预录环形缓冲并创建本次会话独立队列。

        在锁内完成：取出预录缓冲 -> 切换 recording=True -> 投递 begin，
        确保预录音频与实时音频之间零丢帧、零重复、严格按时间有序，
        且各次录音会话互不串线。
        """
        with self._lock:
            pre_roll_sec = self._get_pre_roll_duration()
            pre_roll_chunks: List[np.ndarray] = []
            if pre_roll_sec > 0 and self._pre_roll:
                # 过滤掉过久之前的陈旧音频块（例如系统休眠唤醒残留）
                cutoff = start_time - pre_roll_sec - self.BLOCK_DURATION * 2
                pre_roll_chunks = [
                    chunk for ts, chunk in self._pre_roll if ts >= cutoff
                ]
            self._pre_roll.clear()

            session_queue: asyncio.Queue = asyncio.Queue()
            self._active_queue = session_queue
            self.state.queue_in = session_queue
            self.state.start_recording(start_time)

            self._enqueue_threadsafe(session_queue, {
                'type': 'begin',
                'time': start_time,
                'data': None,
                'pre_roll': pre_roll_chunks,
            })

        if pre_roll_chunks:
            logger.debug(
                f"录音开始，附带预录缓冲 {len(pre_roll_chunks)} 块 "
                f"({len(pre_roll_chunks) * self.BLOCK_DURATION:.2f}s)"
            )
        return session_queue

    def end_recording(self, send_finish: bool = True) -> float:
        """
        原子结束录音状态，并可选向当前会话队列投递 finish 标志。
        """
        with self._lock:
            target_queue = self._active_queue or self.state.queue_in
            self._active_queue = None
            duration = self.state.stop_recording()
            if send_finish:
                self._enqueue_threadsafe(target_queue, {
                    'type': 'finish',
                    'time': time.time(),
                    'data': None,
                })
        return duration

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags
    ) -> None:
        """
        音频数据回调函数

        - 录音中：直接投递到当前会话的异步队列
        - 未录音：写入预录环形缓冲区，保留按键前的一小段音频
        """
        now = time.time()

        with self._lock:
            if self.state.recording:
                target_queue = self._active_queue or self.state.queue_in
                self._enqueue_threadsafe(target_queue, {
                    'type': 'data',
                    'time': now,
                    'data': indata.copy(),
                })
                return

            pre_roll_sec = self._get_pre_roll_duration()
            if pre_roll_sec > 0:
                max_blocks = max(1, math.ceil(pre_roll_sec / self.BLOCK_DURATION))
                self._pre_roll.append((now, indata.copy()))
                while len(self._pre_roll) > max_blocks:
                    self._pre_roll.popleft()
            elif self._pre_roll:
                self._pre_roll.clear()

    def _on_stream_finished(self) -> None:
        """音频流结束回调"""
        if not threading.main_thread().is_alive():
            return
        if not self._running:
            return

        logger.info("音频流意外结束，正在尝试重启...")
        self.reopen()

    def start(self) -> Optional[sd.InputStream]:
        """
        启动音频流

        Returns:
            创建的音频输入流，如果失败返回 None
        """
        if self._running:
            logger.debug("音频流已在运行，跳过启动")
            return self.state.stream

        # 检测音频设备
        try:
            device = sd.query_devices(kind='input')
            self._channels = min(2, device['max_input_channels'])
            device_name = device.get('name', '未知设备')
            console.print(
                f'使用默认音频设备：[italic]{device_name}，声道数：{self._channels}',
                end='\n\n'
            )
            logger.info(f"找到音频设备: {device_name}, 声道数: {self._channels}")
        except UnicodeDecodeError:
            logger.warning("无法获取音频设备名称（编码问题）")
        except sd.PortAudioError:
            logger.error("未找到麦克风设备")
            input('按回车键退出')
            sys.exit(1)

        # 创建音频流
        try:
            stream = sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                blocksize=int(self.BLOCK_DURATION * self.SAMPLE_RATE),
                device=None,
                dtype="float32",
                channels=self._channels,
                callback=self._audio_callback,
                finished_callback=self._on_stream_finished,
            )
            stream.start()

            self.state.stream = stream
            self._running = True
            logger.debug(
                f"音频流已启动: 采样率={self.SAMPLE_RATE}, "
                f"块大小={int(self.BLOCK_DURATION * self.SAMPLE_RATE)}"
            )
            return stream

        except sd.PortAudioError as e:
            logger.error(f"创建音频流失败: {e}", exc_info=True)
            if '-9999' in str(e):
                console.print("""
[bold red]检测到麦克风被占用或权限异常（错误码 -9999）[/bold red]
请尝试以下解决方案：

  1. 设置 > 隐私和安全性 > 麦克风，将「允许桌面应用访问麦克风」打开
  2. 状态栏右下角音量图标 > 右键菜单 > 声音 > 麦克风的属性，关闭「允许应用程序独占控制该设备」
  3. 状态栏右下角音量图标 > 右键菜单 > 声音 > 麦克风的属性，关闭「增强效果」
""")
            return None
        except Exception as e:
            logger.error(f"创建音频流失败: {e}", exc_info=True)
            return None

    def stop(self) -> None:
        """停止音频流"""
        if not self._running:
            return

        self._running = False  # 标记为停止
        if self.state.stream is not None:
            try:
                self.state.stream.close()
                logger.debug("音频流已停止")
            except Exception as e:
                logger.debug(f"停止音频流时发生错误: {e}")
            finally:
                self.state.stream = None

        with self._lock:
            self._pre_roll.clear()
            self._active_queue = None

    def reopen(self) -> Optional[sd.InputStream]:
        """
        重新启动音频流

        Returns:
            新创建的音频输入流
        """
        logger.info("正在重启音频流...")

        # 停止旧流
        self.stop()

        # 重载 PortAudio，更新设备列表
        try:
            sd._terminate()
            sd._ffi.dlclose(sd._lib)
            sd._lib = sd._ffi.dlopen(sd._libname)
            sd._initialize()
        except Exception as e:
            logger.warning(f"重载 PortAudio 时发生警告: {e}")

        # 等待设备稳定
        time.sleep(0.1)

        # 启动新流
        return self.start()
