# coding: utf-8
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import sherpa_onnx

from core import get_logger
from ..base import BaseASREngine, EngineCapabilities, RecognitionStream

logger = get_logger('server')


@dataclass
class FireRedASRConfig:
    """FireRedASR 引擎配置参数"""
    variant: str = 'aed'          # 'aed' 或 'ctc'
    encoder: str = ''
    decoder: str = ''
    ctc_model: str = ''
    tokens: str = ''
    num_threads: int = 6
    sample_rate: int = 16000
    decoding_method: str = 'greedy_search'
    provider: str = 'cpu'
    max_duration: float = 60.0
    debug: bool = False


class FireRedASRStream(RecognitionStream):
    """FireRedASR 识别流包装类"""

    def __init__(
        self,
        recognizer: sherpa_onnx.OfflineRecognizer,
        sample_rate: int = 16000,
        max_duration: float = 60.0,
    ):
        super().__init__(sample_rate)
        self.max_duration = max_duration
        self.internal_stream = recognizer.create_stream()

    def accept_waveform(self, sample_rate: int, audio: np.ndarray):
        samples = audio.astype(np.float32)
        if self.max_duration and self.max_duration > 0:
            max_samples = int(self.max_duration * sample_rate)
            if len(samples) > max_samples:
                logger.warning(
                    f"FireRedASR 音频长度 {len(samples) / sample_rate:.2f}s "
                    f"超过上限 {self.max_duration:.1f}s，已截断"
                )
                samples = samples[:max_samples]
        self.internal_stream.accept_waveform(sample_rate, samples)


class FireRedASREngine(BaseASREngine):
    """
    FireRedASR 识别引擎适配器（基于 sherpa-onnx）

    - variant='aed': 声明 ASR 能力，由 ModelLoader 自动挂载标点与延迟对齐器
    - variant='ctc': 声明 ASR + TIMESTAMPS 能力，由 ModelLoader 自动挂载标点
    """

    def __init__(self, config: FireRedASRConfig):
        super().__init__(config)
        self.variant = (config.variant or 'aed').lower()
        logger.debug(f"正在初始化 FireRedASREngine (variant={self.variant}), 配置: {self.config}")

        if self.variant == 'aed':
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
                encoder=config.encoder,
                decoder=config.decoder,
                tokens=config.tokens,
                num_threads=config.num_threads,
                decoding_method=config.decoding_method,
                debug=config.debug,
                provider=config.provider,
            )
        elif self.variant == 'ctc':
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
                model=config.ctc_model,
                tokens=config.tokens,
                num_threads=config.num_threads,
                decoding_method=config.decoding_method,
                debug=config.debug,
                provider=config.provider,
            )
        else:
            raise ValueError(f"不支持的 FireRedASR variant: '{config.variant}'，仅支持 'aed' 或 'ctc'")

    @property
    def capabilities(self) -> List[EngineCapabilities]:
        """声明引擎具备的能力"""
        if self.variant == 'ctc':
            return [EngineCapabilities.ASR, EngineCapabilities.TIMESTAMPS]
        return [EngineCapabilities.ASR]

    def create_stream(self, hotwords: Optional[str] = None) -> FireRedASRStream:
        """创建包装后的识别流"""
        return FireRedASRStream(
            self.recognizer,
            sample_rate=self.config.sample_rate,
            max_duration=self.config.max_duration,
        )

    def decode_stream(
        self,
        stream: FireRedASRStream,
        context: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs,
    ):
        """解码识别流并同步结果"""
        if context:
            logger.debug("FireRedASR2 不支持解码 context，已忽略")
        if language and language != 'auto':
            logger.debug(f"FireRedASR2 为中英及方言自动识别模型，语言设置 '{language}' 已忽略")

        self.recognizer.decode_stream(stream.internal_stream)

        res = stream.internal_stream.result
        stream.result.text = (res.text or '').strip()

        # AED 模式下 res.timestamps 为空而 res.tokens 非空，不能在无时间戳时填充 tokens，
        # 否则 token_merger 会异常或覆盖后续兜底逻辑。
        tokens = list(res.tokens) if res.tokens else []
        timestamps = list(res.timestamps) if res.timestamps else []
        if timestamps and len(tokens) == len(timestamps):
            stream.result.tokens = tokens
            stream.result.timestamps = timestamps
        else:
            stream.result.tokens = []
            stream.result.timestamps = []

    def update_hotwords(self, hotwords: List[str]):
        """FireRedASR 暂不支持动态更新热词"""
        pass

    def cleanup(self):
        """释放资源"""
        self.recognizer = None
