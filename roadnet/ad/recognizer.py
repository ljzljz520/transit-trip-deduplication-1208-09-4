"""车载广告识别模型：逐帧签名匹配 -> 按 1 秒窗聚合有效播放概率。

模型刻意做成无状态纯函数对象（可 pickle 后丢进独立推理进程），识别只
依赖三类**与回传顺序、分区、到达时间完全无关**的输入：

1. 行程身份 ``trip_key``（运营日/车辆/车次）；
2. 广告素材 ``creative_id``（注册素材的视觉签名盐）；
3. 车载时钟帧号与帧内容指纹。

判定原理（真实车载模型的确定性替身）：识别模型把每帧画面与注册广告素材
的视觉签名比对——帧内容指纹等于该素材在该时钟帧位的在播签名
（``ad_frame_fingerprint``）即视为拍到了约定广告，给出高位置信度；切到
别的画面（其他素材、黑屏、路拍）时签名不匹配，置信度回落到门槛以下。
因此同一辆车的片段无论按什么顺序、从哪个分区、在哪个进程里推理，同一
窗得到的有效播放概率逐位一致；并排行驶的两辆车因行程键不同各自独立
打分，播错素材也拿不到该素材的有效窗。

确定性来源：帧分由 SHA-256（跨进程稳定，不吃 ``PYTHONHASHSEED``）派生，
在播/非在播两侧各自叠加小幅抖动，但始终分居 ``PROB_THRESHOLD`` 两侧。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .model import (
    FPS,
    Frame,
    PlayWindow,
    VideoSegment,
    fingerprint_of,
    frame_business_key,
    stable_hash,
)

#: 命中素材签名的在播帧置信度区间（恒在门槛之上）。
_AD_SCORE_LOW, _AD_SCORE_HIGH = 0.85, 0.99
#: 未命中签名的非在播帧置信度区间（恒在门槛之下）。
_OFF_SCORE_LOW, _OFF_SCORE_HIGH = 0.02, 0.22


def ad_frame_fingerprint(creative_id: str, frame_index: int) -> str:
    """注册素材在某时钟帧位上的在播画面签名。"""
    return fingerprint_of("AD-FRAME", creative_id, frame_index)


def offair_frame_fingerprint(trip_key: tuple[str, str, str], frame_index: int) -> str:
    """非在播画面（路拍/黑屏/其他素材）的内容指纹。"""
    return fingerprint_of("OFF-FRAME", *trip_key, frame_index)


def make_frame(
    trip_key: tuple[str, str, str],
    creative_id: str,
    frame_index: int,
    *,
    is_playing: bool,
) -> Frame:
    """按真实在播标签构造一帧：在播帧携带素材签名，否则携带非在播指纹。"""
    if is_playing:
        return Frame(frame_index, ad_frame_fingerprint(creative_id, frame_index))
    return Frame(frame_index, offair_frame_fingerprint(trip_key, frame_index))


@dataclass(frozen=True, slots=True)
class VehicleAdRecognizer:
    """无状态车载识别模型。

    ``model_version`` 参与打分盐值，保证模型版本可追溯；模型不持有任何
    随片段变化的状态，可安全地在多个推理进程中各放一份。
    """

    model_version: str = "vad-recognizer-1"

    def frame_score(self, trip_key: tuple[str, str, str], creative_id: str,
                    frame: Frame) -> float:
        """单帧“正在播放约定广告”的置信度，``[0,1]`` 内确定值。

        只依赖行程键、素材、帧号与帧内容指纹，不含任何到达顺序信息。
        """
        key = frame_business_key(trip_key, creative_id, frame)
        digest = stable_hash("FRAME", self.model_version, *key)
        jitter = int(digest[:8], 16) / 0x100000000
        expected = ad_frame_fingerprint(creative_id, frame.frame_index)
        if frame.content_fp == expected:
            low, high = _AD_SCORE_LOW, _AD_SCORE_HIGH
        else:
            low, high = _OFF_SCORE_LOW, _OFF_SCORE_HIGH
        return round(low + (high - low) * jitter, 12)

    def recognize_frames(
        self,
        trip_key: tuple[str, str, str],
        creative_id: str,
        frames: Iterable[Frame],
    ) -> dict[int, float]:
        """返回 ``{车载时钟帧号: 帧置信度}``；同帧重复出现结果天然一致。"""
        return {f.frame_index: self.frame_score(trip_key, creative_id, f) for f in frames}

    def recognize_segment(self, segment: VideoSegment) -> dict[int, float]:
        return self.recognize_frames(segment.trip_key, segment.creative_id, segment.frames)


def recognize_windows(
    trip_key: tuple[str, str, str],
    creative_id: str,
    frames: Sequence[Frame],
    *,
    recognizer: VehicleAdRecognizer | None = None,
) -> list[PlayWindow]:
    """把若干（可能来自多个乱序片段的）帧聚合成按车载时钟对齐的播放窗。

    去重与聚合只认车载时钟帧号：重复上传的帧在字典里被折叠一次；片段倒序
    回传只影响遍历顺序，不影响最终每个窗的帧集合与平均概率。窗按秒
    对齐（窗 ``w`` 覆盖帧 ``[w*FPS, (w+1)*FPS)``），窗概率为该窗全部
    去重帧置信度的算术平均，求和严格按帧号升序进行，跨进程/倒序回传
    得到同一个浮点结果。
    """
    recognizer = recognizer or VehicleAdRecognizer()
    frame_scores: dict[int, float] = {}
    frame_fp: dict[int, str] = {}
    for fr in frames:
        if fr.frame_index in frame_scores:
            if frame_fp[fr.frame_index] != fr.content_fp:
                raise ValueError(
                    f"同一车载时钟帧号 {fr.frame_index} 出现不同内容指纹，"
                    f"录像时间线冲突: {frame_fp[fr.frame_index]} != {fr.content_fp}"
                )
            continue
        frame_scores[fr.frame_index] = recognizer.frame_score(trip_key, creative_id, fr)
        frame_fp[fr.frame_index] = fr.content_fp

    by_window: dict[int, list[tuple[int, float]]] = {}
    for frame_index in sorted(frame_scores):
        by_window.setdefault(frame_index // FPS, []).append(
            (frame_index, frame_scores[frame_index])
        )

    windows: list[PlayWindow] = []
    for w in sorted(by_window):
        members = by_window[w]
        total = 0.0
        for _, score in members:  # 已按帧号升序，求和次序确定
            total += score
        prob = total / len(members)
        start_frame = w * FPS
        windows.append(
            PlayWindow(
                trip_key=trip_key,
                creative_id=creative_id,
                window_index=w,
                start_frame=start_frame,
                end_frame=start_frame + FPS - 1,
                prob=prob,
                frame_count=len(members),
            )
        )
    return windows


def recognize_segments(
    segments: Sequence[VideoSegment],
    *,
    recognizer: VehicleAdRecognizer | None = None,
) -> list[PlayWindow]:
    """对同一行程+素材的一组片段（允许乱序、重叠、重复）做整窗识别。"""
    if not segments:
        return []
    trip_keys = {s.trip_key for s in segments}
    creatives = {s.creative_id for s in segments}
    if len(trip_keys) != 1 or len(creatives) != 1:
        raise ValueError("recognize_segments 只接受同一行程、同一素材的片段")
    trip_key = trip_keys.pop()
    creative_id = creatives.pop()
    frames: list[Frame] = [f for s in segments for f in s.frames]
    windows = recognize_windows(trip_key, creative_id, frames, recognizer=recognizer)
    seg_by_id = {s.segment_id: s for s in segments}
    for win in windows:
        sources = sorted(
            sid for sid, seg in seg_by_id.items()
            if seg.first_frame <= win.end_frame and seg.last_frame >= win.start_frame
        )
        win.source_segment_ids = sources
    return windows
