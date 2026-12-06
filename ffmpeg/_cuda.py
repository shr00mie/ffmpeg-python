# -*- coding: utf-8 -*-
"""CUDA / NVENC / NVDEC helpers for everyday GPU pipelines.

These helpers mirror common modern FFmpeg CUDA workflows:

* Decode with ``-hwaccel cuda -hwaccel_output_format cuda`` (frames stay in VRAM)
* Filter with CUDA filters (``scale_cuda``, ``overlay_cuda``, …)
* Encode with ``*_nvenc`` using modern ``p1``–``p7`` presets

They compose with the existing fluent graph API and never require a GPU at
import/test time — they only build argv / filter graphs.
"""

from __future__ import unicode_literals

import warnings

from ._ffmpeg import input as _input
from ._ffmpeg import output as _output
from .nodes import FilterNode, GlobalNode, filter_operator, output_operator


# output_nvenc is intentionally a filter_operator (like output) so it can be
# chained from FilterableStream: stream.output_nvenc('out.mp4').


# Modern NVENC presets (FFmpeg 4.4+ / Video Codec SDK). Prefer these over the
# legacy named aliases (slow/medium/fast/hq/…).
NVENC_PRESET_P1 = 'p1'  # fastest / lowest quality
NVENC_PRESET_P2 = 'p2'
NVENC_PRESET_P3 = 'p3'
NVENC_PRESET_P4 = 'p4'  # balanced default
NVENC_PRESET_P5 = 'p5'
NVENC_PRESET_P6 = 'p6'
NVENC_PRESET_P7 = 'p7'  # slowest / highest quality

NVENC_PRESETS = (
    NVENC_PRESET_P1,
    NVENC_PRESET_P2,
    NVENC_PRESET_P3,
    NVENC_PRESET_P4,
    NVENC_PRESET_P5,
    NVENC_PRESET_P6,
    NVENC_PRESET_P7,
)

# Still accepted by FFmpeg as aliases, but discouraged for new code.
_LEGACY_NVENC_PRESETS = frozenset(
    {
        'default',
        'slow',
        'medium',
        'fast',
        'hp',
        'hq',
        'bd',
        'll',
        'llhq',
        'llhp',
        'lossless',
        'losslesshp',
    }
)

# Preferred rate-control modes for modern NVENC.
NVENC_RC_CONSTQP = 'constqp'
NVENC_RC_VBR = 'vbr'
NVENC_RC_CBR = 'cbr'
NVENC_RC_VBR_HQ = 'vbr_hq'
NVENC_RC_CBR_HQ = 'cbr_hq'
NVENC_RC_CBR_LD_HQ = 'cbr_ld_hq'

# FFmpeg still lists these but marks them deprecated on h264_nvenc/hevc_nvenc.
_DEPRECATED_NVENC_RC = frozenset(
    {
        'vbr_minqp',
        'll_2pass_quality',
        'll_2pass_size',
        'vbr_2pass',
    }
)

NVENC_TUNE_HQ = 'hq'
NVENC_TUNE_LL = 'll'
NVENC_TUNE_ULL = 'ull'
NVENC_TUNE_LOSSLESS = 'lossless'

_NVENC_CODEC_MAP = {
    'h264': 'h264_nvenc',
    'h264_nvenc': 'h264_nvenc',
    'hevc': 'hevc_nvenc',
    'h265': 'hevc_nvenc',
    'hevc_nvenc': 'hevc_nvenc',
    'av1': 'av1_nvenc',
    'av1_nvenc': 'av1_nvenc',
}

_CUVID_CODEC_MAP = {
    'h264': 'h264_cuvid',
    'hevc': 'hevc_cuvid',
    'h265': 'hevc_cuvid',
    'av1': 'av1_cuvid',
    'mjpeg': 'mjpeg_cuvid',
    'mpeg1': 'mpeg1_cuvid',
    'mpeg2': 'mpeg2_cuvid',
    'mpeg4': 'mpeg4_cuvid',
    'vc1': 'vc1_cuvid',
    'vp8': 'vp8_cuvid',
    'vp9': 'vp9_cuvid',
}


def _warn_legacy_nvenc_preset(preset):
    if preset is None:
        return
    preset_s = '{}'.format(preset)
    if preset_s in _LEGACY_NVENC_PRESETS:
        warnings.warn(
            'NVENC preset {!r} is a legacy alias; prefer modern presets '
            'p1–p7 (see ffmpeg.NVENC_PRESETS).'.format(preset_s),
            DeprecationWarning,
            stacklevel=3,
        )


def _warn_deprecated_nvenc_rc(rc):
    if rc is None:
        return
    rc_s = '{}'.format(rc)
    if rc_s in _DEPRECATED_NVENC_RC:
        warnings.warn(
            'NVENC rate-control mode {!r} is deprecated in modern FFmpeg; '
            'prefer vbr/cbr/constqp (optionally vbr_hq/cbr_hq) with '
            '-cq / -b:v as needed.'.format(rc_s),
            DeprecationWarning,
            stacklevel=3,
        )


def input_cuda(filename, hwaccel_output_format='cuda', **kwargs):
    """Open an input with CUDA hardware decoding.

    Sets ``-hwaccel cuda`` and, by default, ``-hwaccel_output_format cuda`` so
    decoded frames remain in GPU memory for CUDA filters / NVENC.

    Args:
        filename: Input URL / path (same as :func:`ffmpeg.input`).
        hwaccel_output_format: Pixel / hw format for decoded frames. Use
            ``'cuda'`` to keep frames on the GPU (recommended for full GPU
            pipelines). Pass ``None`` to omit the option (frames download to
            system memory after decode).
        **kwargs: Forwarded to :func:`ffmpeg.input` (e.g. ``ss``, ``t``,
            ``hwaccel_device``).

    Example::

        (
            ffmpeg
            .input_cuda('in.mp4')
            .scale_cuda(1280, 720)
            .output_nvenc('out.mp4')
            .run()
        )
    """
    kwargs = dict(kwargs)
    kwargs.setdefault('hwaccel', 'cuda')
    if hwaccel_output_format is not None:
        kwargs.setdefault('hwaccel_output_format', hwaccel_output_format)
    return _input(filename, **kwargs)


def input_cuvid(filename, codec='h264', **kwargs):
    """Open an input using an explicit CUVID decoder (``*_cuvid``).

    Prefer :func:`input_cuda` for most pipelines. CUVID is useful when you need
    decoder-specific options (``resize``, ``crop``, ``deint``, …).

    Args:
        filename: Input URL / path.
        codec: Short codec name (``h264``, ``hevc``, ``av1``, …) or a full
            ``*_cuvid`` decoder name.
        **kwargs: Forwarded to :func:`ffmpeg.input` (e.g. CUVID ``resize``).
    """
    codec_key = '{}'.format(codec).lower()
    vcodec = _CUVID_CODEC_MAP.get(codec_key, codec)
    kwargs = dict(kwargs)
    kwargs.setdefault('vcodec', vcodec)
    return _input(filename, **kwargs)


def nvenc_codec_name(codec='h264'):
    """Resolve a short codec name to an NVENC encoder name."""
    codec_key = '{}'.format(codec).lower()
    if codec_key not in _NVENC_CODEC_MAP:
        raise ValueError(
            'Unsupported NVENC codec {!r}; expected one of {}'.format(
                codec, sorted(set(_NVENC_CODEC_MAP))
            )
        )
    return _NVENC_CODEC_MAP[codec_key]


def nvenc_encode_args(
    codec='h264',
    preset=NVENC_PRESET_P4,
    tune=None,
    rc=None,
    cq=None,
    video_bitrate=None,
    **extra
):
    """Build keyword args for an NVENC encode (for use with :func:`ffmpeg.output`).

    Emits DeprecationWarning for legacy presets and deprecated ``rc`` modes.

    Example::

        ffmpeg.input('in.mp4').output(
            'out.mp4', **ffmpeg.nvenc_encode_args(preset='p5', cq=23)
        )
    """
    _warn_legacy_nvenc_preset(preset)
    _warn_deprecated_nvenc_rc(rc)

    args = {'vcodec': nvenc_codec_name(codec)}
    if preset is not None:
        args['preset'] = preset
    if tune is not None:
        args['tune'] = tune
    if rc is not None:
        args['rc'] = rc
    if cq is not None:
        args['cq'] = cq
    if video_bitrate is not None:
        args['video_bitrate'] = video_bitrate
    args.update(extra)
    return args


@filter_operator()
def output_nvenc(*streams_and_filename, **kwargs):
    """Output using an NVIDIA NVENC hardware encoder.

    Same calling convention as :func:`ffmpeg.output`, with NVENC-oriented
    defaults and helpers:

    Args:
        codec: ``h264`` (default), ``hevc`` / ``h265``, or ``av1`` (or a full
            ``*_nvenc`` name).
        preset: Modern ``p1``–``p7`` preset (default ``p4``). Legacy aliases
            still work but emit :class:`DeprecationWarning`.
        tune: Optional ``hq`` / ``ll`` / ``ull`` / ``lossless``.
        rc: Optional rate-control mode (``vbr``, ``cbr``, ``constqp``, …).
        cq: Optional constant-quality target (VBR CQ mode).
        video_bitrate: Optional ``-b:v`` value.
        **kwargs: Additional output options (``format``, audio options, …).

    Example::

        ffmpeg.input_cuda('in.mp4').output_nvenc(
            'out.mp4', preset='p5', cq=23, tune='hq'
        ).run()
    """
    streams_and_filename = list(streams_and_filename)
    codec = kwargs.pop('codec', 'h264')
    preset = kwargs.pop('preset', NVENC_PRESET_P4)
    tune = kwargs.pop('tune', None)
    rc = kwargs.pop('rc', None)
    cq = kwargs.pop('cq', None)
    video_bitrate = kwargs.pop('video_bitrate', None)

    encode = nvenc_encode_args(
        codec=codec,
        preset=preset,
        tune=tune,
        rc=rc,
        cq=cq,
        video_bitrate=video_bitrate,
    )
    # Caller kwargs win over defaults (except vcodec unless explicitly set).
    for key, value in encode.items():
        kwargs.setdefault(key, value)
    return _output(*streams_and_filename, **kwargs)


@filter_operator()
def hwupload_cuda(stream, device=None, **kwargs):
    """Upload system-memory frames to a CUDA device (``hwupload_cuda``).

    Official documentation: `hwupload_cuda
    <https://ffmpeg.org/ffmpeg-filters.html#hwupload_005fcuda>`__
    """
    if device is not None:
        kwargs = dict(kwargs)
        kwargs['device'] = device
    return FilterNode(stream, hwupload_cuda.__name__, kwargs=kwargs).stream()


@filter_operator()
def hwupload(stream, **kwargs):
    """Upload frames to a hardware device (``hwupload``).

    Official documentation: `hwupload
    <https://ffmpeg.org/ffmpeg-filters.html#hwupload>`__
    """
    return FilterNode(stream, hwupload.__name__, kwargs=kwargs).stream()


@filter_operator()
def hwdownload(stream, **kwargs):
    """Download hardware frames to system memory (``hwdownload``).

    Typically followed by :func:`format` (e.g. ``format='nv12'``) before CPU
    filters.

    Official documentation: `hwdownload
    <https://ffmpeg.org/ffmpeg-filters.html#hwdownload>`__
    """
    return FilterNode(stream, hwdownload.__name__, kwargs=kwargs).stream()


@filter_operator()
def format(stream, pix_fmts, **kwargs):
    """Convert the input video to one of the specified pixel formats.

    Essential when bridging GPU↔CPU (e.g. after ``hwdownload``).

    Args:
        pix_fmts: Target format string, e.g. ``'nv12'``, ``'yuv420p'``,
            ``'cuda'``.

    Official documentation: `format
    <https://ffmpeg.org/ffmpeg-filters.html#format>`__
    """
    return FilterNode(stream, format.__name__, args=[pix_fmts], kwargs=kwargs).stream()


@filter_operator()
def scale_cuda(stream, w=None, h=None, **kwargs):
    """GPU-accelerated video scaler (``scale_cuda``).

    Prefer this over CPU ``scale`` (and over ``scale_npp``) when frames are
    already on a CUDA device.

    Args:
        w: Output width expression (default ``iw`` / unchanged when omitted).
        h: Output height expression (default ``ih`` / unchanged when omitted).
        **kwargs: Additional ``scale_cuda`` options (``interp_algo``,
            ``format``, ``force_original_aspect_ratio``, …).

    Official documentation: `scale_cuda
    <https://ffmpeg.org/ffmpeg-filters.html#scale_005fcuda>`__
    """
    kwargs = dict(kwargs)
    if w is not None:
        kwargs['w'] = w
    if h is not None:
        kwargs['h'] = h
    return FilterNode(stream, scale_cuda.__name__, kwargs=kwargs).stream()


@filter_operator()
def overlay_cuda(main_parent_node, overlay_parent_node, **kwargs):
    """Overlay one CUDA video on another (``overlay_cuda``).

    Both inputs should be CUDA frames (e.g. from :func:`input_cuda` /
    :func:`hwupload_cuda`).

    Official documentation: `overlay_cuda
    <https://ffmpeg.org/ffmpeg-filters.html#overlay_005fcuda>`__
    """
    return FilterNode(
        [main_parent_node, overlay_parent_node],
        overlay_cuda.__name__,
        kwargs=kwargs,
        max_inputs=2,
    ).stream()


@filter_operator()
def colorspace_cuda(stream, **kwargs):
    """CUDA accelerated video color converter (``colorspace_cuda``).

    Official documentation: `colorspace_cuda
    <https://ffmpeg.org/ffmpeg-filters.html#colorspace_005fcuda>`__
    """
    return FilterNode(stream, colorspace_cuda.__name__, kwargs=kwargs).stream()


@filter_operator()
def yadif_cuda(stream, **kwargs):
    """Deinterlace CUDA frames with yadif (``yadif_cuda``).

    Official documentation: `yadif_cuda
    <https://ffmpeg.org/ffmpeg-filters.html#yadif_005fcuda>`__
    """
    return FilterNode(stream, yadif_cuda.__name__, kwargs=kwargs).stream()


@filter_operator()
def bwdif_cuda(stream, **kwargs):
    """Deinterlace CUDA frames with bwdif (``bwdif_cuda``).

    Official documentation: `bwdif_cuda
    <https://ffmpeg.org/ffmpeg-filters.html#bwdif_005fcuda>`__
    """
    return FilterNode(stream, bwdif_cuda.__name__, kwargs=kwargs).stream()


@output_operator()
def cuda_device(stream, device='0'):
    """Select the CUDA device used for filtering (``-filter_hw_device``).

    Also initializes a CUDA hwdevice via ``-init_hw_device cuda=cuda:<device>``.
    """
    device_s = '{}'.format(device)
    return GlobalNode(
        stream,
        cuda_device.__name__,
        [
            '-init_hw_device',
            'cuda=cuda:{}'.format(device_s),
            '-filter_hw_device',
            'cuda',
        ],
    ).stream()


__all__ = [
    'NVENC_PRESET_P1',
    'NVENC_PRESET_P2',
    'NVENC_PRESET_P3',
    'NVENC_PRESET_P4',
    'NVENC_PRESET_P5',
    'NVENC_PRESET_P6',
    'NVENC_PRESET_P7',
    'NVENC_PRESETS',
    'NVENC_RC_CBR',
    'NVENC_RC_CBR_HQ',
    'NVENC_RC_CBR_LD_HQ',
    'NVENC_RC_CONSTQP',
    'NVENC_RC_VBR',
    'NVENC_RC_VBR_HQ',
    'NVENC_TUNE_HQ',
    'NVENC_TUNE_LL',
    'NVENC_TUNE_LOSSLESS',
    'NVENC_TUNE_ULL',
    'bwdif_cuda',
    'colorspace_cuda',
    'cuda_device',
    'format',
    'hwdownload',
    'hwupload',
    'hwupload_cuda',
    'input_cuda',
    'input_cuvid',
    'nvenc_codec_name',
    'nvenc_encode_args',
    'output_nvenc',
    'overlay_cuda',
    'scale_cuda',
    'yadif_cuda',
]
