from __future__ import unicode_literals

import warnings

import ffmpeg
import pytest


def test_input_cuda_defaults():
    args = ffmpeg.input_cuda('in.mp4').output('out.mp4').get_args()
    assert args == [
        '-hwaccel',
        'cuda',
        '-hwaccel_output_format',
        'cuda',
        '-i',
        'in.mp4',
        'out.mp4',
    ]


def test_input_cuda_without_hwaccel_output_format():
    args = (
        ffmpeg.input_cuda('in.mp4', hwaccel_output_format=None)
        .output('out.mp4')
        .get_args()
    )
    assert args == ['-hwaccel', 'cuda', '-i', 'in.mp4', 'out.mp4']


def test_input_cuvid():
    args = ffmpeg.input_cuvid('in.mp4', codec='hevc').output('out.mp4').get_args()
    assert args == ['-vcodec', 'hevc_cuvid', '-i', 'in.mp4', 'out.mp4']


def test_scale_cuda_and_output_nvenc_fluent():
    args = (
        ffmpeg.input_cuda('in.mp4')
        .scale_cuda(1280, 720)
        .output_nvenc('out.mp4', preset='p5', cq=23, tune='hq')
        .get_args()
    )
    assert args == [
        '-hwaccel',
        'cuda',
        '-hwaccel_output_format',
        'cuda',
        '-i',
        'in.mp4',
        '-filter_complex',
        '[0]scale_cuda=h=720:w=1280[s0]',
        '-map',
        '[s0]',
        '-cq',
        '23',
        '-preset',
        'p5',
        '-tune',
        'hq',
        '-vcodec',
        'h264_nvenc',
        'out.mp4',
    ]


def test_output_nvenc_hevc_bitrate():
    args = (
        ffmpeg.input('in.mp4')
        .output_nvenc(
            'out.mp4',
            codec='hevc',
            preset='p4',
            rc='cbr',
            video_bitrate='5M',
        )
        .get_args()
    )
    assert args == [
        '-i',
        'in.mp4',
        '-b:v',
        '5M',
        '-preset',
        'p4',
        '-rc',
        'cbr',
        '-vcodec',
        'hevc_nvenc',
        'out.mp4',
    ]


def test_nvenc_encode_args_helper():
    args = ffmpeg.nvenc_encode_args(codec='av1', preset='p6', cq=30)
    assert args == {'vcodec': 'av1_nvenc', 'preset': 'p6', 'cq': 30}


def test_legacy_nvenc_preset_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ffmpeg.nvenc_encode_args(preset='slow')
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert any('legacy alias' in str(w.message) for w in caught)


def test_deprecated_nvenc_rc_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ffmpeg.nvenc_encode_args(rc='vbr_2pass')
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert any('deprecated' in str(w.message).lower() for w in caught)


def test_hwupload_download_format_bridge():
    args = (
        ffmpeg.input_cuda('in.mp4')
        .hwdownload()
        .format('nv12')
        .hwupload_cuda()
        .output_nvenc('out.mp4')
        .get_args()
    )
    assert args[args.index('-filter_complex') + 1] == (
        '[0]hwdownload[s0];[s0]format=nv12[s1];[s1]hwupload_cuda[s2]'
    )
    assert '-vcodec' in args and 'h264_nvenc' in args


def test_overlay_cuda_args():
    main = ffmpeg.input_cuda('main.mp4')
    logo = ffmpeg.input('logo.png').hwupload_cuda()
    args = main.overlay_cuda(logo, x=10, y=20).output_nvenc('out.mp4').get_args()
    flt = args[args.index('-filter_complex') + 1]
    assert 'hwupload_cuda' in flt
    assert 'overlay_cuda=x=10:y=20' in flt


def test_colorspace_yadif_bwdif_cuda():
    args = (
        ffmpeg.input_cuda('in.mp4')
        .yadif_cuda()
        .colorspace_cuda(range='tv')
        .bwdif_cuda()
        .output('out.mp4', vcodec='h264_nvenc')
        .get_args()
    )
    flt = args[args.index('-filter_complex') + 1]
    assert flt == (
        '[0]yadif_cuda[s0];' '[s0]colorspace_cuda=range=tv[s1];' '[s1]bwdif_cuda[s2]'
    )


def test_cuda_device_global_args():
    args = (
        ffmpeg.input('in.mp4')
        .hwupload_cuda()
        .scale_cuda(w=640, h=360)
        .output_nvenc('out.mp4')
        .cuda_device(0)
        .get_args()
    )
    assert args[-4:] == [
        '-init_hw_device',
        'cuda=cuda:0',
        '-filter_hw_device',
        'cuda',
    ]


def test_overlay_rgb_deprecated_warns():
    main = ffmpeg.input('main.mp4')
    overlay = ffmpeg.input('logo.png')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        main.overlay(overlay, rgb=1).output('out.mp4')
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert any('format=' in str(w.message) for w in caught)


def test_nvenc_codec_name_invalid():
    with pytest.raises(ValueError):
        ffmpeg.nvenc_codec_name('vp9')


def test_full_gpu_pipeline_compile():
    cmd = (
        ffmpeg.input_cuda('in.mp4')
        .scale_cuda(1280, 720, interp_algo='lanczos')
        .output_nvenc('out.mp4', preset=ffmpeg.NVENC_PRESET_P4, rc='vbr', cq=23)
        .overwrite_output()
        .compile()
    )
    assert cmd[0] == 'ffmpeg'
    assert '-hwaccel' in cmd and 'cuda' in cmd
    assert 'scale_cuda' in cmd[cmd.index('-filter_complex') + 1]
    assert 'h264_nvenc' in cmd
    assert cmd[-1] == '-y'
