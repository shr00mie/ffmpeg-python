#!/usr/bin/env python
from __future__ import unicode_literals

"""
Example: full-GPU transcode with CUDA decode, scale_cuda, and NVENC encode.

Requires an FFmpeg build with CUDA/NVENC and a working NVIDIA driver/GPU.
Assemble-only (no GPU) check::

    python examples/cuda_nvenc.py --print-args
"""

import argparse

import ffmpeg


def build_graph(in_filename, out_filename, width, height, preset, cq):
    return (
        ffmpeg.input_cuda(in_filename)
        .scale_cuda(width, height)
        .output_nvenc(
            out_filename,
            preset=preset,
            cq=cq,
            tune=ffmpeg.NVENC_TUNE_HQ,
            rc=ffmpeg.NVENC_RC_VBR,
        )
        .overwrite_output()
    )


def main():
    parser = argparse.ArgumentParser(description='CUDA + NVENC transcode example')
    parser.add_argument('in_filename', help='Input video')
    parser.add_argument('out_filename', help='Output video')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--preset', default=ffmpeg.NVENC_PRESET_P4)
    parser.add_argument('--cq', type=float, default=23)
    parser.add_argument(
        '--print-args',
        action='store_true',
        help='Print ffmpeg argv instead of running',
    )
    args = parser.parse_args()

    graph = build_graph(
        args.in_filename,
        args.out_filename,
        args.width,
        args.height,
        args.preset,
        args.cq,
    )
    if args.print_args:
        print(' '.join(graph.compile()))
        return
    graph.run()


if __name__ == '__main__':
    main()
