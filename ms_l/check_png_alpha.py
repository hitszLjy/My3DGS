#!/usr/bin/env python3
import os
import sys
import struct
import argparse

PNG_SIG = b"\x89PNG\r\n\x1a\n"

# Color type meanings: 0 - grayscale, 2 - truecolor, 3 - indexed-color, 4 - grayscale+alpha, 6 - truecolor+alpha

def inspect_png(path):
    try:
        with open(path, 'rb') as f:
            sig = f.read(8)
            if sig != PNG_SIG:
                print(f"{path}: not a PNG (bad signature)")
                return
            # Read IHDR chunk
            length_bytes = f.read(4)
            if len(length_bytes) < 4:
                print(f"{path}: truncated")
                return
            length = struct.unpack('>I', length_bytes)[0]
            chunk_type = f.read(4)
            if chunk_type != b'IHDR':
                print(f"{path}: first chunk not IHDR: {chunk_type}")
                return
            ihdr_data = f.read(length)
            if len(ihdr_data) < 13:
                print(f"{path}: IHDR too short")
                return
            width, height, bit_depth, color_type, comp, filt, inter = struct.unpack('>IIBBBBB', ihdr_data[:13])
            has_alpha = (color_type == 4 or color_type == 6)
            color_desc = {
                0: 'grayscale',
                2: 'truecolor(RGB)',
                3: 'indexed-color(palette)',
                4: 'grayscale+alpha',
                6: 'truecolor+alpha'
            }.get(color_type, f'unknown({color_type})')
            print(f"{path}: PNG IHDR: {width}x{height}, bit_depth={bit_depth}, color_type={color_type} ({color_desc}), has_alpha={has_alpha}")
            # Additionally scan next few chunks to find tRNS or PLTE
            # rewind to after IHDR CRC
            f.read(4)  # CRC
            # look at next few chunks
            for _ in range(10):
                len_b = f.read(4)
                if not len_b or len(len_b) < 4:
                    break
                l = struct.unpack('>I', len_b)[0]
                ctype = f.read(4)
                if not ctype:
                    break
                if ctype == b'tRNS':
                    print(f"  contains tRNS chunk (transparency for palette or single-color)")
                    return
                # skip data + crc
                f.seek(l + 4, os.SEEK_CUR)
            # no tRNS found in first chunks
    except Exception as e:
        print(f"{path}: ERROR {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('images_dir')
    parser.add_argument('--limit', type=int, default=50)
    args = parser.parse_args()
    images_dir = args.images_dir
    if not os.path.isdir(images_dir):
        print(f"Not a dir: {images_dir}")
        sys.exit(1)
    exts = ['.png']
    files = [os.path.join(images_dir, f) for f in sorted(os.listdir(images_dir)) if os.path.splitext(f.lower())[1] in exts]
    if not files:
        print('No PNG files found')
        sys.exit(0)
    for i, f in enumerate(files[:args.limit]):
        inspect_png(f)
    print(f"Inspected {min(len(files), args.limit)} / {len(files)} PNG files")
