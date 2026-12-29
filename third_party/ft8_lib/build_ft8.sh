#!/bin/sh
# Rebuild the FT8 decoder libraries from the included ft8_lib source (MIT).
# Windows DLL needs MinGW-w64: apt install mingw-w64
set -e
cd "$(dirname "$0")"
mkdir -p ../../modules/ft8
SRC="eb_ft8.c ft8/decode.c ft8/encode.c ft8/constants.c ft8/crc.c ft8/ldpc.c ft8/message.c ft8/text.c common/monitor.c fft/kiss_fft.c fft/kiss_fftr.c"
gcc -O2 -DHAVE_STPCPY -I. -fPIC -shared -o ../../modules/ft8/libebft8.so $SRC -lm
if command -v x86_64-w64-mingw32-gcc >/dev/null; then
  x86_64-w64-mingw32-gcc -O2 -DHAVE_STPCPY -include eb_compat.h -I. -shared -o ../../modules/ft8/ebft8.dll $SRC -lm -static-libgcc
fi
