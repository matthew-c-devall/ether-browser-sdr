@echo off
REM Build the FT8 decoder library. Windows: needs MinGW-w64 (x86_64-w64-mingw32-gcc).
REM From third_party/ft8_lib run: build_ft8.bat
x86_64-w64-mingw32-gcc -O2 -DHAVE_STPCPY -include eb_compat.h -I. -shared -o ..\..\modules\ft8\ebft8.dll eb_ft8.c ft8\decode.c ft8\encode.c ft8\constants.c ft8\crc.c ft8\ldpc.c ft8\message.c ft8\text.c common\monitor.c fft\kiss_fft.c fft\kiss_fftr.c -lm -static-libgcc
