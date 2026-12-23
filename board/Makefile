# SPDX-License-Identifier: Apache-2.0
# Build intact_hi3403_runner for OrangePi 3403 (SS928 / Hi3403 AArch64)
#
# Mode 1 (Cross-compile on Mac/x86 with svp-pico-aarch64-tc Docker + acllib stub):
#   make CC=/opt/linux/x86-arm/aarch64-mix210-linux/bin/aarch64-mix210-linux-gcc \
#        SVP_INC=/sdk/unified_ddk/acllib/include/acl \
#        SVP_LIB=/sdk/unified_ddk/acllib/lib64_aarch64-mix210-linux/stub \
#        SVP_LIBS='-lsvp_acl -lsvp_aicpu -lsecurec -l:libprotobuf-c.so.1' \
#        EXTRA_LDFLAGS='-Wl,--allow-shlib-undefined'
#
# Mode 2 (Native build directly on OrangePi 3403 board):
#   make CC=gcc SVP_INC=/usr/include/svp_npu SVP_LIB=/opt/lib/npu \
#        SVP_LIBS='-lsvp_acl -lsvp_aicpu -lprotobuf-c -lot_osal -lot_base -lsecurec'

CC ?= aarch64-mix210-linux-gcc
SVP_INC ?= /opt/ss928v100_gcc/smp/a55_linux/mpp/out/include/svp_npu
SVP_LIB ?= /opt/ss928v100_gcc/smp/a55_linux/mpp/out/lib/svp_npu
SVP_BASE_LIB ?= /opt/ss928v100_gcc/smp/a55_linux/mpp/out/lib
SVP_LIBS ?= -lsvp_acl -lsvp_aicpu -lprotobuf-c -lot_osal -lot_base -lsecurec
EXTRA_LDFLAGS ?=
TARGET ?= intact_hi3403_runner.aarch64

CFLAGS += -O2 -Wall -Wextra -I$(SVP_INC)
LDFLAGS += -L$(SVP_LIB) -L$(SVP_BASE_LIB) \
           -Wl,-rpath-link,$(SVP_LIB) -Wl,-rpath-link,$(SVP_BASE_LIB) \
           $(EXTRA_LDFLAGS)
LDLIBS += $(SVP_LIBS) -lpthread -ldl -lm

.PHONY: all clean

all: $(TARGET)

$(TARGET): intact_hi3403_runner.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) $(LDLIBS)

clean:
	rm -f $(TARGET)
