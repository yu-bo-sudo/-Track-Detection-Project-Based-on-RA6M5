################################################################################
# Automatically-generated file. Do not edit!
################################################################################

# Add inputs and outputs from these tool invocations to the build variables 
C_SRCS += \
../ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/startup.c \
../ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/system.c 

C_DEPS += \
./ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/startup.d \
./ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/system.d 

OBJS += \
./ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/startup.o \
./ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/system.o 

SREC += \
mfcc.srec 

MAP += \
mfcc.map 


# Each subdirectory must supply rules for building sources it contributes
ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/%.o: ../ra/fsp/src/bsp/cmsis/Device/RENESAS/Source/%.c
	$(file > $@.in,-mcpu=cortex-m33 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -O2 -fmessage-length=0 -fsigned-char -ffunction-sections -fdata-sections -fno-strict-aliasing -Wunused -Wuninitialized -Wall -Wextra -Wmissing-declarations -Wconversion -Wpointer-arith -Wshadow -Wlogical-op -Waggregate-return -Wfloat-equal -g -D_RENESAS_RA_ -D_RA_CORE=CM33 -D_RA_ORDINAL=1 -I"D:/Rwork/mfcc/src" -I"." -I"D:/Rwork/mfcc/ra/fsp/inc" -I"D:/Rwork/mfcc/ra/fsp/inc/api" -I"D:/Rwork/mfcc/ra/fsp/inc/instances" -I"D:/Rwork/mfcc/ra/arm/CMSIS_6/CMSIS/Core/Include" -I"D:/Rwork/mfcc/ra_gen" -I"D:/Rwork/mfcc/ra_cfg/fsp_cfg/bsp" -I"D:/Rwork/mfcc/ra_cfg/fsp_cfg" -I"D:/Rwork/mfcc/ra/arm/CMSIS-NN/Include" -I"D:/Rwork/mfcc/ra/arm/CMSIS-NN" -I"D:/Rwork/mfcc/ra/arm/CMSIS-DSP/PrivateInclude" -I"D:/Rwork/mfcc/ra/arm/CMSIS-DSP/Include" -std=c99 -Wno-stringop-overflow -Wno-format-truncation --param=min-pagesize=0 -MMD -MP -MF"$(@:%.o=%.d)" -MT"$@" -c -o "$@" -x c "$<")
	@echo Building file: $< && arm-none-eabi-gcc @"$@.in"

