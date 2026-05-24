################################################################################
# Automatically-generated file. Do not edit!
################################################################################

# Add inputs and outputs from these tool invocations to the build variables 
C_SRCS += \
../ra_gen/common_data.c \
../ra_gen/hal_data.c \
../ra_gen/main.c \
../ra_gen/pin_data.c \
../ra_gen/vector_data.c 

C_DEPS += \
./ra_gen/common_data.d \
./ra_gen/hal_data.d \
./ra_gen/main.d \
./ra_gen/pin_data.d \
./ra_gen/vector_data.d 

OBJS += \
./ra_gen/common_data.o \
./ra_gen/hal_data.o \
./ra_gen/main.o \
./ra_gen/pin_data.o \
./ra_gen/vector_data.o 

SREC += \
mfcc.srec 

MAP += \
mfcc.map 


# Each subdirectory must supply rules for building sources it contributes
ra_gen/%.o: ../ra_gen/%.c
	$(file > $@.in,-mcpu=cortex-m33 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -O2 -fmessage-length=0 -fsigned-char -ffunction-sections -fdata-sections -fno-strict-aliasing -Wunused -Wuninitialized -Wall -Wextra -Wmissing-declarations -Wconversion -Wpointer-arith -Wshadow -Wlogical-op -Waggregate-return -Wfloat-equal -g -D_RENESAS_RA_ -D_RA_CORE=CM33 -D_RA_ORDINAL=1 -I"D:/Rwork/mfcc/src" -I"." -I"D:/Rwork/mfcc/ra/fsp/inc" -I"D:/Rwork/mfcc/ra/fsp/inc/api" -I"D:/Rwork/mfcc/ra/fsp/inc/instances" -I"D:/Rwork/mfcc/ra/arm/CMSIS_6/CMSIS/Core/Include" -I"D:/Rwork/mfcc/ra_gen" -I"D:/Rwork/mfcc/ra_cfg/fsp_cfg/bsp" -I"D:/Rwork/mfcc/ra_cfg/fsp_cfg" -I"D:/Rwork/mfcc/ra/arm/CMSIS-NN/Include" -I"D:/Rwork/mfcc/ra/arm/CMSIS-NN" -I"D:/Rwork/mfcc/ra/arm/CMSIS-DSP/PrivateInclude" -I"D:/Rwork/mfcc/ra/arm/CMSIS-DSP/Include" -std=c99 -Wno-stringop-overflow -Wno-format-truncation --param=min-pagesize=0 -MMD -MP -MF"$(@:%.o=%.d)" -MT"$@" -c -o "$@" -x c "$<")
	@echo Building file: $< && arm-none-eabi-gcc @"$@.in"

