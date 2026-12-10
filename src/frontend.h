#pragma once
#include <stdint.h>

/*
 * YAMNet's log-mel front-end, ported to plain C (same maths as
 * model/esp32-yamnet/tools/frontend.py): 16 kHz audio, 25 ms Hann window,
 * 10 ms hop, 64 mel bands from 125 Hz to 7.5 kHz.
 */

#define FE_SAMPLE_RATE 16000
#define FE_NMEL 64
#define FE_PATCH 96      /* frames per model input (0.96 s) */
#define FE_PATCH_HOP 48  /* frames between patches (0.48 s) */

/* Samples read for exactly one model patch: 95 hops plus the last window tail. */
#define FE_PATCH_SAMPLES ((FE_PATCH - 1) * 160 + 400) /* 15600 */

void frontend_init(void);

/* Frames frontend_frames() writes for n samples, after YAMNet's padding. */
int frontend_n_frames(int n);

/* Log-mel spectrogram of n 16 kHz samples, quantized to the model input
 * (q = x / scale + zp), frontend_n_frames(n) rows of FE_NMEL into out.
 * Call with n = FE_PATCH_SAMPLES to get one FE_PATCH x FE_NMEL patch. */
void frontend_frames(const int16_t *pcm, int n, float scale, int zp, int8_t *out);
