#pragma once
#include <stddef.h>
#include <stdint.h>

/*
 * Loads the .tflite embedded in flash (model/model.tflite, see platformio.ini)
 * and runs it on YAMNet-shaped log-mel patches. Nothing here is YAMNet specific:
 * the input/output shape and quantization are read back from the model, so the
 * real YAMNet INT8 file drops in with no code changes.
 */

struct InferenceResult {
    bool ok;
    int class_count;
    int top_index[3];
    float top_score[3];
    float max_score;
};

bool modelInferInit();

/* Patch is `frames * mels` int8 log-mel values (one YAMNet patch is 96x64). */
bool modelInferRun(const int8_t *patch, int frames, int mels, InferenceResult *out);

int modelInferInputFrames();
int modelInferInputMels();
float modelInferInputScale();
int modelInferInputZeroPoint();
int modelInferClassCount();
size_t modelInferArenaUsed();
size_t modelInferArenaSize();

/* Display name for a class index (from YAMNet's class map), or "?" if unknown. */
const char *modelInferClassName(int index);
