#include "model_infer.h"

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <new>

#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "frontend.h"
#include "yamnet_labels.h"

/* Embedded by PlatformIO's board_build.embed_files = model/model.tflite. */
extern const uint8_t model_tflite_start[] asm("_binary_model_model_tflite_start");
extern const uint8_t model_tflite_end[] asm("_binary_model_model_tflite_end");

namespace {

constexpr int kOps = 12;

const tflite::Model *g_model = nullptr;
tflite::MicroInterpreter *g_interp = nullptr;
uint8_t *g_arena = nullptr;
size_t g_arena_size = 0;
tflite::MicroMutableOpResolver<kOps> g_resolver;

int g_class_count = 0;
int g_in_frames = 0;
int g_in_mels = 0;
float g_in_scale = 0.0f;
int g_in_zero_point = 0;

void registerOps(tflite::MicroMutableOpResolver<kOps> &ops) {
    /* YAMNet's op set plus a couple of common extras; unused slots are harmless. */
    ops.AddConv2D();
    ops.AddDepthwiseConv2D();
    ops.AddFullyConnected();
    ops.AddLogistic();
    ops.AddMaximum();
    ops.AddMean();
    ops.AddMinimum();
    ops.AddReshape();
    ops.AddSoftmax();
    ops.AddAdd();
    ops.AddMul();
    ops.AddPad();
}

int dimsCount(const TfLiteTensor *t) {
    int n = 1;
    for (int i = 0; i < t->dims->size; i++) n *= t->dims->data[i];
    return n;
}

/* Try growing arenas until AllocateTensors fits, so the tiny placeholder and
 * the ~264 KB YAMNet share the same code and we waste as little RAM as possible. */
bool allocateInterpreter() {
    static const size_t kKb[] = {32, 48, 64, 96, 128, 160, 192, 224, 256, 272, 288};

    for (size_t kb : kKb) {
        size_t size = kb * 1024;
        auto *arena = static_cast<uint8_t *>(
            heap_caps_malloc(size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (!arena) continue;

        void *storage = malloc(sizeof(tflite::MicroInterpreter));
        if (!storage) {
            free(arena);
            continue;
        }

        auto *interp = new (storage) tflite::MicroInterpreter(g_model, g_resolver, arena, size);
        if (interp->AllocateTensors() == kTfLiteOk) {
            g_interp = interp;
            g_arena = arena;
            g_arena_size = size;
            return true;
        }

        interp->~MicroInterpreter();
        free(storage);
        free(arena);
    }
    return false;
}

}  // namespace

bool modelInferInit() {
    g_model = tflite::GetModel(model_tflite_start);
    if (g_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("Model schema %d != supported %d\n",
                      (int)g_model->version(), (int)TFLITE_SCHEMA_VERSION);
        return false;
    }
    Serial.printf("Model in flash: %u bytes\n",
                  (unsigned)(model_tflite_end - model_tflite_start));

    registerOps(g_resolver);
    if (!allocateInterpreter()) {
        Serial.println("AllocateTensors failed at every arena size");
        return false;
    }

    TfLiteTensor *in = g_interp->input(0);
    TfLiteTensor *out = g_interp->output(0);
    g_in_scale = in->params.scale;
    g_in_zero_point = in->params.zero_point;

    if (in->dims->size >= 3) {
        g_in_frames = in->dims->data[in->dims->size - 2];
        g_in_mels = in->dims->data[in->dims->size - 1];
    } else {
        int count = dimsCount(in);
        g_in_frames = FE_PATCH;
        g_in_mels = count / FE_PATCH;
    }
    g_class_count = dimsCount(out);

    Serial.printf("Model ready: input %dx%d (scale %.6f, zp %d), %d classes, "
                  "arena %u/%u KB\n",
                  g_in_frames, g_in_mels, g_in_scale, g_in_zero_point, g_class_count,
                  (unsigned)(g_interp->arena_used_bytes() / 1024),
                  (unsigned)(g_arena_size / 1024));
    return true;
}

bool modelInferRun(const int8_t *patch, int frames, int mels, InferenceResult *out) {
    if (!g_interp || !out) return false;

    TfLiteTensor *in = g_interp->input(0);
    const int expected = frames * mels;
    if (expected != dimsCount(in)) {
        Serial.printf("Input size %d != model %d\n", expected, dimsCount(in));
        return false;
    }

    if (in->type == kTfLiteInt8) {
        memcpy(in->data.int8, patch, expected);
    } else if (in->type == kTfLiteFloat32) {
        for (int i = 0; i < expected; i++)
            in->data.f[i] = (patch[i] - g_in_zero_point) * g_in_scale;
    } else {
        Serial.println("Unsupported input dtype");
        return false;
    }

    if (g_interp->Invoke() != kTfLiteOk) {
        Serial.println("Invoke failed");
        return false;
    }

    TfLiteTensor *t = g_interp->output(0);
    const int n = dimsCount(t);
    out->ok = true;
    out->class_count = n;
    out->top_index[0] = out->top_index[1] = out->top_index[2] = -1;
    out->top_score[0] = out->top_score[1] = out->top_score[2] = 0.0f;
    out->max_score = 0.0f;

    for (int k = 0; k < n; k++) {
        float score = (t->type == kTfLiteInt8)
                          ? (t->data.int8[k] - t->params.zero_point) * t->params.scale
                          : t->data.f[k];
        if (score > out->max_score) out->max_score = score;
        for (int j = 0; j < 3; j++) {
            if (out->top_index[j] < 0 || score > out->top_score[j]) {
                for (int m = 2; m > j; m--) {
                    out->top_index[m] = out->top_index[m - 1];
                    out->top_score[m] = out->top_score[m - 1];
                }
                out->top_index[j] = k;
                out->top_score[j] = score;
                break;
            }
        }
    }
    return true;
}

int modelInferInputFrames() { return g_in_frames; }
int modelInferInputMels() { return g_in_mels; }
float modelInferInputScale() { return g_in_scale; }
int modelInferInputZeroPoint() { return g_in_zero_point; }
int modelInferClassCount() { return g_class_count; }
size_t modelInferArenaUsed() { return g_interp ? g_interp->arena_used_bytes() : 0; }
size_t modelInferArenaSize() { return g_arena_size; }

const char *modelInferClassName(int index) {
    if (index >= 0 && index < YAMNET_NUM_CLASSES) return kYamnetLabels[index];
    return "?";
}
