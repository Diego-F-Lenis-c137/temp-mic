#include <Arduino.h>
#include <Wire.h>
#include <driver/i2s.h>
#include <Adafruit_MLX90614.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/stream_buffer.h>

#include <math.h>
#include <string.h>

#include "frontend.h"
#include "model_infer.h"
#include "iot_net.h"
#include "yamnet_labels.h"

// Mic (INMP441)
#define I2S_SCK 18
#define I2S_WS  19
#define I2S_SD  4

// Thermometer (GY-906 / MLX90614)
#define I2C_SDA 16
#define I2C_SCL 17

// YAMNet classes "Crying, sobbing" (19) and "Baby cry, infant cry" (20).
static constexpr int kCryClasses[] = {19, 20};
static constexpr float kCryThreshold = 0.65f;
static constexpr int kCryWindows = 3;    // ~1.4 s of sustained crying
static constexpr float kLoudDbfs = -28.0f;

static constexpr int kHopSamples = FE_PATCH_HOP * 160;  // 7680 samples (0.48 s)

Adafruit_MLX90614 mlx;
volatile float objC = NAN, ambC = NAN;
volatile bool mlxOk = false;

static StreamBufferHandle_t g_audio;

// Reads temperature on its own task so the mic is never blocked.
void tempTask(void *) {
    for (;;) {
        objC = mlx.readObjectTempC();
        ambC = mlx.readAmbientTempC();
        vTaskDelay(pdMS_TO_TICKS(250));
    }
}

// I2S -> int16 PCM -> stream buffer. Only this task touches the I2S driver.
void audioCaptureTask(void *) {
    int32_t raw[256];
    int16_t pcm[256];
    for (;;) {
        size_t bytes = 0;
        if (i2s_read(I2S_NUM_0, raw, sizeof(raw), &bytes, portMAX_DELAY) != ESP_OK) continue;
        int n = bytes / 4;
        for (int i = 0; i < n; i++) {
            // INMP441 is 24-bit left-aligned in a 32-bit word.
            pcm[i] = (int16_t)(raw[i] >> 16);
        }
        if (n > 0) {
            // Never block here: a full buffer means inference fell behind, and
            // blocking would overrun the I2S DMA instead.
            xStreamBufferSend(g_audio, pcm, n * sizeof(int16_t), 0);
        }
    }
}

static float rmsDbfs(const int16_t *samples, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double v = samples[i];
        sum += v * v;
    }
    double rms = sqrt(sum / (double)n);
    if (rms < 1.0) rms = 1.0;
    return (float)(20.0 * log10(rms / 32768.0));
}

// Holds the last FE_PATCH_SAMPLES samples; each new kHopSamples shifts the window.
static int16_t g_window[FE_PATCH_SAMPLES];
static int8_t g_mel[FE_PATCH * FE_NMEL];

void inferenceTask(void *) {
    int16_t incoming[kHopSamples];
    int cryRun = 0;

    for (;;) {
        // Gather one hop of audio (0.48 s).
        int got = 0;
        while (got < (int)sizeof(incoming)) {
            size_t r = xStreamBufferReceive(g_audio, (uint8_t *)incoming + got,
                                            sizeof(incoming) - got, portMAX_DELAY);
            if (r == 0) break;
            got += r;
        }
        if (got < (int)sizeof(incoming)) continue;

        // Slide the window: drop the oldest hop, append the new one.
        memmove(g_window, g_window + kHopSamples,
                (FE_PATCH_SAMPLES - kHopSamples) * sizeof(g_window[0]));
        memcpy(g_window + (FE_PATCH_SAMPLES - kHopSamples), incoming, sizeof(incoming));

        if (modelInferClassCount() == 0 || modelInferInputScale() <= 0.0f) {
            Serial.println("Skipping inference: no model loaded");
            continue;
        }

        frontend_frames(g_window, FE_PATCH_SAMPLES,
                        modelInferInputScale(), modelInferInputZeroPoint(), g_mel);

        InferenceResult r;
        if (!modelInferRun(g_mel, modelInferInputFrames(), modelInferInputMels(), &r)) {
            continue;
        }

        // The top-3 is enough: a real cry scores clearly highest, so it is always
        // among the three best classes when it matters.
        float cryScore = 0.0f;
        for (int j = 0; j < 3; j++) {
            for (int idx : kCryClasses) {
                if (r.top_index[j] == idx && r.top_score[j] > cryScore)
                    cryScore = r.top_score[j];
            }
        }
        cryRun = (cryScore >= kCryThreshold) ? cryRun + 1 : 0;
        bool crying = cryRun >= kCryWindows;

        float dbfs = rmsDbfs(g_window, FE_PATCH_SAMPLES);
        bool loud = dbfs >= kLoudDbfs;

        IotStatus st = {};
        st.valid = true;
        st.hasTemperature = mlxOk && !isnan(objC);
        st.temperatureC = objC;
        st.hasSoundDb = true;
        st.soundDb = dbfs;
        st.crying = crying;
        strncpy(st.soundState, crying ? "crying" : (loud ? "loud" : "quiet"),
                sizeof(st.soundState) - 1);
        const char *top = modelInferClassName(r.top_index[0]);
        strncpy(st.topClass, top ? top : "?", sizeof(st.topClass) - 1);
        st.confidence = r.top_score[0];
        iotNetPublish(st);

        Serial.printf("Mic %.1f dBFS | %s: %.2f | cry %.2f | temp %.1f C | fw %.1f KB\n",
                      dbfs, st.topClass, st.confidence, cryScore,
                      st.hasTemperature ? st.temperatureC : 0.0f,
                      modelInferArenaUsed() / 1024.0f);
    }
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("Booted, starting sensors...");

    Wire.begin(I2C_SDA, I2C_SCL);
    mlxOk = mlx.begin();
    if (mlxOk) {
        xTaskCreatePinnedToCore(tempTask, "temp", 4096, NULL, 1, NULL, 0);
    } else {
        Serial.println("MLX90614 not found, check wiring");
    }

    i2s_config_t cfg = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = FE_SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = 0,
        .dma_buf_count = 4,
        .dma_buf_len = 256,
        .use_apll = false,
    };
    i2s_pin_config_t pins = {
        .mck_io_num = I2S_PIN_NO_CHANGE,
        .bck_io_num = I2S_SCK,
        .ws_io_num = I2S_WS,
        .data_out_num = I2S_PIN_NO_CHANGE,
        .data_in_num = I2S_SD,
    };
    i2s_driver_install(I2S_NUM_0, &cfg, 0, NULL);
    i2s_set_pin(I2S_NUM_0, &pins);

    frontend_init();

    bool modelOk = modelInferInit();
    if (!modelOk) {
        Serial.println("Model init failed; /status will report no detections");
    }
    (void)modelOk;

    // Buffer ~1 s of audio so inference (a few hundred ms) never blocks the mic.
    g_audio = xStreamBufferCreate(FE_PATCH_SAMPLES * sizeof(int16_t),
                                  kHopSamples * sizeof(int16_t));
    if (!g_audio) {
        Serial.println("Could not create audio stream buffer");
    }

    iotNetBegin();

    xTaskCreatePinnedToCore(audioCaptureTask, "audio", 4096, NULL, 3, NULL, 1);
    xTaskCreatePinnedToCore(inferenceTask, "infer", 8192, NULL, 2, NULL, 0);
}

void loop() {
    iotNetLoop();
    vTaskDelay(pdMS_TO_TICKS(10));
}
