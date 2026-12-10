#pragma once
#include <Arduino.h>

/*
 * Connectivity for the Babenitor app (see Babenitor/docs/AUDIO_BOARD_API.md).
 *
 * The board joins the home Wi-Fi as a station, announces itself over mDNS as
 * "babe-audio" (_babenitor._tcp, TXT type=audio) and serves plain HTTP:
 *
 *   GET /info    -> {"type":"audio","name":"babe-audio","fw":"0.2"}
 *   GET /status  -> temperature_c, sound_db, sound_state, crying, age_ms, ...
 *
 * The app's existing esp32/HttpEsp32Bridge.kt polls /status every second, so no
 * app change is needed. If no saved/compiled network works, the board opens the
 * setup AP "babe-audio-setup" (192.168.0.1) with POST /update-creds.
 */

struct IotStatus {
    bool valid;
    bool hasTemperature;
    float temperatureC;
    bool hasSoundDb;
    float soundDb;
    bool crying;
    char soundState[8];   /* "quiet" | "crying" | "loud" */
    char topClass[48];    /* best YAMNet class for the last window */
    float confidence;
    uint32_t updatedAtMs; /* millis() when this snapshot was produced */
};

void iotNetBegin();
void iotNetLoop();

/* Thread-safe: called from the inference task, read from the HTTP handler. */
void iotNetPublish(const IotStatus &status);

bool iotNetConnected();
IPAddress iotNetAddress();
